"""Multi-turn chatbot: conversation state + recommendation tools + verified answers.

One pipeline serves ``/chat`` and ``/chat/stream``:

1. load the conversation (owner-checked) and the catalog snapshot;
2. understand the turn (parser, optional LLM) and update the slot state;
3. call a recommendation tool for the intent (search, similar, accessories,
   compare, product question);
4. emit the product cards first, then verified LLM prose and any price quotes
   rendered by the backend, with a deterministic answer when the LLM is unavailable;
5. save state, log the turn and the served list.
"""

from __future__ import annotations

import asyncio
import logging
import re
from contextlib import aclosing
from dataclasses import dataclass, field
from decimal import Decimal
from typing import AsyncIterator

import httpx

from app.core.privacy import redact_pii
from app.core.taxonomy import fold, names_power_bank
from app.repositories import conversation_repository as conversations
from app.schemas.chat import ChatResponse, RecommendedProductSummary, RecommendedVariantSummary
from app.schemas.consultation import ConsultationRequirements
from app.schemas.conversation import ConversationState, StateUpdate, TurnInterpretation, apply_update, start_product_topic
from app.schemas.product import Product
from app.services import chat_image, chat_tools, llm_client, recommendation_tracking
from app.services.llm_client import chat_deadline, report_failure
from app.services.catalog_variant import VARIANT_SNAPSHOT_KEY, VariantEligibility, evaluate_product_variants
from app.services.chat_nlu import asks_product_price, current_product_request, interpret_turn, parse_turn, product_attribute
from app.services.consultation_core import capacity_gb
# Module reference (not names) so the catalog loader can be swapped at runtime/tests.
from app.services import chat_common

logger = logging.getLogger("ai-service.chat-v2")

ASK_CATEGORY = (
    "Bạn đang tìm loại sản phẩm nào (laptop, điện thoại, tai nghe, màn hình...) "
    "và ngân sách khoảng bao nhiêu?"
)
OFF_TOPIC = "Mình chỉ hỗ trợ tư vấn mua sắm tại Kyro Store. " + ASK_CATEGORY
SYSTEM_PROMPT = (
    "Bạn là trợ lý tư vấn mua sắm thiết bị công nghệ của Kyro Store. Trả lời tiếng Việt, "
    "tự nhiên, ngắn gọn (1-3 câu).\n"
    "- Chỉ dùng DỮ KIỆN bên dưới; không thêm sản phẩm, thông số hay giá khác.\n"
    "- Khi nhắc sản phẩm, viết [Tên sản phẩm](/product/ID).\n"
    "- Hệ thống hiển thị giá từ catalog. Không tự viết số tiền, khoảng giá, mức chênh lệch "
    "hoặc lặp số tiền ngân sách trong phần giải thích.\n"
    "- Giải thích ngắn vì sao từng sản phẩm hợp với nhu cầu; có thể kết thúc bằng một câu hỏi "
    "giúp thu hẹp lựa chọn.\n"
    "- Hệ thống tự hiển thị thông số màn hình, pin, trọng lượng, kích thước và tình trạng thiếu dữ liệu. "
    "Trong lời của bạn, không diễn giải, đánh giá hơn kém, ước lượng hay nhận xét dữ liệu thiếu về các thông số đó. "
    "Không suy ra thời lượng sử dụng từ dung lượng pin.\n"
)


@dataclass
class TurnPlan:
    conversation: conversations.LoadedConversation
    state: ConversationState
    interpretation: TurnInterpretation
    products: list[Product] = field(default_factory=list)          # cards, in order
    matched_variants: dict[int, list] = field(default_factory=dict)
    reasons: dict[int, list[str]] = field(default_factory=dict)
    facts: str = ""                 # context for the LLM; empty = no LLM prose
    fallback: str = ""              # deterministic answer
    catalog_summary: str = ""       # exact catalog facts appended to LLM prose
    suffix: str = ""                # deterministic text appended after prose
    recommendation_id: str | None = None
    model_version: str | None = None
    source: str = "database"
    llm_task: str = ""              # instruction for this intent
    positions: list[int] = field(default_factory=list)  # positions in the previous list (compare/question)
    deadline: float | None = None


# ---------------------------------------------------------------- helpers
def _price(product: Product) -> int:
    return int(product.discounted_price or product.original_price or 0)


def _fmt_money(value: int) -> str:
    return f"{value:,} VNĐ".replace(",", ".") if value > 0 else "chưa rõ giá"


_BATTERY_PLACEHOLDER = re.compile(r"(?:0(?:[.,]0+)?|5)\s*(?:mah)?", re.I)
_BATTERY_RUNTIME = re.compile(r"\bpin\b.*\b(?:bao lau|bao nhieu gio|may gio|thoi luong)\b|\bthoi luong pin\b")
_SCREEN_INCHES = re.compile(r'^(\d+(?:[.,]\d+)?)\s*(?:inch\b|")')


def _battery_spec(product: Product) -> str | None:
    for value in (product.battery_capacity, product.battery_type):
        if value and value.strip() and not _BATTERY_PLACEHOLDER.fullmatch(value.strip()):
            return value.strip()
    return None


def _catalog_specs(product: Product) -> list[str]:
    parts = []
    if product.screen_size:
        parts.append(f"màn hình {product.screen_size}")
    if battery := _battery_spec(product):
        parts.append(f"pin {battery}")
    if product.weight:
        parts.append(f"trọng lượng {product.weight}")
    return parts


def _configuration_specs(product: Product, variants: list | None) -> list[str]:
    parts = []
    if variants:
        row = variants[0]
        if getattr(row, "ram_gb", None):
            parts.append(f"RAM {row.ram_gb}GB")
        if getattr(row, "storage_gb", None):
            parts.append(f"bộ nhớ {row.storage_gb}GB")
        parts.append(f"SKU {row.sku}")
    else:
        if product.ram_capacity:
            parts.append(f"RAM {product.ram_capacity}")
        if product.rom_capacity:
            parts.append(f"bộ nhớ {product.rom_capacity}")
    return parts


def _spec_line(product: Product, variants: list | None) -> str:
    return ", ".join([*_configuration_specs(product, variants), *_catalog_specs(product)])


def _recommendation_specs(plan: TurnPlan) -> str:
    rows = []
    for product in plan.products:
        catalog_specs = _catalog_specs(product)
        if not catalog_specs:
            continue
        specs = ", ".join([
            *_configuration_specs(product, plan.matched_variants.get(product.product_id)), *catalog_specs,
        ])
        rows.append(f"- [{product.title}](/product/{product.product_id}) · {specs}")
    return "\n".join(["Thông số theo catalog", *rows]) if rows else ""


def _facts(plan: TurnPlan) -> str:
    lines = []
    if plan.positions:
        lines.append(
            "Khách đang hỏi về sản phẩm ở vị trí "
            + ", ".join(f"số {p}" for p in plan.positions)
            + " trong danh sách vừa gợi ý (chỉ các sản phẩm này được liệt kê bên dưới):"
        )
    for index, product in enumerate(plan.products, start=1):
        specs = ", ".join(_configuration_specs(product, plan.matched_variants.get(product.product_id)))
        why = "; ".join(plan.reasons.get(product.product_id, []))
        label = plan.positions[index - 1] if len(plan.positions) >= index else index
        lines.append(
            f"{label}. [{product.title}](/product/{product.product_id}) | Hãng: {product.brand or 'chưa rõ'}"
            + (f" | {specs}" if specs else "")
            + (f" | Lý do khớp: {why}" if why else "")
        )
    conditions = ", ".join(plan.state.chips()) or "chưa có"
    wanted = [*plan.state.soft_preferences, *([plan.state.usage] if plan.state.usage else [])]
    evidence = _evidence_text(plan)
    unconfirmed = [w for w in wanted if fold(w) not in evidence]
    note = (
        "\nƯu tiên của khách mà catalog CHƯA có dữ liệu xác nhận: " + ", ".join(unconfirmed)
        if unconfirmed else ""
    )
    lines.append(
        f"Danh sách có đúng {len(plan.products)} sản phẩm; nếu nêu số lượng thì phải là "
        f"{len(plan.products)}."
    )
    return f"Điều kiện hiện tại: {conditions}{note}\n" + "\n".join(lines)


def _list_answer(plan: TurnPlan, intro: str) -> str:
    rows = [intro]
    for index, product in enumerate(plan.products, start=1):
        variants = plan.matched_variants.get(product.product_id)
        specs = _spec_line(product, variants)
        if "mỏng nhẹ" in plan.state.soft_preferences and product.dimension:
            specs = ", ".join(filter(None, [specs, f"kích thước {product.dimension}"]))
        why = ", ".join(plan.reasons.get(product.product_id, []))
        position = plan.positions[index - 1] if plan.positions else index
        price = _fmt_money(_price(product))
        if plan.positions and not variants and VARIANT_SNAPSHOT_KEY in (product.specs or {}):
            price = f"giá tham khảo theo sản phẩm: {price}"
            why = "Bạn có thể chọn cấu hình để xem giá theo SKU."
        rows.append(
            f"{position}. [{product.title}](/product/{product.product_id}) - {price}"
            + (f" ({specs})" if specs else "") + (f" - {why}" if why else "")
        )
    return "\n".join(rows)


def _comparison_answer(plan: TurnPlan) -> str:
    answer = _list_answer(plan, "So sánh theo giá và thông số trong catalog:")
    if len(plan.products) != 2:
        return answer
    a, b = plan.products
    first = _SCREEN_INCHES.match(fold(a.screen_size or "").strip())
    second = _SCREEN_INCHES.match(fold(b.screen_size or "").strip())
    if first and second:
        a_inches, b_inches = (Decimal(size.group(1).replace(",", ".")) for size in (first, second))
        if a_inches != b_inches:
            larger, smaller = (a, b) if a_inches > b_inches else (b, a)
            answer += f"\n{larger.title} có màn hình lớn hơn {smaller.title}."
        else:
            answer += "\nHai mẫu có cùng kích thước màn hình."
    return answer


def _target(plan: TurnPlan, catalog: dict[int, Product], position: int | None) -> Product | None:
    shown = plan.state.last_shown_ids
    if position and 1 <= position <= len(shown):
        return catalog.get(shown[position - 1])
    return catalog.get(shown[0]) if shown else None


CHEAPER_RATIO = 0.85


def _cheaper_than(
    state: ConversationState, references: list[int], catalog: dict[int, Product], message: str = "rẻ hơn",
) -> ConversationState | None:
    """Business rule B3: "rẻ hơn cái 2" is cheaper than item 2; a bare "rẻ hơn"
    caps the budget at 85 % of the average price of the items just shown."""
    def shown_price(product_id: int) -> int:
        product = catalog.get(product_id)
        if product is None or not product.is_active:
            return 0
        variant_id = state.last_shown_variant_ids.get(product_id)
        if variant_id is None:
            return _price(product)
        variant = _current_variant(product, variant_id, message)
        return (variant.sale_price_vnd or variant.price_vnd) if variant else 0

    if references:
        if not 1 <= references[0] <= len(state.last_shown_ids):
            return None
        cap = shown_price(state.last_shown_ids[references[0] - 1]) - 1
    else:
        prices = [price for pid in state.last_shown_ids if (price := shown_price(pid))]
        if not prices:
            return None
        # Rounded down to 100k so the chip reads "≤ 16tr", not "≤ 16,074,690đ".
        cap = int(sum(prices) / len(prices) * CHEAPER_RATIO) // 100_000 * 100_000
    if cap <= 0:
        return None
    if state.budget_ceiling is not None:
        cap = min(cap, state.budget_ceiling)
    return state.model_copy(update={"budget_max": cap, "budget_target": None})


# ---------------------------------------------------------------- intent handlers
def _search(plan: TurnPlan, catalog: list[Product], message: str, user_id: int, db, k: int) -> None:
    state = plan.state
    excluded = set(state.last_shown_ids) if plan.interpretation.wants_alternatives else set()
    from app.services.catalog_quality import recommendable

    # Products with implausible prices are not recommended until the catalog is fixed.
    pool = recommendable(catalog)
    if state.accessory_type == "power_bank":
        pool = [p for p in pool if names_power_bank(p.title) or names_power_bank(p.category_name or "")]
    eligibility = chat_tools.eligible_products(state.to_requirements(message), pool, title_category=True)
    candidates = [p for pid, p in eligibility.candidates.items() if pid not in excluded]
    if not candidates:
        conditions = ", ".join(state.chips())
        plan.fallback = (
            f"Chưa có sản phẩm nào đáp ứng đủ các điều kiện: {conditions}. "
            "Bạn muốn nới điều kiện nào (ví dụ tăng ngân sách hoặc bỏ yêu cầu hãng)?"
            if conditions else ASK_CATEGORY
        )
        return
    profile, popularity, popular_ids = chat_tools.behaviour_signals(db, user_id, catalog)
    query_text = " ".join(filter(None, [message, state.usage, *state.soft_preferences]))
    ranked = chat_tools.rank_products(
        candidates, query_text=query_text,
        soft_preferences=[*state.soft_preferences, *([state.usage] if state.usage else [])],
        profile=profile, popularity=popularity, popular_ids=popular_ids,
        budget_target=state.budget_target, preferred_brands=state.brands_preferred, k=k,
    )
    plan.products = [r.product for r in ranked]
    plan.reasons = {r.product.product_id: r.reasons for r in ranked}
    plan.matched_variants = {
        pid: rows for pid, rows in eligibility.matched_variants.items()
        if pid in {p.product_id for p in plan.products}
    }
    if "mỏng nhẹ" in state.soft_preferences:
        plan.fallback = _list_answer(
            plan, "Các lựa chọn để bạn đối chiếu trọng lượng và kích thước theo catalog:",
        )
    else:
        plan.llm_task = "Giới thiệu các sản phẩm phù hợp với điều kiện của khách."
        plan.fallback = _list_answer(plan, "Các lựa chọn đáp ứng điều kiện của bạn:")


def _from_recommendation(plan: TurnPlan, response, catalog: dict[int, Product], k: int) -> None:
    items = [item for item in (response.items if response else []) if item.product_id in catalog]
    for item in items[:k]:
        product = catalog[item.product_id]
        if item.original_price is not None:
            product = product.model_copy(update={
                "original_price": item.original_price, "discounted_price": item.discounted_price,
            })
        plan.products.append(product)
        plan.reasons[item.product_id] = [item.reason] if item.reason else []
        if item.selected_variant is not None:
            plan.matched_variants[item.product_id] = [item.selected_variant]


def _similar(plan: TurnPlan, catalog_list: list[Product], catalog: dict[int, Product], k: int) -> None:
    from app.services.recommendation.sku_projection import InvalidTargetVariant
    from app.services.recommendation_service import recommend_similar_products

    refs = plan.interpretation.references
    target = _target(plan, catalog, refs[0] if refs else None)
    if target is None:
        plan.fallback = "Bạn muốn tìm sản phẩm tương tự với mẫu nào? Hãy chọn một sản phẩm trước nhé."
        return
    variant_id = plan.state.last_shown_variant_ids.get(target.product_id)
    cheaper = plan.interpretation.cheaper
    if cheaper and variant_id is None and not _price(target):
        plan.fallback = f"Catalog chưa ghi nhận giá của {target.title} để tìm mẫu rẻ hơn."
        return
    try:
        response = recommend_similar_products(
            catalog_list, target.product_id, limit=k, target_variant_id=variant_id, cheaper_only=cheaper,
            min_candidate_price=plan.state.budget_min, max_candidate_price=plan.state.budget_ceiling,
        )
    except InvalidTargetVariant:
        plan.fallback = f"Cấu hình vừa gợi ý của {target.title} hiện không còn khả dụng. Bạn có thể chọn lại mẫu khác."
        return
    _from_recommendation(plan, response, catalog, k)
    relation = "tương tự và rẻ hơn" if cheaper else "tương tự"
    if not plan.products:
        plan.fallback = f"Chưa có sản phẩm {relation} {target.title} trong catalog."
        return
    if not cheaper:
        plan.llm_task = f"Giới thiệu sản phẩm tương tự [{target.title}](/product/{target.product_id})."
    plan.fallback = _list_answer(plan, f"Sản phẩm {relation} {target.title}:")


def _accessories(plan: TurnPlan, catalog_list: list[Product], catalog: dict[int, Product], db, k: int) -> None:
    from app.services.recommendation_service import recommend_accessories

    refs = plan.interpretation.references
    target = _target(plan, catalog, refs[0] if refs else None)
    if target is None:
        plan.fallback = "Bạn muốn tìm phụ kiện cho sản phẩm nào?"
        return
    response = recommend_accessories(catalog_list, target.product_id, limit=k, db=db)
    _from_recommendation(plan, response, catalog, k)
    if not plan.products:
        plan.fallback = f"Chưa có phụ kiện phù hợp với {target.title} trong catalog."
        return
    plan.llm_task = f"Gợi ý phụ kiện dùng kèm [{target.title}](/product/{target.product_id}); không khẳng định tương thích."
    plan.fallback = _list_answer(plan, f"Phụ kiện có thể dùng kèm {target.title}:")
    plan.suffix = "Catalog chưa xác nhận khả năng tương thích của từng phụ kiện với cấu hình bạn chọn."


def _current_variant(product: Product, variant_id: int, message: str) -> VariantEligibility | None:
    try:
        rows = evaluate_product_variants(
            ConsultationRequirements(raw_query=message), product, policy="catalog_name_claims",
        )
    except ValueError:
        logger.warning("Could not read SKU snapshot for chat product %s", product.product_id)
        return None
    return next(
        (row for row in rows if row.variant_id == variant_id and row.active and (row.sale_price_vnd or row.price_vnd)),
        None,
    )


def _charging_answer(product: Product) -> str:
    name = f"[{product.title}](/product/{product.product_id})"
    keys = {"fast charging", "fast charging power", "charging power", "charging wattage", "sac nhanh", "cong suat sac"}
    for key, value in (product.specs or {}).items():
        if fold(key.replace("_", " ").replace("-", " ")).strip() not in keys:
            continue
        if isinstance(value, str) and value.strip() not in {"", "0", "-"}:
            return f"Thông tin sạc của {name} theo catalog: {value.strip()}."
        if isinstance(value, bool):
            return f"Catalog ghi nhận {name} {'có' if value else 'không'} hỗ trợ sạc nhanh."
    return f"Catalog chưa xác nhận {name} có hỗ trợ sạc nhanh hay công suất sạc bao nhiêu."


def _compare_or_question(plan: TurnPlan, catalog: dict[int, Product], message: str) -> None:
    shown = plan.state.last_shown_ids
    refs = plan.interpretation.references
    comparing = plan.interpretation.intent == "compare"
    price_question = not comparing and asks_product_price(message)
    attribute = None if comparing or price_question else product_attribute(message)
    if attribute and not refs and len(shown) > 1:
        folded = fold(message)
        refs = [index for index, pid in enumerate(shown, 1) if pid in catalog and fold(catalog[pid].title) in folded]
        if not refs and plan.state.focused_product_id in shown:
            refs = [shown.index(plan.state.focused_product_id) + 1]
        if not refs:
            label = "màn hình" if attribute == "screen" else "sạc nhanh"
            plan.fallback = f"Bạn muốn hỏi về {label} của mẫu số mấy trong danh sách vừa gợi ý?"
            return
    if price_question and not refs and len(shown) > 1:
        plan.fallback = "Bạn muốn xem giá của mẫu số mấy trong danh sách vừa gợi ý?"
        return
    if comparing:
        positions = refs or [1, 2]
    elif price_question or attribute:
        positions = refs or [1]
    else:
        positions = refs[:1] or [1]

    unavailable = []
    missing = [position for position in refs if not 1 <= position <= len(shown)]
    for position in dict.fromkeys(p for p in positions if 1 <= p <= len(shown)):
        product_id = shown[position - 1]
        product = catalog.get(product_id)
        if product is None or not product.is_active:
            unavailable.append(position)
            continue
        variant_id = plan.state.last_shown_variant_ids.get(product_id)
        if variant_id is not None:
            variant = _current_variant(product, variant_id, message)
            if variant is None:
                unavailable.append(position)
                continue
            product = product.model_copy(update={
                "original_price": variant.price_vnd, "discounted_price": variant.sale_price_vnd,
            })
            plan.matched_variants[product_id] = [variant]
        plan.products.append(product)
        plan.positions.append(position)

    if unavailable:
        items = ", ".join(str(position) for position in unavailable)
        plan.suffix = f"Chưa thể xác nhận giá của cấu hình ở vị trí {items}. Bạn có thể chọn lại mẫu khác."
    if missing:
        items = ", ".join(str(position) for position in missing)
        note = f"Danh sách vừa gợi ý không có mẫu ở vị trí {items}. Bạn có thể chọn một mẫu trong danh sách."
        plan.suffix = f"{plan.suffix}\n{note}" if plan.suffix else note
    if not plan.products:
        if plan.suffix:
            plan.fallback, plan.suffix = plan.suffix, ""
            return
        plan.fallback = (
            "Cần ít nhất hai mẫu trong cùng danh sách để so sánh."
            if comparing else "Bạn đang hỏi về sản phẩm nào? Hãy tìm sản phẩm trước rồi hỏi tiếp nhé."
        )
        return
    if comparing:
        if len(plan.products) > 1:
            plan.catalog_summary = _comparison_answer(plan)
            plan.fallback = plan.catalog_summary
            plan.llm_task = (
                "So sánh hãng, RAM và bộ nhớ theo dữ kiện. Phần giá và màn hình do hệ thống hiển thị. "
                "Không bình luận về giá hoặc màn hình."
            )
        else:
            plan.fallback = _list_answer(plan, "Cần ít nhất hai mẫu để so sánh. Đây là mẫu hiện có:")
    elif price_question:
        plan.fallback = _list_answer(plan, "Giá theo catalog:")
    elif attribute == "fast_charging":
        plan.fallback = "\n".join(_charging_answer(product) for product in plan.products)
    elif _BATTERY_RUNTIME.search(fold(message)):
        plan.fallback = _list_answer(plan, "Thông tin pin theo catalog:") + (
            "\nCatalog chưa ghi nhận thời lượng pin đo trong điều kiện sử dụng thực tế cho mẫu này."
        )
    else:
        plan.llm_task = (
            "Trả lời trực tiếp câu hỏi của khách về sản phẩm được hỏi, chỉ dựa trên dữ kiện; "
            "nếu dữ kiện không có thông tin được hỏi thì nói rõ catalog chưa ghi nhận."
        )
        plan.fallback = _list_answer(plan, "Thông tin trong catalog:") + (
            "\nThông số không có ở trên là catalog chưa ghi nhận."
        )
        plan.catalog_summary = plan.fallback


# ---------------------------------------------------------------- answer verification
_LINK = re.compile(r"/product/(\d+)")
# "hai lựa chọn", "3 mẫu" (folded text). "một lựa chọn" is usually an article
# ("là một lựa chọn tốt"), and "thứ 2" / "số 2" / "2 mẫu đầu" are positions,
# so those are not counts.
_COUNT_WORDS = {
    # "tư"/"sáu" are left out: folded they read "tu"/"sau" ("từ sản phẩm", "sau mẫu này").
    "hai": 2, "ba": 3, "bon": 4, "nam": 5, "bay": 7, "tam": 8, "chin": 9, "muoi": 10,
}
_COUNT = re.compile(
    r"(?<!thu )(?<!so )\b(\d+|" + "|".join(_COUNT_WORDS) + r")\s+"
    r"(?:lua chon|mau|san pham|goi y|phuong an|chiec|model|ung vien)\b(?!\s+(?:dau|tren|cuoi))"
)


def wrong_count(sentence: str, plan: TurnPlan) -> bool:
    """The sentence states how many products there are, and the number differs
    from the cards actually shown."""
    for word in _COUNT.findall(fold(sentence)):
        value = int(word) if word.isdigit() else _COUNT_WORDS[word]
        if value != len(plan.products):
            return True
    return False


_NUMBER_WORD = r"(?:mot|hai|ba|bon|tu|nam|lam|sau|bay|tam|chin|muoi|tram|ruoi)"
_MONEY_TEXT = re.compile(
    rf"\b(?:\d+(?:[.,]\d+)*|{_NUMBER_WORD})\s*(?:trieu\b|tr(?=\b|\d)|cu\b|nghin\b|ngan\b|vnd\b|usd\b|₫)"
    r"|\b\d{2,}(?:[.,]\d+)*\s*(?:k|d)\b|(?:₫|\$)\s*\d|\b\d{1,3}(?:[., ]\d{3}){2,}\b"
    rf"|(?<!danh )\bgia\b(?:\s+(?:ban|niem yet|khuyen mai|chi|la|khoang|tam|tu|duoi|tren|con))*"
    rf"(?:\s*:\s*$|\s*:?\s*(?:\d|{_NUMBER_WORD}\b))"
)
_DONG_CURRENCY = re.compile(r"\bđồng\b(?!\s+(?:hồ|bộ|thời|ý|nhất|nghĩa)\b)")
_COMPARISON_CATALOG_ONLY = re.compile(
    r"\b(?:gia|ngan sach|re hon|dat hon|lon hon|nho hon)\b"
)
_CATALOG_FIELDS = re.compile(
    r"\b(?:pin|thoi luong|sac nhanh|thoi gian (?:su dung|hoat dong)|(?:su dung|dung|hoat dong) (?:ca ngay|lau)|"
    r"man hinh|tan so quet|ltpo|amoled|oled|promotion|kich thuoc|do mong|trong luong|can nang|"
    r"mong nhe|gon nhe|sieu nhe|nang hon|nhe hon|mong hon|day hon|nhe (?:nhat|nha|can))\b"
    r"|\d\s*(?:mah|wh|ah|hz|inch|kg|g|mm|cm)\b"
)
_CATALOG_GAP = re.compile(r"\b(?:catalog|du lieu)\b[^.!?\n]*\b(?:chua|khong) (?:co|ghi|cung cap|xac nhan|neu|du)\b")
_EQUIVALENT = re.compile(r"\b(?:giong nhau|nhu nhau|tuong duong|bang nhau)\b")
_MEMORY_TERMS = (
    (re.compile(r"\bram\b"), "ram_gb", "ram_capacity"),
    (re.compile(r"\b(?:bo nho|luu tru|ssd|rom|o cung)\b"), "storage_gb", "rom_capacity"),
)
_MEMORY_VALUE = re.compile(r"\s*(?:la\s+)?(\d+(?:[.,]\d+)?\s*(?:gb|tb))\b")


# Attribute claims and the catalog terms that can support them (folded text).
_CLAIMS: dict[str, tuple[str, ...]] = {
    r"\bpin\b": ("pin ",),
    r"\bmong nhe\b|\bsieu nhe\b|\bgon nhe\b": ("trong luong", "kg"),
    r"\bchong on\b": ("chong on",),
    r"\bman hinh dep\b|\bsac net\b|\bruc ro\b|\bhien thi dep\b": (
        "oled", "amoled", "120 hz", "144 hz", "240 hz", "promotion",
    ),
    r"\bsac nhanh\b": ("sac nhanh",),
    r"\bcamera\b|\bchup anh\b": ("camera",),
    r"\bben bi\b|\bchong nuoc\b|\bkhang nuoc\b": ("chong nuoc", "ip6"),
}
_DISCLAIMER = re.compile(
    r"chua co thong tin|chua ghi nhan|khong co du lieu|chua ro|chua xac nhan|chua co du lieu"
)


def _evidence_text(plan: TurnPlan) -> str:
    """Folded catalog facts of the shown products (not the customer's wishes)."""
    rows = []
    for product in plan.products:
        rows.append(product.title)
        rows.append(_spec_line(product, plan.matched_variants.get(product.product_id)))
        rows.append(product.description or "")
        rows += list(product.tags or [])
    return fold(" ".join(rows))


def unsupported_claim(sentence: str, plan: TurnPlan) -> bool:
    """True when the sentence asserts an attribute no shown product's facts support.

    Sentences that say the catalog lacks the information are allowed.
    """
    folded = fold(sentence)
    if _DISCLAIMER.search(folded):
        return False
    comparing = plan.interpretation.intent == "compare"
    equivalent = bool(_EQUIVALENT.search(folded))
    linked_ids = {int(pid) for pid in _LINK.findall(sentence)}
    for term, sku_slot, product_slot in _MEMORY_TERMS:
        matches = list(term.finditer(folded))
        written = {
            capacity_gb(number[1]) for mention in matches
            if (number := _MEMORY_VALUE.match(folded, mention.end()))
        }
        if not matches or not (comparing or equivalent or written):
            continue
        values = set()
        for product in plan.products:
            if linked_ids and product.product_id not in linked_ids:
                continue
            variants = plan.matched_variants.get(product.product_id, [])
            values.add(getattr(variants[0], sku_slot) if variants else capacity_gb(getattr(product, product_slot)))
        if not values or None in values or (equivalent and len(values) > 1) or (written and values != written):
            return True
    evidence = _evidence_text(plan)
    return any(
        re.search(pattern, folded) and not any(term in evidence for term in support)
        for pattern, support in _CLAIMS.items()
    )


def sentence_ok(sentence: str, plan: TurnPlan, *, block_catalog_restatements: bool = False) -> bool:
    """Check claims and optionally reserve catalog fields for the backend-rendered summary."""
    if unsupported_claim(sentence, plan) or wrong_count(sentence, plan):
        return False
    allowed_ids = {p.product_id for p in plan.products}
    if any(int(pid) not in allowed_ids for pid in _LINK.findall(sentence)):
        return False
    prose = _DONG_CURRENCY.sub("vnd", _LINK.sub("", sentence.lower()))
    folded = fold(prose)
    for product in plan.products:
        folded = folded.replace(fold(product.title), "")
    if block_catalog_restatements:
        if _CATALOG_FIELDS.search(folded) or _CATALOG_GAP.search(folded):
            return False
        if plan.interpretation.intent == "accessories_for" and "tuong thich" in folded:
            return False
    if plan.interpretation.intent == "compare" and _COMPARISON_CATALOG_ONLY.search(folded):
        return False
    return _MONEY_TEXT.search(folded) is None


_SENTENCE_END = re.compile(r"(?<=[.!?…])\s+|\n+")


async def _verified_stream(chunks: AsyncIterator[str], plan: TurnPlan) -> AsyncIterator[str]:
    """Re-chunk LLM output into sentences and drop any sentence that fails checks."""
    buffer = ""
    async for chunk in chunks:
        buffer += chunk
        parts = _SENTENCE_END.split(buffer)
        for sentence in parts[:-1]:
            if sentence.strip() and sentence_ok(sentence, plan, block_catalog_restatements=True):
                yield sentence.strip() + " "
        buffer = parts[-1]
    if buffer.strip() and sentence_ok(buffer, plan, block_catalog_restatements=True):
        yield buffer.strip()


_DEVICE_NAMES = {
    "phone": "điện thoại", "laptop": "laptop", "tablet": "máy tính bảng",
    "keyboard": "bàn phím", "mouse": "chuột", "headphone": "tai nghe",
    "monitor": "màn hình", "desktop": "máy tính để bàn", "accessory": "phụ kiện",
}


def _identify_device(
    plan: TurnPlan, label: chat_image.DeviceLabel | None, catalog: list[Product], message: str, limit: int,
) -> None:
    plan.state.awaiting_device_code = True
    if label is None:
        plan.fallback = (
            "Dịch vụ nhận diện ảnh hiện chưa khả dụng. "
            "Bạn có thể nhập tên sản phẩm hoặc mã máy để mình tư vấn ngay, hoặc thử lại sau nhé."
        )
        return
    result, exact = chat_image.match_label(label, catalog, plan.state, message)
    device = _DEVICE_NAMES.get(plan.state.category, "")
    item = "máy" if plan.state.category in {"laptop", "phone", "tablet", "desktop"} else "sản phẩm"
    ask_code = f"Bạn có thể gửi thêm mã {item} hoặc ảnh chụp rõ tem thông tin sản phẩm nhé!"
    if not label.logo.strip() and not label.text.strip():
        intro = f"Ảnh có vẻ là {device}, nhưng mình chưa nhận ra hãng." if device else (
            "Mình chưa đọc rõ hãng hoặc tên máy trong ảnh."
        )
        plan.fallback = (
            f"{intro} Bạn cho mình biết hãng và mã {item} hoặc gửi ảnh chụp rõ logo hay tem thông tin sản phẩm nhé!"
        )
        return
    plan.products = list(result.candidates.values())[:min(3, limit)]
    if not plan.products:
        kind = device or "sản phẩm"
        plan.fallback = f"Mình chưa tìm được {kind} khớp trong catalog Kyro. " + ask_code
        return
    plan.matched_variants = {
        p.product_id: result.matched_variants[p.product_id]
        for p in plan.products if p.product_id in result.matched_variants
    }
    if exact:
        plan.state.awaiting_device_code = False
        plan.fallback = _list_answer(plan, "Mẫu khớp trong catalog Kyro:")
    else:
        brands = {p.brand for p in plan.products}
        brand = brands.pop() if len(brands) == 1 else None
        kind = device or "sản phẩm"
        intro = f"Đây có vẻ là {kind} của {brand}. " if brand else ""
        count = "một mẫu" if len(plan.products) == 1 else "một số mẫu"
        suggestion = f"{kind} {brand}" if brand else kind
        plan.fallback = (
            f"{intro}Mình chưa xác định được chính xác mẫu {item}. {ask_code}\n\n"
            f"Dưới đây là {count} {suggestion} bạn có thể tham khảo."
        )


# ---------------------------------------------------------------- pipeline
async def prepare_turn(
    message: str,
    *,
    conversation_id: str | None,
    user_id: int,
    session_id: str | None,
    db,
    limit: int,
    http_client: httpx.AsyncClient | None,
    image_base64: str | None = None,
) -> TurnPlan:
    deadline = chat_deadline()
    conversation, (catalog_list, source) = await asyncio.gather(
        asyncio.to_thread(
            conversations.load_conversation, conversation_id, user_id=user_id, session_id=session_id
        ),
        asyncio.to_thread(chat_common._load_chat_catalog_snapshot),
    )
    catalog = {p.product_id: p for p in catalog_list}
    state = conversation.state
    device_label = None
    if image_base64:
        state = ConversationState(turns=state.turns, topic_started_at=state.turns)
        device_label = await chat_image.read_device_label(image_base64, http_client, deadline=deadline)
        interpretation = parse_turn(message, state)
        interpretation.intent = "recommend"
        state = apply_update(state, interpretation.update)
    else:
        if state.awaiting_device_code:
            device_label = chat_image.follow_up_label(message)
            state = state.model_copy(update={"awaiting_device_code": False})
        if device_label:
            interpretation = TurnInterpretation(intent="recommend")
        else:
            interpretation = await interpret_turn(
                message, state, conversation.history, deadline=deadline,
                catalog_brands={p.brand for p in catalog_list if p.brand}, http_client=http_client,
            )
    plan = TurnPlan(conversation, state, interpretation, source=source, deadline=deadline)
    intent = interpretation.intent
    k = max(1, min(limit, 6))

    if image_base64 or device_label:
        _identify_device(plan, device_label, catalog_list, message, k)
    elif intent == "reset":
        plan.state = ConversationState(turns=state.turns, topic_started_at=state.turns)
        plan.fallback = "Mình đã xóa các điều kiện cũ. " + ASK_CATEGORY
    elif intent == "greeting":
        plan.fallback = chat_common.GREETING_REPLY
    elif intent == "policy":
        plan.fallback = chat_common.get_store_qa_response(" ".join(fold(message).split())) or OFF_TOPIC
    elif intent == "off_topic":
        plan.fallback = OFF_TOPIC
    elif intent == "recommend":
        state = apply_update(start_product_topic(state, interpretation.update), interpretation.update)
        needs_price_anchor = interpretation.cheaper and (state.last_shown_ids or interpretation.references)
        cheaper_state = _cheaper_than(state, interpretation.references, catalog, message) if needs_price_anchor else state
        if cheaper_state is None:
            plan.state = state.model_copy(update={"turns": state.turns + 1})
            plan.fallback = "Chưa thể xác nhận giá của mẫu dùng làm mốc. Bạn có thể chọn một mẫu trong danh sách vừa gợi ý."
            return plan
        state = cheaper_state
        plan.state = state
        if not state.category and not state.has_hard_slots and not state.usage:
            plan.fallback = ASK_CATEGORY
        else:
            await asyncio.to_thread(_search, plan, catalog_list, current_product_request(message), user_id, db, k)
    elif intent == "similar_to":
        update = interpretation.update
        plan.state = apply_update(state, StateUpdate(
            budget_min=update.budget_min, budget_max=update.budget_max, budget_target=update.budget_target,
        ))
        await asyncio.to_thread(_similar, plan, catalog_list, catalog, k)
    elif intent == "accessories_for":
        await asyncio.to_thread(_accessories, plan, catalog_list, catalog, db, k)
    elif intent in {"compare", "product_question"}:
        _compare_or_question(plan, catalog, message)
        if intent == "product_question" and len(plan.products) == 1:
            plan.state = plan.state.model_copy(update={"focused_product_id": plan.products[0].product_id})
    else:
        plan.fallback = ASK_CATEGORY if not state.has_hard_slots else OFF_TOPIC

    if intent in {"recommend", "similar_to", "accessories_for"}:
        if plan.products:
            tracked = await asyncio.to_thread(
                recommendation_tracking.issue,
                ChatResponse(reply=""),
                surface="chat",
                product_ids=[p.product_id for p in plan.products],
                strategy=chat_tools.CHAT_STRATEGY,
                user_id=user_id,
                session_id=session_id,
            )
            plan.recommendation_id, plan.model_version = tracked.recommendation_id, tracked.model_version
        plan.state = plan.state.model_copy(update={
            "last_shown_ids": [p.product_id for p in plan.products],
            "last_shown_variant_ids": {pid: rows[0].variant_id for pid, rows in plan.matched_variants.items() if rows},
            "last_recommendation_id": plan.recommendation_id,
            "focused_product_id": None,
        })
    plan.state = plan.state.model_copy(update={"turns": plan.state.turns + 1})
    if plan.products and plan.llm_task:
        plan.facts = _facts(plan)
        if not plan.catalog_summary:
            plan.catalog_summary = _recommendation_specs(plan)
    return plan


def cards(plan: TurnPlan) -> list[RecommendedProductSummary]:
    return [
        RecommendedProductSummary(
            product_id=p.product_id, title=p.title, category_id=p.category_id,
            category_name=p.category_name, brand=p.brand, original_price=p.original_price,
            discounted_price=p.discounted_price, average_rating=p.average_rating, image_url=p.image_url,
            matched_variants=[
                RecommendedVariantSummary.model_validate(
                    row.model_dump() if hasattr(row, "model_dump") else row
                )
                for row in plan.matched_variants.get(p.product_id, [])
                if hasattr(row, "variant_id")
            ],
        )
        for p in plan.products
    ]


def metadata(plan: TurnPlan) -> dict:
    return {
        "type": "metadata",
        "source": plan.source,
        "recommended_products": [c.model_dump() for c in cards(plan)],
        "recommendation_id": plan.recommendation_id,
        "model_version": plan.model_version,
        "conversation_id": plan.conversation.conversation_id,
        "conditions": plan.state.chips(),
        "intent": plan.interpretation.intent,
    }


async def answer_chunks(
    plan: TurnPlan, message: str, http_client: httpx.AsyncClient | None
) -> AsyncIterator[str]:
    """Verified LLM prose when there are facts and a provider; otherwise the fallback."""
    produced = False
    if plan.facts and not plan.interpretation.llm_failed and llm_client.configured_provider() is not None:
        system = SYSTEM_PROMPT + chat_common.CATALOG_FACTS_POLICY + "NHIỆM VỤ: " + plan.llm_task + "\nDỮ KIỆN:\n" + plan.facts
        if plan.interpretation.intent == "recommend":
            message = current_product_request(message)
        try:
            stream = llm_client.stream_text(
                system, "Tin nhắn của khách: " + redact_pii(message), http_client=http_client
            )
            # Bound model reads without cancelling the caller while it sends a chunk.
            async with aclosing(stream):
                verified = _verified_stream(stream, plan)
                while True:
                    async with asyncio.timeout_at(plan.deadline):
                        piece = await anext(verified, None)
                    if piece is None:
                        break
                    produced = True
                    yield piece
        except Exception as exc:  # provider failure: fall back below
            report_failure("answer", exc)
    if not produced:
        yield plan.fallback
    elif plan.catalog_summary:
        yield "\n\n" + plan.catalog_summary
    if plan.suffix:
        yield "\n\n" + plan.suffix


async def finish_turn(plan: TurnPlan, message: str, reply: str, *, user_id: int, session_id: str | None) -> None:
    from app.repositories.user_interaction_repository import record_user_interaction_in_new_session

    await asyncio.gather(
        asyncio.to_thread(
            conversations.save_turn, plan.conversation, plan.state,
            user_id=user_id, session_id=session_id, user_text=message, assistant_text=reply,
            intent=plan.interpretation.intent, recommendation_id=plan.recommendation_id,
        ),
        asyncio.to_thread(
            record_user_interaction_in_new_session,
            user_id=user_id or 0,
            interaction_type="CHAT",
            query_text=redact_pii(message),
            category_intents=[plan.state.category] if plan.state.category else [],
            session_id=session_id,
            context_data={
                "conversation_id": plan.conversation.conversation_id,
                "intent": plan.interpretation.intent,
                "understanding": plan.interpretation.source,
                "recommended_product_ids": [p.product_id for p in plan.products],
                "recommendation_id": plan.recommendation_id,
            },
        ),
    )


async def process_turn(
    message: str, *, conversation_id: str | None, user_id: int, session_id: str | None,
    db=None, limit: int = 4, http_client: httpx.AsyncClient | None = None,
    image_base64: str | None = None,
) -> ChatResponse:
    plan = await prepare_turn(
        message, conversation_id=conversation_id, user_id=user_id, session_id=session_id,
        db=db, limit=limit, http_client=http_client, image_base64=image_base64,
    )
    reply = "".join([chunk async for chunk in answer_chunks(plan, message, http_client)]).strip()
    await finish_turn(plan, message, reply, user_id=user_id, session_id=session_id)
    meta = metadata(plan)
    return ChatResponse(
        reply=reply,
        recommended_products=cards(plan),
        source=plan.source,
        recommendation_id=meta["recommendation_id"],
        model_version=meta["model_version"],
        conversation_id=meta["conversation_id"],
        conditions=meta["conditions"],
        intent=meta["intent"],
    )


async def stream_turn(
    message: str, *, conversation_id: str | None, user_id: int, session_id: str | None,
    db=None, limit: int = 4, http_client: httpx.AsyncClient | None = None,
    image_base64: str | None = None,
) -> AsyncIterator[str]:
    import json

    plan = await prepare_turn(
        message, conversation_id=conversation_id, user_id=user_id, session_id=session_id,
        db=db, limit=limit, http_client=http_client, image_base64=image_base64,
    )
    yield f"data: {json.dumps(metadata(plan), ensure_ascii=False)}\n\n"
    reply_parts = []
    async for chunk in answer_chunks(plan, message, http_client):
        reply_parts.append(chunk)
        yield f"data: {json.dumps({'type': 'chunk', 'content': chunk}, ensure_ascii=False)}\n\n"
    await finish_turn(plan, message, "".join(reply_parts).strip(), user_id=user_id, session_id=session_id)
    yield f"data: {json.dumps({'type': 'done'})}\n\n"
