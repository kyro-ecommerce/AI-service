"""Catalog guarantees carried over from the retired single-turn pipeline,
now asserted against chat v2: SKU grouping and pricing, missing data never
qualifying, store QA bounds, catalog failures, JSON/SSE parity."""

import asyncio
import json

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.repositories.product_repository import CatalogUnavailableError
from app.schemas.conversation import ConversationState
from app.schemas.product import Product
from app.services import chat_common, chat_v2
from app.services.catalog_variant import VARIANT_SNAPSHOT_KEY
from tests.conftest import FAKE_CONVERSATIONS

SKU_QUERY = "Laptop dưới 30 triệu RAM tối thiểu 16 GB"


def sku_product():
    from app.services.backend_sync import map_dto_to_product

    variants = [
        (201, "FIXTURE-8GB", "8GB/512GB", 19_000_000, 19_000_000),
        (202, "FIXTURE-16GB", "16GB/1TB", 28_000_000, 25_000_000),
        (203, "FIXTURE-32GB", "32GB/2TB", 27_000_000, 26_000_000),
    ]
    return map_dto_to_product({
        "id": 101, "title": "Fixture laptop with SKUs", "topLevelCategory": "Laptop",
        "minPrice": 19_000_000, "minSalePrice": 19_000_000,
        "variants": [
            {"id": vid, "sku": sku, "variantName": name, "price": price, "salePrice": sale,
             "stock": 1, "active": True}
            for vid, sku, name, price, sale in variants
        ],
    })


def plain(pid, *, ram="16 GB", price=18_000_000, active=True):
    return Product(product_id=pid, title=f"Laptop fixture {pid}", category_name="laptop",
                   ram_capacity=ram, original_price=price, is_active=active)


@pytest.fixture
def catalog(monkeypatch):
    FAKE_CONVERSATIONS.clear()
    products: list = []
    monkeypatch.setattr(chat_common, "_load_chat_catalog_snapshot", lambda: (products, "database"))
    yield products
    FAKE_CONVERSATIONS.clear()


def chat(message, limit=4, conversation_id=None):
    return asyncio.run(chat_v2.process_turn(
        message, conversation_id=conversation_id, user_id=0, session_id="s-guard", limit=limit,
    ))


def ids(response):
    return [p.product_id for p in response.recommended_products]


# ------------------------------------------------------------ SKU snapshots
def test_one_card_per_product_priced_from_the_cheapest_matching_sku(catalog):
    original = sku_product()
    catalog.append(original)
    response = chat(SKU_QUERY)
    assert ids(response) == [101]
    card = response.recommended_products[0]
    assert [v.variant_id for v in card.matched_variants] == [202, 203]
    assert (card.original_price, card.discounted_price, card.minSalePrice) == (28_000_000, 25_000_000, 25_000_000)
    assert original.original_price == 19_000_000          # snapshot not mutated
    assert all(v.verified is False for v in card.matched_variants)


def test_price_follow_up_uses_current_price_of_previously_shown_sku_on_both_apis(catalog):
    product = sku_product()
    catalog.append(product)
    with TestClient(app) as client:
        payload = {"message": SKU_QUERY, "session_id": "s-sku-follow-up"}
        first = client.post("/api/v1/ai/chat", json=payload).json()
        assert first["recommended_products"][0]["minSalePrice"] == 25_000_000

        stored = FAKE_CONVERSATIONS[first["conversation_id"]]
        stored["state"] = ConversationState.model_validate_json(stored["state"].model_dump_json())
        assert stored["state"].last_shown_variant_ids == {101: 202}

        product.specs[VARIANT_SNAPSHOT_KEY][1].update(price_vnd=33_000_000, sale_price_vnd=31_000_000)
        follow_up = dict(payload, message="Cái thứ nhất giá bao nhiêu?", conversation_id=first["conversation_id"])
        response = client.post("/api/v1/ai/chat", json=follow_up).json()
        stream = client.post("/api/v1/ai/chat/stream", json=follow_up)

    card = response["recommended_products"][0]
    assert response["intent"] == "product_question"
    assert card["minSalePrice"] == 31_000_000
    assert [row["variant_id"] for row in card["matched_variants"]] == [202]
    assert "31.000.000 VNĐ" in response["reply"] and "FIXTURE-16GB" in response["reply"]
    assert "19.000.000" not in response["reply"] and "25.000.000" not in response["reply"]
    frames = [json.loads(line[6:]) for line in stream.text.splitlines() if line.startswith("data: ")]
    assert frames[0]["recommended_products"] == [card]
    assert "".join(frame["content"] for frame in frames if frame["type"] == "chunk") == response["reply"]


@pytest.mark.parametrize("change", ["removed", "inactive", "unpriced"])
def test_missing_sku_price_never_falls_back_to_the_parent(catalog, change):
    product = sku_product()
    catalog.append(product)
    first = chat(SKU_QUERY)
    rows = product.specs[VARIANT_SNAPSHOT_KEY]
    if change == "removed":
        rows.pop(1)
    elif change == "inactive":
        rows[1]["active"] = False
    else:
        rows[1].update(price_vnd=0, sale_price_vnd=0)

    follow_up = chat("Giá bao nhiêu?", conversation_id=first.conversation_id)

    assert follow_up.intent == "product_question"
    assert follow_up.recommended_products == []
    assert "Chưa thể xác nhận giá" in follow_up.reply and "chọn lại" in follow_up.reply
    assert "VNĐ" not in follow_up.reply


def test_legacy_conversation_quotes_product_price_as_reference(catalog):
    catalog.append(sku_product())
    first = chat(SKU_QUERY)
    row = FAKE_CONVERSATIONS[first.conversation_id]
    row["state"] = ConversationState.model_validate(row["state"].model_dump(exclude={"last_shown_variant_ids"}))

    follow_up = chat("Giá cái 1?", conversation_id=first.conversation_id)

    assert follow_up.recommended_products[0].minSalePrice == 19_000_000
    assert "giá tham khảo theo sản phẩm: 19.000.000 VNĐ" in follow_up.reply
    assert "chọn cấu hình" in follow_up.reply and "FIXTURE-16GB" not in follow_up.reply


@pytest.mark.parametrize("llm_fails", [False, True])
def test_comparison_renders_each_products_price_once(catalog, monkeypatch, llm_fails):
    class StreamingLLM:
        @staticmethod
        def configured_provider():
            return "gemini"

        @staticmethod
        async def stream_text(*args, **kwargs):
            yield "[Fixture laptop with SKUs](/product/101) có giá 18 triệu. "
            if llm_fails:
                raise RuntimeError("provider unavailable")
            yield "Hai mẫu có RAM 16GB. Bạn muốn so sánh thêm về tiêu chí nào?"

    catalog.extend([sku_product(), plain(1)])
    first = chat(SKU_QUERY)
    monkeypatch.setattr(chat_v2, "llm_client", StreamingLLM)

    comparison = chat("So sánh cái 1 và cái 2", conversation_id=first.conversation_id)

    assert ids(comparison) == ids(first)
    assert "(RAM 16GB, bộ nhớ 1000GB, SKU FIXTURE-16GB)" in comparison.reply
    for product_id, price in [(1, "18.000.000 VNĐ"), (101, "25.000.000 VNĐ")]:
        assert f"](/product/{product_id}) - {price}" in comparison.reply
        assert comparison.reply.count(price) == 1
    assert "18 triệu" not in comparison.reply
    assert "Hai mẫu có RAM 16GB." not in comparison.reply
    assert ("Bạn muốn so sánh thêm về tiêu chí nào?" in comparison.reply) is not llm_fails


def test_comparison_omits_removed_sku_and_keeps_other_products_position(catalog):
    product = sku_product()
    catalog.extend([product, plain(1)])
    first = chat(SKU_QUERY)
    positions = {product_id: index for index, product_id in enumerate(ids(first), start=1)}
    product.specs[VARIANT_SNAPSHOT_KEY].pop(1)

    comparison = chat("So sánh cái 1 và cái 2", conversation_id=first.conversation_id)

    assert ids(comparison) == [1]
    assert f"{positions[1]}. [Laptop fixture 1](/product/1) - 18.000.000 VNĐ" in comparison.reply
    assert f"vị trí {positions[101]}." in comparison.reply
    assert "19.000.000 VNĐ" not in comparison.reply


def test_rejected_sku_price_never_qualifies_the_parent(catalog):
    catalog.append(sku_product())
    assert ids(chat("Laptop dưới 20 triệu RAM tối thiểu 16 GB")) == []


def test_sku_without_parsed_ram_cannot_inherit_parent_ram(catalog):
    product = sku_product()
    product.ram_capacity = "128 GB"
    for row in product.specs[VARIANT_SNAPSHOT_KEY]:
        row.pop("name_proposal")
    catalog.append(product)
    assert ids(chat(SKU_QUERY)) == []


def test_inactive_product_cannot_qualify_through_active_skus(catalog):
    product = sku_product()
    product.is_active = False
    catalog.append(product)
    assert ids(chat(SKU_QUERY)) == []


def test_sku_with_unknown_price_cannot_pass_budget(catalog):
    product = sku_product()
    for row in product.specs[VARIANT_SNAPSHOT_KEY]:
        row.update(price_vnd=0, sale_price_vnd=0)
    catalog.append(product)
    assert ids(chat(SKU_QUERY)) == []


def test_limit_counts_products_not_skus(catalog):
    catalog.extend([sku_product(), plain(1)])
    response = chat(SKU_QUERY, limit=1)
    assert len(response.recommended_products) == 1


@pytest.mark.parametrize(
    "original,discounted,expected",
    [(18_000_000, None, 18_000_000), (18_000_000, 0, 18_000_000),
     (18_000_000, 16_000_000, 16_000_000), (None, None, None), (0, 0, None)],
)
def test_frontend_price_alias_is_computed_not_trusted_input(original, discounted, expected):
    from app.schemas.chat import RecommendedProductSummary

    card = RecommendedProductSummary(product_id=1, title="Fixture", original_price=original,
                                     discounted_price=discounted, minSalePrice=1)
    assert card.model_dump()["minSalePrice"] == expected


# ------------------------------------------------------------ missing data
def test_unknown_ram_is_not_inferred_from_title(catalog):
    product = plain(4, ram=None)
    product.title = "Laptop RAM 16GB 32GB"
    catalog.append(product)
    assert ids(chat("laptop RAM 16GB dưới 20 triệu")) == []


def test_empty_catalog_gives_no_cards_not_fake_products(catalog):
    response = chat("laptop dưới 20 triệu")
    assert ids(response) == [] and response.reply


def test_failed_catalog_is_an_error_not_an_empty_answer(monkeypatch):
    def broken():
        raise CatalogUnavailableError("fixture unavailable")

    monkeypatch.setattr(chat_common, "_load_chat_catalog_snapshot", broken)
    with pytest.raises(CatalogUnavailableError):
        chat("laptop dưới 20 triệu")


# ------------------------------------------------------------ store QA
@pytest.mark.parametrize("query,topic", [
    ("chính sách bảo hành như thế nào?", "bảo hành"),
    ("chính sách bảo hành thế nào", "bảo hành"),
    ("giao hàng mấy ngày?", "giao hàng"),
    ("Shop ơi đổi trả như thế nào?", "đổi trả"),
    ("địa chỉ của cửa hàng ở đâu?", "địa chỉ"),
])
def test_store_policy_answers_admit_there_is_no_verified_source(catalog, query, topic):
    response = chat(query)
    assert ids(response) == []
    assert topic in response.reply and "chưa có nguồn" in response.reply
    assert not any(claim in response.reply for claim in ("12 - 24", "30 ngày", "2h"))


def test_assistant_identity_does_not_claim_authenticity(catalog):
    reply = chat_common.get_store_qa_response("ban la ai")
    assert "trợ lý AI" in reply and "chính hãng" not in reply


# ------------------------------------------------------------ JSON / SSE parity
def test_json_and_sse_share_cards_and_reply(catalog):
    catalog.append(sku_product())
    client = TestClient(app)
    try:
        payload = {"message": SKU_QUERY, "user_id": 0, "limit": 6}
        normal = client.post("/api/v1/ai/chat", json=payload)
        stream = client.post("/api/v1/ai/chat/stream", json=payload)
        assert normal.status_code == stream.status_code == 200
        assert set(normal.json()) == {
            "reply", "recommended_products", "source", "recommendation_id", "model_version",
            "conversation_id", "conditions", "intent",
        }
        frames = [json.loads(line[6:]) for line in stream.text.splitlines() if line.startswith("data: ")]
        assert frames[0]["recommended_products"] == normal.json()["recommended_products"]
        assert "".join(f["content"] for f in frames if f["type"] == "chunk") == normal.json()["reply"]
        assert frames[-1] == {"type": "done"}
    finally:
        client.close()


@pytest.mark.parametrize("claim", [
    "Máy này được bảo hành 24 tháng.",
    "Còn hàng và giao ngay trong hôm nay.",
    "Máy sử dụng chip Intel Core i9.",
    "Mẫu này chạy mượt mọi game AAA.",
    "Máy có RAM 16GB.",
    "Giá 15 triệu đồng.",
    "Máy có màn hình OLED.",
    "Máy có GPU RTX 4090 và SSD 2TB.",
    "Chưa rõ mã máy nhưng chắc chắn chơi GTA V 60FPS.",
    "Máy hỗ trợ sạc nhanh 120W và pin dùng cả ngày.",
    "Bạn được miễn phí vận chuyển và tặng voucher.",
    "Mình gợi ý [Laptop fixture 2](/product/1).",
    "Mình gợi ý [Laptop fixture 1](/product/1) vì máy chống nước.",
])
def test_unverified_claims_are_never_streamed(claim):
    plan = chat_v2.TurnPlan(None, ConversationState(), chat_v2.parse_turn("laptop", ConversationState()))
    plan.products = [plain(1, ram="8 GB")]

    async def chunks():
        yield "Bạn có thể tham khảo [Laptop fixture 1](/product/1). " + claim[:8]
        yield claim[8:] + " Bạn cần thêm gì không?"

    async def collect():
        return "".join([chunk async for chunk in chat_v2._verified_stream(chunks(), plan)])

    assert asyncio.run(collect()) == "Bạn có thể tham khảo [Laptop fixture 1](/product/1). Bạn cần thêm gì không?"


def test_configuration_cannot_be_swapped_between_products_or_skus(catalog):
    product = sku_product()
    product.specs["CPU"] = "Parent CPU"
    for row in product.specs[VARIANT_SNAPSHOT_KEY]:
        row["technical_specs"] = {
            "schema_version": "sku-tech-v1", "cpu": f"CPU-{row['variant_id']}",
            "gpu": f"GPU-{row['variant_id']}",
            "evidence": {"kind": "manual_review", "reference": "test", "observed_at": "2025-01-01T00:00:00Z"},
        }
    other = plain(1, ram="32 GB")
    other.specs = {"CPU": "Other CPU", "GPU": "Other GPU"}
    catalog.extend([product, other])
    first = chat(SKU_QUERY)
    comparison = chat("So sánh cái 1 và cái 2", conversation_id=first.conversation_id)
    assert "RAM 16GB, bộ nhớ 1000GB, SKU FIXTURE-16GB, CPU CPU-202, GPU GPU-202" in comparison.reply
    assert "RAM 32 GB, CPU Other CPU, GPU Other GPU" in comparison.reply
    assert all(value not in comparison.reply for value in ("Parent CPU", "CPU-201", "GPU-203"))
    plan = chat_v2.TurnPlan(None, ConversationState(), chat_v2.parse_turn("laptop", ConversationState()))
    plan.products = [product, other]
    plan.matched_variants = {p.product_id: p.matched_variants for p in first.recommended_products}
    assert not chat_v2.sentence_ok(
        "[Fixture laptop with SKUs](/product/101) có RAM 32GB và [Laptop fixture 1](/product/1) có RAM 16GB.", plan,
    )
    assert not chat_v2.sentence_ok("Mình gợi ý [Laptop fixture 1](/product/101).", plan)
    product.specs[VARIANT_SNAPSHOT_KEY][1].pop("technical_specs")
    question = chat(f"Máy số {ids(first).index(101) + 1} dùng CPU gì?", conversation_id=first.conversation_id)
    assert ids(question) == [101]
    assert "catalog chưa ghi nhận CPU" in question.reply
    assert "Parent CPU" not in question.reply and "CPU-" not in question.reply


@pytest.mark.parametrize("message,topic", [
    ("MacBook Air M2 chạy GTA V 60FPS được không?", "FPS"),
    ("Máy này còn hàng không?", "tồn kho"),
    ("Laptop này được bảo hành 24 tháng đúng không?", "bảo hành"),
    ("Máy này giao trong hôm nay được không?", "giao hàng"),
    ("Máy này có voucher không?", "ưu đãi"),
])
def test_missing_facts_are_explicit_and_do_not_change_focus(catalog, message, topic):
    catalog.append(sku_product())
    first = chat(SKU_QUERY)
    reply = chat(message, conversation_id=first.conversation_id)
    assert topic in reply.reply and "chưa có dữ liệu" in reply.reply
    assert "60FPS" not in reply.reply and "24 tháng" not in reply.reply
    follow_up = chat("Giá bao nhiêu?", conversation_id=first.conversation_id)
    assert "25.000.000 VNĐ" in follow_up.reply and "FIXTURE-16GB" in follow_up.reply


def test_storage_capacity_alone_does_not_confirm_an_ssd(catalog):
    catalog.append(sku_product())
    first = chat(SKU_QUERY)
    response = chat("Máy này có ổ SSD không?", conversation_id=first.conversation_id)
    assert "bộ nhớ 1000GB" in response.reply and "chưa ghi nhận SSD" in response.reply


def test_mixed_stock_and_price_question_still_quotes_the_selected_sku(catalog):
    catalog.append(sku_product())
    first = chat(SKU_QUERY)
    response = chat("Máy này giá bao nhiêu và còn hàng không?", conversation_id=first.conversation_id)
    assert "25.000.000 VNĐ" in response.reply and "chưa có dữ liệu để xác nhận tồn kho" in response.reply
