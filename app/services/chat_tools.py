"""Recommendation tools the chatbot calls; no product selection logic of its own.

* ``eligible_products``: hard-constraint eligibility (catalog + per-SKU checks),
  shared by the single-turn and conversational chat paths.
* ``search_catalog``: eligibility, then ranking with the same signals the
  recommendation API uses (semantic vectors, user profile, recent popularity)
  plus soft-preference matching, then brand diversification.
* ``similar_to`` / ``accessories_for`` / ``product_facts``: thin adapters over
  the recommendation service and the catalog snapshot.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Sequence

from app.core.taxonomy import fold
from app.schemas.consultation import ConsultationRequirements
from app.schemas.product import Product
from app.services.catalog_variant import (
    VARIANT_SNAPSHOT_KEY,
    VariantEligibility,
    evaluate_product_variants,
)
from app.services.consultation_core import filter_catalog

logger = logging.getLogger("ai-service.chat-tools")

CHAT_STRATEGY = "chat_v2_hybrid"
SEARCH_WEIGHTS = {
    "semantic": 0.40, "profile": 0.25, "popularity": 0.20, "soft": 0.15,
    # Business rules B1/B2: only present when the customer gave a target budget
    # or a preferred brand; weights are renormalised over available signals.
    "price_fit": 0.30, "brand": 0.30,
}
SAME_BRAND_PENALTY = 0.85


@dataclass
class Eligibility:
    candidates: dict[int, Product] = field(default_factory=dict)
    matched_variants: dict[int, list[VariantEligibility]] = field(default_factory=dict)
    decision: Any = None
    sku_checks: list[VariantEligibility] = field(default_factory=list)


def _category_matches(product: Product, category: str) -> bool:
    """Category stored on the product, or named by its title ("Tai nghe Sony ..."
    stored under a generic "accessory" category still is a headphone)."""
    from app.core.taxonomy import canonical_category, detect_categories

    return canonical_category(product.category_name) == category or category in detect_categories(product.title)


def eligible_products(
    requirements: ConsultationRequirements,
    products: Sequence[Product],
    *,
    evaluate_skus: bool = True,
    title_category: bool = False,
) -> Eligibility:
    """Products satisfying every hard constraint.

    Products declaring SKU snapshots qualify only through a matching SKU, and
    their card price pair comes from the cheapest matching SKU (never from the
    parent product or a rejected SKU). All matching SKUs stay exposed.
    """
    result = Eligibility()
    if title_category:
        categories = [c for c in requirements.constraints if c.field == "category" and c.operator == "eq"]
        if categories:
            wanted = str(categories[0].value)
            products = [p for p in products if _category_matches(p, wanted)]
            requirements = requirements.model_copy(update={
                "constraints": [c for c in requirements.constraints if c not in categories],
            })
    plain = [p for p in products if VARIANT_SNAPSHOT_KEY not in (p.specs or {})]
    result.decision = filter_catalog(requirements, plain)
    by_id = {p.product_id: p for p in plain}
    result.candidates = {pid: by_id[pid] for pid in result.decision.eligible_product_ids}
    if not evaluate_skus:
        return result
    for product in products:
        if VARIANT_SNAPSHOT_KEY not in (product.specs or {}):
            continue
        evaluations = evaluate_product_variants(requirements, product, policy="catalog_name_claims")
        result.sku_checks.extend(evaluations)
        matches = [row for row in evaluations if row.eligible]
        if not matches:
            continue
        matches.sort(
            key=lambda row: (
                (row.sale_price_vnd if row.sale_price_vnd > 0 else row.price_vnd) or float("inf"),
                row.variant_id,
            )
        )
        result.matched_variants[product.product_id] = matches
        representative = matches[0]
        result.candidates[product.product_id] = product.model_copy(
            update={
                "original_price": representative.price_vnd,
                "discounted_price": representative.sale_price_vnd,
            }
        )
    return result


# ---------------------------------------------------------------- ranking
@dataclass
class RankedProduct:
    product: Product
    score: float
    reasons: list[str]
    components: dict[str, float]


def _price(product: Product) -> int:
    return int(product.discounted_price or product.original_price or 0)


def _semantic_scores(query_text: str, products: Sequence[Product]) -> dict[int, float]:
    """Cosine to the query, mapped to [0, 1]; empty when vectors are unavailable."""
    from app.services.embedding_service import EmbeddingError, embed_query
    from app.services.search_service import calculate_cosine_similarity

    if not query_text.strip() or not any(p.embedding for p in products):
        return {}
    try:
        query_vector = embed_query(query_text)
    except EmbeddingError:
        return {}
    raw = {
        p.product_id: calculate_cosine_similarity(query_vector, p.embedding)
        for p in products if p.embedding
    }
    if not raw:
        return {}
    low, high = min(raw.values()), max(raw.values())
    span = high - low
    return {pid: (value - low) / span if span > 0 else 1.0 for pid, value in raw.items()}


_WEIGHT = re.compile(r"(?:khoang\s+)?(\d+(?:[.,]\d+)?)\s*(kg|g)")


def _weight_kg(product: Product) -> float:
    match = _WEIGHT.fullmatch(fold(product.weight or "").strip())
    if match is None:
        return 0.0
    value, unit = match.groups()
    return float(value.replace(",", ".")) / (1000 if unit == "g" else 1)


def _soft_scores(preferences: Sequence[str], products: Sequence[Product]) -> dict[int, float]:
    from app.services.product_content import build_embedding_text

    terms = [fold(p).strip() for p in preferences if p and p.strip()]
    if not terms:
        return {}
    prefer_light = "mong nhe" in terms
    weights = {p.product_id: _weight_kg(p) for p in products} if prefer_light else {}
    lightest = min((w for w in weights.values() if w > 0), default=0.0)
    scores = {}
    for product in products:
        text = fold(build_embedding_text(product))
        weight = weights.get(product.product_id, 0.0)
        matched = sum(1 for term in terms if term != "mong nhe" and term in text)
        scores[product.product_id] = (matched + (lightest / weight if weight else 0.0)) / len(terms)
    return scores


def rank_products(
    candidates: Sequence[Product],
    *,
    query_text: str,
    soft_preferences: Sequence[str] = (),
    profile=None,
    popularity: dict[int, float] | None = None,
    popular_ids: set[int] | None = None,
    budget_target: int | None = None,
    preferred_brands: Sequence[str] = (),
    k: int = 4,
) -> list[RankedProduct]:
    """Weighted blend of available signals; missing signals are dropped and the
    remaining weights renormalised, so no signal is faked."""
    from app.core.taxonomy import product_category

    semantic = _semantic_scores(query_text, candidates)
    soft = _soft_scores(soft_preferences, candidates)
    pop = popularity or {}
    available = {
        "semantic": bool(semantic),
        "profile": profile is not None and not profile.empty,
        "popularity": bool(pop),
        "soft": bool(soft) and any(soft.values()),
        "price_fit": bool(budget_target),
        "brand": bool(preferred_brands),
    }
    wanted_brands = {b.casefold() for b in preferred_brands}
    total = sum(w for name, w in SEARCH_WEIGHTS.items() if available[name])
    weights = {
        name: (w / total if total else 0.0) for name, w in SEARCH_WEIGHTS.items() if available[name]
    }

    ranked = []
    for product in candidates:
        pid = product.product_id
        parts: dict[str, float] = {}
        if "semantic" in weights:
            parts["semantic"] = semantic.get(pid, 0.0)
        if "profile" in weights:
            category = product_category(product.category_name, product.title)
            brand = (product.brand or "").strip().casefold()
            parts["profile"] = max(
                profile.categories.get(category, 0.0) if category else 0.0,
                profile.brands.get(brand, 0.0) if brand else 0.0,
            )
        if "popularity" in weights:
            parts["popularity"] = pop.get(pid, 0.0)
        if "soft" in weights:
            parts["soft"] = soft.get(pid, 0.0)
        if "price_fit" in weights:
            price = _price(product)
            parts["price_fit"] = max(0.0, 1 - abs(price - budget_target) / budget_target) if price else 0.0
        if "brand" in weights:
            parts["brand"] = 1.0 if (product.brand or "").casefold() in wanted_brands else 0.0
        score = sum(weights[name] * value for name, value in parts.items())
        # Reasons are claims shown to the customer: only absolute evidence.
        # (Semantic and popularity scores are relative, so the top item would
        # always look "matching"/"popular"; they rank but do not explain.)
        reasons = []
        if parts.get("brand", 0) > 0:
            reasons.append(f"đúng hãng {product.brand} bạn ưu tiên")
        if parts.get("price_fit", 0) >= 0.9:
            reasons.append("sát mức giá bạn nêu")
        if parts.get("soft", 0) > 0 and "mỏng nhẹ" not in soft_preferences:
            reasons.append("khớp ưu tiên của bạn theo mô tả catalog")
        if parts.get("profile", 0) >= 0.5:
            reasons.append("gần với sản phẩm bạn hay xem")
        if popular_ids and pid in popular_ids:
            reasons.append("được nhiều người quan tâm gần đây")
        ranked.append(RankedProduct(product, score, reasons, parts))

    ranked.sort(key=lambda r: (-r.score, _price(r.product), r.product.product_id))
    return diversify(ranked, k)


def diversify(ranked: list[RankedProduct], k: int) -> list[RankedProduct]:
    """Greedy pick that discounts brands already chosen (no four cards of one brand)."""
    remaining = list(ranked)
    picked: list[RankedProduct] = []
    while remaining and len(picked) < k:
        counts: dict[str, int] = {}
        for item in picked:
            key = (item.product.brand or "").casefold()
            counts[key] = counts.get(key, 0) + 1
        best = max(
            remaining,
            key=lambda r: (
                r.score * SAME_BRAND_PENALTY ** counts.get((r.product.brand or "").casefold(), 0),
                -_price(r.product),
                -r.product.product_id,
            ),
        )
        picked.append(best)
        remaining.remove(best)
    return picked


def behaviour_signals(db: Any, user_id: int, products: Sequence[Product]):
    """(profile, normalised popularity, ids with >= 3 interested people)."""
    from app.services.recommendation import signals

    popularity, _ = signals.global_signals(db)
    profile = None
    if user_id and user_id > 0 and db is not None:
        now = datetime.now(timezone.utc)
        rows = signals.load_rows(db, now - signals.PROFILE_WINDOW, user_id=user_id)
        profile = signals.actor_profile(
            rows, f"user:{user_id}", {p.product_id: p for p in products}, now
        )
    popular_ids = {pid for pid in popularity.score if popularity.is_popular(pid)}
    return profile, signals.normalise_scores(popularity.score), popular_ids
