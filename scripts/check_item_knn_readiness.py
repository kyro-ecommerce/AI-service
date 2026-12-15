"""Check Item-KNN readiness and optionally train an isolated candidate."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

from app.core.event_time import parse_aware_timestamp
from app.services.recommendation.user_item import ACTION_WEIGHTS, UserItemEvent
from scripts import train_batch_collaborative as training


def last_training_time(feature_store: Path) -> datetime | None:
    try:
        with feature_store.open(encoding="utf-8") as stream:
            metadata = json.load(stream)["metadata"]
    except FileNotFoundError:
        return None

    trained_at = parse_aware_timestamp(metadata.get("trained_at"))
    if trained_at is None:
        raise ValueError(f"Invalid training timestamp in {feature_store}")
    return trained_at


def assess_readiness(
    events: list[UserItemEvent],
    catalog_ids: set[int],
    *,
    checked_at: datetime,
    trained_at: datetime | None,
    min_user_product_pairs: int = 20,
    min_users: int = 5,
    min_shared_product_pairs: int = 3,
) -> dict:
    products_by_user: dict[str, set[int]] = defaultdict(set)
    for event in events:
        if (
            event.actor_id.startswith("user:")
            and event.interaction_type in ACTION_WEIGHTS
            and event.product_id in catalog_ids
            and event.occurred_at < checked_at
            and (trained_at is None or event.occurred_at >= trained_at)
        ):
            products_by_user[event.actor_id].add(event.product_id)

    pair_support: Counter[tuple[int, int]] = Counter()
    for products in products_by_user.values():
        pair_support.update(combinations(sorted(products), 2))

    counts = {
        "user_product_pairs": sum(map(len, products_by_user.values())),
        "users": len(products_by_user),
        "shared_product_pairs": sum(count >= 2 for count in pair_support.values()),
    }
    thresholds = {
        "user_product_pairs": min_user_product_pairs,
        "users": min_users,
        "shared_product_pairs": min_shared_product_pairs,
    }
    shortfalls = [name for name, count in counts.items() if count < thresholds[name]]
    return {
        "status": "skipped_insufficient_data" if shortfalls else "ready_to_train",
        "checked_at": checked_at.isoformat(),
        "last_trained_at": trained_at.isoformat() if trained_at is not None else None,
        "counts": counts,
        "thresholds": thresholds,
        "shortfalls": shortfalls,
    }


def run_job(
    feature_store: Path, candidate_path: Path | None = None, **thresholds: int,
) -> dict:
    model_paths = [feature_store]
    if candidate_path is not None:
        serving_paths = {feature_store.resolve(), Path(training.FEATURE_STORE_PATH).resolve()}
        if candidate_path.resolve() in serving_paths:
            raise ValueError("Candidate output must be separate from the serving model")
        model_paths.append(candidate_path)

    previous_runs = [last_training_time(path) for path in model_paths]
    trained_at = max((value for value in previous_runs if value is not None), default=None)
    checked_at = datetime.now(timezone.utc)
    events, catalog_ids = training.load_training_events()
    result = assess_readiness(
        events, catalog_ids, checked_at=checked_at, trained_at=trained_at, **thresholds,
    )
    if candidate_path is not None and result["status"] == "ready_to_train":
        training.run_batch_training(str(candidate_path), cutoff=checked_at)
        result.update(status="candidate_trained", candidate_path=str(candidate_path))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-store", type=Path, default=Path(training.FEATURE_STORE_PATH))
    parser.add_argument("--train-candidate", type=Path, help="Write only to this separate model file")
    parser.add_argument("--min-user-product-pairs", type=int, default=20)
    parser.add_argument("--min-users", type=int, default=5)
    parser.add_argument("--min-shared-product-pairs", type=int, default=3)
    args = parser.parse_args()
    if min(args.min_user_product_pairs, args.min_users, args.min_shared_product_pairs) < 1:
        parser.error("readiness thresholds must be positive")

    result = run_job(
        args.feature_store,
        args.train_candidate,
        min_user_product_pairs=args.min_user_product_pairs,
        min_users=args.min_users,
        min_shared_product_pairs=args.min_shared_product_pairs,
    )
    print(json.dumps(result))


if __name__ == "__main__":
    main()
