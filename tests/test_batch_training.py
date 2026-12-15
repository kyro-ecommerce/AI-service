import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import mock_open, patch

import pytest

from app.services.recommendation.collaborative import _load_versioned_store, load_user_item_model
from app.services.recommendation.user_item import UserItemEvent, UserItemModel
from scripts.check_item_knn_readiness import assess_readiness, last_training_time, run_job
from scripts.train_batch_collaborative import FEATURE_STORE_PATH, run_batch_training

CUTOFF = datetime(2026, 1, 10, tzinfo=timezone.utc)


def training_rows():
    return [
        UserItemEvent(actor, pid, "VIEW", CUTOFF - timedelta(days=1))
        for actor, items in (("user:1", [1]), ("user:2", [1, 2]), ("user:3", [1, 2]))
        for pid in items
    ], {1, 2, 3}


def test_batch_artifact_preserves_online_offline_ranking(tmp_path: Path):
    target = tmp_path / "model.json"
    events, catalog = training_rows()
    with patch("scripts.train_batch_collaborative.load_training_events", return_value=(events, catalog)):
        payload = run_batch_training(str(target), cutoff=CUTOFF)
    assert payload["metadata"]["model_version"] == "user-item-knn-v1"
    assert len(payload["profiles"]) == 3
    served = load_user_item_model(str(target))
    assert served is not None
    expected = UserItemModel().fit(events, cutoff=CUTOFF, catalog_ids=catalog)
    assert served.rank("user:1", catalog, 2, hybrid=True) == expected.rank("user:1", catalog, 2, hybrid=True)
    assert served.rank("user:1", catalog, 1, hybrid=True) == [2]


def test_database_failure_preserves_existing_artifact(tmp_path: Path):
    target = tmp_path / "model.json"
    original = {"existing": "artifact"}
    # Seed through the training/export workflow, then fail a later refresh.
    with patch("scripts.train_batch_collaborative.load_training_events", return_value=training_rows()):
        original = run_batch_training(str(target), cutoff=CUTOFF)
    with patch("scripts.train_batch_collaborative.load_training_events", side_effect=RuntimeError("db offline")):
        with pytest.raises(RuntimeError, match="db offline"):
            run_batch_training(str(target))
    assert json.loads(target.read_text(encoding="utf-8")) == json.loads(json.dumps(original))


def test_demo_requires_isolated_output_and_cannot_be_served(tmp_path: Path):
    with pytest.raises(ValueError, match="explicit output_path"):
        run_batch_training(demo=True)
    target = tmp_path / "demo.json"
    run_batch_training(str(target), demo=True, cutoff=CUTOFF)
    assert load_user_item_model(str(target)) is None


def test_empty_training_preserves_store(tmp_path: Path):
    target = tmp_path / "empty.json"
    with patch("scripts.train_batch_collaborative.load_training_events", return_value=([], set())):
        with pytest.raises(ValueError, match="No eligible"):
            run_batch_training(str(target))
    assert not target.exists()


def test_pre_timestamp_policy_artifact_requires_retraining():
    events, catalog = training_rows()
    payload = UserItemModel().fit(events, cutoff=CUTOFF, catalog_ids=catalog).to_payload(
        cutoff=CUTOFF, source="postgresql",
    )
    with patch("builtins.open", mock_open(read_data=json.dumps(payload))):
        with pytest.raises(ValueError, match="timestamp-origin policy"):
            _load_versioned_store("pre-policy-model-test.json", 0, 0)


def test_readiness_counts_new_distinct_pairs_from_authenticated_users():
    trained_at = CUTOFF - timedelta(days=1)
    events = [
        UserItemEvent(actor, product_id, "VIEW", trained_at)
        for actor in ("user:1", "user:2")
        for product_id in (1, 2)
    ]
    events.extend([
        events[0],
        UserItemEvent("session:1", 3, "VIEW", trained_at),
        UserItemEvent("user:3", 3, "IMPRESSION", trained_at),
        UserItemEvent("user:4", 4, "CLICK", trained_at),
        UserItemEvent("user:5", 3, "CLICK", trained_at - timedelta(seconds=1)),
        UserItemEvent("user:6", 3, "CLICK", CUTOFF),
    ])
    report = assess_readiness(events, {1, 2, 3}, checked_at=CUTOFF, trained_at=trained_at)
    assert report["counts"] == {"user_product_pairs": 4, "users": 2, "shared_product_pairs": 1}
    assert report["status"] == "skipped_insufficient_data"

    ready = assess_readiness(
        events, {1, 2, 3}, checked_at=CUTOFF, trained_at=trained_at,
        min_user_product_pairs=4, min_users=2, min_shared_product_pairs=1,
    )
    assert ready["status"] == "ready_to_train"
    assert ready["shortfalls"] == []


def test_readiness_reads_the_last_successful_training_cutoff(tmp_path: Path):
    target = tmp_path / "model.json"
    assert last_training_time(target) is None

    with patch("scripts.train_batch_collaborative.load_training_events", return_value=training_rows()):
        run_batch_training(str(target), cutoff=CUTOFF)
    assert last_training_time(target) == CUTOFF


def test_nightly_job_only_trains_a_candidate_when_enough_events_are_new(tmp_path: Path):
    serving = tmp_path / "serving.json"
    candidate = tmp_path / "candidate.json"
    now = datetime.now(timezone.utc)
    serving_contents = json.dumps({"metadata": {"trained_at": (now - timedelta(days=2)).isoformat()}})
    serving.write_text(serving_contents, encoding="utf-8")
    catalog = {1, 2, 3, 4}
    events = [
        UserItemEvent(f"user:{actor}", product_id, "VIEW", now - timedelta(days=1))
        for actor in range(1, 6)
        for product_id in catalog
    ]

    with patch("scripts.train_batch_collaborative.load_training_events", return_value=(events, catalog)):
        assert run_job(serving)["status"] == "ready_to_train"
        assert not candidate.exists()
        result = run_job(serving, candidate)
        assert result["status"] == "candidate_trained"
        saved_candidate = candidate.read_text(encoding="utf-8")
        repeat = run_job(serving, candidate)

    assert json.loads(saved_candidate)["metadata"]["training_rows"] == 20
    assert repeat["last_trained_at"] == result["checked_at"]
    assert repeat["status"] == "skipped_insufficient_data"
    assert candidate.read_text(encoding="utf-8") == saved_candidate
    assert serving.read_text(encoding="utf-8") == serving_contents


def test_nightly_job_rejects_active_model_paths_as_candidate_output(tmp_path: Path):
    serving = tmp_path / "serving.json"
    for output in (serving, Path(FEATURE_STORE_PATH)):
        with pytest.raises(ValueError, match="separate from the serving model"):
            run_job(serving, output)
