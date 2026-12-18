"""Unit tests for speaker-disjoint split checks and deterministic N-shot hour slicing."""

import pandas as pd

from src.common.dataset_builder import check_speaker_disjoint, slice_manifest_by_hours


def test_check_speaker_disjoint_removes_overlapping_train_speakers():
    train_df = pd.DataFrame(
        {
            "hf_index": [0, 1, 2, 3],
            "client_id": ["spk_1", "spk_2", "spk_leak_val", "spk_leak_test"],
            "duration_sec": [5.0, 5.0, 5.0, 5.0],
        }
    )
    val_df = pd.DataFrame(
        {"hf_index": [0], "client_id": ["spk_leak_val"], "duration_sec": [5.0]}
    )
    test_df = pd.DataFrame(
        {"hf_index": [0], "client_id": ["spk_leak_test"], "duration_sec": [5.0]}
    )

    clean_train, report = check_speaker_disjoint(train_df, val_df, test_df)
    assert len(clean_train) == 2
    assert set(clean_train["client_id"]) == {"spk_1", "spk_2"}
    assert report["dropped_train_rows_for_leakage"] == 2
    assert report["final_train_val_overlap"] == 0
    assert report["final_train_test_overlap"] == 0


def test_nested_n_shot_hour_slicing_is_deterministic():
    # 100 clips of 60 seconds each = 6000 seconds (~1.67 hours)
    df = pd.DataFrame(
        {
            "hf_index": list(range(100)),
            "duration_sec": [60.0] * 100,
        }
    )
    shuffled = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    sub_05h = slice_manifest_by_hours(shuffled, target_hours=0.5, already_shuffled=True)
    sub_10h = slice_manifest_by_hours(shuffled, target_hours=1.0, already_shuffled=True)

    assert len(sub_05h) == 30  # 30 * 60s = 1800s = 0.5h
    assert len(sub_10h) == 60  # 60 * 60s = 3600s = 1.0h
    # 0.5h slice must be an exact prefix of 1.0h slice
    assert sub_05h["hf_index"].tolist() == sub_10h["hf_index"].iloc[:30].tolist()
