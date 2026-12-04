from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from train import (
    collect_misclassified_examples,
    create_estimator,
    select_deployment_samples,
)
from vision import (
    DatasetIntegrityError,
    DatasetRecord,
    discover_dataset,
    extract_features,
    mask_has_defect,
    split_groups,
)


def test_mask_rule_marks_any_positive_pixel_as_defect(tmp_path: Path) -> None:
    normal_mask = tmp_path / "normal.bmp"
    defect_mask = tmp_path / "defect.bmp"
    Image.new("L", (4, 4), 0).save(normal_mask)
    defect = Image.new("L", (4, 4), 0)
    defect.putpixel((2, 1), 1)
    defect.save(defect_mask)

    assert mask_has_defect(normal_mask) is False
    assert mask_has_defect(defect_mask) is True


def test_dataset_discovery_reports_unpaired_jpg(tmp_path: Path) -> None:
    group = tmp_path / "kos01"
    group.mkdir()
    Image.new("RGB", (20, 20)).save(group / "Part0.jpg")

    with pytest.raises(DatasetIntegrityError, match="마스크 누락"):
        discover_dataset(tmp_path)


def test_group_split_is_repeatable_complete_and_disjoint() -> None:
    groups = [f"kos{index:02d}" for index in range(1, 51)]
    first = split_groups(groups, seed=42)
    second = split_groups(groups, seed=42)

    assert first == second
    assert set(first["train"]).isdisjoint(first["validation"])
    assert set(first["train"]).isdisjoint(first["test"])
    assert set(first["validation"]).isdisjoint(first["test"])
    assert set.union(*(set(values) for values in first.values())) == set(groups)
    assert tuple(map(len, first.values())) == (30, 10, 10)


def test_scaler_is_fitted_only_on_training_rows() -> None:
    features = np.array(
        [
            [0.0, 0.1],
            [0.2, 0.3],
            [0.8, 0.7],
            [1.0, 0.9],
        ],
        dtype=np.float32,
    )
    labels = np.array([0, 0, 1, 1], dtype=np.int8)
    estimator = create_estimator()
    estimator.fit(features[:3], labels[:3])

    assert estimator.named_steps["scaler"].n_samples_seen_ == 3
    assert estimator.named_steps["classifier"].class_weight == "balanced"


def test_feature_extractor_is_stable_and_uses_only_image() -> None:
    image = Image.new("RGB", (80, 160), color=(100, 110, 120))

    first = extract_features(image)
    second = extract_features(image)

    np.testing.assert_array_equal(first, second)
    assert first.ndim == 1
    assert first.size > 16


def test_sample_selection_uses_sorted_test_paths_before_inference() -> None:
    records = [
        DatasetRecord(Path("kos02/Part1.jpg"), Path("kos02/Part1_label.bmp"), 1, "kos02"),
        DatasetRecord(Path("kos01/Part0.jpg"), Path("kos01/Part0_label.bmp"), 0, "kos01"),
        DatasetRecord(Path("kos04/Part3.jpg"), Path("kos04/Part3_label.bmp"), 1, "kos04"),
        DatasetRecord(Path("kos03/Part2.jpg"), Path("kos03/Part2_label.bmp"), 0, "kos03"),
    ]

    selected = select_deployment_samples(records, ["kos01", "kos02", "kos03", "kos04"])

    assert [row["source_relative_path"] for row in selected] == [
        "kos01/Part0.jpg",
        "kos03/Part2.jpg",
        "kos02/Part1.jpg",
        "kos04/Part3.jpg",
    ]
    assert "prediction" not in selected[0]


def test_misclassified_examples_record_truth_prediction_and_model_score() -> None:
    records = [
        DatasetRecord(
            Path("kos01/Part0.jpg"),
            Path("kos01/Part0_label.bmp"),
            1,
            "kos01",
        ),
        DatasetRecord(
            Path("kos02/Part1.jpg"),
            Path("kos02/Part1_label.bmp"),
            0,
            "kos02",
        ),
    ]

    errors = collect_misclassified_examples(
        records,
        np.array([1, 0]),
        np.array([0, 0]),
        np.array([0.42, 0.1]),
    )

    assert errors == [
        {
            "image_path": "kos01/Part0.jpg",
            "part_group": "kos01",
            "actual_label": "defect",
            "predicted_label": "normal",
            "defect_model_score": pytest.approx(0.42),
        }
    ]
