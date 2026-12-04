from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import sklearn
from PIL import Image, __version__ as pillow_version
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from skimage import __version__ as skimage_version

from vision import (
    ARTIFACTS_DIR,
    PREPROCESSING_SPEC,
    PREPROCESSING_VERSION,
    PROJECT_ROOT,
    DatasetIntegrityError,
    DatasetRecord,
    discover_dataset,
    extract_features,
    split_groups,
)

DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "KolektorSDD"
SAMPLE_DIR = PROJECT_ROOT / "deployment_samples"
SAMPLE_IMAGE_DIR = SAMPLE_DIR / "images"
SEED = 42
SAMPLE_COUNT_PER_CLASS = 2


def create_estimator(seed: int = SEED) -> Pipeline:
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=3000,
                    random_state=seed,
                    solver="liblinear",
                ),
            ),
        ]
    )


def rows_for_groups(
    records: list[DatasetRecord], groups: list[str]
) -> list[DatasetRecord]:
    allowed = set(groups)
    return [record for record in records if record.part_group in allowed]


def select_deployment_samples(
    records: list[DatasetRecord], test_groups: list[str]
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    test_records = rows_for_groups(records, test_groups)
    for label, name in ((0, "normal"), (1, "defect")):
        candidates = sorted(
            (record for record in test_records if record.label == label),
            key=lambda record: record.relative_image_path,
        )
        if len(candidates) < SAMPLE_COUNT_PER_CLASS:
            raise DatasetIntegrityError(
                f"시험 세트에 {name} 고정 샘플이 "
                f"{SAMPLE_COUNT_PER_CLASS}개보다 적습니다."
            )
        for index, record in enumerate(candidates[:SAMPLE_COUNT_PER_CLASS], start=1):
            selected.append(
                {
                    "id": f"{name}_{index:02d}",
                    "image_path": f"images/{name}_{index:02d}.jpg",
                    "ground_truth": label,
                    "part_group": record.part_group,
                    "source_relative_path": record.relative_image_path,
                    "selection_order": index,
                }
            )
    return selected


def collect_misclassified_examples(
    records: list[DatasetRecord],
    actual_labels: np.ndarray,
    predicted_labels: np.ndarray,
    defect_scores: np.ndarray,
) -> list[dict[str, Any]]:
    label_names = ("normal", "defect")
    return [
        {
            "image_path": record.relative_image_path,
            "part_group": record.part_group,
            "actual_label": label_names[int(actual)],
            "predicted_label": label_names[int(predicted)],
            "defect_model_score": float(score),
        }
        for record, actual, predicted, score in zip(
            records, actual_labels, predicted_labels, defect_scores, strict=True
        )
        if actual != predicted
    ]


def choose_threshold(y_true: np.ndarray, defect_scores: np.ndarray) -> float:
    if set(np.unique(y_true)) != {0, 1}:
        raise DatasetIntegrityError(
            "검증 세트에 정상과 불량이 모두 있어야 임계값을 선택할 수 있습니다."
        )
    thresholds = np.unique(np.concatenate(([0.0, 1.0], defect_scores)))
    candidates: list[tuple[float, float, float]] = []
    for threshold in thresholds:
        predicted = (defect_scores >= threshold).astype(np.int8)
        f1 = f1_score(y_true, predicted, pos_label=1, zero_division=0)
        recall = recall_score(y_true, predicted, pos_label=1, zero_division=0)
        candidates.append((float(f1), float(recall), float(threshold)))
    return max(candidates)[2]


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def build_and_save_samples(
    selected: list[dict[str, Any]], by_path: dict[str, DatasetRecord]
) -> None:
    SAMPLE_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    for sample in selected:
        source = by_path[sample["source_relative_path"]].image_path
        destination = SAMPLE_DIR / sample["image_path"]
        shutil.copyfile(source, destination)
    public_manifest = [
        {
            "id": sample["id"],
            "image_path": sample["image_path"],
            "ground_truth": sample["ground_truth"],
            "part_group": sample["part_group"],
            "selection_order": sample["selection_order"],
        }
        for sample in selected
    ]
    write_json(SAMPLE_DIR / "samples.json", {"samples": public_manifest})


def train(data_dir: Path = DEFAULT_DATA_DIR, artifacts_dir: Path = ARTIFACTS_DIR) -> dict[str, Any]:
    records = discover_dataset(data_dir)
    groups = sorted({record.part_group for record in records})
    splits = split_groups(groups, seed=SEED)
    split_group_sets = [set(splits[name]) for name in ("train", "validation", "test")]
    if any(
        split_group_sets[left] & split_group_sets[right]
        for left in range(3)
        for right in range(left + 1, 3)
    ):
        raise DatasetIntegrityError("부품 그룹이 학습/검증/시험에 중복되었습니다.")
    if set.union(*split_group_sets) != set(groups):
        raise DatasetIntegrityError("그룹 분할에 누락되거나 알 수 없는 그룹이 있습니다.")

    train_records = rows_for_groups(records, splits["train"])
    validation_records = rows_for_groups(records, splits["validation"])
    test_records = rows_for_groups(records, splits["test"])
    for split_name, split_records in (
        ("학습", train_records),
        ("검증", validation_records),
        ("시험", test_records),
    ):
        if {record.label for record in split_records} != {0, 1}:
            raise DatasetIntegrityError(f"{split_name} 세트에 두 클래스가 모두 없습니다.")

    # Sample identity and class are fixed from sorted test paths before any prediction.
    selected_samples = select_deployment_samples(records, splits["test"])
    record_by_relative_path = {
        record.relative_image_path: record for record in records
    }

    feature_by_path: dict[str, np.ndarray] = {}
    for record in records:
        with Image.open(record.image_path) as image:
            feature_by_path[record.relative_image_path] = extract_features(image)

    def arrays(split_records: list[DatasetRecord]) -> tuple[np.ndarray, np.ndarray]:
        features = np.stack(
            [feature_by_path[record.relative_image_path] for record in split_records]
        )
        labels = np.asarray([record.label for record in split_records], dtype=np.int8)
        return features, labels

    X_train, y_train = arrays(train_records)
    X_validation, y_validation = arrays(validation_records)
    X_test, y_test = arrays(test_records)

    estimator = create_estimator()
    estimator.fit(X_train, y_train)
    validation_scores = estimator.predict_proba(X_validation)[:, 1]
    threshold = choose_threshold(y_validation, validation_scores)

    test_scores = estimator.predict_proba(X_test)[:, 1]
    test_predictions = (test_scores >= threshold).astype(np.int8)
    matrix = confusion_matrix(y_test, test_predictions, labels=[0, 1])
    evaluation = {
        "model_version": PREPROCESSING_VERSION,
        "threshold": threshold,
        "selection_rule": "validation F1 maximum; ties prefer higher defect recall",
        "test": {
            "sample_count": int(len(y_test)),
            "group_count": len(splits["test"]),
            "class_counts": {
                "normal": int(np.count_nonzero(y_test == 0)),
                "defect": int(np.count_nonzero(y_test == 1)),
            },
            "accuracy": float(accuracy_score(y_test, test_predictions)),
            "defect_precision": float(
                precision_score(y_test, test_predictions, pos_label=1, zero_division=0)
            ),
            "defect_recall": float(
                recall_score(y_test, test_predictions, pos_label=1, zero_division=0)
            ),
            "defect_f1": float(
                f1_score(y_test, test_predictions, pos_label=1, zero_division=0)
            ),
            "defect_model_score_note": (
                "Classifier score; not a calibrated defect probability."
            ),
            "confusion_matrix": {
                "labels": ["normal", "defect"],
                "rows_actual_columns_predicted": matrix.tolist(),
            },
            "misclassified_examples": collect_misclassified_examples(
                test_records, y_test, test_predictions, test_scores
            ),
        },
        "split_counts": {
            name: {
                "groups": len(splits[name]),
                "samples": len(split_rows),
                "normal": sum(record.label == 0 for record in split_rows),
                "defect": sum(record.label == 1 for record in split_rows),
            }
            for name, split_rows in (
                ("train", train_records),
                ("validation", validation_records),
                ("test", test_records),
            )
        },
        "education_notice": (
            "KolektorSDD 소표본 기반 교육용 평가이며 다른 제품의 품질을 보증하지 않습니다."
        ),
    }
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "estimator": estimator,
            "threshold": threshold,
            "preprocessing_version": PREPROCESSING_VERSION,
        },
        artifacts_dir / "model.joblib",
    )
    write_json(artifacts_dir / "preprocessing.json", PREPROCESSING_SPEC)
    shutil.copyfile(PROJECT_ROOT / "vision.py", artifacts_dir / "vision.py")
    write_json(artifacts_dir / "evaluation.json", evaluation)

    label_rows = [
        {
            "image_path": record.relative_image_path,
            "mask_path": record.relative_mask_path,
            "label": record.label,
            "part_group": record.part_group,
        }
        for record in records
    ]
    write_csv(
        artifacts_dir / "labels.csv",
        ["image_path", "mask_path", "label", "part_group"],
        label_rows,
    )
    group_split = {
        group: split_name
        for split_name, split_groups_list in splits.items()
        for group in split_groups_list
    }
    manifest_rows = [
        {
            "image_path": record.relative_image_path,
            "mask_path": record.relative_mask_path,
            "label": record.label,
            "part_group": record.part_group,
            "split": group_split[record.part_group],
        }
        for record in records
    ]
    write_csv(
        artifacts_dir / "split_manifest.csv",
        ["image_path", "mask_path", "label", "part_group", "split"],
        manifest_rows,
    )
    write_json(
        artifacts_dir / "training_metadata.json",
        {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "python_version": sys.version.split()[0],
            "numpy_version": np.__version__,
            "pillow_version": pillow_version,
            "joblib_version": joblib.__version__,
            "scikit_image_version": skimage_version,
            "scikit_learn_version": sklearn.__version__,
            "seed": SEED,
            "group_splits": splits,
            "training_parameters": {
                "classifier": "LogisticRegression",
                "class_weight": "balanced",
                "solver": "liblinear",
                "max_iter": 3000,
                "scaler": "StandardScaler, fit on training samples only",
            },
            "training_scaler_sample_count": int(
                estimator.named_steps["scaler"].n_samples_seen_
            ),
        },
    )
    build_and_save_samples(selected_samples, record_by_relative_path)
    return evaluation


def main() -> None:
    parser = argparse.ArgumentParser(
        description="KolektorSDD 부품 그룹 분리 기반 HOG 분류 모델을 학습합니다."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="kosXX 그룹 폴더가 들어 있는 데이터 경로",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=ARTIFACTS_DIR,
        help="학습 산출물 저장 경로",
    )
    arguments = parser.parse_args()
    evaluation = train(arguments.data_dir, arguments.artifacts_dir)
    print("학습과 평가가 완료되었습니다.")
    print(f"분할: {json.dumps(evaluation['split_counts'], ensure_ascii=False)}")
    print(f"시험 정확도: {evaluation['test']['accuracy']:.3f}")
    print(f"불량 정밀도: {evaluation['test']['defect_precision']:.3f}")
    print(f"불량 재현율: {evaluation['test']['defect_recall']:.3f}")
    print(
        "혼동행렬 (실제 행/예측 열, 정상·불량 순): "
        f"{evaluation['test']['confusion_matrix']['rows_actual_columns_predicted']}"
    )
    print(
        "틀린 사례: "
        + json.dumps(
            evaluation["test"]["misclassified_examples"],
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
