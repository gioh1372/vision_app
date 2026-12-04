from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from PIL import Image, ImageOps
from skimage.feature import hog

PROJECT_ROOT = Path(__file__).resolve().parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "model.joblib"
PREPROCESSING_VERSION = "hog-brightness-v1"
IMAGE_SIZE = (64, 160)

PREPROCESSING_SPEC: dict[str, Any] = {
    "version": PREPROCESSING_VERSION,
    "color_mode": "grayscale",
    "image_size_width_height": list(IMAGE_SIZE),
    "resize": "aspect-preserving letterbox, bilinear, fill=128",
    "hog": {
        "orientations": 9,
        "pixels_per_cell": [8, 8],
        "cells_per_block": [2, 2],
        "block_norm": "L2-Hys",
        "feature_vector": True,
    },
    "brightness": {
        "histogram_bins": 16,
        "histogram_range": [0, 256],
        "histogram_normalization": "count / pixel_count",
        "statistics": ["mean", "std", "q10", "q50", "q90"],
        "value_range": [0, 255],
    },
}


class DatasetIntegrityError(ValueError):
    """Raised when an image dataset cannot be paired and labelled safely."""


@dataclass(frozen=True)
class DatasetRecord:
    image_path: Path
    mask_path: Path
    label: int
    part_group: str

    @property
    def relative_image_path(self) -> str:
        return (Path(self.part_group) / self.image_path.name).as_posix()

    @property
    def relative_mask_path(self) -> str:
        return (Path(self.part_group) / self.mask_path.name).as_posix()


@dataclass(frozen=True)
class ModelBundle:
    estimator: Any
    threshold: float
    version: str


def extract_features(image: Image.Image) -> np.ndarray:
    """Build the shared HOG and brightness feature vector from the image only."""
    grayscale = ImageOps.exif_transpose(image).convert("L")
    normalized = ImageOps.pad(
        grayscale,
        IMAGE_SIZE,
        method=Image.Resampling.BILINEAR,
        color=128,
        centering=(0.5, 0.5),
    )
    pixels = np.asarray(normalized, dtype=np.uint8)
    hog_features = hog(
        pixels,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    )
    flattened = pixels.astype(np.float32).ravel()
    histogram = np.histogram(flattened, bins=16, range=(0, 256))[0].astype(
        np.float32
    )
    histogram /= flattened.size
    statistics = np.array(
        [
            flattened.mean() / 255.0,
            flattened.std() / 255.0,
            *(
                np.quantile(flattened, [0.1, 0.5, 0.9]).astype(np.float32)
                / 255.0
            ),
        ],
        dtype=np.float32,
    )
    return np.concatenate(
        [hog_features.astype(np.float32, copy=False), histogram, statistics]
    )


def mask_has_defect(mask_path: Path) -> bool:
    with Image.open(mask_path) as mask:
        grayscale = np.asarray(mask.convert("L"), dtype=np.uint8)
    return bool(np.any(grayscale > 0))


def discover_dataset(data_dir: Path) -> list[DatasetRecord]:
    if not data_dir.is_dir():
        raise DatasetIntegrityError(f"데이터 폴더를 찾을 수 없습니다: {data_dir}")

    records: list[DatasetRecord] = []
    problems: list[str] = []
    groups = sorted(path for path in data_dir.iterdir() if path.is_dir())
    if not groups:
        raise DatasetIntegrityError(f"부품 그룹 폴더가 없습니다: {data_dir}")

    for group_dir in groups:
        if not group_dir.name.startswith("kos"):
            continue
        images = {
            path.stem: path
            for path in group_dir.iterdir()
            if path.is_file() and path.suffix.lower() == ".jpg"
        }
        masks = {
            path.name[: -len("_label.bmp")]: path
            for path in group_dir.iterdir()
            if path.is_file() and path.name.lower().endswith("_label.bmp")
        }
        for stem in sorted(images.keys() - masks.keys()):
            problems.append(f"마스크 누락: {images[stem].relative_to(data_dir.parent)}")
        for stem in sorted(masks.keys() - images.keys()):
            problems.append(f"원본 JPG 누락: {masks[stem].relative_to(data_dir.parent)}")

        for stem in sorted(images.keys() & masks.keys()):
            try:
                with Image.open(images[stem]) as image:
                    if image.format != "JPEG":
                        raise ValueError("JPG 파일의 실제 형식이 아닙니다.")
                    image.verify()
                label = int(mask_has_defect(masks[stem]))
            except (OSError, ValueError, Image.DecompressionBombError) as error:
                problems.append(
                    f"이미지/마스크를 읽을 수 없음: {images[stem]} / "
                    f"{masks[stem]} ({error})"
                )
                continue
            records.append(
                DatasetRecord(
                    image_path=images[stem],
                    mask_path=masks[stem],
                    label=label,
                    part_group=group_dir.name,
                )
            )

    if problems:
        details = "\n".join(f"- {problem}" for problem in problems)
        raise DatasetIntegrityError(f"데이터 쌍/마스크 검사 실패:\n{details}")
    if not records:
        raise DatasetIntegrityError(f"학습 가능한 JPG/마스크 쌍이 없습니다: {data_dir}")
    return records


def split_groups(
    groups: list[str], seed: int = 42
) -> dict[str, list[str]]:
    unique_groups = sorted(set(groups))
    if len(unique_groups) < 5:
        raise DatasetIntegrityError("그룹 분할에는 최소 5개 부품 그룹이 필요합니다.")
    rng = np.random.default_rng(seed)
    shuffled = list(rng.permutation(unique_groups))
    test_count = max(1, round(len(shuffled) * 0.2))
    validation_count = max(1, round(len(shuffled) * 0.2))
    train_count = len(shuffled) - test_count - validation_count
    if train_count < 1:
        raise DatasetIntegrityError("학습 그룹이 남지 않는 분할 비율입니다.")
    return {
        "train": sorted(shuffled[:train_count]),
        "validation": sorted(shuffled[train_count : train_count + validation_count]),
        "test": sorted(shuffled[train_count + validation_count :]),
    }


def load_model(path: Path = MODEL_PATH) -> ModelBundle:
    if not path.is_file():
        raise FileNotFoundError(f"학습 모델을 찾을 수 없습니다: {path}")
    stored = joblib.load(path)
    if not isinstance(stored, dict):
        raise ValueError("모델 파일 형식이 올바르지 않습니다.")
    if stored.get("preprocessing_version") != PREPROCESSING_VERSION:
        raise ValueError("모델과 이미지 전처리 규격 버전이 일치하지 않습니다.")
    estimator = stored.get("estimator")
    threshold = stored.get("threshold")
    if estimator is None or not isinstance(threshold, (float, int)):
        raise ValueError("모델 파일에 추론에 필요한 값이 없습니다.")
    return ModelBundle(
        estimator=estimator,
        threshold=float(threshold),
        version=PREPROCESSING_VERSION,
    )


def predict_image(image: Image.Image, bundle: ModelBundle) -> dict[str, Any]:
    features = extract_features(image).reshape(1, -1)
    defect_score = float(bundle.estimator.predict_proba(features)[0, 1])
    is_defective = defect_score >= bundle.threshold
    return {
        "label": "defect" if is_defective else "normal",
        "label_ko": "불량" if is_defective else "정상",
        "defect_score": defect_score,
        "threshold": bundle.threshold,
        "model_version": bundle.version,
    }
