from __future__ import annotations

import csv
from pathlib import Path

import pytest
from PIL import Image

from python.maizevision import CLASS_NAMES
from python.inference import MaizeClassifier

REPO_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = (
    REPO_ROOT
    / "models"
    / "classification"
    / "mobilenetv3s_224_bs8_seed42_20261110_035002"
    / "best.pt"
)
PREDICTIONS = (
    REPO_ROOT
    / "results"
    / "classification"
    / "mobilenetv3s_224_bs8_seed42_20261110_035002"
    / "test_predictions.csv"
)


def read_test_paths(limit: int) -> list[Path]:
    with PREDICTIONS.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return [REPO_ROOT / row["image_path"] for row in rows[:limit]]


@pytest.fixture(scope="module")
def classifier() -> MaizeClassifier:
    return MaizeClassifier.from_checkpoint(CHECKPOINT, threads=4)


def test_checkpoint_loads_expected_architecture(classifier: MaizeClassifier) -> None:
    assert classifier.class_names == tuple(CLASS_NAMES)
    assert classifier.num_classes == 5
    assert classifier.image_size == 224
    assert classifier.device.type == "cpu"
    assert classifier.model.training is False


def test_single_prediction_has_expected_fields(classifier: MaizeClassifier) -> None:
    prediction = classifier.predict(read_test_paths(1)[0])

    assert 0 <= prediction.class_id < classifier.num_classes
    assert prediction.class_name == classifier.class_names[prediction.class_id]
    assert len(prediction.probabilities) == classifier.num_classes
    assert all(0.0 <= value <= 1.0 for value in prediction.probabilities)
    assert sum(prediction.probabilities) == pytest.approx(1.0, abs=1e-5)
    assert prediction.confidence == pytest.approx(
        prediction.probabilities[prediction.class_id],
        abs=1e-9,
    )


def test_batch_matches_individual_predictions(classifier: MaizeClassifier) -> None:
    paths = read_test_paths(3)
    batch_predictions = classifier.predict_paths(paths, batch_size=2)
    individual_predictions = [classifier.predict(path) for path in paths]

    assert len(batch_predictions) == len(individual_predictions)
    for batch_prediction, individual_prediction in zip(
        batch_predictions,
        individual_predictions,
    ):
        assert batch_prediction.class_id == individual_prediction.class_id
        assert batch_prediction.class_name == individual_prediction.class_name
        assert batch_prediction.confidence == pytest.approx(
            individual_prediction.confidence,
            abs=1e-6,
        )
        assert batch_prediction.probabilities == pytest.approx(
            individual_prediction.probabilities,
            abs=1e-6,
        )


def test_pil_image_matches_path_input(classifier: MaizeClassifier) -> None:
    path = read_test_paths(1)[0]
    path_prediction = classifier.predict(path)
    with Image.open(path) as image:
        pil_prediction = classifier.predict(image.convert("RGB"))

    assert pil_prediction.class_id == path_prediction.class_id
    assert pil_prediction.class_name == path_prediction.class_name
    assert pil_prediction.probabilities == pytest.approx(
        path_prediction.probabilities,
        abs=1e-6,
    )


def test_empty_batch_returns_empty_list(classifier: MaizeClassifier) -> None:
    assert classifier.predict_batch([]) == []
