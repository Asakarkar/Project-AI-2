"""Independent species-identity validation hooks for generated images."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Protocol

from PIL import Image


@dataclass(frozen=True)
class SpeciesPrediction:
    species: str
    confidence: float


class SpeciesClassifier(Protocol):
    """Independent classifier interface; return a label and calibrated confidence."""

    def predict(self, image: Image.Image) -> SpeciesPrediction | dict[str, Any]: ...


def _parse_prediction(
    prediction: Any,
) -> SpeciesPrediction:
    if isinstance(prediction, SpeciesPrediction):
        parsed = prediction
    elif isinstance(prediction, dict):
        species = prediction.get("species", prediction.get("label"))
        confidence = prediction.get("confidence")
        if not isinstance(species, str) or not species.strip():
            raise ValueError("Classifier result must contain a non-empty species label.")
        if not isinstance(confidence, (int, float)) or isinstance(confidence, bool):
            raise ValueError("Classifier result must contain numeric confidence.")
        parsed = SpeciesPrediction(species.strip(), float(confidence))
    else:
        raise ValueError(
            "Classifier predict() must return SpeciesPrediction or a mapping."
        )
    if not parsed.species.strip():
        raise ValueError("Classifier species label cannot be empty.")
    if (
        not isinstance(parsed.confidence, (int, float))
        or isinstance(parsed.confidence, bool)
        or not math.isfinite(parsed.confidence)
        or not 0.0 <= parsed.confidence <= 1.0
    ):
        raise ValueError("Classifier confidence must be finite and in [0, 1].")
    return parsed


def validate_species_identity(
    image: Image.Image,
    expected_species: str | None,
    classifier: SpeciesClassifier | None,
    *,
    confidence_threshold: float = 0.7,
) -> dict[str, Any]:
    """Compare an independent classifier output with known source species.

    Missing classifiers, labels, uncertain predictions, and classifier errors
    never count as a verified identity match.
    """
    if (
        not isinstance(confidence_threshold, (int, float))
        or isinstance(confidence_threshold, bool)
        or not math.isfinite(confidence_threshold)
        or not 0.0 <= confidence_threshold <= 1.0
    ):
        raise ValueError("confidence_threshold must be finite and in [0, 1].")
    result: dict[str, Any] = {
        "status": "manual_review_required",
        "expected_species": expected_species,
        "predicted_species": None,
        "confidence": None,
        "confidence_threshold": float(confidence_threshold),
        "classifier": (
            getattr(classifier, "model_name", classifier.__class__.__name__)
            if classifier is not None
            else None
        ),
        "verified_match": False,
        "reason": None,
    }
    if not expected_species or not str(expected_species).strip():
        result["reason"] = "Source species label is missing."
        return result
    if classifier is None:
        result["reason"] = "No independent species classifier is configured."
        return result
    try:
        prediction = _parse_prediction(classifier.predict(image.convert("RGB")))
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        result["status"] = "manual_review_required"
        result["reason"] = f"Classifier could not provide a valid prediction: {error}"
        return result

    result["predicted_species"] = prediction.species
    result["confidence"] = prediction.confidence
    if prediction.confidence < confidence_threshold:
        result["reason"] = "Classifier confidence is below the configured threshold."
        return result

    if prediction.species.strip().casefold() == str(expected_species).strip().casefold():
        result["status"] = "verified_match"
        result["verified_match"] = True
        result["reason"] = "Independent classifier agrees with source species label."
    else:
        result["status"] = "mismatch"
        result["reason"] = "Independent classifier predicts a different species."
    return result
