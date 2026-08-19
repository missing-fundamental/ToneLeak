"""Fit and intervene on a public reference-to-OpenAmp conditioning bridge."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler


@dataclass(slots=True)
class ReferenceBridge:
    """Frozen linear bridge plus training-only nuisance interventions."""

    scaler: StandardScaler
    regressor: Ridge
    tone_centroids: dict[str, np.ndarray]
    source_directions: np.ndarray

    def transform(
        self, features: np.ndarray, tone_ids: np.ndarray, mode: str = "raw"
    ) -> np.ndarray:
        standardized = self.scaler.transform(np.asarray(features))
        if mode == "raw":
            return standardized
        if mode == "source_projected":
            if self.source_directions.size:
                standardized = (
                    standardized
                    - (standardized @ self.source_directions.T) @ self.source_directions
                )
            return standardized
        if mode == "tone_centroid":
            try:
                return np.stack([self.tone_centroids[str(tone)] for tone in tone_ids])
            except KeyError as error:
                raise ValueError(
                    f"unknown tone for centroid intervention: {error.args[0]}"
                ) from error
        raise ValueError(f"unknown bridge mode: {mode}")

    def predict(self, features: np.ndarray, tone_ids: np.ndarray, mode: str = "raw") -> np.ndarray:
        """Predict continuous generator conditions after the requested intervention."""

        return self.regressor.predict(self.transform(features, tone_ids, mode)).astype(
            np.float32, copy=False
        )


def fit_reference_bridge(
    features: np.ndarray,
    tone_ids: np.ndarray,
    source_ids: np.ndarray,
    target_conditions: np.ndarray,
    train_mask: np.ndarray,
    *,
    ridge_alpha: float = 10.0,
    source_dimensions: int = 5,
    source_classifier_c: float = 0.001,
) -> ReferenceBridge:
    """Fit a ridge bridge and iterative linear source subspace on training contents only."""

    features = np.asarray(features)
    tone_ids = np.asarray(tone_ids)
    source_ids = np.asarray(source_ids)
    target_conditions = np.asarray(target_conditions)
    train_mask = np.asarray(train_mask, dtype=bool)
    if features.ndim != 2 or target_conditions.ndim != 2:
        raise ValueError("features and target_conditions must be matrices")
    if len(features) != len(tone_ids) or len(features) != len(source_ids):
        raise ValueError("features and labels must contain the same number of rows")
    if train_mask.shape != (len(features),) or not np.any(train_mask):
        raise ValueError("train_mask must select at least one feature row")
    if len(np.unique(source_ids[train_mask])) != 2:
        raise ValueError("the source intervention currently requires exactly two sources")

    scaler = StandardScaler().fit(features[train_mask])
    standardized = scaler.transform(features)
    regressor = Ridge(alpha=ridge_alpha).fit(
        standardized[train_mask], target_conditions[train_mask]
    )
    tone_centroids = {
        str(tone): standardized[train_mask & (tone_ids == tone)].mean(axis=0)
        for tone in np.unique(tone_ids[train_mask])
    }

    binary_source = (source_ids == np.unique(source_ids[train_mask])[1]).astype(int)
    residual = standardized.copy()
    directions: list[np.ndarray] = []
    for _ in range(source_dimensions):
        classifier = LogisticRegression(
            C=source_classifier_c, class_weight="balanced", max_iter=5_000
        ).fit(residual[train_mask], binary_source[train_mask])
        direction = classifier.coef_[0].astype(np.float64, copy=True)
        for previous in directions:
            direction -= np.dot(direction, previous) * previous
        norm = np.linalg.norm(direction)
        if norm <= np.finfo(np.float64).eps:
            break
        direction /= norm
        directions.append(direction)
        residual -= np.outer(residual @ direction, direction)
    matrix = (
        np.stack(directions).astype(np.float32)
        if directions
        else np.empty((0, features.shape[1]), dtype=np.float32)
    )
    return ReferenceBridge(scaler, regressor, tone_centroids, matrix)
