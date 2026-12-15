"""Bounded paired resampling for fixed-vocabulary, single-label F1 scores."""
from __future__ import annotations

import numpy as np


# Cap the dense summary and per-batch workspace separately. Very wide
# problems keep the original single-draw approach.
MAX_SUMMARY_CELLS = 1_000_000
MAX_DRAW_CELLS = 131_072
F1_METRICS = {"macro_f1", "micro_f1", "weighted_f1"}


class PreparedF1:
    def __init__(self, y, predictions, size, metric, weight):
        self.y = y
        self.predictions = predictions
        self.size = size
        self.metric = metric
        self.weight = weight

    def _score(self, actual, predicted, hits):
        if self.metric == "micro_f1":
            result = hits.sum(axis=-1) / actual.sum(axis=-1)
        else:
            support = actual + predicted
            # Zero contribution from classes absent on both sides of a draw.
            f1 = np.divide(2.0 * hits, support, out=np.zeros_like(hits, dtype=float), where=support != 0)
            if self.metric == "weighted_f1":
                result = np.average(f1, axis=-1, weights=actual)
            else:
                result = f1.mean(axis=-1)
        # Match the generic aggregate's rounding even with a single target.
        return result * self.weight / self.weight

    def __call__(self, truth, frame, indices):
        y = self.y[indices]
        p = self.predictions[id(frame)][indices]
        return float(self._score(*(np.bincount(v, minlength=self.size) for v in (y, p, y[y == p]))))

    def _summary(self, a, b, units):
        """One row per group or distinct (truth, candidate, control) triple."""
        k, y = self.size, self.y
        if units is None:
            if k > 256:
                return None
            codes, rows = np.unique((y * k + a) * k + b, return_inverse=True)
            count = len(codes)
            if count * 5 * k > MAX_SUMMARY_CELLS:
                return None
            y, a, b = codes // (k * k), codes // k % k, codes % k
            unit = np.arange(count)
        else:
            count = len(units)
            if count * 5 * k > MAX_SUMMARY_CELLS:
                return None
            rows = None
            unit = np.empty(len(y), dtype=np.intp)
            for index, members in enumerate(units):
                unit[members] = index

        def counts(values, mask=slice(None)):
            return np.bincount(unit[mask] * k + values[mask], minlength=count * k).reshape(count, k)

        matrix = np.concatenate((counts(y), counts(a), counts(y, y == a),
                                 counts(b), counts(y, y == b)), axis=1)
        return rows, matrix

    def paired_differences(self, candidate, control, rng, resamples, units, strata):
        summary = self._summary(self.predictions[id(candidate)], self.predictions[id(control)], units)
        if summary is None:
            return None
        rows, matrix = summary
        width = len(units) if units is not None else len(self.y)
        batch = max(1, min(256, MAX_DRAW_CELLS // max(width, matrix.shape[1])))
        differences = np.empty(resamples)
        for start in range(0, resamples, batch):
            n = min(batch, resamples - start)
            if strata is None:
                draws = rng.integers(0, width, size=(n, width))
            else:
                # Preserve the original per-replicate, per-stratum RNG order.
                draws = np.empty((n, width), dtype=np.intp)
                for row in draws:
                    offset = 0
                    for group in strata:
                        row[offset:offset + len(group)] = rng.choice(group, len(group), replace=True)
                        offset += len(group)
            if rows is not None:
                draws = rows[draws]
            draws += np.arange(n)[:, None] * len(matrix)
            multiplicity = np.bincount(draws.ravel(), minlength=n * len(matrix)).reshape(n, -1)
            actual, a, hits_a, b, hits_b = np.split(multiplicity @ matrix, 5, axis=1)
            differences[start:start + n] = self._score(actual, a, hits_a) - self._score(actual, b, hits_b)
        return differences
