"""Fast evaluation of trained LightGBM trees, for forecasts.

LightGBM sends one grid cell at a time through every tree, so thousands of trees are
reloaded from memory for each cell, and several workers at once compete for that memory.
Here a block of cells goes through one tree before the next is loaded. The raw scores are
bit-for-bit the same as LightGBM's; only the order of the work changes.
"""

from __future__ import annotations

import os
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np

try:
    from numba import njit
except ImportError:                 # optional: models then use LightGBM's own prediction
    njit = None

BLOCK = 512                         # cells per block


def _walk(X, feat, thr, left, nan_left, value, start, depth, k, out):
    n = X.shape[0]
    node = np.zeros(BLOCK, np.int32)
    for a in range(0, n, BLOCK):
        m = min(BLOCK, n - a)
        for t in range(len(start)):
            for i in range(m):
                node[i] = start[t]
            for _ in range(depth[t]):
                for i in range(m):
                    j = node[i]
                    x = X[a + i, feat[j]]
                    # children sit side by side; a leaf points to itself
                    node[i] = left[j] + (not ((x <= thr[j]) | ((x != x) & nan_left[j])))
            for i in range(m):
                out[a + i, t % k] += value[node[i]]


if njit is not None:
    _walk = njit(nogil=True, cache=True)(_walk)


class FlatTrees:
    """The trees of a LightGBM booster as flat arrays."""

    def __init__(self, booster):
        self.k = booster.num_model_per_iteration()
        self.n_features = booster.num_feature()
        text = booster.model_to_string()
        objective = re.search(r"^objective=(.*)$", text, re.M)[1].split()
        if objective[0] not in ("binary", "multiclass") or "average_output" in text:
            raise ValueError(f"unsupported model: {objective}")
        if objective[0] == "binary" and "sigmoid:1" not in objective:
            raise ValueError(f"unsupported model: {objective}")
        parts, self.start, self.depth, off = [], [], [], 0
        for tree in re.split(r"\nTree=\d+\n", text)[1:]:
            d = dict(line.split("=", 1) for line in tree.split("\n") if "=" in line)
            if int(d["num_cat"]) or int(d.get("is_linear", 0)):
                raise ValueError("categorical and linear trees are not supported")
            a, depth = self._flatten(d, off)
            parts.append(a)
            self.start.append(off)
            self.depth.append(depth)
            off += len(a[0])
        self.arrays = [np.concatenate(p) for p in zip(*parts)]
        self.start, self.depth = np.array(self.start, np.int32), np.array(self.depth, np.int32)

    @staticmethod
    def _flatten(d, off):
        leaf = [float(v) for v in d["leaf_value"].split()]
        if len(leaf) > 1:
            f, t, l, r, m = (d[s].split() for s in ("split_feature", "threshold", "left_child",
                                                    "right_child", "decision_type"))
            order = [0]
        else:
            order = [-1]
        feat, thr, left, nan_left, value, level = [], [], [], [], [], [0]
        i = 0
        while i < len(order):               # breadth first, so siblings are neighbours
            j = order[i]
            if j < 0:
                feat.append(0), thr.append(np.inf), left.append(off + i)
                nan_left.append(True), value.append(leaf[~j])
            else:
                x, kind = float(t[j]), int(m[j])
                missing = (kind >> 2) & 3
                if missing == 1:
                    raise ValueError("zero-as-missing trees are not supported")
                feat.append(int(f[j])), thr.append(x), left.append(off + len(order))
                # a blank goes to the split's default side, or counts as 0 if it has none
                nan_left.append(bool(kind & 2) if missing == 2 else 0.0 <= x)
                value.append(0.0)
                order += [int(l[j]), int(r[j])]
                level += [level[i] + 1] * 2
            i += 1
        # features are float32: x <= t exactly when x <= the largest float32 not above t
        t64 = np.array(thr)
        t32 = t64.astype(np.float32)
        t32 = np.where(t32.astype(np.float64) > t64, np.nextafter(t32, np.float32(-np.inf)), t32)
        return (np.array(feat, np.int32), t32.astype(np.float32), np.array(left, np.int32),
                np.array(nan_left, np.bool_), np.array(value)), max(level)

    def raw(self, X: np.ndarray, threads: int = 0) -> np.ndarray:
        """Raw scores (cells x classes)."""
        if X.shape[1] != self.n_features:
            raise ValueError(f"expected {self.n_features} features, got {X.shape[1]}")
        X = np.ascontiguousarray(X, dtype=np.float32)
        out = np.zeros((len(X), self.k))
        threads = threads or os.cpu_count() or 1
        step = max(BLOCK, -(-len(X) // (4 * threads) // BLOCK) * BLOCK)

        def part(a):
            _walk(X[a:a + step], *self.arrays, self.start, self.depth, self.k, out[a:a + step])

        with ThreadPoolExecutor(threads) as ex:
            list(ex.map(part, range(0, len(X), step)))
        return out

    def predict_proba(self, X: np.ndarray, threads: int = 0) -> np.ndarray:
        r = self.raw(X, threads)
        if self.k == 1:
            p = 1.0 / (1.0 + np.exp(-r[:, 0]))
            return np.column_stack([1.0 - p, p])
        e = np.exp(r - r.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)
