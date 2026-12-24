"""Spatial means and motion-relative gradient fields, computed grid-wide.

For a base field we compute its circular spatial mean at 25/50/100 mi
(``grid.neighborhood_mean``), then, relative to each storm-motion vector, the
forward / leftward / straddling gradients of that mean (nadocast definitions):

  * forward    = mean_ahead  - mean_behind
  * leftward   = mean_left   - mean_right
  * straddling = (mean_ahead + mean_behind) - (mean_left + mean_right)

"ahead/behind/left/right" are the spatial-mean field sampled at points displaced
one radius along / across the (per-cell) motion direction, via bilinear sampling.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import map_coordinates

from ..config import FIGS_DX_KM, GRADIENT_TYPES, SPATIAL_MEAN_RADII_MI
from ..data import grid
from ..data.grid import MI_TO_KM


def spatial_mean(field: np.ndarray, radius_mi: float) -> np.ndarray:
    """Circular neighborhood mean (delegates to grid.neighborhood_mean)."""
    return grid.neighborhood_mean(field, radius_mi)


def _unit_motion(motion: tuple[np.ndarray, np.ndarray]):
    cu, cv = motion
    mag = np.sqrt(cu**2 + cv**2)
    mag = np.where(mag < 1e-3, 1e-3, mag)
    return cu / mag, cv / mag  # east, north unit components


def directional_gradients(
    mean_field: np.ndarray, motion: tuple[np.ndarray, np.ndarray], radius_mi: float
) -> dict[str, np.ndarray]:
    """forward/leftward/straddling gradients of ``mean_field`` for one motion."""
    du, dv = _unit_motion(motion)                 # east(col), north(row) units
    r = radius_mi * MI_TO_KM / FIGS_DX_KM         # displacement in cells
    rows, cols = np.indices(mean_field.shape).astype(float)

    def sample(drow, dcol):
        coords = np.array([rows + drow, cols + dcol])
        return map_coordinates(mean_field, coords, order=1, mode="nearest")

    ahead = sample(r * dv, r * du)
    behind = sample(-r * dv, -r * du)
    left = sample(r * du, -r * dv)                # +90° (CCW) of motion
    right = sample(-r * du, r * dv)
    return {
        "forward": ahead - behind,
        "leftward": left - right,
        "straddling": (ahead + behind) - (left + right),
    }


class _GradientSampler:
    """``directional_gradients`` for many fields at once. Where to sample depends only on
    the motion and radius, so it is worked out once. Samples are interpolated as
    a + f*(b - a), which keeps the gradient of a flat area exactly 0."""

    TERMS = {"forward": ("ahead", "behind"), "leftward": ("left", "right"),
             "straddling": ("ahead", "behind", "left", "right")}

    def __init__(self, shape, motion, radius_mi: float, kinds):
        self.shape, (ny, nx) = shape, shape
        du, dv = _unit_motion(motion)
        r = radius_mi * MI_TO_KM / FIGS_DX_KM
        rows, cols = np.indices(shape).astype(float)
        steps = {"ahead": (r * dv, r * du), "behind": (-r * dv, -r * du),
                 "left": (r * du, -r * dv), "right": (-r * du, r * dv)}
        self.at = {}
        for side in {t for k in kinds for t in self.TERMS[k]}:
            drow, dcol = steps[side]
            y = np.clip(rows + drow, 0, ny - 1).ravel()    # = map_coordinates "nearest"
            x = np.clip(cols + dcol, 0, nx - 1).ravel()
            bad = ~(np.isfinite(y) & np.isfinite(x))        # no motion here -> NaN gradient
            y0 = np.floor(np.where(bad, 0, y)).astype(np.intp)
            x0 = np.floor(np.where(bad, 0, x)).astype(np.intp)
            y1, x1 = np.minimum(y0 + 1, ny - 1), np.minimum(x0 + 1, nx - 1)
            self.at[side] = (y0 * nx + x0, y0 * nx + x1, y1 * nx + x0, y1 * nx + x1,
                             y - y0, x - x0)

    def __call__(self, field: np.ndarray, kinds) -> dict[str, np.ndarray]:
        f = field.ravel()
        v = {}
        for side in {t for k in kinds for t in self.TERMS[k]}:
            a, b, c, d, fy, fx = self.at[side]
            top, bottom = f[a], f[c]
            top = top + fx * (f[b] - top)
            bottom = bottom + fx * (f[d] - bottom)
            v[side] = top + fy * (bottom - top)
        out = {}
        for k in kinds:
            if k == "straddling":
                g = (v["ahead"] + v["behind"]) - (v["left"] + v["right"])
            else:
                plus, minus = self.TERMS[k]
                g = v[plus] - v[minus]
            out[k] = g.reshape(self.shape)
        return out


def spatial_features(
    base_fields: dict[str, np.ndarray],
    motions: dict[str, tuple[np.ndarray, np.ndarray]],
    *,
    do_gradients: bool = True,
    needed: set[str] | None = None,
) -> dict[str, np.ndarray]:
    """Spatial means (all radii) + per-motion directional gradients of those means.

    Output keys:
      ``{field}_mean{r}``                          (spatial mean)
      ``{field}_mean{r}_{motion}_{gradtype}``      (directional gradient)

    ``needed`` (names a pruned model uses) skips every mean/gradient not in it.
    """
    out: dict[str, np.ndarray] = {}
    if not base_fields:
        return out
    use = lambda name: needed is None or name in needed
    for r in SPATIAL_MEAN_RADII_MI:
        rkey = int(r)
        # {motion: {gradient type: [fields]}} that are used at this radius
        grads = {m: {gt: [f for f in base_fields if use(f"{f}_mean{rkey}_{m}_{gt}")]
                     for gt in GRADIENT_TYPES} for m in motions} if do_gradients else {}
        with_grad = {f for by in grads.values() for fields in by.values() for f in fields}
        means = {f: spatial_mean(v, r) for f, v in base_fields.items()
                 if f in with_grad or use(f"{f}_mean{rkey}")}
        out.update({f"{f}_mean{rkey}": m for f, m in means.items()})
        for mname, by in grads.items():
            kinds = {}                                    # {field: gradient types used}
            for gt, fields in by.items():
                for f in fields:
                    kinds.setdefault(f, []).append(gt)
            if not kinds:
                continue
            sample = _GradientSampler(next(iter(means.values())).shape, motions[mname], r,
                                      [gt for gt, fields in by.items() if fields])
            for f, ks in kinds.items():
                for gt, g in sample(means[f], ks).items():
                    out[f"{f}_mean{rkey}_{mname}_{gt}"] = g
    return out
