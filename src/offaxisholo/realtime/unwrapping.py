"""
Phase unwrapping for realtime results (NOT part of the default hot path).

The realtime kernel delivers the wrapped phase. Unwrapping is optional:

    unwrap(phase, "fast2d")         Herraez et al. (scikit-image), CPU only. GPU
                                    data is copied to the host and back; in a
                                    service run it in a separate CPU thread.
    unwrap(phase, "least_squares")  DCT least squares (Ghiglia-Romero), runs on
                                    the GPU. NOT YET VALIDATED for DHM data
                                    (see docs/realtime, G1.8) - results differ
                                    from 'fast2d' (smoothing, step heights).
    TemporalUnwrapper               temporal unwrapping of a live stream,
                                    phi_t = phi_{t-1} + angle(U_t conj(U_{t-1})).
                                    Pixelwise and GPU trivial, but drifts with
                                    noise -> for tracking only; optional
                                    re-anchoring on a spatial result (K11).

One tile of a group (MIRA's group step, MI-40) is unwrapped with
``unwrap_tile``, which also reports quality data (method, residues,
consistency with the wrapped phase). A single ``ReconstructionResult`` stays
wrapped (G5-new, rule 7).
"""

from dataclasses import dataclass

import numpy as np

from .. import backend
from ..reconstruction import fieldops
from ..reconstruction.phaseUnwrapping import (
    phase_unwrapping_fast2d,
    phase_unwrapping_ls_dct,
)

METHODS = ("none", "fast2d", "least_squares")

#: Largest deviation from a multiple of 2 pi that still counts as consistent (rad)
CONSISTENCY_TOL_RAD = 1e-6


def unwrap(phase_wrapped, method="fast2d", **kwargs):
    """Unwrap a 2D wrapped phase with ``method`` (see module docstring)."""
    method = method.lower()
    if method == "none":
        return phase_wrapped
    if method == "fast2d":
        return phase_unwrapping_fast2d(phase_wrapped)
    if method == "least_squares":
        return phase_unwrapping_ls_dct(phase_wrapped, **kwargs)
    raise ValueError(f"Unknown unwrapping method '{method}'. Possible: {METHODS}.")


class TemporalUnwrapper:
    """
    Temporal unwrapping of a sequence of complex fields of the same scene:
    the phase increment between consecutive fields (small for a slowly changing
    scene) is added up per pixel. Errors (noise, increments > pi) accumulate.

    Re-anchoring (K11, test plan K11-T): every ``reanchor_every`` updates, and
    whenever more than ``max_mismatch_fraction`` of the pixels differ by more
    than pi from a spatial unwrap of the current field (``reanchor_method``),
    the accumulated phase is replaced by that spatial result, shifted to the
    accumulated phase (median offset; rounded to a multiple of 2 pi for the
    congruent ``fast2d``). Without both options nothing changes.

    Guarded re-anchoring (K29, ``guard="regions"``): the accumulated phase and
    the aligned spatial result are congruent, so they differ only by multiples
    of 2 pi, in connected regions. A small region (at most
    ``max_region_fraction`` of the pixels) is a 2 pi slip of the temporal sum at
    a noisy pixel: it takes the spatial value. A large coherent region is where
    the spatial unwrap lost a step (a wall steeper than pi per pixel): it keeps
    the temporal value. ``guard=None`` (default) replaces every pixel, as before.

    Parameters
    ----------
    reanchor_every : int, optional
        Re-anchor after every N-th update (counting from the first).
    reanchor_method : str, optional
        Spatial method for re-anchoring and the consistency check.
    max_mismatch_fraction : float, optional
        Consistency check after every update (one spatial unwrap each).
    guard : {None, "regions"}, optional
        Guarded re-anchoring (K29, see above); default None.
    max_region_fraction : float, optional
        Largest disagreement region (fraction of the pixels, 8-connected) that
        takes the spatial value under ``guard="regions"``; default 0.002.
    """

    def __init__(
        self,
        reanchor_every=None,
        reanchor_method="fast2d",
        max_mismatch_fraction=None,
        guard=None,
        max_region_fraction=0.002,
    ):
        if reanchor_every is not None and reanchor_every < 1:
            raise ValueError("reanchor_every must be >= 1.")
        if reanchor_method not in ("fast2d", "least_squares"):
            raise ValueError("reanchor_method must be 'fast2d' or 'least_squares'.")
        if guard not in (None, "regions"):
            raise ValueError("guard must be None or 'regions'.")
        if not 0.0 < max_region_fraction <= 1.0:
            raise ValueError("max_region_fraction must lie in (0, 1].")
        self.reanchor_every = reanchor_every
        self.reanchor_method = reanchor_method
        self.max_mismatch_fraction = max_mismatch_fraction
        self.guard = guard
        self.max_region_fraction = float(max_region_fraction)
        self.reset()

    def reset(self):
        """Forget the sequence."""
        self._previous = None
        self._phase = None
        self.n_updates = 0
        self.reanchored = []
        self.mismatch_fraction = None
        #: Fraction of the pixels the last re-anchor replaced (guarded: only small
        #: regions; unguarded: every pixel that differed).
        self.replaced_fraction = None

    def update(self, field):
        """Add the next complex field and return the accumulated phase."""
        xp = backend.get_namespace(field)
        if self._previous is None:
            self._phase = fieldops.phase(field)
        else:
            self._phase = self._phase + fieldops.phase(field * xp.conj(self._previous))
        self._previous = field
        self.n_updates += 1
        due = (
            self.reanchor_every is not None
            and self.n_updates % self.reanchor_every == 0
        )
        if due or self.max_mismatch_fraction is not None:
            self._check(field, due)
        return self._phase

    def _check(self, field, due):
        xp = backend.get_namespace(field)
        spatial = unwrap(fieldops.phase(field), self.reanchor_method)
        offset = float(np.median(backend.to_numpy(self._phase - spatial)))
        if self.reanchor_method == "fast2d":
            offset = 2 * np.pi * round(offset / (2 * np.pi))
        aligned = spatial + offset
        self.mismatch_fraction = float(
            backend.to_numpy(xp.mean(xp.abs(self._phase - aligned) > np.pi))
        )
        too_far = (
            self.max_mismatch_fraction is not None
            and self.mismatch_fraction > self.max_mismatch_fraction
        )
        if due or too_far:
            if self.guard == "regions":
                take = _small_regions(
                    backend.to_numpy(xp.abs(self._phase - aligned) > np.pi),
                    self.max_region_fraction,
                )
                self.replaced_fraction = float(take.mean())
                self._phase = xp.where(xp.asarray(take), aligned, self._phase)
            else:
                self.replaced_fraction = self.mismatch_fraction
                self._phase = aligned
            self.reanchored.append(self.n_updates)

    @property
    def phase(self):
        return self._phase


def _small_regions(disagree: np.ndarray, max_fraction: float) -> np.ndarray:
    """Pixels of the 8-connected ``disagree`` regions of at most ``max_fraction``."""
    if not disagree.any():
        return disagree
    from scipy import ndimage  # host only, once per re-anchor (not per frame)

    labels, n = ndimage.label(disagree, structure=np.ones((3, 3), dtype=bool))
    sizes = np.bincount(labels.ravel(), minlength=n + 1)
    small = sizes <= max_fraction * disagree.size
    small[0] = False  # background label
    return small[labels]


def _wrap(values):
    """Wrap to (-pi, pi]."""
    xp = backend.get_namespace(values)
    return xp.angle(xp.exp(1j * values))


def residue_count(phase_wrapped, valid=None) -> int:
    """Number of phase residues of a wrapped phase (Goldstein et al.).

    A residue is a 2 x 2 pixel loop whose wrapped phase differences do not
    add up to zero; every residue marks a point where spatial unwrapping is
    path-dependent.

    Parameters
    ----------
    phase_wrapped : array_like
        Wrapped phase (rad), 2D.
    valid : array_like of bool, optional
        Pixels to use; a loop counts only if all four corners are valid.

    Returns
    -------
    int
    """
    psi = backend.to_numpy(phase_wrapped).astype(float)
    d_right = _wrap(psi[:-1, 1:] - psi[:-1, :-1])
    d_down = _wrap(psi[1:, 1:] - psi[:-1, 1:])
    d_left = _wrap(psi[1:, :-1] - psi[1:, 1:])
    d_up = _wrap(psi[:-1, :-1] - psi[1:, :-1])
    charge = np.rint((d_right + d_down + d_left + d_up) / (2 * np.pi))
    if valid is not None:
        v = np.asarray(backend.to_numpy(valid), dtype=bool)
        charge = np.where(v[:-1, :-1] & v[:-1, 1:] & v[1:, :-1] & v[1:, 1:], charge, 0)
    return int(np.count_nonzero(charge))


@dataclass
class TileUnwrap:
    """Unwrapped phase of one tile with its quality data (K11, for MI-40).

    Parameters
    ----------
    phase_rad : array
        Unwrapped phase (same backend as the input); NaN outside ``valid``.
    method : str
        ``"none"``, ``"fast2d"`` or ``"least_squares"``.
    congruent : bool
        Least squares: the result was made congruent with the wrapped phase.
    n_residues : int
        Phase residues of the wrapped input (inside ``valid``).
    consistent : bool
        The result differs from the wrapped phase only by multiples of 2 pi
        plus one constant offset (within :data:`CONSISTENCY_TOL_RAD`) on every
        valid pixel.
    max_congruence_error_rad : float
        Largest deviation from a multiple of 2 pi (after the offset).
    n_valid : int
        Number of valid pixels.
    """

    phase_rad: object
    method: str
    congruent: bool
    n_residues: int
    consistent: bool
    max_congruence_error_rad: float
    n_valid: int

    def quality(self) -> dict:
        """Quality data as plain JSON values (without the phase)."""
        return {
            "unwrap_method": self.method,
            "unwrap_congruent": self.congruent,
            "unwrap_residues": self.n_residues,
            "unwrap_consistent": self.consistent,
            "unwrap_max_congruence_error_rad": self.max_congruence_error_rad,
            "unwrap_n_valid": self.n_valid,
        }


def unwrap_tile(phase_wrapped, method="fast2d", *, congruent=False, valid=None):
    """Unwrap the wrapped phase of one tile and report quality data (K11).

    Parameters
    ----------
    phase_wrapped : array_like
        Wrapped phase (rad), 2D, NumPy or CuPy.
    method : {"fast2d", "least_squares", "none"}
        ``fast2d`` runs on the CPU (GPU data is copied); ``least_squares``
        on the device of the input.
    congruent : bool, optional
        Least squares only: add W(psi - phi) so that the result differs from
        the wrapped phase only by multiples of 2 pi.
    valid : array_like of bool, optional
        Valid pixels. ``fast2d`` unwraps only these (masked array); least
        squares uses all pixels. Invalid pixels are NaN in the result.

    Returns
    -------
    TileUnwrap

    Raises
    ------
    ValueError
        For an unknown method, ``congruent`` with another method than least
        squares, or a ``valid`` mask of another shape.
    """
    method = method.lower()
    if method not in METHODS:
        raise ValueError(f"Unknown unwrapping method '{method}'. Possible: {METHODS}.")
    if congruent and method != "least_squares":
        raise ValueError("congruent applies to method 'least_squares' only.")
    xp = backend.get_namespace(phase_wrapped)
    mask = None
    if valid is not None:
        mask = np.asarray(backend.to_numpy(valid), dtype=bool)
        if mask.shape != tuple(phase_wrapped.shape):
            raise ValueError(
                f"valid has shape {mask.shape}, phase {phase_wrapped.shape}."
            )
    if method == "fast2d" and mask is not None:
        from skimage.restoration import unwrap_phase

        masked = np.ma.masked_array(backend.to_numpy(phase_wrapped), mask=~mask)
        result = np.ma.filled(unwrap_phase(masked).astype(float), np.nan)
        phase = backend.asarray(result, dtype=phase_wrapped.dtype, like=phase_wrapped)
    elif method == "least_squares":
        phase = phase_unwrapping_ls_dct(phase_wrapped, congruent=congruent)
    else:
        phase = unwrap(phase_wrapped, method)
    if mask is not None:
        phase = xp.where(xp.asarray(mask), phase, xp.nan)
    host = backend.to_numpy(phase)
    wrapped = backend.to_numpy(phase_wrapped)
    used = np.isfinite(host) if mask is None else mask & np.isfinite(host)
    difference = host[used] - wrapped[used]
    # a constant offset is allowed (least squares fixes no offset)
    offset = (
        float(np.angle(np.mean(np.exp(1j * difference)))) if difference.size else 0.0
    )
    error = np.abs(_wrap(difference - offset))
    max_error = float(error.max()) if error.size else 0.0
    return TileUnwrap(
        phase_rad=phase,
        method=method,
        congruent=bool(congruent),
        n_residues=residue_count(phase_wrapped, mask),
        consistent=max_error <= CONSISTENCY_TOL_RAD,
        max_congruence_error_rad=max_error,
        n_valid=int(used.sum()),
    )
