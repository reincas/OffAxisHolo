"""
Fresnel propagation (paraxial), for comparison with the angular spectrum method (P8).

The Fresnel transfer function is the paraxial approximation of the exact free-space
transfer function used by :func:`numericalPropagation.angularSpectrum`:

    exact:    H(fx, fy; z) = exp( i 2 pi z sqrt( (n / lambda0)^2 - fx^2 - fy^2 ) )
    Fresnel:  H(fx, fy; z) = exp( i 2 pi z n / lambda0 )
                             * exp( -i pi lambda0 z / n * (fx^2 + fy^2) )

(second-order expansion of the square root in the spatial frequency). It is exact
for spatial frequencies much smaller than n / lambda0 and loses accuracy for steep
angles and large z, where the neglected fourth-order term
pi lambda^3 z (fx^2 + fy^2)^2 / 4 approaches pi. The transfer-function form keeps the
sampling of the input field (same grid as the angular spectrum method), so the two
can be compared pixel by pixel; ``tests/test_fresnel.py`` does that on a tilted plane
wave (exact solution known) and a Gaussian beam.

The angular spectrum method stays the method of the package (offline and realtime);
this module is a reference for studies and for teaching. Backend-agnostic (NumPy /
CuPy through the active backend or the namespace of the field).

References
----------
J. W. Goodman, "Introduction to Fourier Optics", 3rd ed. (2005), Sec. 4.2 (Fresnel
approximation) and Sec. 5 (transfer function of Fresnel diffraction).
D. G. Voelz, "Computational Fourier Optics", SPIE (2011), Ch. 5 (sampling of the
Fresnel transfer function: valid for dx >= lambda z / L).
"""

from __future__ import annotations

import math

from .. import backend

__all__ = ["fresnel_transfer_function", "fresnel_propagate", "fresnel_tf_valid"]


def fresnel_transfer_function(
    shape, dx, dy, wavelength, z, *, n_medium=1.0, xp=None, dtype=None
):
    """Fresnel transfer function in the standard (unshifted) FFT layout.

    Parameters
    ----------
    shape : (rows, columns)
    dx, dy : float
        Sampling interval along columns (x) and rows (y) in metres.
    wavelength : float
        Vacuum wavelength in metres.
    z : float
        Propagation distance in metres.
    n_medium : float, optional
        Refractive index of the medium (wavelength lambda0 / n).
    xp : module, optional
    dtype : dtype, optional
        Real dtype of the frequency grid.

    Returns
    -------
    array
        Complex transfer function.
    """
    xp = xp if xp is not None else backend.get_namespace()
    rdtype = dtype if dtype is not None else backend.real_dtype(xp)
    rows, columns = shape
    fx = xp.fft.fftfreq(columns, d=dx, dtype=rdtype)
    fy = xp.fft.fftfreq(rows, d=dy, dtype=rdtype)
    FX, FY = xp.meshgrid(fx, fy, indexing="xy")
    wavelength_medium = wavelength / n_medium
    piston = 2 * math.pi * z / wavelength_medium
    return xp.exp(1j * (piston - math.pi * wavelength_medium * z * (FX**2 + FY**2)))


def fresnel_propagate(field, z, wavelength, dx, dy, *, n_medium=1.0):
    """Propagate a complex field by ``z`` with the Fresnel transfer function.

    Parameters
    ----------
    field : array (rows, columns)
    z : float
        Distance in metres (negative: backwards).
    wavelength, dx, dy, n_medium : float
        As in :func:`numericalPropagation.angularSpectrum`.

    Returns
    -------
    array
        Complex field in the plane z (namespace of the input).
    """
    xp = backend.get_namespace(field)
    field = xp.asarray(field)
    if field.ndim != 2:
        raise ValueError("2D field required for Fresnel propagation.")
    if z is None or float(z) == 0.0:
        return field
    transfer = fresnel_transfer_function(
        field.shape,
        dx,
        dy,
        wavelength,
        float(z),
        n_medium=n_medium,
        xp=xp,
        dtype=xp.real(field).dtype if xp.iscomplexobj(field) else None,
    )
    spectrum = xp.fft.fftn(field, axes=(-2, -1))
    return xp.fft.ifftn(spectrum * transfer, axes=(-2, -1))


def fresnel_tf_valid(shape, dx, dy, wavelength, z, *, n_medium=1.0) -> bool:
    """True when the sampled Fresnel transfer function is not aliased.

    Criterion (Voelz 2011): the transfer-function form is well sampled for
    ``dx >= lambda z / L`` along both axes (L = side length of the grid).
    """
    wavelength_medium = wavelength / n_medium
    rows, columns = shape
    return dx >= wavelength_medium * abs(z) / (
        columns * dx
    ) and dy >= wavelength_medium * abs(z) / (rows * dy)
