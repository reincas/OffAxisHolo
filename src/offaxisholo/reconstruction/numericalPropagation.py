import cmath
import math
import warnings

from .. import backend

#: Fraction of the field power outside the correctly sampled band (evanescent part
#: plus band limitation) above which a propagation warns (P19).
POWER_WARNING_FRACTION = 0.01


class PropagationPowerWarning(RuntimeWarning):
    """More field power than the limit lies outside the propagated band (P19)."""


def angularSpectrum(
    field,
    z,
    wavelength,
    dx,
    dy,
    *,
    n_medium=1.0,
    band_limit=True,
    padding=False,
    power_warning=POWER_WARNING_FRACTION,
):
    """
    Numerical propagation of a complex field with the angular spectrum method (ASM).

    Theory
    ------
    The field E(x, y; 0) is decomposed into plane waves by a 2D Fourier transform
    (its angular spectrum A(fx, fy; 0)). Each plane wave propagates along z with the
    longitudinal wave number

        kz(fx, fy) = 2 * pi * sqrt( (n / lambda0)^2 - fx^2 - fy^2 ),

    so that the angular spectrum in the plane z is obtained by multiplication with
    the transfer function of free space

        H(fx, fy; z) = exp(i * kz * z)          for fx^2 + fy^2 <  (n / lambda0)^2
        H(fx, fy; z) = 0                        otherwise (evanescent waves).

    The propagated field is

        E(x, y; z) = IFFT2{ FFT2{E(x, y; 0)} * H(fx, fy; z) }.

    The method is exact within scalar diffraction theory (no paraxial / Fresnel
    approximation). Positive z propagates forward, negative z backward.
    Evanescent components decay exponentially and do not carry information to the
    far field; they are set to zero, which is the standard choice and avoids
    exponential amplification for negative z.

    Band limitation
    ---------------
    For larger distances the sampled transfer function H oscillates faster than the
    frequency sampling interval allows (aliasing of H), which produces artefacts.
    Matsushima and Shimobaba showed that the spectrum has to be limited to

        |fx| < 1 / ( lambda * sqrt( (2 * delta_fx * z)^2 + 1 ) ),
        delta_fx = 1 / (Nx * dx)   (frequency sampling interval),

    and analogously for fy, with lambda = lambda0 / n. For the very short
    propagation distances used in DHM (sub-micrometre to a few micrometre) this
    limit is practically identical to the evanescent cut-off, so band limitation
    is harmless and enabled by default.

    Periodic boundaries and padding
    -------------------------------
    The discrete Fourier transform treats the field as one period of an
    infinitely repeated pattern. Multiplying the spectrum with H is therefore a
    circular (periodic) convolution: light that leaves the window on one side
    re-enters on the opposite side (wrap-around), instead of leaving the field
    of view as it would physically. In addition, if the field values at opposite
    borders do not match (tilt, curvature), the periodic continuation contains a
    jump which diffracts like a sharp edge.

    Padding with zeros removes the wrap-around, but in DHM the field does not
    vanish at the borders (the illumination fills the whole field of view).
    Zero padding then creates an artificial hard aperture at the border whose
    diffraction is just as wrong. Therefore, padding=True works as follows:

        1. c = mean of the field along the window border (background wave),
        2. E = c + (E - c); the constant part c is a plane wave at normal
           incidence and propagates exactly as c * exp(2j*pi*n*z/lambda0),
        3. only (E - c), which is close to zero at the borders, is zero padded
           to twice the size, propagated and cropped.

    Because propagation is linear, this decomposition is exact. It works best
    for aberration compensated fields (flat background).

    Independent of the method: light from outside the recorded field of view,
    which would enter the window during propagation, was never recorded. A
    border band of width ~ |z| * tan(asin(NA / n)) can therefore never be
    reconstructed correctly and should be excluded from evaluation.

    Parameters
    ----------
    field : array
        Complex input field in the plane z = 0. It is moved to the active backend
        (see offaxisholo.backend) and converted to its complex precision.
    z : float
        Propagation distance in metres (negative for backward propagation).
    wavelength : float
        Vacuum wavelength lambda0 in metres.
    dx, dy : float
        Sampling interval (pixel pitch in the object plane) in metres along x
        (columns) and y (rows).
    n_medium : float
        Refractive index of the medium in which the field propagates
        (default 1.0, air). The wavelength in the medium is lambda0 / n.
    band_limit : bool
        Apply the band limitation of Matsushima and Shimobaba (default True).
    padding : bool
        Subtract the border mean (propagated analytically as plane wave) and
        zero pad the remaining field to double size (default False). See above.
    power_warning : float or None
        Warn (``PropagationPowerWarning``) when more than this fraction of the
        field power lies where the transfer function is zero (evanescent waves or
        outside the band limitation): such a field is not correctly sampled for
        this distance (P19, default 1 %). None switches the check off. The
        result is the same either way.

    Returns
    -------
    array
        Complex field in the plane z (active backend).

    References
    ----------
    J. W. Goodman, "Introduction to Fourier Optics", 3rd ed., Roberts & Company
    (2005), Sec. 3.10 "The angular spectrum of plane waves" (transfer function
    of free space, evanescent waves).

    K. Matsushima and T. Shimobaba, "Band-limited angular spectrum method for
    numerical simulation of free-space propagation in far and near fields,"
    Opt. Express 17, 19662-19673 (2009). https://doi.org/10.1364/OE.17.019662

    U. Schnars and W. Jueptner, "Digital Holography", Springer (2005),
    Sec. 3.2 (numerical reconstruction by the convolution approach / ASM).
    """
    xp = backend.get_namespace()
    rdtype = backend.real_dtype(xp)
    field = backend.asarray(field, dtype=backend.complex_dtype(xp))
    if field.ndim != 2:
        raise ValueError("2D field required for angular spectrum propagation.")
    if z is None or float(z) == 0.0:
        return field
    z = float(z)

    M, N = field.shape  # rows (y), columns (x)

    # Optional padding against circular wrap-around (see docstring)
    if padding:
        background = border_mean(field)
        field = pad_centered(field - background)

    transfer = transfer_function(
        field.shape,
        dx,
        dy,
        wavelength,
        z,
        n_medium=n_medium,
        band_limit=band_limit,
        xp=xp,
        dtype=rdtype,
    )
    xp_field = backend.get_namespace(field)
    spectrum = xp_field.fft.fftn(field, axes=(-2, -1))
    if power_warning is not None:
        lost = float(power_outside_band(spectrum, transfer))
        if lost > power_warning:
            warnings.warn(
                f"{100 * lost:.2f} % of the field power lies outside the propagated "
                f"band at z = {z:.3g} m (limit {100 * power_warning:.2f} %): the "
                "field is not correctly sampled for this distance.",
                PropagationPowerWarning,
                stacklevel=2,
            )
    propagated = xp_field.fft.ifftn(spectrum * transfer, axes=(-2, -1))

    if padding:
        propagated = crop_centered(propagated, (M, N))
        # exact propagation of the plane background wave (normal incidence)
        propagated = propagated + background * plane_wave_factor(
            z, wavelength, n_medium
        )

    return propagated


# --------------------------------------------------------------------------
# Building blocks of angularSpectrum. They are shared with the realtime kernel
# (offaxisholo.realtime), which caches the transfer function, so that offline
# and realtime reconstruction use exactly the same formulas.
# --------------------------------------------------------------------------
def transfer_function(
    shape,
    dx,
    dy,
    wavelength,
    z,
    *,
    n_medium=1.0,
    band_limit=True,
    xp=None,
    dtype=None,
):
    """
    Transfer function H(fx, fy; z) of free space in the standard (unshifted) FFT
    layout, including the evanescent cut-off and the optional band limitation of
    Matsushima and Shimobaba (see angularSpectrum for theory and references).

    Parameters
    ----------
    shape : (rows, columns) of the (padded) field.
    dx, dy : sampling interval along columns (x) and rows (y) in metres.
    wavelength : vacuum wavelength in metres.
    z : propagation distance in metres.
    n_medium : refractive index of the propagation medium.
    band_limit : apply the band limitation.
    xp : array namespace (default: active backend).
    dtype : real dtype of the frequency grid (default: active precision). The
        result has the corresponding complex dtype.
    """
    xp = xp if xp is not None else backend.get_namespace()
    rdtype = dtype if dtype is not None else backend.real_dtype(xp)
    z = float(z)
    Mp, Np = shape

    # Spatial frequencies in the standard (unshifted) FFT layout.
    # fftfreq is correct for even and odd array sizes.
    fx = xp.fft.fftfreq(Np, d=dx, dtype=rdtype)
    fy = xp.fft.fftfreq(Mp, d=dy, dtype=rdtype)
    FX, FY = xp.meshgrid(fx, fy, indexing="xy")

    wavelength_medium = wavelength / n_medium
    argument = (1.0 / wavelength_medium) ** 2 - FX**2 - FY**2
    propagating = argument > 0.0

    kz = 2 * math.pi * xp.sqrt(xp.where(propagating, argument, 0.0))
    transfer = xp.where(propagating, xp.exp(1j * kz * z), 0.0)

    if band_limit:
        dfx = 1.0 / (Np * dx)
        dfy = 1.0 / (Mp * dy)
        fx_limit = 1.0 / (wavelength_medium * math.sqrt((2 * dfx * z) ** 2 + 1))
        fy_limit = 1.0 / (wavelength_medium * math.sqrt((2 * dfy * z) ** 2 + 1))
        band = (xp.abs(FX) < fx_limit) & (xp.abs(FY) < fy_limit)
        transfer = xp.where(band, transfer, 0.0)
    return transfer


def power_outside_band(spectrum, transfer):
    """Fraction of the power of ``spectrum`` where ``transfer`` is zero (P19).

    Parameters
    ----------
    spectrum : array
        FFT of the field (same layout and shape as ``transfer``).
    transfer : array
        Transfer function of :func:`transfer_function`.

    Returns
    -------
    0-d array
        Power fraction in [0, 1] (0 for a zero field); a device scalar for CuPy.
    """
    xp = backend.get_namespace(spectrum)
    power = xp.abs(spectrum) ** 2
    total = xp.sum(power)
    lost = xp.sum(xp.where(transfer == 0, power, 0.0))
    return xp.where(total > 0, lost / xp.where(total > 0, total, 1.0), 0.0)


def apply_transfer_function(field, transfer):
    """IFFT2{ FFT2{field} * H } (field and H in the same layout and shape)."""
    xp = backend.get_namespace(field)
    spectrum = xp.fft.fftn(field, axes=(-2, -1))
    return xp.fft.ifftn(spectrum * transfer, axes=(-2, -1))


def border_mean(field):
    """Mean of the field along the window border (plane background wave c)."""
    xp = backend.get_namespace(field)
    border = xp.concat((field[0, :], field[-1, :], field[1:-1, 0], field[1:-1, -1]))
    return xp.mean(border)


def pad_centered(field):
    """Zero pad a (M, N) field centred to (2M, 2N)."""
    M, N = field.shape
    pad_y, pad_x = M // 2, N // 2
    return backend.pad(field, ((pad_y, M - pad_y), (pad_x, N - pad_x)))


def crop_centered(field, shape):
    """Inverse of pad_centered: crop the centred (M, N) window."""
    M, N = shape
    pad_y, pad_x = M // 2, N // 2
    return field[pad_y : pad_y + M, pad_x : pad_x + N]


def plane_wave_factor(z, wavelength, n_medium=1.0):
    """Propagation factor exp(2j*pi*n*z/lambda0) of a plane wave at normal
    incidence (used for the background wave of the padding method)."""
    return cmath.exp(2j * math.pi * float(z) / (wavelength / n_medium))
