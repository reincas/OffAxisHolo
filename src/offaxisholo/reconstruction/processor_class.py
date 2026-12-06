"""
Coordinates the entire reconstruction process, ensuring that all necessary steps
(spatial filtering, aberration compensation, propagation, phase unwrapping and
height calculation) are executed in the physically correct order.
"""

import copy
import warnings
from typing import Literal

from .. import backend, preprocessing
from ..utils import get_logger
from . import fieldops
from .base_class import HologramCore
from .hologram_class import Hologram, ReferenceHologram
from .numerical_compensation import compensate_numerically
from .numericalPropagation import angularSpectrum
from .phaseUnwrapping import (  # , phase_unwrapping_kamui_normal
    phase_unwrapping_fast2d,
    phase_unwrapping_ls_dct,
)
from .plotter_class import DHMPlotter

# Refractive index of the surrounding medium for each structure mode.
#   "developed": structure after development, surrounded by air.
#   "print":     structure during printing, surrounded by the non-polymerised
#                liquid resin. The index of the liquid resin must be given in the
#                material dictionary ("refractiveIndexLiquid").
STRUCTURE_MODES = ("developed", "print")
N_AIR = 1.0


class HologramProcessor(HologramCore):
    """
    Reconstruction of an off-axis hologram (optionally with a background hologram
    for aberration compensation).

    Processing order (run):
        0. Optional hologram-domain filters (offaxisholo.preprocessing) on the
           object and background hologram (filtering=True, filter_applied).
        1. Spatial filtering of the first diffraction order -> complex field in the
           hologram plane (Hologram.reconstruct).
        2. Aberration compensation in the hologram plane: with the reference
           conjugated hologram (compensate, compensation_mode="Background") or
           numerically with a Zernike fit of the phase, without background
           hologram (compensation_mode="ZernikePolynomial", P17).
        3. Numerical propagation of the compensated field to the focal plane
           (propagate, angular spectrum method).
        4. Phase unwrapping of the final wrapped phase.
        5. Conversion of the unwrapped phase to a height profile (phase_to_height).

    The compensation is performed before the propagation, as the reference
    hologram describes the aberrations in the hologram plane. Compensating after
    propagating only the object field would mix fields of different planes.
    Reference:
        Tristan Colomb, Jonas Kuehn, Frederic Charriere, Christian Depeursinge,
        Pierre Marquet, and Nicolas Aspert, "Total aberrations compensation in
        digital holographic microscopy with a reference conjugated hologram,"
        Opt. Express 14, 4300-4306 (2006). https://doi.org/10.1364/OE.14.004300
    """

    hologram: Hologram
    background: ReferenceHologram = None
    required_dhm_keys = {"propagationDistance", "name", "pixelPitch", "wavelength"}
    refractive_index_default = 1.5  # default value for refractive index
    unwrapping_methods = ("Fast 2D", "Least Squares")

    # compensated field (hologram plane)
    field_compensated = None  # E_obj * conj(E_ref) / |E_ref|^2
    phase_compensated = None  # wrapped phase of the compensated field
    intensity_compensated_linear = None  # I_obj / I_ref
    intensity_compensated_db = None  # 10 * log10(I_obj / I_ref)

    # numerical compensation (compensation_mode="ZernikePolynomial", P17)
    numerical_compensation = None  # NumericalCompensation of the last run

    # propagated field (focal plane)
    field_propagated = None  # (compensated) field after propagation

    # hologram after the optional preprocessing filters (None: no filter)
    hologram_preprocessed = None

    # finished fields
    field_reconstructed = None  # final reconstructed complex field
    phase_wrapped = None  # wrapped phase of the final field
    intensity_reconstructed = None  # intensity (dB) of the final field
    phase_map = None  # unwrapped phase of the final field
    height_profile = None  # height profile calculated from the unwrapped phase

    def __init__(
        self,
        hologram: Hologram,
        reference: ReferenceHologram = None,
        dhm_parameter: dict = None,
        material_parameter: dict = None,
        logger=None,
        saving_path=None,
    ):
        super().__init__(logger if logger is not None else get_logger())
        self.hologram = hologram
        # copy, so that the caller's dictionary is not modified by update()
        self.params = dict(dhm_parameter) if dhm_parameter is not None else {}
        if material_parameter is not None:
            self.params["MaterialDictionary"] = material_parameter
        self.material = material_parameter if material_parameter is not None else {}
        self.reconstruction_dict = {}

        self.refractiveIndex = self._structure_index()

        if reference is not None:
            self.background = reference
            self.background_available = True
        else:
            self.background_available = False

        self._validate_input()
        self.plotter = DHMPlotter(img_path=saving_path)

    @property
    def available_filters(self) -> tuple:
        """Names of the hologram filters registered in offaxisholo.preprocessing."""
        return preprocessing.available_filters()

    def set_dhm_dict(self, dhm_parameter: dict) -> None:
        """
        Replace the DHM parameters (copied; the material dictionary is kept).

        Raises
        ------
        AssertionError
            If a required DHM parameter is missing (the old parameters stay).
        """
        params = dict(dhm_parameter)
        missing = self.required_dhm_keys - params.keys()
        assert not missing, f"Missing required parameter(s): {missing}"
        if self.material:
            params["MaterialDictionary"] = self.material
        self.params = params
        self.refractiveIndex = self._structure_index()

    def set_material_dict(self, material_parameter: dict | None) -> None:
        """
        Replace the material parameters; the refractive index of the structure
        follows ("refractiveIndex", default refractive_index_default).
        """
        self.material = dict(material_parameter) if material_parameter else {}
        if self.material:
            self.params["MaterialDictionary"] = self.material
        else:
            self.params.pop("MaterialDictionary", None)
        self.refractiveIndex = self._structure_index()

    def _structure_index(self) -> float:
        """
        Refractive index of the structure: material dictionary, else (old DHM
        presets, P3) "refractiveIndex" of the DHM parameters with a
        DeprecationWarning, else refractive_index_default.
        """
        if "refractiveIndex" in self.material:
            return self.material["refractiveIndex"]
        if "refractiveIndex" in self.params:
            warnings.warn(
                "'refractiveIndex' in the DHM parameters is deprecated: the "
                "refractive index is a material property (material dictionary / "
                "material preset, P3)",
                DeprecationWarning,
                stacklevel=3,
            )
            return self.params["refractiveIndex"]
        return self.refractive_index_default

    def plot_reconstruction(
        self,
        show_plot=False,
        save_single=False,
        cmap="gray",
        title=None,
        mode: Literal["short", "full", "debug"] = "short",
        compensation=True,
        **settings,
    ):
        """
        Plot the reconstruction. 'short' shows hologram, background, final phase
        and intensity; 'full' shows every intermediate step; 'debug' shows every
        step with the filter geometry and the parameters used (P6, settings such
        as ``fontsize``, ``figsize`` or ``cmaps`` are passed on, see
        ``offaxisholo.visualization.plot_reconstruction_debug``; ``cmap`` and
        ``save_single`` do not apply).
        """
        if not self.plotter.img_save_path:
            show_plot = True
        if settings and mode.lower() != "debug":
            raise TypeError(
                f"settings {sorted(settings)} are only used by mode='debug'"
            )

        if mode.lower() == "short":
            self.plotter.plot_reconstruction_short(
                self,
                show_plot=show_plot,
                save_single=save_single,
                cmap=cmap,
                save_title=title,
                compensation=compensation,
            )
        elif mode.lower() == "full":
            self.plotter.plot_full_reconstruction_process(
                self,
                show_plot=show_plot,
                save_single=save_single,
                cmap=cmap,
                save_title=title,
            )
        elif mode.lower() == "debug":
            self.plotter.plot_debug(
                self, show_plot=show_plot, save_title=title, **settings
            )
        else:
            raise ValueError(
                "Plotting mode can only be 'short' reconstruction, "
                "'full' reconstruction or 'debug'."
            )

    @property
    def pixel_pitch(self):
        return self.params["pixelPitch"]

    def _validate_input(self):
        self.logger.debug("Validating input for reconstruction process")
        assert isinstance(self.hologram, Hologram), "Hologram must be of type Hologram."
        assert all(
            key in self.params for key in self.required_dhm_keys
        ), f"Missing required parameter(s): \
                {self.required_dhm_keys - self.params.keys()}"

    def medium_refractive_index(self, mode: str) -> float:
        """
        Return the refractive index of the medium surrounding the structure.

        'developed': structure in air (n = 1.0) unless the material dictionary
                     defines "refractiveIndexMedium".
        'print':     structure embedded in the liquid, non-polymerised resin. The
                     index has to be given as "refractiveIndexLiquid" in the
                     material dictionary.
        """
        mode = mode.lower()
        if mode not in STRUCTURE_MODES:
            raise ValueError(
                f"Unknown structure mode '{mode}'. Possible modes: {STRUCTURE_MODES}."
            )
        if mode == "developed":
            return self.material.get("refractiveIndexMedium", N_AIR)
        if "refractiveIndexLiquid" not in self.material:
            raise ValueError(
                "Mode 'print' requires the refractive index of the liquid resin "
                "('refractiveIndexLiquid') in the material dictionary."
            )
        return self.material["refractiveIndexLiquid"]

    def run(
        self,
        hologram: Hologram = None,
        background_hologram: ReferenceHologram = None,
        *,
        prop_dist=None,
        propagate=True,
        compensate=True,
        compensation_mode: Literal["Background", "ZernikePolynomial"] = "Background",
        filtering=False,
        filter_applied: list = None,
        compensation_options: dict = None,
        refractive_index=None,
        n_medium=None,
        mode: Literal["developed", "print"] = "developed",
        phase_unwrapping_method="Fast 2D",
        propagation_method="angularSpectrum",
        propagation_padding=False,
    ) -> None:
        """
        Full reconstruction (see class documentation for the processing order).

        Parameters
        ----------
        filtering : bool
            Apply hologram-domain filters before the spatial filtering (step 0).
        filter_applied : list
            Filter names or (name, options) pairs, see
            offaxisholo.preprocessing.apply_filters; the same filters are applied
            to the background hologram, so that the compensation stays consistent.
            The holograms passed in are not modified.
        prop_dist : float
            Propagation distance in metres. Default: DHM parameter
            "propagationDistance". Set propagate=False to skip propagation.
        compensate : bool
            Aberration compensation (see compensation_mode).
        compensation_mode : 'Background' or 'ZernikePolynomial'
            'Background': division by the background field (default);
            'ZernikePolynomial': numerical compensation without background
            hologram (Zernike fit of the unwrapped phase, P17).
        compensation_options : dict
            'ZernikePolynomial' only: keyword arguments of
            numerical_compensation.fit_aberration (mask, n_modes, iterations,
            outlier_sigma).
        refractive_index : float
            Refractive index of the structure. Default: material dictionary.
        n_medium : float
            Refractive index of the surrounding medium. Overrides the value
            derived from 'mode'.
        mode : 'developed' or 'print'
            'developed': structure in air; 'print': structure in liquid resin
            (see medium_refractive_index).
        phase_unwrapping_method : str
            'Fast 2D' (default, Herraez et al., always computed on the CPU) or
            'Least Squares' (DCT based, runs on the GPU, not yet validated).
            See phase_unwrapping.
        propagation_padding : bool
            Padding against wrap-around during propagation (see
            numericalPropagation.angularSpectrum).
        """
        self.logger.info("Starting hologram processing ...")
        self.numerical_compensation = None

        if hologram is None:
            hologram = self.hologram
        if background_hologram is None:
            if self.background_available:
                background_hologram = self.background
            elif compensation_mode == "Background":
                compensate = False

        if refractive_index is None:
            refractive_index = self.refractiveIndex
        if n_medium is None:
            n_medium = self.medium_refractive_index(mode)

        if prop_dist is None and propagate:
            prop_dist = self.params["propagationDistance"]

        self.logger.debug(
            f"Hologram processing with {mode} mode. "
            f"Refractive index structure: {refractive_index}, "
            f"medium: {n_medium}. "
            f"Propagation distance: {prop_dist}. "
            f"Compensation: {compensate}"
        )

        # 0. Optional hologram-domain filters
        used_filters = []
        self.hologram_preprocessed = None
        if filtering:
            if filter_applied is None:
                warnings.warn(
                    "No filter selected! "
                    "Please select filter using the variable 'filter_applied'.",
                    stacklevel=2,
                )
                self.logger.info("No filter applied.")
            elif filter_applied:
                self.logger.info(f"Applying hologram filters {filter_applied}.")
                hologram = self._preprocessed(hologram, filter_applied)
                self.hologram_preprocessed = hologram.data
                if compensate and background_hologram is not None:
                    background_hologram = self._preprocessed(
                        background_hologram, filter_applied
                    )
                used_filters = preprocessing.describe_filters(filter_applied)
        else:
            self.logger.info("No filter applied.")

        # 1. Spatial filtering -> complex field in the hologram plane
        holo_field = hologram.reconstruct(force=True)

        # 2. Aberration compensation in the hologram plane
        if compensate:
            if compensation_mode == "Background":
                self.logger.info("Starting compensation with the background field...")
                background_field = background_hologram.reconstruct()
                field = self.compensate(original=holo_field, reference=background_field)
            elif compensation_mode == "ZernikePolynomial":
                self.logger.info("Starting numerical compensation (Zernike fit)...")
                field, self.numerical_compensation = compensate_numerically(
                    holo_field, **(compensation_options or {})
                )
                self.field_compensated = field
                self.phase_compensated = self.phase(field)
            else:
                raise NotImplementedError(
                    f"Compensation method {compensation_mode} not implemented."
                )
        else:
            field = holo_field

        # 3. Propagation to the focal plane
        if propagate:
            self.logger.info(
                f"Starting propagation of reconstructed field "
                f"with {propagation_method} method."
            )
            self.field_propagated = self.propagate(
                field=field,
                distance=prop_dist,
                propagation_method=propagation_method,
                padding=propagation_padding,
            )
        else:
            self.field_propagated = field

        self.field_reconstructed = self.field_propagated

        # 4. Phase unwrapping
        self.phase_wrapped = self.phase(self.field_reconstructed)
        self.intensity_reconstructed = self.intensity(
            self.field_reconstructed, mode="db"
        )
        self.logger.info(
            f"Starting phase unwrapping with {phase_unwrapping_method} method."
        )
        self.phase_map = self.phase_unwrapping(
            self.phase_wrapped, method=phase_unwrapping_method
        )

        # 5. Height profile
        self.logger.info(
            f"Converting unwrapped phase to height map using refractive index "
            f"{refractive_index} (structure) and {n_medium} (medium)."
        )
        self.height_profile = self.phase_to_height(
            self.phase_map, n_resin=refractive_index, n_medium=n_medium
        )

        self.reconstruction_dict = {
            "Field propagated": propagate,
            "Field compensated": compensate,
            "Compensation method": (
                "None"
                if not compensate
                else "Numerical Zernike fit (no background hologram)"
                if compensation_mode == "ZernikePolynomial"
                else "Reference conjugated hologram (background image)"
            ),
            "propagationDistance": prop_dist,
            "propagationMethod": propagation_method,
            "propagationPadding": propagation_padding,
            "phaseUnwrappingMethod": phase_unwrapping_method,
            "structureMode": mode,
            "refractiveIndex_used": refractive_index,
            "refractiveIndexMedium_used": n_medium,
            "usedFilter": used_filters if used_filters else "None",
            "DHM Dictionary": self.params,
        }

    @staticmethod
    def _preprocessed(hologram, filters):
        """
        Copy of ``hologram`` with filtered data; the position of the first order
        and the mask radius are kept, the reconstruction is recomputed.
        """
        filtered = copy.copy(hologram)
        filtered.data = preprocessing.apply_filters(hologram.data, filters)
        filtered.finished_reconstruction = False
        return filtered

    def propagate(
        self,
        field,
        distance,
        pixel_pitch: list[float] = None,
        propagation_method: Literal["angularSpectrum", "Fresnel"] = "angularSpectrum",
        padding=False,
    ):
        """
        Propagate a complex field by the given distance (metres).

        The pixel pitch has to be the pitch in the object plane (camera pixel size
        divided by the magnification). The refractive index of the propagation
        medium can be set with the DHM parameter "propagationMediumIndex"
        (default 1.0). See numericalPropagation.angularSpectrum for the theory.
        """
        if distance is None:
            distance = self.params["propagationDistance"]
        if float(distance) == 0.0:
            return field
        if pixel_pitch is None:
            dx = self.params["pixelPitch"][0]
            dy = self.params["pixelPitch"][1]
        elif isinstance(pixel_pitch, (float, int)):
            dx = dy = pixel_pitch
        else:
            dx = pixel_pitch[0]
            dy = pixel_pitch[1]

        if propagation_method == "angularSpectrum":
            propagated = angularSpectrum(
                field=field,
                z=distance,
                wavelength=self.params["wavelength"],
                dx=dx,
                dy=dy,
                n_medium=self.params.get("propagationMediumIndex", 1.0),
                padding=padding,
            )
        elif propagation_method == "Fresnel":
            raise NotImplementedError("Fresnel propagation not yet implemented.")
        else:
            raise NotImplementedError(
                f"No propagation method {propagation_method} implemented."
            )

        self.logger.info("Propagation finished ...")
        return propagated

    def compensate(self, original, reference):
        """
        Aberration compensation with a reference (background) hologram.

        The background hologram is recorded with the same optical setup but
        without the specimen. Its reconstructed field E_ref contains all phase
        aberrations (wavefront curvature, tilt, higher order aberrations) and the
        inhomogeneous illumination. Dividing the object field by the reference
        field removes them:

            E_comp = E_obj / E_ref = E_obj * conj(E_ref) / |E_ref|^2

        This yields
            phase:      phi_comp = arg(E_obj * conj(E_ref)) = phi_obj - phi_ref
                        (wrapped to (-pi, pi])
            intensity:  I_comp   = |E_comp|^2 = I_obj / I_ref
            in dB:      I_comp,dB = I_obj,dB - I_ref,dB

        i.e. the compensated intensity is the relative intensity transmission of
        the specimen. A subtraction of linear intensities is not physically
        meaningful and is therefore not used. To avoid division by zero, a small
        regularisation (machine epsilon times the maximum reference intensity) is
        added to |E_ref|^2.

        References:
            Pietro Ferraro, Sergio De Nicola, Andrea Finizio, Giuseppe Coppola,
            Simonetta Grilli, Carlo Magro, and Giovanni Pierattini, "Compensation of
            the inherent wave front curvature in digital holographic coherent
            microscopy for quantitative phase-contrast imaging,"
            Appl. Opt. 42, 1938-1946 (2003). https://doi.org/10.1364/AO.42.001938

            Tristan Colomb, Jonas Kuehn, Frederic Charriere, Christian Depeursinge,
            Pierre Marquet, and Nicolas Aspert, "Total aberrations compensation in
            digital holographic microscopy with a reference conjugated hologram,"
            Opt. Express 14, 4300-4306 (2006). https://doi.org/10.1364/OE.14.004300
        """
        xp = backend.get_namespace(original, reference)
        reference_intensity = xp.abs(reference) ** 2
        eps = xp.finfo(reference_intensity.dtype).eps * xp.max(reference_intensity)
        self.field_compensated = (
            original * xp.conj(reference) / (reference_intensity + eps)
        )
        self.phase_compensated = self.phase(self.field_compensated)
        self.intensity_compensated_linear = self.intensity(
            self.field_compensated, mode="linear"
        )
        self.intensity_compensated_db = self.intensity(
            self.field_compensated, mode="db"
        )
        self.logger.info("Compensation finished ...")
        return self.field_compensated

    def to_cpu(self):
        """
        Convert all result arrays of the processor and of its holograms to NumPy
        arrays (copy from the GPU if the CuPy backend was used). Returns self.
        """
        super().to_cpu()
        self.hologram.to_cpu()
        if self.background is not None:
            self.background.to_cpu()
        return self

    def phase_unwrapping(
        self,
        phase_wrapped,
        method: Literal["Fast 2D", "Least Squares"] = "Fast 2D",
    ):
        """
        2D phase unwrapping.

        'Fast 2D' (default): reliability sorting (Herraez et al.), see
            phaseUnwrapping.phase_unwrapping_fast2d. Computed on the CPU; GPU
            arrays are transferred automatically.
        'Least Squares': unweighted least squares unwrapping with the DCT
            (Ghiglia and Romero), see phaseUnwrapping.phase_unwrapping_ls_dct.
            Runs completely on the active backend. Results differ from
            'Fast 2D' and are not yet validated for DHM data (see ToDos.txt).
        """
        if method == "Fast 2D":
            phase_unwrapped = phase_unwrapping_fast2d(phase_wrapped)
        elif method == "Least Squares":
            phase_unwrapped = phase_unwrapping_ls_dct(phase_wrapped)
        # elif method == "Kamui":
        #     phase_unwrapped = phase_unwrapping_kamui_normal(phase_wrapped)
        else:
            raise ValueError(
                f"Unsupported phase unwrapping method: {method}. "
                f"Possible unwrapping methods: {self.unwrapping_methods}."
            )
        self.logger.info("Phase unwrapping finished ...")
        return phase_unwrapped

    def phase_to_height(self, phase, n_resin=None, n_medium=N_AIR):
        """
        Convert the unwrapped phase (transmission measurement) into a height map.

        Light passing a structure of height h and refractive index n_s, surrounded
        by a medium of refractive index n_m, accumulates the optical path
        difference OPD = (n_s - n_m) * h relative to light passing only the
        medium. The corresponding phase difference is

            delta_phi = 2 * pi / lambda0 * (n_s - n_m) * h

        and therefore

            h = lambda0 * delta_phi / (2 * pi * (n_s - n_m)),

        with the vacuum wavelength lambda0. This holds for a transmission setup
        with (approximately) normal incidence and a homogeneous structure. The
        height is relative: the phase offset (e.g. of the substrate) has to be
        removed by the user, as the unwrapped phase has an arbitrary constant.

        References:
            Thanh Nguyen, George Nehmetallah, Christopher Raub, Scott Mathews, and
            Rola Aylo, "Accurate quantitative phase digital holographic microscopy
            with single- and multiple-wavelength telecentric and nontelecentric
            configurations," Appl. Opt. 55, 5666-5683 (2016).
            http://dx.doi.org/10.1364/AO.55.005666

            Benjamin Rappaz, Pierre Marquet, Etienne Cuche, Yves Emery, Christian
            Depeursinge, and Pierre Magistretti, "Measurement of the integral
            refractive index and dynamic cell morphometry of living cells with
            digital holographic microscopy," Opt. Express 13, 9361-9373 (2005).
            https://doi.org/10.1364/OPEX.13.009361
        """
        if n_resin is None:
            n_resin = self.refractive_index_default
        if n_medium is None:
            n_medium = N_AIR
        return fieldops.phase_to_height(
            phase, self.params["wavelength"], n_resin, n_medium
        )

    def get_dict(self):
        return self.reconstruction_dict if self.reconstruction_dict else self.params
