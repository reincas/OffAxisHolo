"""
Containers for a printed structure (holograms of the DHM) and an experiment.

``StructureContainer.dhm_params`` returns the DHM parameters stored in the
container with the key names of the library (``name``, ``dcRadius``,
``pixelPitch``, ``wavelength``, ``propagationDistance``, ...), so that
``ReconstructionPipeline`` can use them instead of a preset (P2).

Creating a container needs the author name and e-mail address in
``meta.json`` (scidatacontainer); pass ``author=`` / ``email=``, put them into
the ``meta.json`` item, or set them in the scidatacontainer configuration
(environment variables ``DC_AUTHOR`` / ``DC_EMAIL`` or its config file).
"""

import warnings

from scidatacontainer import Container
from scidatacontainer.config import load_config


def _author_meta(kwargs: dict, meta: dict, container_type: str) -> None:
    """
    Put ``author`` / ``email`` of the constructor into ``meta`` and check that
    an author is known (P2: a missing author made every creation fail with the
    unspecific scidatacontainer error "Author name is missing!").
    """
    for key in ("author", "email"):
        value = kwargs.pop(key, None)
        if value and not meta.get(key):
            meta[key] = value
    if not meta.get("author"):
        config = kwargs.get("config") or load_config()
        if not config.get("author"):
            raise RuntimeError(
                f"{container_type}: author name missing. Pass author= and email=, "
                "add them to the 'meta.json' item or set DC_AUTHOR / DC_EMAIL "
                "(scidatacontainer configuration)."
            )


def _first(mapping, *keys):
    """Value of the first key present in ``mapping`` (camelCase or snake_case)."""
    if not isinstance(mapping, dict):
        return None
    for key in keys:
        if mapping.get(key) is not None:
            return mapping[key]
    return None


class StructureContainer(Container):
    containerType = "StructureContainer"
    containerVersion = 1.1

    def __pre_init__(self):
        """Build items dictionary if in creation mode."""

        # Not in creation mode
        if (self.kwargs["file"] is not None) or (self.kwargs["uuid"] is not None):
            return

        # Initialize items dictionary
        if self.kwargs["items"] is None:
            items = {}
        else:
            items = dict(self.kwargs["items"])

        # Container type
        content = items.get("content.json", {})
        content["containerType"] = {
            "name": self.containerType,
            "version": self.containerVersion,
        }

        # Basic meta data
        meta = items.get("meta.json", {})
        meta["title"] = "Structure Information"
        meta["general description"] = (
            "Collected Information of a 2PP printed structure. Used for easy handling \
         of all information of the structure. DHM as well as Camera images are saved."
        )

        _author_meta(self.kwargs, meta, self.containerType)

        # Update items dictionary
        items["content.json"] = content
        items["meta.json"] = meta

        # Camera image
        # img = self.kwargs.pop("img")
        # if not isinstance(img, np.ndarray) or len(img.shape) != 2:
        #     raise RuntimeError("Hologram image expected!")
        # items["meas/image.png"] = img

        # Camera parameters
        # params = self.kwargs.pop("params")
        # if not isinstance(params, dict):
        #     raise RuntimeError("Parameter dictionary expected!")
        # items["data/camera.json"] = params
        #
        # # Objective parameters
        # objective = self.kwargs.pop("objective")
        # if not isinstance(objective, dict):
        #     raise RuntimeError("Objective dictionary expected!")
        # items["data/objective.json"] = objective

        # Optional location coordinates
        loc = self.kwargs.pop("loc", None)
        if loc:
            if not isinstance(loc, dict):
                raise RuntimeError("Location dictionary expected!")
            items["data/location.json"] = loc

        # Replace container items dictionary
        self.kwargs["items"] = items

    def __post_init__(self):
        """Initialize this container."""

        # Type check of the container
        if (self.content["containerType"]["name"] != self.containerType) or (
            self.content["containerType"]["version"] != self.containerVersion
        ):
            raise RuntimeError(f"Containertype must be '{self.containerType}'!")

    @property
    def objective(self):
        """Shortcut to the parameter data dictionary."""
        return self["data/objective.json"]

    @property
    def dhm_params(self):
        """
        DHM parameters stored in the container, with the key names of the
        library (``Hologram`` / ``HologramProcessor``).

        Keys: ``name`` (objective), ``dcRadius``, ``magnification``,
        ``numericalAperture``, ``wavelength`` (m), ``pixelPitch`` ([x, y] in m),
        ``propagationDistance`` (m) and ``pixelPitchSource``. The pixel pitch in the object plane is the sensor
        pixel size divided by the magnification (same rule as
        ``offaxisholo.io.read_zdc``; the Koala objective pixel size is wrong for
        63x, finding B17 of nanofactorysystem); without a sensor pixel size the
        Koala value is used with a warning. Values that are not stored are
        left out, so that a preset can fill them.

        Both the old camelCase keys of ``data/objective.json`` (``key``,
        ``dcRadius``, ``numericalAperture``) and the snake_case keys of the
        nanofactorysystem objective configuration (``dc_radius``,
        ``numerical_aperture``) are read.
        """
        objective = self["data/objective.json"] if "data/objective.json" in self else {}
        hologram = self["data/hologram.json"] if "data/hologram.json" in self else {}
        device = hologram.get("device", {}) if isinstance(hologram, dict) else {}
        holo_objective = hologram.get("objective", {}) if isinstance(hologram, dict) else {}
        camera = hologram.get("camera", {}) or device.get("camera", {})

        params = {
            "name": _first(objective, "key", "name") or _first(holo_objective, "name"),
            "dcRadius": _first(objective, "dcRadius", "dc_radius", "DC radius"),
            "magnification": _first(objective, "magnification")
            or _first(holo_objective, "magnification"),
            "numericalAperture": _first(
                objective, "numericalAperture", "numerical_aperture"
            )
            or _first(holo_objective, "numericalAperture"),
        }
        wavelength_um = _first(device.get("laser", {}), "wavelengthUm") or _first(
            hologram.get("laser", {}) if isinstance(hologram, dict) else {},
            "wavelengthUm",
        )
        if wavelength_um is not None:
            params["wavelength"] = float(wavelength_um) * 1e-6  # µm -> m

        sensor_um = _first(camera, "pixelSizeUm")
        magnification = params["magnification"]
        if sensor_um and magnification:
            pitch = float(sensor_um) / float(magnification) * 1e-6
            params["pixelPitch"] = [pitch, pitch]
            params["pixelPitchSource"] = "sensor pixel / magnification"
        elif _first(holo_objective, "xPixelSizeUm") is not None:
            x_um = float(holo_objective["xPixelSizeUm"])
            y_um = float(_first(holo_objective, "yPixelSizeUm") or x_um)
            params["pixelPitch"] = [x_um * 1e-6, y_um * 1e-6]
            params["pixelPitchSource"] = "Koala objective pixel size"
            warnings.warn(
                "StructureContainer: pixel pitch taken from the Koala objective "
                "pixel size (no sensor pixel size stored); it is wrong for 63x "
                "(finding B17)",
                stacklevel=2,
            )

        dhm = device.get("dhm", {})
        distance = _first(dhm, "propagationDistance")
        if distance is not None:
            params["propagationDistance"] = float(distance)
        return {key: value for key, value in params.items() if value is not None}

    @property
    def material_params(self):
        """
        Material parameters (refractive index of the structure) or None.
        The refractive index is a material property and therefore not part of
        the DHM parameters.
        """
        if "info/substrate.json" not in self:  # ToDo create the substrate json file
            return None
        substrate = self["info/substrate.json"]
        if "refractive index material" not in substrate:
            return None
        return {"refractiveIndex": substrate["refractive index material"]}

    @property
    def background_hologram(self):
        """Shortcut to the background hologram."""
        return self["meas/dhm/background.png"]

    @property
    def complete_hologram(self):
        """Shortcut to the last taken hologram."""
        return self["meas/dhm/finished.png"]

    @property
    def number_of_layer(self):
        return self["info/properties.json"]["number of layer"]

    @property
    def camera_params(self):
        """Shortcut to the amera-parameter data dictionary."""

        return self["data/camera.json"]

    @property
    def location(self):
        """Return xyz position of the image or None."""

        if "data/location.json" not in self:
            return None
        return self["data/location.json"]


class ExperimentContainer(Container):
    containerType = "ExperimentContainer"
    containerVersion = 1.0

    def __pre_init__(self):
        """Build items dictionary if in creation mode."""

        # Not in creation mode
        if (self.kwargs["file"] is not None) or (self.kwargs["uuid"] is not None):
            return

        # Initialize items dictionary
        if self.kwargs["items"] is None:
            items = {}
        else:
            items = dict(self.kwargs["items"])

        # Container type
        content = items.get("content.json", {})
        content["containerType"] = {
            "name": self.containerType,
            "version": self.containerVersion,
        }

        # Basic meta data
        meta = items.get("meta.json", {})
        meta["title"] = "Experiment Information"
        meta["general description"] = "Complete Experiment of a Femtika print."

        _author_meta(self.kwargs, meta, self.containerType)

        # Update items dictionary
        items["content.json"] = content
        items["meta.json"] = meta

        # Replace container items dictionary
        self.kwargs["items"] = items

    def __post_init__(self):
        """Initialize this container."""

        # Type check of the container
        if (self.content["containerType"]["name"] != self.containerType) or (
            self.content["containerType"]["version"] != self.containerVersion
        ):
            raise RuntimeError(f"Containertype must be '{self.containerType}'!")

    @property
    def objective(self):
        """Shortcut to the parameter data dictionary."""
        return self["data/objective.json"]

    @property
    def dhm_params(self):
        """Shortcut to the parameter data dictionary."""
        return self["data/hologram.json"]

    @property
    def camera_params(self):
        """Shortcut to the parameter data dictionary."""
        return self["data/camera.json"]

    @property
    def location(self):
        """Return xyz position of the image or None."""
        if "data/location.json" not in self:
            return None
        return self["data/location.json"]
