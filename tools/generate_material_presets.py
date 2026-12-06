"""
Generate the material presets from the nanofactorysystem material registry export (P3, G7).

Usage (in nanofactorysystem: ``MaterialRegistry(...).export_json("material_registry.json")``)::

    python tools/generate_material_presets.py material_registry.json
    python tools/generate_material_presets.py material_registry.json --names SZ2080 --out <folder>

Writes ``<name>.json`` into ``src/offaxisholo/config/Background_preset`` (default) with the refractive
indices at the DHM wavelength and their sources; see ``offaxisholo.config.material_registry``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from offaxisholo.config.material_registry import (
    DHM_WAVELENGTH_NM,
    load_registry_export,
    write_material_presets,
)

DEFAULT_OUT = Path(__file__).resolve().parents[1] / "src" / "offaxisholo" / "config" / "Background_preset"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("export", type=Path, help="registry export (nanofactory.material_registry/1)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="preset folder")
    parser.add_argument("--names", nargs="+", help="materials to write (default: all with an index)")
    parser.add_argument("--wavelength-nm", type=float, default=DHM_WAVELENGTH_NM)
    args = parser.parse_args(argv)
    written = write_material_presets(load_registry_export(args.export), args.out, args.names,
                                     wavelength_nm=args.wavelength_nm)
    for path in written:
        print(f"written: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
