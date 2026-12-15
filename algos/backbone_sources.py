"""Locate an optional upstream backbone checkout under models/ without modifying source."""
import os
import sys
from importlib import import_module
from pathlib import Path

from algos.model_path import REPO_ROOT


# Git checkout directory, Python import root, and model class.
SOURCES = {
    "vggt_omega": ("vggt-omega", "vggt_omega.models", "VGGTOmega"),
    "vggt": ("vggt", "vggt.models.vggt", "VGGT"),
    "pi3": ("Pi3", "pi3.models.pi3", "Pi3"),
    "pi3x": ("Pi3", "pi3.models.pi3x", "Pi3X"),
    "mapanything": ("map-anything", "mapanything.models", "MapAnything"),
    "da3": ("Depth-Anything-3", "depth_anything_3.api", "DepthAnything3"),
}


def source_root():
    override = os.environ.get("AERO3R_BACKBONE_ROOT")
    if override:
        return Path(override).expanduser()
    return Path(REPO_ROOT) / "models"


def _candidate_roots(repo: str) -> list[Path]:
    primary = source_root() / repo
    roots = [primary]
    legacy = Path(REPO_ROOT) / "external" / repo
    if legacy != primary:
        roots.append(legacy)
    return roots


def backbone_class(name):
    """Prefer a local checkout under models/ (or external/), then the active environment."""
    repo, module, symbol = SOURCES[name]
    package = module.split(".")[0]
    repo_root = str(Path(REPO_ROOT).resolve())
    for candidate in _candidate_roots(repo):
        root = candidate / "src" if name == "da3" else candidate
        if (root / package).is_dir() and str(root) not in sys.path:
            # Keep REPO_ROOT ahead of external checkouts so upstream eval/ or utils/
            # directories never shadow Aero3R's own top-level packages, while still
            # preferring local models/ checkouts over site-packages.
            if repo_root not in sys.path:
                sys.path.insert(0, repo_root)
            insert_at = sys.path.index(repo_root) + 1
            sys.path.insert(insert_at, str(root))
            break
    try:
        implementation = import_module(module)
    except ModuleNotFoundError as exc:
        if exc.name != package and not module.startswith(f"{exc.name}."):
            raise
        raise ImportError(
            f"{name} requires {module}. Run `bash scripts/setup_backbone.sh {name}` "
            f"(clones into models/{repo}) or install the package in this environment."
        ) from exc
    return getattr(implementation, symbol)
