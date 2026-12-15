"""Benchmark scene registry for GauUscene, UrbanScene3D, and UseGeo."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from algos.model_path import REPO_ROOT


SCENES: dict[str, tuple[str, str, str]] = {
    "lfls": ("lfls", "LFLS", "gauuscene"),
    "sziit": ("sziit", "SZIIT", "gauuscene"),
    "cuhk_lower": ("cuhk_lower", "CUHK_LOWER", "gauuscene"),
    "cuhk_upper": ("cuhk_upper", "CUHK_UPPER", "gauuscene"),
    "hav": ("hav", "HAV", "gauuscene"),
    "smbu": ("smbu", "SMBU", "gauuscene"),
    "sztu": ("sztu", "SZTU", "gauuscene"),
    "sciart": ("sciart", "SciArt", "urbanscene3d"),
    "sci-art": ("sciart", "SciArt", "urbanscene3d"),
    "campus": ("campus", "Campus", "urbanscene3d"),
    "residence": ("residence", "Residence", "urbanscene3d"),
    "usegeo1": ("usegeo1", "Dataset-1", "usegeo"),
    "dataset1": ("usegeo1", "Dataset-1", "usegeo"),
    "dataset-1": ("usegeo1", "Dataset-1", "usegeo"),
    "usegeo2": ("usegeo2", "Dataset-2", "usegeo"),
    "dataset2": ("usegeo2", "Dataset-2", "usegeo"),
    "dataset-2": ("usegeo2", "Dataset-2", "usegeo"),
    "usegeo3": ("usegeo3", "Dataset-3", "usegeo"),
    "dataset3": ("usegeo3", "Dataset-3", "usegeo"),
    "dataset-3": ("usegeo3", "Dataset-3", "usegeo"),
}

_URBANSCENE_LAYOUT = {
    "sciart": ("Sci-Art", "sci-art-pixsfm", "sciart_gt_poses_flat.json"),
    "campus": ("Campus", "campus-pixsfm", "campus_gt_poses_flat.json"),
    "residence": ("Residence", "residence-pixsfm", "residence_gt_poses_flat.json"),
}


@dataclass(frozen=True)
class SceneSpec:
    key: str
    name: str
    family: str
    has_lidar: bool
    meta_csv: Path
    img_dir: Path
    cache_prefix: str
    result_prefix: Path
    gt_coords: str = "opengl"
    gt_sparse: Path | None = None
    gt_json: Path | None = None
    gt_orientation: Path | None = None
    gt_lidar: Path | None = None
    raw_img_dir: Path | None = None
    pixsfm_dir: Path | None = None


def _first_existing_dir(*paths: Path) -> Path:
    for path in paths:
        if path.is_dir():
            return path
    return paths[0]


def _first_existing_file(*paths: Path) -> Path:
    for path in paths:
        if path.is_file():
            return path
    return paths[0]


def list_scenes() -> list[str]:
    return sorted({entry[0] for entry in SCENES.values()})


def resolve_scene(
    scene: str,
    data_root: str | Path | None = None,
    project_root: str | Path | None = None,
) -> SceneSpec:
    entry = SCENES.get(scene.strip().lower())
    if entry is None:
        raise KeyError(
            f"Unknown benchmark scene {scene!r}. Available scenes: {', '.join(list_scenes())}"
        )
    key, name, family = entry
    root = Path(project_root) if project_root is not None else Path(REPO_ROOT)
    data = Path(
        data_root
        if data_root is not None
        else os.environ.get("DATA_ROOT", root / "data")
    ).expanduser()

    if family == "gauuscene":
        img_dir = _first_existing_dir(
            data / "GauUscene" / "H-G-G-D" / name / "colmap_metrics" / "images",
            data / "GauUscene" / name / "colmap_metrics" / "images",
        )
        colmap_root = img_dir.parent
        return SceneSpec(
            key=key,
            name=name,
            family=family,
            has_lidar=True,
            meta_csv=root / "metadata" / "uav_prior" / "GauUscene" / f"{name}_metadata.csv",
            img_dir=img_dir,
            cache_prefix=key,
            result_prefix=root / "results" / "gauuscene" / name / name,
            gt_sparse=colmap_root / "sparse" / "0",
            gt_lidar=colmap_root.parent / "LiDAR.ply",
        )

    if family == "urbanscene3d":
        photo_name, pixsfm_name, gt_name = _URBANSCENE_LAYOUT[key]
        pixsfm_dir = data / "UrbanScene3D" / pixsfm_name
        return SceneSpec(
            key=key,
            name=name,
            family=family,
            has_lidar=False,
            meta_csv=root / "metadata" / "uav_prior" / "UrbanScene3D" / f"{photo_name}_metadata.csv",
            img_dir=root / "metadata" / "image_links" / "UrbanScene3D" / photo_name,
            cache_prefix=key,
            result_prefix=root / "results" / "urbanscene3d" / photo_name / key,
            gt_json=root / "metadata" / "evaluation" / "UrbanScene3D" / gt_name,
            raw_img_dir=data / "UrbanScene3D" / photo_name / "photos",
            pixsfm_dir=pixsfm_dir,
        )

    idx = name.removeprefix("Dataset-")
    scene_dir = data / "UseGeo" / name
    return SceneSpec(
        key=key,
        name=name,
        family=family,
        has_lidar=True,
        meta_csv=root / "metadata" / "uav_prior" / "UseGeo" / f"{name}_metadata.csv",
        img_dir=scene_dir / "Undistorted_images_full_res",
        cache_prefix=key,
        result_prefix=root / "results" / "usegeo" / name / name,
        gt_json=root / "metadata" / "evaluation" / "UseGeo" / f"{name}_gt_poses.json",
        gt_orientation=_first_existing_file(
            scene_dir / f"Image_orientations_dataset{idx}.xyz",
            scene_dir / name / f"Image_orientations_dataset{idx}.xyz",
        ),
        gt_lidar=_first_existing_file(
            scene_dir / f"LiDAR_dataset{idx}.las",
            scene_dir / name / f"LiDAR_dataset{idx}.las",
        ),
    )
