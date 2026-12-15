"""Adapters for image-only geometry backbones used by the reconstruction pipeline.

The upstream implementations are installed separately. This
module only translates their native inputs and outputs to Aero3R's common contract.
"""

from __future__ import annotations

import os
from pathlib import Path
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import torch


from algos.backbone_sources import backbone_class, source_root
from algos.model_path import OFFICIAL_HF_REPOS, resolve_hf_backbone_source


_EXTENDED_MODELS = {"pi3x", "mapanything", "da3"}


def is_extended_model(model) -> bool:
    return getattr(model, "_aero3r_model_name", None) in _EXTENDED_MODELS


def _require_hf_checkpoint(path: str, label: str) -> str:
    config = os.path.join(path, "config.json")
    weights = os.path.join(path, "model.safetensors")
    missing = [p for p in (config, weights) if not os.path.isfile(p)]
    if missing:
        raise FileNotFoundError(
            f"{label} checkpoint is incomplete under {path}. Missing: {', '.join(missing)}"
        )
    return path


def dinov2_source():
    """Find the official DINOv2 source for MapAnything, independently of Pi3."""
    override = os.getenv("AERO3R_DINOV2_DIR")
    roots = [Path(override)] if override else [
        source_root() / "dinov2",
        Path(REPO_ROOT) / "external" / "dinov2",
        Path(torch.hub.get_dir()) / "facebookresearch_dinov2_main",
    ]
    for root in roots:
        if (root / "hubconf.py").is_file() and (root / "dinov2/hub/backbones.py").is_file():
            return root.resolve()
    raise FileNotFoundError(
        "MapAnything requires DINOv2 source. Clone facebookresearch/dinov2 into "
        "models/dinov2 or set AERO3R_DINOV2_DIR to its checkout."
    )


@contextmanager
def _mapanything_local_dinov2_factory():
    """Use the encoder weights already present in the MapAnything checkpoint."""
    source = dinov2_source()
    original_load = torch.hub.load

    def local_load(repo_or_dir, model_name, *args, **kwargs):
        if repo_or_dir == "facebookresearch/dinov2":
            kwargs.update(source="local", pretrained=False)
            return original_load(str(source), model_name, *args, **kwargs)
        return original_load(repo_or_dir, model_name, *args, **kwargs)

    with patch("torch.hub.load", side_effect=local_load):
        yield


def load_extended_model(model_name: str, checkpoint_root: str):
    del checkpoint_root  # Resolved via algos.model_path.resolve_hf_backbone_source.
    if model_name == "pi3x":
        Pi3X = backbone_class(model_name)

        source, local_only = resolve_hf_backbone_source(
            ("AERO3R_PI3X_CKPT", "GEOVGGT_PI3X_CKPT"),
            "Pi3X",
            OFFICIAL_HF_REPOS["pi3x"],
        )
        if local_only:
            _require_hf_checkpoint(source, "Pi3X")
        print(f"Loading Pi3X from {'local' if local_only else 'Hugging Face Hub'}: {source}")
        model = Pi3X.from_pretrained(source, local_files_only=local_only)
        # The comparison is image-only; remove unused depth/ray/pose prior branches.
        model.disable_multimodal(free_cuda_cache=False)
    elif model_name == "mapanything":
        MapAnything = backbone_class(model_name)

        source, local_only = resolve_hf_backbone_source(
            ("AERO3R_MAPANYTHING_CKPT", "GEOVGGT_MAPANYTHING_CKPT"),
            "MapAnything",
            OFFICIAL_HF_REPOS["mapanything"],
        )
        if local_only:
            _require_hf_checkpoint(source, "MapAnything")
        print(f"Loading MapAnything from {'local' if local_only else 'Hugging Face Hub'}: {source}")
        with _mapanything_local_dinov2_factory():
            model = MapAnything.from_pretrained(source, local_files_only=local_only)
    elif model_name == "da3":
        DepthAnything3 = backbone_class(model_name)

        source, local_only = resolve_hf_backbone_source(
            ("AERO3R_DA3_CKPT", "GEOVGGT_DA3_CKPT"),
            "DA3-LARGE",
            OFFICIAL_HF_REPOS["da3"],
        )
        if local_only:
            _require_hf_checkpoint(source, "DA3-LARGE")
        print(f"Loading DA3-LARGE from {'local' if local_only else 'Hugging Face Hub'}: {source}")
        model = DepthAnything3.from_pretrained(source, local_files_only=local_only)
    else:
        raise ValueError(f"Unsupported extended model: {model_name}")

    model._aero3r_model_name = model_name
    return model


def _estimate_intrinsics(local_points: torch.Tensor) -> torch.Tensor:
    n, h, w, _ = local_points.shape
    device = local_points.device
    dtype = local_points.dtype
    u = torch.arange(w, device=device, dtype=dtype).view(1, 1, w).expand(n, h, w)
    v = torch.arange(h, device=device, dtype=dtype).view(1, h, 1).expand(n, h, w)
    x, y, z = local_points.unbind(dim=-1)
    valid = torch.isfinite(local_points).all(dim=-1) & (z > 1e-6)
    intrinsics = torch.zeros((n, 3, 3), device=device, dtype=dtype)
    intrinsics[:, 2, 2] = 1
    for idx in range(n):
        mask = valid[idx]
        if mask.sum() < 4:
            raise RuntimeError(f"Cannot estimate Pi3X intrinsics for view {idx}: too few valid points")
        ones = torch.ones_like(z[idx][mask])
        au = torch.stack((x[idx][mask] / z[idx][mask], ones), dim=-1)
        av = torch.stack((y[idx][mask] / z[idx][mask], ones), dim=-1)
        fx_cx = torch.linalg.lstsq(au, u[idx][mask].unsqueeze(1)).solution[:, 0]
        fy_cy = torch.linalg.lstsq(av, v[idx][mask].unsqueeze(1)).solution[:, 0]
        intrinsics[idx, 0, 0], intrinsics[idx, 0, 2] = fx_cx
        intrinsics[idx, 1, 1], intrinsics[idx, 1, 2] = fy_cy
    return intrinsics


def _unproject(depth: torch.Tensor, extrinsic: torch.Tensor, intrinsic: torch.Tensor) -> torch.Tensor:
    n, h, w = depth.shape
    device, dtype = depth.device, depth.dtype
    yy, xx = torch.meshgrid(
        torch.arange(h, device=device, dtype=dtype),
        torch.arange(w, device=device, dtype=dtype),
        indexing="ij",
    )
    pixels = torch.stack((xx, yy, torch.ones_like(xx)), dim=-1)
    rays = torch.einsum("nij,hwj->nhwi", torch.linalg.inv(intrinsic), pixels)
    cam_points = rays * depth[..., None]
    cam_h = torch.cat((cam_points, torch.ones_like(cam_points[..., :1])), dim=-1)
    ext4 = torch.eye(4, device=device, dtype=dtype).repeat(n, 1, 1)
    ext4[:, :3] = extrinsic
    return torch.einsum("nij,nhwj->nhwi", torch.linalg.inv(ext4), cam_h)[..., :3]


def _tensor_images_to_numpy(images: torch.Tensor) -> list[np.ndarray]:
    images = images.detach().float().cpu().clamp(0, 1)
    return [
        (image.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
        for image in images
    ]


def _infer_pi3x(model, images: torch.Tensor, device) -> dict[str, torch.Tensor]:
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        result = model(images[None].to(device), with_prior=False)
    camera_to_world = result["camera_poses"].squeeze(0).float()
    extrinsic = torch.linalg.inv(camera_to_world)[:, :3]
    local_points = result["local_points"].squeeze(0).float()
    intrinsic = _estimate_intrinsics(local_points)
    depth = local_points[..., 2]
    confidence = torch.sigmoid(result["conf"].squeeze(0).squeeze(-1).float())
    return {
        "extrinsic": extrinsic.cpu(),
        "intrinsic": intrinsic.cpu(),
        "depth": depth[..., None].cpu(),
        "depth_conf": confidence.cpu(),
    }


def _infer_mapanything(model, images) -> dict[str, torch.Tensor]:
    from mapanything.utils.image import load_images, preprocess_inputs

    if isinstance(images, torch.Tensor):
        raw_views = [{"img": image} for image in _tensor_images_to_numpy(images)]
        views = preprocess_inputs(
            raw_views,
            resize_mode="fixed_mapping",
            norm_type="dinov2",
            patch_size=14,
            resolution_set=518,
        )
    else:
        views = load_images(
            list(images),
            resize_mode="fixed_mapping",
            norm_type="dinov2",
            patch_size=14,
            resolution_set=518,
        )
    outputs = model.infer(
        views,
        memory_efficient_inference=True,
        use_amp=True,
        amp_dtype="bf16",
        apply_mask=False,
        mask_edges=False,
        apply_confidence_mask=False,
    )
    camera_to_world = torch.cat([out["camera_poses"] for out in outputs], dim=0).float()
    extrinsic = torch.linalg.inv(camera_to_world)[:, :3]
    return {
        "extrinsic": extrinsic.cpu(),
        "intrinsic": torch.cat([out["intrinsics"] for out in outputs], dim=0).float().cpu(),
        "depth": torch.cat([out["depth_z"] for out in outputs], dim=0).float().cpu(),
        "depth_conf": torch.cat([out["conf"] for out in outputs], dim=0).float().cpu(),
    }


def _infer_da3(model, images) -> dict[str, torch.Tensor]:
    model_inputs = (
        _tensor_images_to_numpy(images) if isinstance(images, torch.Tensor) else list(images)
    )
    result = model.inference(
        model_inputs,
        process_res=504,
        process_res_method="upper_bound_resize",
    )
    depth = torch.from_numpy(np.asarray(result.depth)).float()
    confidence = (
        torch.from_numpy(np.asarray(result.conf)).float()
        if result.conf is not None
        else torch.ones_like(depth)
    )
    extrinsic = torch.from_numpy(np.asarray(result.extrinsics)).float()
    if extrinsic.shape[-2:] == (4, 4):
        extrinsic = extrinsic[:, :3]
    intrinsic = torch.from_numpy(np.asarray(result.intrinsics)).float()
    return {
        "extrinsic": extrinsic,
        "intrinsic": intrinsic,
        "depth": depth[..., None],
        "depth_conf": confidence,
    }


def run_extended_inference(model, images, device) -> dict[str, torch.Tensor]:
    model_name = getattr(model, "_aero3r_model_name", None)
    if model_name == "pi3x":
        return _infer_pi3x(model, images, device)
    if model_name == "mapanything":
        return _infer_mapanything(model, images)
    if model_name == "da3":
        return _infer_da3(model, images)
    raise TypeError(f"Model is not an extended backbone: {type(model)}")
