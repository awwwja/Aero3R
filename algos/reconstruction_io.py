"""Shared reconstruction input and depth conversion, independent of model sources.

The input convention and unprojection follow VGGT (Meta Platforms, Inc.
and affiliates). See LICENSE and README.md for upstream license terms.
"""
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor


def unproject_depth_map_to_point_map(
    depth_map, extrinsics_cam, intrinsics_cam, dtype=np.float64
):
    """Map optical-axis depths to world space using OpenCV world-to-camera poses."""
    def array(x):
        return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)

    depths, poses, intrinsics = map(array, (depth_map, extrinsics_cam, intrinsics_cam))
    if depths.ndim == 4:
        depths = depths.squeeze(-1)
    num_frames, height, width = depths.shape
    v, u = np.ogrid[:height, :width]
    out = np.empty((num_frames, height, width, 3), dtype=dtype)
    for i, (depth, pose, k) in enumerate(zip(depths, poses, intrinsics, strict=True)):
        if k[0, 1] or k[1, 0]:
            raise ValueError("Expected zero-skew intrinsics")
        x = (u - k[0, 2]) * depth / k[0, 0]
        y = (v - k[1, 2]) * depth / k[1, 1]
        camera = np.stack((x, y, depth), axis=-1).astype(np.float32)
        rotation = pose[:3, :3]
        center = -(rotation.T @ pose[:3, 3:4])
        # Preserve the original float64 camera-to-world transform for IRLS.
        out[i] = np.dot(camera, rotation.astype(np.float64)) + center.ravel()
    return out


def _standard_input(path):
    """Use the 518-pixel, 14-pixel-patch crop used by non-Omega experiments."""
    with Image.open(path) as image:
        if image.mode == "RGBA":
            image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image)
        height = max(14, round(image.height * (518 / image.width) / 14) * 14)
        rgb = image.convert("RGB").resize((518, height), Image.Resampling.BICUBIC)
        top = max(0, (height - 518) // 2)
        return to_tensor(rgb)[:, top:top + 518]


def load_inputs(paths, backend):
    """Parallelize per-image preprocessing outside the upstream model packages."""
    if backend == "vggt_omega":
        from algos.backbone_sources import backbone_class
        backbone_class(backend)
        from vggt_omega.utils.load_fn import load_and_preprocess_images

        def read(path):
            return load_and_preprocess_images([path], image_resolution=512)[0]
    else:
        read = _standard_input

    workers = int(os.getenv("AERO3R_IMAGE_LOAD_WORKERS") or os.getenv("GEOVGGT_IMAGE_LOAD_WORKERS", "8"))
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        images = list(pool.map(read, paths))
    height = max(t.shape[1] for t in images)
    width = max(t.shape[2] for t in images)
    for i, image in enumerate(images):
        dy, dx = height - image.shape[1], width - image.shape[2]
        if dx or dy:
            padding = (dx // 2, dx - dx // 2, dy // 2, dy - dy // 2)
            images[i] = torch.nn.functional.pad(image, padding, value=1.0)
    return torch.stack(images)
