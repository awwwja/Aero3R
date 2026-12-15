#!/usr/bin/env python3
"""Convert one UseGeo exterior-orientation file to centered c2w OpenGL JSON."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def axis_rotation(axis: str, angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    if axis == "x":
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
    if axis == "y":
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def opk_rotation(omega: float, phi: float, kappa: float) -> np.ndarray:
    omega, phi, kappa = np.radians([omega, phi, kappa])
    return axis_rotation("x", omega) @ axis_rotation("y", phi) @ axis_rotation("z", kappa)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--orientations", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    image_names = {
        path.name
        for path in args.images.iterdir()
        if path.is_file() and path.suffix.casefold() in {".jpg", ".jpeg", ".png"}
    }
    records = []
    for line in args.orientations.read_text().splitlines():
        fields = line.split()
        if not fields or fields[0].startswith("#") or len(fields) < 7:
            continue
        name = Path(fields[0]).name
        if name not in image_names:
            continue
        try:
            x, y, z, omega, phi, kappa = map(float, fields[1:7])
        except ValueError:
            continue
        records.append((name, np.array([x, y, z]), (omega, phi, kappa)))
    if not records:
        raise RuntimeError(f"No named image poses found in {args.orientations}")
    records.sort(key=lambda item: item[0].casefold())
    origin = np.mean([item[1] for item in records], axis=0)
    frames = []
    for name, center, angles in records:
        transform = np.eye(4, dtype=np.float64)
        transform[:3, :3] = opk_rotation(*angles)
        transform[:3, 3] = center - origin
        frames.append(
            {
                "file_path": name,
                "transform_matrix": transform.tolist(),
                "source_center_m": center.tolist(),
                "omega_phi_kappa_deg": list(angles),
            }
        )
    output = {
        "dataset": "UseGeo",
        "scene": args.scene,
        "pose_type": "camera_to_world",
        "camera_convention": "opengl",
        "coordinate_system": "source projected coordinates centered at mean GT camera center",
        "source_coordinate_origin_m": origin.tolist(),
        "rotation_definition": "R_c2w = Rx(omega) @ Ry(phi) @ Rz(kappa)",
        "source_file": args.orientations.name,
        "frames": frames,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2) + "\n")
    print(f"[USEGEO_GT] {len(frames)} poses, origin={origin.tolist()} -> {args.out}")


if __name__ == "__main__":
    main()
