#!/usr/bin/env python3
"""Convert a COLMAP text model to a transforms JSON file.

This pose-evaluation-oriented converter avoids image decoding and sharpness
computation while preserving the expected output fields and coordinate options.
"""
import argparse
import json
import math
import os
from pathlib import Path

import numpy as np


# COLMAP uses OpenCV camera axes (+X right, +Y down, +Z forward). OpenGL uses
# +X right, +Y up, -Z forward. For a c2w matrix, changing the camera basis is
# therefore a right multiplication by this matrix.
OPENCV_TO_OPENGL = np.diag([1.0, -1.0, -1.0, 1.0])

# Preserve the historical output world axes used by this project. This is a
# proper rotation (det=+1) and is independent of the camera-axis convention.
COLMAP_WORLD_TO_OUTPUT = np.array([
    [0.0, 1.0, 0.0, 0.0],
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, -1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
])


def qvec2rotmat(q):
    q = np.asarray(q, dtype=np.float64)
    norm = np.linalg.norm(q)
    if norm > 0:
        q = q / norm
    w, x, y, z = q
    return np.array([
        [1 - 2*y*y - 2*z*z,     2*x*y - 2*w*z,     2*z*x + 2*w*y],
        [2*x*y + 2*w*z,     1 - 2*x*x - 2*z*z,     2*y*z - 2*w*x],
        [2*z*x - 2*w*y,         2*y*z + 2*w*x, 1 - 2*x*x - 2*y*y],
    ])


def convert_colmap_c2w(c2w, convention, keep_colmap_coords=False):
    """Convert raw COLMAP/OpenCV c2w to the requested camera convention."""
    result = np.asarray(c2w, dtype=np.float64)
    if not keep_colmap_coords:
        result = COLMAP_WORLD_TO_OUTPUT @ result
    if convention == "opengl":
        result = result @ OPENCV_TO_OPENGL
    elif convention != "opencv":
        raise ValueError(f"Unknown camera convention: {convention}")
    return result


def read_cameras(path):
    cams = {}
    with open(path) as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            els = line.split()
            cid = int(els[0])
            model = els[1]
            w, h = float(els[2]), float(els[3])
            fx = float(els[4]); fy = fx
            cx, cy = w/2, h/2
            k1 = k2 = k3 = k4 = p1 = p2 = 0.0
            is_fisheye = False
            if model == "SIMPLE_PINHOLE":
                cx, cy = float(els[5]), float(els[6])
            elif model == "PINHOLE":
                fy = float(els[5]); cx = float(els[6]); cy = float(els[7])
            elif model == "SIMPLE_RADIAL":
                cx, cy, k1 = float(els[5]), float(els[6]), float(els[7])
            elif model == "RADIAL":
                cx, cy = float(els[5]), float(els[6])
                k1, k2 = float(els[7]), float(els[8])
            elif model == "OPENCV":
                fy = float(els[5]); cx, cy = float(els[6]), float(els[7])
                k1, k2, p1, p2 = map(float, els[8:12])
            elif model == "SIMPLE_RADIAL_FISHEYE":
                is_fisheye = True
                cx, cy, k1 = float(els[5]), float(els[6]), float(els[7])
            elif model == "RADIAL_FISHEYE":
                is_fisheye = True
                cx, cy = float(els[5]), float(els[6])
                k1, k2 = float(els[7]), float(els[8])
            elif model == "OPENCV_FISHEYE":
                is_fisheye = True
                fy = float(els[5]); cx, cy = float(els[6]), float(els[7])
                k1, k2, k3, k4 = map(float, els[8:12])
            cax = math.atan(w / (fx * 2)) * 2
            cay = math.atan(h / (fy * 2)) * 2
            cams[cid] = dict(
                w=w, h=h, fl_x=fx, fl_y=fy, cx=cx, cy=cy,
                k1=k1, k2=k2, k3=k3, k4=k4, p1=p1, p2=p2,
                is_fisheye=is_fisheye,
                camera_angle_x=cax, camera_angle_y=cay,
            )
    return cams


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True, help="colmap text dir (cameras.txt, images.txt)")
    ap.add_argument("--images", required=True, help="image root (recorded into file_path)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--convention", choices=["opencv", "opengl"], default="opencv")
    ap.add_argument("--keep-colmap-coords", action="store_true")
    ap.add_argument("--aabb-scale", type=int, default=32)
    args = ap.parse_args()

    text_dir = Path(args.text)
    cams = read_cameras(text_dir / "cameras.txt")
    if not cams:
        raise SystemExit("no cameras found")

    image_rel = os.path.relpath(args.images)
    single_cam = len(cams) == 1
    if single_cam:
        c = next(iter(cams.values()))
        out = {**c, "aabb_scale": args.aabb_scale, "frames": []}
    else:
        out = {"frames": [], "aabb_scale": args.aabb_scale}
    out.update({
        "pose_type": "camera_to_world",
        "camera_model_coords": args.convention,
    })

    bottom = np.array([[0, 0, 0, 1.0]])

    # COLMAP alternates image pose and POINTS2D lines. Comment lines do not
    # participate in this parity, while empty POINTS2D lines still do.
    n = 0
    i = 0
    with open(text_dir / "images.txt") as f:
        for raw in f:
            s = raw.strip()
            if s.startswith("#"):
                continue
            i += 1
            if i % 2 == 0:
                continue  # POINTS2D line
            if not s:
                continue  # Ignore an unexpected empty pose line.
            ln = s.split()
            if len(ln) < 10:
                continue
            qvec = np.array(list(map(float, ln[1:5])))
            tvec = np.array(list(map(float, ln[5:8])))
            cam_id = int(ln[8])
            name = " ".join(ln[9:])

            # COLMAP stores world-to-camera poses in OpenCV camera axes.
            # Quaternion sign is immaterial; use the stored value directly.
            R = qvec2rotmat(qvec)
            m = np.vstack([np.hstack([R, tvec.reshape(3, 1)]), bottom])
            c2w = convert_colmap_c2w(
                np.linalg.inv(m),
                convention=args.convention,
                keep_colmap_coords=args.keep_colmap_coords,
            )

            frame = {
                "file_path": f"./{image_rel}/{name}",
                "sharpness": 0.0,
                "transform_matrix": c2w.tolist(),
            }
            if not single_cam:
                frame.update(cams[cam_id])
            out["frames"].append(frame)
            n += 1

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {args.out} ({n} frames)")


if __name__ == "__main__":
    main()
