#!/usr/bin/env python3
"""Prepare flat UrbanScene3D image names and matching PixSfM poses."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch


OPENCV_TO_OPENGL = np.diag([1.0, -1.0, -1.0, 1.0])


def convert_c2w_coords(c2w, src_coords, dst_coords):
    if src_coords == dst_coords:
        return c2w
    if {src_coords, dst_coords} != {"opencv", "opengl"}:
        raise ValueError(f"unsupported coord conversion: {src_coords} -> {dst_coords}")
    return c2w @ OPENCV_TO_OPENGL


def torch_load_cpu(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def build_flat(photos_dir: Path, flat_dir: Path):
    """Link sorted JPGs to numbered filenames and return the original path mapping."""
    flat_dir.mkdir(parents=True, exist_ok=True)

    subdirs = sorted([p for p in photos_dir.iterdir() if p.is_dir()])
    if not subdirs:
        raise ValueError(f"No photo subdirectories found in {photos_dir}")

    mapping = {}  # "A/DJI_0413.JPG" -> "000001.JPG"
    idx = 0
    for sub in subdirs:
        files = sorted([f for f in sub.iterdir() if f.is_file() and f.suffix.upper() == ".JPG"])
        for f in files:
            idx += 1
            new_name = f"{idx:06d}.JPG"
            link = flat_dir / new_name
            target = f.resolve()
            mapping[f"{sub.name}/{f.name}"] = new_name
            if link.is_symlink():
                if link.resolve() == target:
                    continue
                link.unlink()
            elif link.exists():
                raise FileExistsError(f"Unexpected regular file in flat image directory: {link}")
            link.symlink_to(target)
    if not mapping:
        raise ValueError(f"No JPG images found in {photos_dir}")
    expected_names = set(mapping.values())
    for path in flat_dir.iterdir():
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"} and path.name not in expected_names:
            if path.is_symlink():
                path.unlink()
            else:
                raise ValueError(f"Unexpected regular image file in flat image directory: {path}")
    return mapping


def build_gt(
    pixsfm_dir: Path,
    old_to_new: dict,
    out_json: Path,
    src_coords="opengl",
    dst_coords="opengl",
):
    """Convert the PixSfM poses to transforms JSON keyed by flat image names."""
    # 1) pt_name -> original_rel ("A/DJI_0413.JPG")
    pt_to_old = {}
    with open(pixsfm_dir / "mappings.txt") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            old_rel, pt_name = line.split(",")
            pt_to_old[pt_name] = old_rel

    frames = []
    missing = 0
    for split in ("train", "val"):
        md = pixsfm_dir / split / "metadata"
        if not md.is_dir():
            continue
        for pt_path in sorted(md.glob("*.pt")):
            old_rel = pt_to_old.get(pt_path.name)
            if old_rel is None:
                missing += 1
                continue
            new_name = old_to_new.get(old_rel)
            if new_name is None:
                missing += 1
                continue

            m = torch_load_cpu(pt_path)
            c2w = m["c2w"].numpy()
            if c2w.shape == (3, 4):
                c2w = np.vstack([c2w, [0, 0, 0, 1]])
            c2w = convert_c2w_coords(c2w, src_coords, dst_coords)
            intr = m["intrinsics"].numpy()
            frames.append({
                "file_path": new_name,
                "transform_matrix": c2w.tolist(),
                "fl_x": float(intr[0]),
                "fl_y": float(intr[1]),
                "cx": float(intr[2]),
                "cy": float(intr[3]),
                "w": int(m["W"]),
                "h": int(m["H"]),
                "split": split,
            })

    if not frames:
        raise ValueError(f"No PixSfM poses matched the images in {pixsfm_dir}")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w") as f:
        json.dump({
            "pose_type": "camera_to_world",
            "camera_model_coords": dst_coords,
            "source_camera_model_coords": src_coords,
            "source_pose_format": "Mega-NeRF metadata c2w",
            "frames": frames,
        }, f)
    return len(frames), missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--photos", type=Path, required=True, help="photos root (contains subdirs)")
    ap.add_argument("--pixsfm", type=Path, required=True, help="pixsfm root (has mappings.txt, train/val)")
    ap.add_argument("--out-flat", type=Path, required=True, help="output flat symlink dir")
    ap.add_argument("--out-gt", type=Path, required=True, help="output GT json path")
    ap.add_argument("--src-coords", choices=["opencv", "opengl"], default="opengl",
                    help="coordinate convention of Mega-NeRF metadata c2w; default: opengl")
    ap.add_argument("--dst-coords", choices=["opencv", "opengl"], default="opengl",
                    help="coordinate convention written to GT json; default: opengl")
    args = ap.parse_args()

    photos, pixsfm, out_flat, out_gt = args.photos, args.pixsfm, args.out_flat, args.out_gt

    print(f"photos  = {photos}")
    print(f"pixsfm  = {pixsfm}")
    print(f"out_flat= {out_flat}")
    print(f"out_gt  = {out_gt}")

    print("\n[1/2] building flat symlinks...")
    old_to_new = build_flat(photos, out_flat)
    print(f"  created {len(old_to_new)} symlinks in {out_flat}")

    out_gt.parent.mkdir(parents=True, exist_ok=True)
    map_file = out_gt.parent / "old_to_new.txt"
    with open(map_file, "w") as f:
        for k, v in sorted(old_to_new.items(), key=lambda kv: kv[1]):
            f.write(f"{k}\t{v}\n")
    print(f"  wrote mapping -> {map_file}")

    print("\n[2/2] building GT json...")
    n, missing = build_gt(pixsfm, old_to_new, out_gt, args.src_coords, args.dst_coords)
    print(f"  wrote {n} frames to {out_gt}  (missing={missing}, coords={args.dst_coords}, source={args.src_coords})")


if __name__ == "__main__":
    main()
