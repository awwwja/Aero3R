#!/usr/bin/env python3
"""Fixed camera-pose and LiDAR point-cloud evaluation entry point for Aero3R."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from algos.scenes import resolve_scene


def _run_py(script: Path, args: list[str], env: dict[str, str] | None = None) -> None:
    cmd = [sys.executable, str(script), *args]
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    code = proc.wait()
    if code != 0:
        raise RuntimeError(f"{script.name} failed with exit code {code}")


def run_evaluation(
    scene: str,
    pred_source: str | Path,
    *,
    pred_ply: str | Path | None = "auto",
    out_dir: str | Path | None = None,
    data_root: str | Path | None = None,
    image_dir: str | Path | None = None,
    gt_lidar: str | Path | None = None,
    rpe_deltas: str = "1,10,100",
    voxel_size: float = 0.2,
    thresholds: str = "0.5,1.0,2.0,5.0",
    max_eval_points: int = 5_000_000,
    bbox_margin: float = 0.0,
    seed: int = 42,
) -> Path:
    eval_start = perf_counter()
    spec = resolve_scene(scene, data_root=data_root)
    img_dir = Path(image_dir) if image_dir is not None else spec.img_dir
    source = Path(pred_source).expanduser().resolve()
    eval_dir = Path(__file__).resolve().parent

    if source.is_dir():
        result_dir: Path | None = source
        out_path = Path(out_dir) if out_dir is not None else (source / "eval")
    else:
        result_dir = None
        out_path = Path(out_dir) if out_dir is not None else (source.parent / "eval")
    out_path = out_path.expanduser().resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["MPLBACKEND"] = "Agg"

    with tempfile.TemporaryDirectory(prefix="aero3r_eval_") as tmp_dir:
        tmp = Path(tmp_dir)
        if result_dir is not None:
            colmap_dir = result_dir / "colmap"
            if not ((colmap_dir / "cameras.txt").is_file() and (colmap_dir / "images.txt").is_file()):
                raise FileNotFoundError(
                    f"Result directory lacks colmap/cameras.txt and colmap/images.txt: {result_dir}"
                )
            pred_json = tmp / "transforms_pred.json"
            _run_py(
                eval_dir / "convert_colmap_poses.py",
                [
                    "--text", str(colmap_dir),
                    "--images", str(img_dir),
                    "--out", str(pred_json),
                    "--convention", "opengl",
                    "--keep-colmap-coords",
                ],
                env=env,
            )
            if pred_ply == "auto":
                candidate = result_dir / "points.ply"
                ply_path: Path | None = candidate if candidate.is_file() else None
            elif pred_ply in (None, "-"):
                ply_path = None
            else:
                ply_path = Path(pred_ply).expanduser().resolve()
        else:
            if not source.is_file():
                raise FileNotFoundError(f"Missing prediction JSON: {source}")
            pred_json = source
            if pred_ply in (None, "-", "auto"):
                ply_path = None
            else:
                ply_path = Path(pred_ply).expanduser().resolve()

        if ply_path is not None and not ply_path.is_file():
            raise FileNotFoundError(f"Missing prediction PLY: {ply_path}")

        gt_json = tmp / "transforms_gt.json"
        if spec.family == "gauuscene":
            if spec.gt_sparse is None or not spec.gt_sparse.is_dir():
                raise FileNotFoundError(f"Missing GT COLMAP sparse model: {spec.gt_sparse}")
            _run_py(
                eval_dir / "convert_colmap_poses.py",
                [
                    "--text", str(spec.gt_sparse.resolve()),
                    "--images", str(img_dir),
                    "--out", str(gt_json),
                    "--convention", "opengl",
                    "--keep-colmap-coords",
                ],
                env=env,
            )
        elif spec.family == "urbanscene3d":
            if spec.gt_json is None or not spec.gt_json.is_file():
                raise FileNotFoundError(f"Missing GT pose JSON: {spec.gt_json}")
            shutil.copy2(spec.gt_json, gt_json)
        elif spec.family == "usegeo":
            if spec.gt_json is not None and spec.gt_json.is_file():
                shutil.copy2(spec.gt_json, gt_json)
            else:
                if spec.gt_orientation is None or not spec.gt_orientation.is_file():
                    raise FileNotFoundError(f"Missing UseGeo orientations: {spec.gt_orientation}")
                _run_py(
                    eval_dir / "convert_usegeo_poses.py",
                    [
                        "--orientations", str(spec.gt_orientation),
                        "--images", str(img_dir),
                        "--scene", spec.name,
                        "--out", str(gt_json),
                    ],
                    env=env,
                )
        else:
            raise ValueError(f"Unsupported scene family: {spec.family}")

        print(f"[PROTOCOL] scene={spec.name} family={spec.family}", flush=True)
        pose_out = out_path / "pose"
        trans_unit = "n.u." if spec.family == "urbanscene3d" else "m"
        _run_py(
            eval_dir / "pose_protocol.py",
            [
                "--pred", str(pred_json),
                "--gt", str(gt_json),
                "--out-dir", str(pose_out),
                "--pred-format", os.environ.get("PRED_FORMAT", "c2w"),
                "--gt-format", os.environ.get("GT_FORMAT", "c2w"),
                "--pred-coords", os.environ.get("PRED_COORDS", "opengl"),
                "--gt-coords", spec.gt_coords,
                "--rpe-deltas", rpe_deltas,
                "--unit", trans_unit,
            ],
            env=env,
        )

        if not spec.has_lidar:
            print(f"[PROTOCOL] point cloud: N/A ({spec.family} has no LiDAR GT)", flush=True)
        elif ply_path is None:
            print("[PROTOCOL] point cloud: skipped (no prediction PLY supplied)", flush=True)
        else:
            lidar_path = Path(gt_lidar) if gt_lidar is not None else spec.gt_lidar
            if lidar_path is None or not lidar_path.is_file():
                raise FileNotFoundError(f"Missing LiDAR GT: {lidar_path}")
            point_out = out_path / "pointcloud"
            _run_py(
                eval_dir / "pointcloud_protocol.py",
                [
                    "--scene", spec.name,
                    "--pred-ply", str(ply_path),
                    "--gt-cloud", str(lidar_path),
                    "--gt-pose-json", str(gt_json),
                    "--alignment", str(pose_out / "sim3_alignment.json"),
                    "--out-dir", str(point_out),
                    "--voxel-size", str(voxel_size),
                    "--thresholds", thresholds,
                    "--max-eval-points", str(max_eval_points),
                    "--bbox-margin", str(bbox_margin),
                    "--seed", str(seed),
                ],
                env=env,
            )

    print(f"[PROTOCOL] complete -> {out_path} ({perf_counter() - eval_start:.1f}s)", flush=True)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser("Aero3R pose and LiDAR point-cloud evaluation")
    parser.add_argument("--scene", required=True, help="Benchmark scene name (e.g. lfls, campus, usegeo1)")
    parser.add_argument("--result_dir", required=True, help="Reconstruction output directory or transforms JSON")
    parser.add_argument("--pred_ply", default="auto", help="Prediction PLY path, 'auto', or '-' to skip")
    parser.add_argument("--out_dir", default=None, help="Output directory (defaults to <result_dir>/eval)")
    parser.add_argument("--data_root", default=None, help="Benchmark dataset root (defaults to $DATA_ROOT or ./data)")
    parser.add_argument("--images", default=None, help="Override image directory")
    parser.add_argument("--gt_lidar", default=None, help="Override LiDAR GT file path")
    parser.add_argument("--rpe_deltas", default="1,10,100")
    parser.add_argument("--voxel_size", type=float, default=0.2)
    parser.add_argument("--thresholds", default="0.5,1.0,2.0,5.0")
    parser.add_argument("--max_eval_points", type=int, default=5_000_000)
    parser.add_argument("--bbox_margin", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_evaluation(
        args.scene,
        args.result_dir,
        pred_ply=args.pred_ply,
        out_dir=args.out_dir,
        data_root=args.data_root,
        image_dir=args.images,
        gt_lidar=args.gt_lidar,
        rpe_deltas=args.rpe_deltas,
        voxel_size=args.voxel_size,
        thresholds=args.thresholds,
        max_eval_points=args.max_eval_points,
        bbox_margin=args.bbox_margin,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
