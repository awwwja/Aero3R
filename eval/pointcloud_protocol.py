#!/usr/bin/env python3
"""Fixed metric point-cloud evaluation against PLY/LAS LiDAR ground truth.

Prediction alignment must come from pose_protocol.py.  Both point sets are
voxel-downsampled at the same metric resolution before bidirectional nearest-
neighbor distances are evaluated.
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path
from time import perf_counter

import numpy as np
import open3d as o3d


def load_las_points(path: Path) -> np.ndarray:
    """Read uncompressed LAS XYZ coordinates without an optional laspy dependency."""
    with path.open("rb") as stream:
        header = stream.read(375)
    if len(header) < 227 or header[:4] != b"LASF":
        raise ValueError(f"Invalid LAS header: {path}")
    version = (header[24], header[25])
    point_offset = struct.unpack_from("<I", header, 96)[0]
    point_format_byte = header[104]
    if point_format_byte & 0x80:
        raise ValueError(f"Compressed LAZ data is not supported directly: {path}")
    record_length = struct.unpack_from("<H", header, 105)[0]
    legacy_count = struct.unpack_from("<I", header, 107)[0]
    point_count = legacy_count
    if version >= (1, 4) and len(header) >= 255:
        extended_count = struct.unpack_from("<Q", header, 247)[0]
        if extended_count:
            point_count = extended_count
    if point_count <= 0 or record_length < 12:
        raise ValueError(
            f"Invalid LAS point layout: count={point_count}, record={record_length}"
        )
    scales = np.asarray(struct.unpack_from("<3d", header, 131), dtype=np.float64)
    offsets = np.asarray(struct.unpack_from("<3d", header, 155), dtype=np.float64)
    expected_size = point_offset + point_count * record_length
    if path.stat().st_size < expected_size:
        raise ValueError(
            f"Truncated LAS file: expected at least {expected_size:,} bytes, "
            f"got {path.stat().st_size:,}"
        )
    raw = np.memmap(path, mode="r", dtype=np.uint8, offset=point_offset)
    points = np.empty((point_count, 3), dtype=np.float64)
    for axis, byte_offset in enumerate((0, 4, 8)):
        integers = np.ndarray(
            shape=(point_count,),
            dtype="<i4",
            buffer=raw,
            offset=byte_offset,
            strides=(record_length,),
        )
        points[:, axis] = integers * scales[axis] + offsets[axis]
    del raw
    print(
        f"[POINT] LAS {version[0]}.{version[1]} format={point_format_byte & 0x3f} "
        f"points={point_count:,}"
    )
    return points


def load_points(path: Path) -> np.ndarray:
    if path.suffix.casefold() == ".las":
        points = load_las_points(path)
    else:
        cloud = o3d.io.read_point_cloud(str(path))
        points = np.asarray(cloud.points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
        raise ValueError(f"No valid point array in {path}")
    finite = np.isfinite(points).all(axis=1)
    if not finite.all():
        print(f"[POINT] removed {(~finite).sum():,} non-finite points from {path}")
        points = points[finite]
    if len(points) == 0:
        raise ValueError(f"No finite points in {path}")
    return points


def voxel_downsample(
    points: np.ndarray,
    voxel_size: float,
    grid_origin: np.ndarray,
    grid_shape: np.ndarray,
) -> np.ndarray:
    if voxel_size <= 0.0:
        raise ValueError("voxel_size must be positive")
    indices = np.floor((points - grid_origin) / voxel_size).astype(np.int64)
    if np.any(indices < 0) or np.any(indices >= grid_shape):
        raise RuntimeError("Point lies outside the shared voxel grid")
    # Pack 3D indices into one int64 key. np.unique on a 1D array is much more
    # memory-efficient than Open3D's trace API, which retains a Python-visible
    # source-index list for every voxel and can exhaust memory on LiDAR scenes.
    cell_count = int(grid_shape[0]) * int(grid_shape[1]) * int(grid_shape[2])
    if cell_count >= np.iinfo(np.int64).max:
        raise OverflowError(f"Voxel grid is too large to pack safely: {grid_shape.tolist()}")
    keys = (indices[:, 0] * grid_shape[1] + indices[:, 1]) * grid_shape[2]
    keys += indices[:, 2]
    del indices
    _, inverse = np.unique(keys, return_inverse=True)
    del keys
    counts = np.bincount(inverse)
    result = np.empty((len(counts), 3), dtype=np.float64)
    for axis in range(3):
        result[:, axis] = np.bincount(inverse, weights=points[:, axis]) / counts
    del inverse, counts
    if len(result) == 0:
        raise RuntimeError(f"Voxel downsampling at {voxel_size} m removed every point")
    return result


def deterministic_cap(points: np.ndarray, limit: int, seed: int) -> np.ndarray:
    if limit <= 0 or len(points) <= limit:
        return points
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(points), size=limit, replace=False)
    return points[indices]


def distance_statistics(values: np.ndarray) -> dict[str, float]:
    return {
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "rmse": float(np.sqrt(np.mean(values**2))),
        "p90": float(np.percentile(values, 90)),
        "p95": float(np.percentile(values, 95)),
    }


def parse_thresholds(text: str) -> list[float]:
    values = sorted({float(item) for item in text.split(",") if item.strip()})
    if not values or any(value <= 0.0 for value in values):
        raise ValueError(f"Invalid positive thresholds: {text!r}")
    return values


def load_alignment(path: Path) -> tuple[float, np.ndarray, np.ndarray]:
    data = json.loads(path.read_text())
    scale = float(data["scale"])
    rotation = np.asarray(data["rotation"], dtype=np.float64)
    translation = np.asarray(data["translation"], dtype=np.float64)
    if (
        not np.isfinite(scale)
        or scale <= 0.0
        or rotation.shape != (3, 3)
        or translation.shape != (3,)
        or not np.isfinite(rotation).all()
        or not np.isfinite(translation).all()
    ):
        raise ValueError(f"Invalid Sim(3) in {path}")
    if np.linalg.det(rotation) <= 0.0:
        raise ValueError(f"Sim(3) contains a reflection in {path}")
    return scale, rotation, translation


def load_gt_origin(path: Path | None) -> np.ndarray:
    if path is None:
        return np.zeros(3, dtype=np.float64)
    data = json.loads(path.read_text())
    origin = np.asarray(data.get("source_coordinate_origin_m", [0.0, 0.0, 0.0]), dtype=np.float64)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError(f"Invalid source_coordinate_origin_m in {path}")
    return origin


def nearest_neighbor_distances(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    source_cloud = o3d.geometry.PointCloud()
    target_cloud = o3d.geometry.PointCloud()
    source_cloud.points = o3d.utility.Vector3dVector(source)
    target_cloud.points = o3d.utility.Vector3dVector(target)
    return np.asarray(source_cloud.compute_point_cloud_distance(target_cloud))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred-ply", type=Path, required=True)
    parser.add_argument("--gt-cloud", "--gt-ply", dest="gt_cloud", type=Path, required=True)
    parser.add_argument(
        "--gt-pose-json",
        type=Path,
        help="GT pose JSON; source_coordinate_origin_m is subtracted from the GT cloud",
    )
    parser.add_argument("--alignment", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--scene", default="")
    parser.add_argument("--voxel-size", type=float, default=0.2)
    parser.add_argument("--thresholds", default="0.5,1.0,2.0,5.0")
    parser.add_argument(
        "--max-eval-points", type=int, default=5_000_000,
        help="Deterministic compute cap applied after voxel downsampling; <=0 disables it",
    )
    parser.add_argument("--bbox-margin", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.bbox_margin < 0.0:
        raise ValueError("bbox-margin must be non-negative")
    thresholds = parse_thresholds(args.thresholds)
    scale, rotation, translation = load_alignment(args.alignment)
    gt_origin = load_gt_origin(args.gt_pose_json)
    print(
        f"[POINT] alignment=pose-derived Sim(3), ICP=disabled, voxel={args.voxel_size:g} m, "
        f"max samples={args.max_eval_points:,}, seed={args.seed}, crop margin={args.bbox_margin:g} m, "
        f"thresholds={thresholds} m"
    )

    print(f"[POINT] loading prediction: {args.pred_ply}")
    predicted_raw = load_points(args.pred_ply)
    pred_raw_count = len(predicted_raw)
    predicted_metric = scale * (predicted_raw @ rotation.T) + translation
    del predicted_raw

    print(f"[POINT] loading LiDAR GT: {args.gt_cloud}")
    target = load_points(args.gt_cloud)
    gt_raw_count = len(target)
    if np.any(gt_origin != 0.0):
        target -= gt_origin
        print(f"[POINT] centered LiDAR GT at pose origin: {gt_origin.tolist()}")
    target_min = target.min(axis=0)
    target_max = target.max(axis=0)
    numerical_margin = max(1e-9, args.voxel_size * 1e-6)
    lower = target_min - args.bbox_margin - numerical_margin
    upper = target_max + args.bbox_margin + numerical_margin
    in_bounds = np.all((predicted_metric >= lower) & (predicted_metric <= upper), axis=1)
    predicted_cropped = predicted_metric[in_bounds]
    pred_crop_count = len(predicted_cropped)
    if pred_crop_count == 0:
        raise RuntimeError("No predicted points remain inside the LiDAR evaluation bounds")
    print(
        f"[POINT] prediction crop: {pred_crop_count:,}/{len(predicted_metric):,} "
        f"({100.0 * pred_crop_count / len(predicted_metric):.2f}%)"
    )
    del predicted_metric

    shared_min = np.minimum(predicted_cropped.min(axis=0), target_min)
    shared_max = np.maximum(predicted_cropped.max(axis=0), target_max)
    # Use a deterministic non-boundary offset so common decimal coordinates
    # are unlikely to lie exactly on a voxel face after Sim(3) arithmetic.
    grid_min = np.floor(shared_min / args.voxel_size) * args.voxel_size
    grid_min -= 0.37 * args.voxel_size
    grid_max = np.ceil(shared_max / args.voxel_size) * args.voxel_size
    grid_max += args.voxel_size
    grid_shape = np.ceil((grid_max - grid_min) / args.voxel_size).astype(np.int64) + 1
    print("[POINT] voxelizing predicted and reference clouds", flush=True)
    operation_start = perf_counter()
    print("[TIME] eval.voxel started", flush=True)
    predicted_voxel = voxel_downsample(
        predicted_cropped, args.voxel_size, grid_min, grid_shape
    )
    target_voxel = voxel_downsample(target, args.voxel_size, grid_min, grid_shape)
    print(f"[TIME] eval.voxel elapsed={perf_counter() - operation_start:.6f}s")
    pred_voxel_count = len(predicted_voxel)
    gt_voxel_count = len(target_voxel)
    del predicted_cropped, target

    predicted_eval = deterministic_cap(predicted_voxel, args.max_eval_points, args.seed)
    target_eval = deterministic_cap(target_voxel, args.max_eval_points, args.seed)
    print(
        f"[POINT] after {args.voxel_size:g} m voxel: "
        f"pred={pred_voxel_count:,}, gt={gt_voxel_count:,}; "
        f"evaluating pred={len(predicted_eval):,}, gt={len(target_eval):,}"
    )

    # Accuracy is prediction -> GT; completeness is GT -> prediction.
    print("[POINT] measuring accuracy (prediction to LiDAR)", flush=True)
    operation_start = perf_counter()
    print("[TIME] eval.accuracy started", flush=True)
    accuracy_distances = nearest_neighbor_distances(predicted_eval, target_eval)
    print(f"[TIME] eval.accuracy elapsed={perf_counter() - operation_start:.6f}s")
    print("[POINT] measuring completeness (LiDAR to prediction)", flush=True)
    operation_start = perf_counter()
    print("[TIME] eval.completeness started", flush=True)
    completeness_distances = nearest_neighbor_distances(target_eval, predicted_eval)
    print(f"[TIME] eval.completeness elapsed={perf_counter() - operation_start:.6f}s")
    accuracy = distance_statistics(accuracy_distances)
    completeness = distance_statistics(completeness_distances)
    chamfer_l1 = 0.5 * (accuracy["mean"] + completeness["mean"])
    chamfer_l2 = 0.5 * (
        float(np.mean(accuracy_distances**2)) + float(np.mean(completeness_distances**2))
    )

    fscores = {}
    for threshold in thresholds:
        precision = float(np.mean(accuracy_distances <= threshold))
        recall = float(np.mean(completeness_distances <= threshold))
        fscore = 2.0 * precision * recall / max(precision + recall, 1e-12)
        fscores[str(threshold)] = {
            "precision": precision,
            "recall": recall,
            "fscore": fscore,
        }

    result = {
        "protocol": "Aero3R LiDAR point-cloud protocol v1",
        "scene": args.scene,
        "alignment": "pose-derived Sim(3); no ICP",
        "voxel_size_m": args.voxel_size,
        "bbox_margin_m": args.bbox_margin,
        "max_eval_points_after_voxel": args.max_eval_points,
        "random_seed": args.seed,
        "gt_source_coordinate_origin_m": gt_origin.tolist(),
        "counts": {
            "prediction_raw": pred_raw_count,
            "prediction_after_gt_bbox_crop": pred_crop_count,
            "prediction_after_voxel": pred_voxel_count,
            "prediction_evaluated": len(predicted_eval),
            "gt_raw": gt_raw_count,
            "gt_after_voxel": gt_voxel_count,
            "gt_evaluated": len(target_eval),
        },
        "accuracy_pred_to_gt_m": accuracy,
        "completeness_gt_to_pred_m": completeness,
        "chamfer_l1_m": chamfer_l1,
        "chamfer_l2_m2": chamfer_l2,
        "fscore": fscores,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "pointcloud_metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    lines = [
        "Aero3R fixed LiDAR point-cloud protocol v1",
        f"alignment: pose-derived Sim(3), no ICP",
        f"voxel: {args.voxel_size:g} m",
        f"points: pred raw={pred_raw_count:,}, crop={pred_crop_count:,}, "
        f"voxel={pred_voxel_count:,}, eval={len(predicted_eval):,}",
        f"points: GT raw={gt_raw_count:,}, voxel={gt_voxel_count:,}, "
        f"eval={len(target_eval):,}",
        f"Accuracy pred->GT: mean={accuracy['mean']:.6f} m  median={accuracy['median']:.6f} m",
        f"Completeness GT->pred: mean={completeness['mean']:.6f} m  "
        f"median={completeness['median']:.6f} m",
        f"Chamfer-L1: {chamfer_l1:.6f} m",
    ]
    for threshold, values in fscores.items():
        lines.append(
            f"F@{threshold}m: precision={100 * values['precision']:.3f}%  "
            f"recall={100 * values['recall']:.3f}%  fscore={100 * values['fscore']:.3f}%"
        )
    print("\n".join(lines))
    print(f"[POINT] wrote {args.out_dir}")


if __name__ == "__main__":
    main()
