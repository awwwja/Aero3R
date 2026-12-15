#!/usr/bin/env python3
"""Fixed Sim(3)-aligned camera-pose evaluation for Aero3R.

The estimated trajectory is aligned once to the metric GT camera centers with
Umeyama Sim(3). The same saved transform is consumed by pointcloud_protocol.py, so
point clouds are never independently aligned with ICP.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np


CAMERA_BASIS_FLIP = np.diag([1.0, -1.0, -1.0, 1.0])


def canonical_name(path: str) -> str:
    return Path(path).stem.casefold()


def load_frames(path: Path, pose_format: str, coordinates: str) -> dict[str, np.ndarray]:
    data = json.loads(path.read_text())
    frames = data.get("frames")
    if not isinstance(frames, list):
        raise ValueError(f"{path} does not contain a frames list")

    declared_format = data.get("pose_type")
    aliases = {
        "camera_to_world": "c2w",
        "world_to_camera": "w2c",
        "c2w": "c2w",
        "w2c": "w2c",
    }
    if declared_format in aliases and aliases[declared_format] != pose_format:
        raise ValueError(
            f"{path} declares pose_type={declared_format}, but {pose_format} was requested"
        )
    declared_coords = data.get("camera_model_coords", data.get("camera_convention"))
    if declared_coords is not None and str(declared_coords).lower() != coordinates:
        raise ValueError(
            f"{path} declares coordinates={declared_coords}, but {coordinates} was requested"
        )

    result: dict[str, np.ndarray] = {}
    for frame in frames:
        key = canonical_name(str(frame["file_path"]))
        if key in result:
            raise ValueError(f"Duplicate frame key {key!r} in {path}")
        matrix = np.asarray(frame["transform_matrix"], dtype=np.float64)
        if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
            raise ValueError(f"Invalid 4x4 pose for {key!r} in {path}")
        if pose_format == "w2c":
            matrix = np.linalg.inv(matrix)
        if coordinates == "opencv":
            matrix = matrix @ CAMERA_BASIS_FLIP
        result[key] = sanitize_c2w(matrix, key, path)
    return result


def sanitize_c2w(matrix: np.ndarray, key: str, path: Path) -> np.ndarray:
    """Project small numerical rotation drift to SO(3), rejecting reflections."""
    rotation = matrix[:3, :3]
    determinant = float(np.linalg.det(rotation))
    if not np.isfinite(determinant) or determinant <= 0.0:
        raise ValueError(f"Reflection/singular rotation for {key!r} in {path}")
    u, _, vt = np.linalg.svd(rotation)
    projected = u @ vt
    if np.linalg.det(projected) <= 0.0:
        raise ValueError(f"Could not project rotation to SO(3) for {key!r} in {path}")
    relative_change = np.linalg.norm(rotation - projected, ord="fro")
    if relative_change > 5e-2:
        raise ValueError(
            f"Rotation for {key!r} in {path} is too far from SO(3): {relative_change:.3g}"
        )
    clean = matrix.copy()
    clean[:3, :3] = projected
    clean[3] = [0.0, 0.0, 0.0, 1.0]
    return clean


def umeyama_sim3(source: np.ndarray, target: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 3:
        raise ValueError(f"Bad Sim(3) input shapes: {source.shape}, {target.shape}")
    if len(source) < 4:
        raise ValueError(f"At least four matched cameras are required, got {len(source)}")
    source_mean = source.mean(axis=0)
    target_mean = target.mean(axis=0)
    source_centered = source - source_mean
    target_centered = target - target_mean
    source_variance = float(np.sum(source_centered**2) / len(source))
    if source_variance <= 1e-12:
        raise ValueError("Predicted camera centers are degenerate")
    covariance = (target_centered.T @ source_centered) / len(source)
    u, singular_values, vt = np.linalg.svd(covariance)
    signs = np.ones(3, dtype=np.float64)
    if np.linalg.det(u @ vt) < 0.0:
        signs[-1] = -1.0
    rotation = u @ np.diag(signs) @ vt
    if np.linalg.det(rotation) <= 0.0:
        raise ValueError("Umeyama alignment produced a reflection")
    scale = float(np.dot(singular_values, signs) / source_variance)
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"Invalid Umeyama scale: {scale}")
    translation = target_mean - scale * (rotation @ source_mean)
    return scale, rotation, translation


def apply_sim3_to_poses(
    poses: np.ndarray, scale: float, rotation: np.ndarray, translation: np.ndarray
) -> np.ndarray:
    aligned = poses.copy()
    aligned[:, :3, :3] = np.einsum("ij,njk->nik", rotation, poses[:, :3, :3])
    aligned[:, :3, 3] = scale * (poses[:, :3, 3] @ rotation.T) + translation
    return aligned


def rotation_angle_deg(rotation: np.ndarray) -> np.ndarray:
    traces = np.trace(rotation, axis1=-2, axis2=-1)
    cosines = np.clip((traces - 1.0) / 2.0, -1.0, 1.0)
    return np.degrees(np.arccos(cosines))


def statistics(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        raise ValueError("Cannot summarize an empty error array")
    return {
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "rmse": float(np.sqrt(np.mean(values**2))),
        "p90": float(np.percentile(values, 90)),
        "max": float(values.max()),
    }


def relative_pose_errors(
    predicted: np.ndarray, target: np.ndarray, delta: int
) -> tuple[np.ndarray, np.ndarray]:
    if delta <= 0 or delta >= len(predicted):
        raise ValueError(f"Invalid RPE delta {delta} for {len(predicted)} poses")
    pred_relative = np.linalg.inv(predicted[:-delta]) @ predicted[delta:]
    target_relative = np.linalg.inv(target[:-delta]) @ target[delta:]
    error = np.linalg.inv(target_relative) @ pred_relative
    translation = np.linalg.norm(error[:, :3, 3], axis=1)
    rotation = rotation_angle_deg(error[:, :3, :3])
    return translation, rotation


def save_plot(
    target: np.ndarray,
    predicted: np.ndarray,
    errors: np.ndarray,
    path: Path,
    unit: str = "m",
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[POSE] matplotlib unavailable; skipping trajectory plot")
        return

    target_positions = target[:, :3, 3]
    predicted_positions = predicted[:, :3, 3]
    axes = np.argsort(np.var(target_positions, axis=0))[-2:]
    axis_names = np.asarray(["X", "Y", "Z"])[axes]
    plt.rcParams.update(
        {"font.family": "serif", "font.size": 8, "pdf.fonttype": 42, "ps.fonttype": 42}
    )
    fig, (ax_map, ax_cdf) = plt.subplots(
        1, 2, figsize=(7.0, 3.0), gridspec_kw={"width_ratios": [1.25, 1.0]}
    )
    ax_map.scatter(
        target_positions[:, axes[0]], target_positions[:, axes[1]],
        s=7, color="#333333", marker=".", linewidths=0,
        label="Ground truth", zorder=1, rasterized=True,
    )
    vmax = max(float(np.percentile(errors, 95)), 1e-9)
    points = ax_map.scatter(
        predicted_positions[:, axes[0]], predicted_positions[:, axes[1]],
        c=errors, cmap="viridis", vmin=0.0, vmax=vmax, s=6,
        marker=".", linewidths=0, label="Estimate", zorder=2, rasterized=True,
    )
    ax_map.set_aspect("equal", adjustable="box")
    ax_map.set_xlabel(f"{axis_names[0]} ({unit})")
    ax_map.set_ylabel(f"{axis_names[1]} ({unit})")
    ax_map.grid(True, color="#dddddd", linewidth=0.45)
    ax_map.legend(frameon=False)
    fig.colorbar(points, ax=ax_map, fraction=0.045, pad=0.025).set_label(f"ATE ({unit})")

    ordered = np.sort(errors)
    cdf = np.arange(1, len(ordered) + 1) / len(ordered)
    ax_cdf.plot(ordered, cdf, color="#0072B2", linewidth=1.5)
    ax_cdf.axvline(
        np.median(errors), color="#D55E00", linestyle="--", linewidth=1.0,
        label=f"Median {np.median(errors):.3g} {unit}",
    )
    ax_cdf.set_xlabel(f"ATE ({unit})")
    ax_cdf.set_ylabel("Fraction of cameras")
    ax_cdf.set_ylim(0.0, 1.01)
    ax_cdf.grid(True, color="#dddddd", linewidth=0.45)
    ax_cdf.legend(frameon=False, loc="lower right")
    fig.tight_layout(pad=0.6)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=400, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def parse_deltas(text: str, pose_count: int) -> list[int]:
    deltas = sorted({int(item) for item in text.split(",") if item.strip()})
    valid = [delta for delta in deltas if 0 < delta < pose_count]
    if not valid:
        raise ValueError(f"No valid RPE delta in {text!r} for {pose_count} poses")
    return valid


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred", type=Path, required=True)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--pred-format", choices=["c2w", "w2c"], default="c2w")
    parser.add_argument("--gt-format", choices=["c2w", "w2c"], default="c2w")
    parser.add_argument("--pred-coords", choices=["opencv", "opengl"], default="opengl")
    parser.add_argument("--gt-coords", choices=["opencv", "opengl"], default="opengl")
    parser.add_argument("--rpe-deltas", default="1,10,100")
    parser.add_argument("--unit", default="m", help="Translation error unit label (e.g. 'm' or 'n.u.')")
    args = parser.parse_args()

    match_start = perf_counter()
    print("[TIME] eval.match started", flush=True)
    predicted_by_name = load_frames(args.pred, args.pred_format, args.pred_coords)
    target_by_name = load_frames(args.gt, args.gt_format, args.gt_coords)
    prediction_document = json.loads(args.pred.read_text())
    conversion = prediction_document.get("conversion", {})
    input_image_count = conversion.get("input_image_count")
    if not isinstance(input_image_count, int) or input_image_count <= 0:
        input_image_count = None
    names = sorted(set(predicted_by_name).intersection(target_by_name))
    print(f"[TIME] eval.match elapsed={perf_counter() - match_start:.6f}s")
    if len(names) < 4:
        raise RuntimeError(f"Only {len(names)} common poses between prediction and GT")
    pose_start = perf_counter()
    print("[TIME] eval.pose started", flush=True)
    predicted = np.stack([predicted_by_name[name] for name in names])
    target = np.stack([target_by_name[name] for name in names])

    scale, rotation, translation = umeyama_sim3(
        predicted[:, :3, 3], target[:, :3, 3]
    )
    aligned = apply_sim3_to_poses(predicted, scale, rotation, translation)
    translation_errors = np.linalg.norm(aligned[:, :3, 3] - target[:, :3, 3], axis=1)
    absolute_rotation = rotation_angle_deg(
        np.einsum("nij,njk->nik", np.transpose(target[:, :3, :3], (0, 2, 1)), aligned[:, :3, :3])
    )

    rpe = {}
    for delta in parse_deltas(args.rpe_deltas, len(names)):
        trans, rot = relative_pose_errors(aligned, target, delta)
        rpe[str(delta)] = {
            "pairs": int(len(trans)),
            "translation_m": statistics(trans),
            "rotation_deg": statistics(rot),
        }

    print(f"[TIME] eval.pose elapsed={perf_counter() - pose_start:.6f}s")
    result = {
        "protocol": "Aero3R pose protocol v1",
        "alignment": "Umeyama Sim(3) on all matched camera centers; reflection forbidden",
        "translation_unit": args.unit,
        "predicted_pose_count": len(predicted_by_name),
        "gt_pose_count": len(target_by_name),
        "matched_pose_count": len(names),
        "matched_fraction_of_prediction": len(names) / len(predicted_by_name),
        "matched_fraction_of_gt": len(names) / len(target_by_name),
        "ate_translation_m": statistics(translation_errors),
        "absolute_rotation_deg": statistics(absolute_rotation),
        "rpe": rpe,
    }
    if input_image_count is not None:
        result["input_image_count"] = input_image_count
        result["predicted_pose_coverage_of_input"] = len(predicted_by_name) / input_image_count
        result["matched_pose_coverage_of_input"] = len(names) / input_image_count
    alignment = {
        "protocol": "pose-derived Umeyama Sim(3); do not refine with point-cloud ICP",
        "source": "prediction",
        "target": "metric_ground_truth",
        "matched_pose_count": len(names),
        "scale": scale,
        "rotation": rotation.tolist(),
        "translation": translation.tolist(),
        "sim3_matrix": np.block(
            [[scale * rotation, translation[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]]
        ).tolist(),
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "pose_metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    (args.out_dir / "sim3_alignment.json").write_text(json.dumps(alignment, indent=2) + "\n")
    unit = args.unit
    lines = [
        "Aero3R fixed pose protocol v1",
        f"matched: {len(names)}/{len(target_by_name)} GT poses",
        f"Sim3 scale: {scale:.9g}",
        f"ATE translation: rmse={result['ate_translation_m']['rmse']:.6f} {unit}  "
        f"mean={result['ate_translation_m']['mean']:.6f} {unit}  "
        f"median={result['ate_translation_m']['median']:.6f} {unit}",
        f"Absolute rotation: mean={result['absolute_rotation_deg']['mean']:.6f} deg  "
        f"median={result['absolute_rotation_deg']['median']:.6f} deg",
    ]
    if input_image_count is not None:
        lines.insert(
            2,
            f"input coverage: predicted={len(predicted_by_name)}/{input_image_count}  "
            f"matched={len(names)}/{input_image_count}",
        )
    for delta, values in rpe.items():
        lines.append(
            f"RPE@{delta}: translation mean={values['translation_m']['mean']:.6f} {unit}  "
            f"rotation mean={values['rotation_deg']['mean']:.6f} deg"
        )
    save_plot(target, aligned, translation_errors, args.out_dir / "trajectory.png", unit=unit)
    print("\n".join(lines))
    print(f"[POSE] wrote {args.out_dir}")


if __name__ == "__main__":
    main()
