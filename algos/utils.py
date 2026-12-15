# Includes code adapted from MERG3R (Cheng et al.), CC BY-NC 4.0.
# See LICENSE and README.md for attribution and license terms.
import gc
import os
import time
import struct

import cv2
import numpy as np
import torch
from pathlib import Path
from scipy.spatial.transform import Rotation
from algos.model_path import (
    CHECKPOINT_ROOT,
    OFFICIAL_HF_REPOS,
    resolve_hf_backbone_source,
    resolve_vggt_omega_checkpoint,
)
from algos.extended_backbones import (
    is_extended_model,
    load_extended_model,
    run_extended_inference,
)

from algos.backbone_sources import backbone_class
from algos.reconstruction_io import load_inputs, unproject_depth_map_to_point_map


def extrinsic_to_colmap_format(extrinsics):
    """Convert extrinsic matrices to COLMAP format (quaternion + translation)."""
    num_cameras = extrinsics.shape[0]
    quaternions = []
    translations = []

    for i in range(num_cameras):
        # VGGT extrinsics are OpenCV world-to-camera [R|t], as COLMAP expects.
        R = extrinsics[i, :3, :3]
        t = extrinsics[i, :3, 3]

        # Convert rotation matrix to quaternion
        # COLMAP quaternion format is [qw, qx, qy, qz]
        rot = Rotation.from_matrix(R)
        quat = rot.as_quat()  # scipy returns [x, y, z, w]
        quat = np.array([quat[3], quat[0], quat[1], quat[2]])  # Convert to [w, x, y, z]

        quaternions.append(quat)
        translations.append(t)

    return np.array(quaternions), np.array(translations)


def _hash_point(point, scale=100):
    """Create a quantized 3D coordinate key for deduplicating COLMAP points."""
    return tuple(np.round(point * scale).astype(np.int64).tolist())


def filter_and_prepare_points(
    predictions,
    conf_threshold,
    stride=1,
    dense_max_points_per_frame=0,
    dense_seed=42,
):
    """
    Filter points based on confidence and prepare for COLMAP format.
    Implementation matches the conventions in the original VGGT code.
    """
    pred_world_points = predictions["world_points_from_depth"]
    pred_world_points_conf = predictions.get(
        "depth_conf", np.ones_like(pred_world_points[..., 0])
    )

    if "colmap_images" in predictions.keys():
        colors_rgb = predictions["colmap_images"]
    else:
        colors_rgb = predictions["images"]

    S, H, W = pred_world_points.shape[:3]
    if colors_rgb.shape[:3] != (S, H, W):
        print(f"Reshaping colors_rgb from {colors_rgb.shape} to match {(S, H, W, 3)}")
        reshaped_colors = np.zeros((S, H, W, 3), dtype=np.float32)
        for i in range(S):
            if i < len(colors_rgb):
                reshaped_colors[i] = cv2.resize(colors_rgb[i], (W, H))
        colors_rgb = reshaped_colors

    if colors_rgb.dtype != np.uint8:
        colors_rgb = (colors_rgb * 255).astype(np.uint8)

    vertices_3d = pred_world_points.reshape(-1, 3)
    conf = pred_world_points_conf.reshape(-1)
    colors_rgb_flat = colors_rgb.reshape(-1, 3)

    if len(conf) != len(colors_rgb_flat):
        print(
            f"WARNING: Shape mismatch between confidence ({len(conf)}) and colors ({len(colors_rgb_flat)})"
        )
        min_size = min(len(conf), len(colors_rgb_flat))
        conf = conf[:min_size]
        vertices_3d = vertices_3d[:min_size]
        colors_rgb_flat = colors_rgb_flat[:min_size]

    if conf_threshold == 0.0:
        conf_thres_value = 0.0
    else:
        conf_thres_value = np.percentile(conf, conf_threshold)

    print(
        f"Using confidence threshold: {conf_threshold}% (value: {conf_thres_value:.4f})"
    )
    conf_mask = (conf >= conf_thres_value) & (conf > 1e-5)

    # Benchmark-only dense export control. Confidence filtering happens first,
    # then each frame receives the same deterministic uniform sampling budget.
    # The sparse COLMAP observations below intentionally keep their original
    # stride-based behavior.
    if dense_max_points_per_frame > 0 and len(conf_mask) == S * H * W:
        sampled_mask = np.zeros_like(conf_mask, dtype=bool)
        conf_mask_by_frame = conf_mask.reshape(S, H * W)
        for frame_index in range(S):
            valid_indices = np.flatnonzero(conf_mask_by_frame[frame_index])
            if len(valid_indices) > dense_max_points_per_frame:
                rng = np.random.default_rng(dense_seed + frame_index)
                valid_indices = rng.choice(
                    valid_indices,
                    size=dense_max_points_per_frame,
                    replace=False,
                )
            sampled_mask[
                frame_index * H * W + valid_indices
            ] = True
        conf_mask = sampled_mask

    filtered_vertices = vertices_3d[conf_mask]
    filtered_colors = colors_rgb_flat[conf_mask]

    if len(filtered_vertices) == 0:
        print("Warning: No points remaining after filtering. Using default point.")
        filtered_vertices = np.array([[0, 0, 0]])
        filtered_colors = np.array([[200, 200, 200]])

    print(f"Filtered to {len(filtered_vertices)} points")

    points3D = []
    point_indices = {}
    image_points2D = [[] for _ in range(len(pred_world_points))]

    print(f"Preparing points for COLMAP format with stride {stride}...")

    total_points = 0
    for img_idx in range(S):
        for y in range(0, H, stride):
            for x in range(0, W, stride):
                flat_idx = img_idx * H * W + y * W + x

                if flat_idx >= len(conf):
                    continue

                if conf[flat_idx] < conf_thres_value or conf[flat_idx] <= 1e-5:
                    continue

                point3D = vertices_3d[flat_idx]
                rgb = colors_rgb_flat[flat_idx]

                if not np.all(np.isfinite(point3D)):
                    continue

                point_hash = _hash_point(point3D, scale=100)

                if point_hash not in point_indices:
                    point_idx = len(points3D)
                    point_indices[point_hash] = point_idx

                    point_entry = {
                        "id": point_idx,
                        "xyz": point3D,
                        "rgb": rgb,
                        "error": 1.0,
                        "track": [(img_idx, len(image_points2D[img_idx]))],
                    }
                    points3D.append(point_entry)
                    total_points += 1
                else:
                    point_idx = point_indices[point_hash]
                    points3D[point_idx]["track"].append(
                        (img_idx, len(image_points2D[img_idx]))
                    )

                image_points2D[img_idx].append(
                    (x, y, point_indices[point_hash])
                )

    print(
        f"Prepared {len(points3D)} 3D points with {sum(len(pts) for pts in image_points2D)} observations for COLMAP"
    )

    # Also return the dense conf-filtered points (no stride sub-sampling) so the
    # caller can export a proper dense .ply. Drop any non-finite XYZ for safety.
    finite_mask = np.isfinite(filtered_vertices).all(axis=1)
    dense_vertices = filtered_vertices[finite_mask]
    dense_colors = filtered_colors[finite_mask]

    return points3D, image_points2D, dense_vertices, dense_colors


def save_dense_prediction_cache(
    cache_dir,
    predictions,
    image_names,
    include_names=None,
):
    """Save per-frame depth/confidence and camera parameters for dense filtering.

    The cache is intentionally frame-based so later filtering experiments can run
    without keeping the full VGGT prediction tensor in memory.
    """
    os.makedirs(cache_dir, exist_ok=True)

    depth = predictions["depth"]
    depth_conf = predictions.get("depth_conf")
    extrinsic = predictions["extrinsic"]
    intrinsic = predictions["intrinsic"]
    image_ids = predictions.get("image_ids")

    if depth.ndim == 4 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    if depth_conf is None:
        depth_conf = np.ones_like(depth, dtype=np.float32)
    elif depth_conf.ndim == 4 and depth_conf.shape[-1] == 1:
        depth_conf = depth_conf[..., 0]

    n_frames = depth.shape[0]
    if len(image_names) != n_frames:
        raise ValueError(
            f"dense cache image_names length mismatch: {len(image_names)} != {n_frames}"
        )

    selected_indices = list(range(n_frames))
    if include_names:
        requested = {os.path.basename(name) for name in include_names}
        selected_indices = [
            i
            for i, name in enumerate(image_names)
            if os.path.basename(name) in requested
        ]
        found = {os.path.basename(image_names[i]) for i in selected_indices}
        missing = sorted(requested - found)
        if missing:
            raise ValueError(
                "dense cache requested frames not present in predictions: "
                + ", ".join(missing)
            )

    meta = {
        "num_frames": int(len(selected_indices)),
        "source_num_frames": int(n_frames),
        "height": int(depth.shape[1]),
        "width": int(depth.shape[2]),
        "frames": [],
    }

    print(
        f"[DENSE CACHE] Saving {len(selected_indices)}/{n_frames} frames "
        f"to {cache_dir}"
    )
    for i in selected_indices:
        frame_name = os.path.basename(image_names[i])
        frame_path = image_names[i]
        out_name = f"{i:06d}_{frame_name}.npz"
        out_path = os.path.join(cache_dir, out_name)

        np.savez_compressed(
            out_path,
            depth=depth[i].astype(np.float16),
            conf=depth_conf[i].astype(np.float16),
            extrinsic=extrinsic[i].astype(np.float32),
            intrinsic=intrinsic[i].astype(np.float32),
        )
        meta["frames"].append({
            "index": int(i),
            "image_id": int(image_ids[i]) if image_ids is not None else int(i),
            "image_name": frame_name,
            "image_path": frame_path,
            "cache_file": out_name,
        })

    with open(os.path.join(cache_dir, "metadata.json"), "w") as f:
        import json
        json.dump(meta, f, indent=2)

    print(f"[DENSE CACHE] Done: {os.path.join(cache_dir, 'metadata.json')}")


def write_colmap_cameras_txt(file_path, intrinsics, image_width, image_height):
    """Write camera intrinsics to COLMAP cameras.txt format."""
    with open(file_path, "w") as f:
        f.write("# Camera list with one line of data per camera:\n")
        f.write("#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n")
        f.write(f"# Number of cameras: {len(intrinsics)}\n")

        for i, intrinsic in enumerate(intrinsics):
            camera_id = i + 1
            model = "PINHOLE"

            fx = intrinsic[0, 0]
            fy = intrinsic[1, 1]
            cx = intrinsic[0, 2]
            cy = intrinsic[1, 2]

            f.write(
                f"{camera_id} {model} {image_width} {image_height} {fx} {fy} {cx} {cy}\n"
            )


def write_colmap_images_txt(
    file_path, quaternions, translations, image_points2D, image_names
):
    """Write camera poses and keypoints to COLMAP images.txt format."""
    with open(file_path, "w") as f:
        f.write("# Image list with two lines of data per image:\n")
        f.write("#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n")
        f.write("#   POINTS2D[] as (X, Y, POINT3D_ID)\n")

        num_points = sum(len(points) for points in image_points2D)
        avg_points = num_points / len(image_points2D) if image_points2D else 0
        f.write(
            f"# Number of images: {len(quaternions)}, mean observations per image: {avg_points:.1f}\n"
        )

        for i in range(len(quaternions)):
            image_id = i + 1
            camera_id = i + 1

            qw, qx, qy, qz = quaternions[i]
            tx, ty, tz = translations[i]

            f.write(
                f"{image_id} {qw} {qx} {qy} {qz} {tx} {ty} {tz} {camera_id} {os.path.basename(image_names[i])}\n"
            )

            points_line = " ".join(
                [
                    f"{x} {y} {point3d_id+1}"
                    for x, y, point3d_id in image_points2D[i]
                ]
            )
            f.write(f"{points_line}\n")


def write_colmap_cameras_bin(file_path, intrinsics, image_width, image_height):
    """Write camera intrinsics to COLMAP cameras.bin format."""
    with open(file_path, 'wb') as fid:
        # Write number of cameras (uint64)
        fid.write(struct.pack('<Q', len(intrinsics)))
        
        for i, intrinsic in enumerate(intrinsics):
            camera_id = i + 1
            model_id = 1 
            
            fx = float(intrinsic[0, 0])
            fy = float(intrinsic[1, 1])
            cx = float(intrinsic[0, 2])
            cy = float(intrinsic[1, 2])
            
            # Camera ID (uint32)
            fid.write(struct.pack('<I', camera_id))
            # Model ID (uint32)
            fid.write(struct.pack('<I', model_id))
            # Width (uint64)
            fid.write(struct.pack('<Q', image_width))
            # Height (uint64)
            fid.write(struct.pack('<Q', image_height))
            
            # Parameters (double)
            fid.write(struct.pack('<dddd', fx, fy, cx, cy))

def write_colmap_images_bin(file_path, quaternions, translations, image_points2D, image_names):
    """Write camera poses and keypoints to COLMAP images.bin format."""
    with open(file_path, 'wb') as fid:
        # Write number of images (uint64)
        fid.write(struct.pack('<Q', len(quaternions)))
        
        for i in range(len(quaternions)):
            image_id = i + 1
            camera_id = i + 1
            
            qw, qx, qy, qz = quaternions[i].astype(float)
            tx, ty, tz = translations[i].astype(float)
            
            image_name = os.path.basename(image_names[i]).encode()
            points = image_points2D[i]
            
            # Image ID (uint32)
            fid.write(struct.pack('<I', image_id))
            # Quaternion (double): qw, qx, qy, qz
            fid.write(struct.pack('<dddd', qw, qx, qy, qz))
            # Translation (double): tx, ty, tz
            fid.write(struct.pack('<ddd', tx, ty, tz))
            # Camera ID (uint32)
            fid.write(struct.pack('<I', camera_id))
            # Image name (null-terminated C string per COLMAP images.bin spec)
            fid.write(image_name + b"\x00")
            
            # Write number of 2D points (uint64)
            fid.write(struct.pack('<Q', len(points)))
            
            # Write 2D points: x, y, point3D_id
            for x, y, point3d_id in points:
                fid.write(struct.pack('<dd', float(x), float(y)))
                fid.write(struct.pack('<Q', point3d_id + 1))

def write_colmap_points3D_bin(file_path, points3D):
    """Write 3D points and tracks to COLMAP points3D.bin format."""
    with open(file_path, 'wb') as fid:
        # Write number of points (uint64)
        fid.write(struct.pack('<Q', len(points3D)))
        
        for point in points3D:
            point_id = point["id"] + 1
            x, y, z = point["xyz"].astype(float)
            r, g, b = point["rgb"].astype(np.uint8)
            error = float(point["error"])
            track = point["track"]
            
            # Point ID (uint64)
            fid.write(struct.pack('<Q', point_id))
            # Position (double): x, y, z
            fid.write(struct.pack('<ddd', x, y, z))
            # Color (uint8): r, g, b
            fid.write(struct.pack('<BBB', int(r), int(g), int(b)))
            # Error (double)
            fid.write(struct.pack('<d', error))
            
            # Track: list of (image_id, point2D_idx)
            fid.write(struct.pack('<Q', len(track)))
            for img_id, point2d_idx in track:
                fid.write(struct.pack('<II', img_id + 1, point2d_idx))


def write_colmap_points3D_txt(file_path, points3D):
    """Write 3D points and tracks to COLMAP points3D.txt format."""
    with open(file_path, "w") as f:
        f.write("# 3D point list with one line of data per point:\n")
        f.write(
            "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n"
        )

        avg_track_length = (
            sum(len(point["track"]) for point in points3D) / len(points3D)
            if points3D
            else 0
        )
        f.write(
            f"# Number of points: {len(points3D)}, mean track length: {avg_track_length:.4f}\n"
        )

        for point in points3D:
            point_id = point["id"] + 1
            x, y, z = point["xyz"]
            r, g, b = point["rgb"]
            error = point["error"]

            track = " ".join(
                f"{img_id+1} {point2d_idx}" for img_id, point2d_idx in point["track"]
            )

            f.write(
                f"{point_id} {x} {y} {z} {int(r)} {int(g)} {int(b)} {error} {track}\n"
            )



def load_model(model_name="vggt_omega", device=None):
    """Load a frozen feed-forward geometry backbone locally or from Hugging Face Hub."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    if model_name == "vggt":
        VGGT = backbone_class(model_name)

        source, local_only = resolve_hf_backbone_source(
            ("AERO3R_VGGT_CKPT", "GEOVGGT_VGGT_CKPT"),
            "VGGT-1B",
            OFFICIAL_HF_REPOS["vggt"],
        )
        print(f"Loading VGGT from {'local' if local_only else 'Hugging Face Hub'}: {source}")
        model = VGGT.from_pretrained(source, local_files_only=local_only)
    elif model_name == "pi3":
        Pi3 = backbone_class(model_name)

        source, local_only = resolve_hf_backbone_source(
            ("AERO3R_PI3_CKPT", "GEOVGGT_PI3_CKPT"),
            "Pi3",
            OFFICIAL_HF_REPOS["pi3"],
        )
        print(f"Loading Pi3 from {'local' if local_only else 'Hugging Face Hub'}: {source}")
        model = Pi3.from_pretrained(source, local_files_only=local_only)
    elif model_name in {"pi3x", "mapanything", "da3"}:
        model = load_extended_model(model_name, CHECKPOINT_ROOT)
    elif model_name == "vggt_omega":
        VGGTOmega = backbone_class(model_name)

        ckpt_path = resolve_vggt_omega_checkpoint()
        print(f"Loading VGGT-Omega from {ckpt_path}")
        model = VGGTOmega()
        model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    else:
        raise NotImplementedError(f"Unsupported model backbone: {model_name}")

    model._aero3r_model_name = model_name
    model.eval()
    model = model.to(device)
    return model, device



def run_inference_step_by_step(model, batches, size_hw, device, need_features=False, *, log_progress=True):
    """
    Output:
     - extrinsic: (N, 3, 4)
     - intrinsic: (N, 3, 3)
     - depth: (N, H, W, 1)
     - depth_conf: (N, H, W)
    """
    # Construct a customized prediction
    predictions = []
    start = time.time()

    progress_start = time.perf_counter()
    last_context_end = progress_start

    def record_prediction(prediction):
        nonlocal last_context_end
        context = len(predictions)
        predictions.append(prediction)
        now = time.perf_counter()
        if log_progress:
            print(
                f"[INFERENCE] completed context {len(predictions)}/{len(batches)} "
                f"id={context} images={prediction['depth'].shape[0]} "
                f"runtime={now - last_context_end:.6f}s device={device} "
                f"elapsed={now - progress_start:.6f}s"
            )
        last_context_end = now

    if log_progress:
        print(f"[INFERENCE] completed context 0/{len(batches)} elapsed=0.000000s")

    backend = getattr(model, "_aero3r_model_name", None)
    if backend == "vggt":
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri

        for i, images in enumerate(batches):
            prediction = dict()

            with torch.no_grad():
                with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                    images = images[None].to(device)  # add batch dimension
                    aggregated_tokens_list, ps_idx = model.aggregator(images)[:2]
            
                    pose_enc = model.camera_head(aggregated_tokens_list)[-1]
                    # Predict depth maps
                    depth_map, depth_conf = model.depth_head(aggregated_tokens_list, images, ps_idx)
                    # No need to predict point maps here
                    # Predict feature maps for tracking
                    if need_features:
                        feature_maps = model.track_head.feature_extractor(aggregated_tokens_list, images, ps_idx)

            prediction['depth'] = depth_map.to(dtype=torch.float32, device='cpu').squeeze(0)
            prediction['depth_conf'] = depth_conf.to(dtype=torch.float32, device='cpu').squeeze(0)
            prediction['pose_enc'] = pose_enc.to(dtype=torch.float32, device='cpu').squeeze(0)

            extri, intri = pose_encoding_to_extri_intri(prediction["pose_enc"][None], size_hw)
            prediction['extrinsic'] = extri.squeeze(0)
            prediction['intrinsic'] = intri.squeeze(0)

            if need_features:
                prediction['features'] = feature_maps.to(dtype=torch.float32, device='cpu')
                
            del aggregated_tokens_list, ps_idx, pose_enc, depth_map, depth_conf, images

            record_prediction(prediction)
            torch.cuda.empty_cache()
            gc.collect()
        
    elif backend == "pi3":
        for i, images in enumerate(batches):
            prediction = dict()
            with torch.no_grad():
                    with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                        images = images[None].to(device)  # add batch dimension
                        res = model(images)
            
            prediction['extrinsic'] = remove_homogeneous_row(torch.linalg.inv(res['camera_poses'].squeeze(0))).to(dtype=torch.float32, device='cpu')
            world_points = res['points'].to(dtype=torch.float32, device='cpu').squeeze(0)
            prediction['depth_conf'] = res['conf'].to(dtype=torch.float32, device='cpu').squeeze(0).squeeze(-1)
            prediction['depth_conf'] = torch.sigmoid(prediction['depth_conf'])

            intrinsic, depth = estimate_intrinsics_and_depth(res['local_points'].squeeze(0))
            prediction['intrinsic'] = intrinsic.to(dtype=torch.float32, device='cpu')
            prediction['depth'] = compute_depth(world_points, prediction['extrinsic']).to(dtype=torch.float32, device='cpu').unsqueeze(-1)
            del world_points

            record_prediction(prediction)

            del res, images

            gc.collect()
            torch.cuda.empty_cache()

    elif is_extended_model(model):
        for images in batches:
            prediction = run_extended_inference(model, images, device)
            record_prediction(prediction)
            gc.collect()
            torch.cuda.empty_cache()

    elif backend == "vggt_omega":
        from vggt_omega.utils.pose_enc import encoding_to_camera

        for i, images in enumerate(batches):
            with torch.no_grad():
                images_in = images[None].to(device)  # (1, N, C, H, W)
                pred = model(images_in)

            depth      = pred['depth'].to(dtype=torch.float32, device='cpu').squeeze(0)      # (N, H, W, 1)
            depth_conf = pred['depth_conf'].to(dtype=torch.float32, device='cpu').squeeze(0) # (N, H, W)
            pose_enc   = pred['pose_enc'].to(dtype=torch.float32, device='cpu')              # (1, N, 9)

            extri, intri = encoding_to_camera(pose_enc, size_hw)
            extri = extri.squeeze(0)   # (N, 3, 4)
            intri = intri.squeeze(0)   # (N, 3, 3)

            prediction = {
                'depth':        depth,
                'depth_conf':   depth_conf,
                'pose_enc':     pose_enc.squeeze(0),
                'extrinsic':    extri,
                'intrinsic':    intri,
            }
            record_prediction(prediction)

            del pred, images_in
            gc.collect()
            torch.cuda.empty_cache()
    else:
        raise ValueError(f"Unknown inference backend {backend!r}. Initialize it with load_model().")

    end = time.time()

    print(f"[INFERENCE] Time used: {end - start}s. ")
    
    return predictions


def compute_depth(points, extrin):
    """
    points: (N, H, W, 3) in world coordinates
    extrin: (N, 3, 4) camera extrinsics (world -> camera)
    intrin: (N, 3, 3) camera intrinsics (unused for depth directly)
    
    Returns:
        depth: (N, H, W)
    """
    N, H, W, _ = points.shape

    # Convert to homogeneous coords: (N, H, W, 4)
    ones = torch.ones((N, H, W, 1), dtype=points.dtype, device=points.device)
    homog_points = torch.cat([points, ones], dim=-1)

    # Transform world -> camera: (N, H, W, 3)
    # First expand extrin to match dimensions
    cam_points = torch.einsum('nij,nhwj->nhwi', extrin, homog_points)

    # Depth is the z-coordinate in camera space
    depth = cam_points[..., 2]

    return depth


@torch.no_grad()
def estimate_intrinsics_and_depth(points: torch.Tensor):
    """
    Estimate intrinsics K (fx, fy, cx, cy, zero skew) from points in camera coords,
    and also return per-pixel depths.

    Args:
        points: (B, H, W, 3)  3D points expressed in the CAMERA frame
                              (i = row = y, j = col = x).
                              Last dimension = (X, Y, Z).

    Returns:
        K:      (B, 3, 3) intrinsics matrix for each camera
        depth:  (B, H, W) depth = Z coordinate (positive forward)
    """
    B, H, W, _ = points.shape
    device = points.device
    # Pixel grids: u = x (cols), v = y (rows)
    u_grid = torch.arange(W, device=device, dtype=torch.float).view(1, 1, W).expand(B, H, W)
    v_grid = torch.arange(H, device=device, dtype=torch.float).view(1, H, 1).expand(B, H, W)

    X = points[..., 0]
    Y = points[..., 1]
    Z = points[..., 2]   # depth map

    # Valid mask
    valid = torch.isfinite(Z) & (Z > 1e-6)

    # Prepare outputs
    K = torch.zeros((B, 3, 3), dtype=points.dtype, device=device)
    K[:, 2, 2] = 1.0

    for b in range(B):
        m = valid[b]
        if m.sum().item() < 4:
            K[b] = torch.full((3, 3), float("nan"), dtype=points.dtype, device=device)
            K[b, 2, 2] = 1.0
            continue

        # Build linear systems: u = fx * (X/Z) + cx ; v = fy * (Y/Z) + cy
        a_u = (X[b][m] / Z[b][m]).unsqueeze(1)
        a_v = (Y[b][m] / Z[b][m]).unsqueeze(1)
        A_u = torch.cat([a_u, torch.ones_like(a_u)], dim=1)
        A_v = torch.cat([a_v, torch.ones_like(a_v)], dim=1)

        u = u_grid[b][m].unsqueeze(1)
        v = v_grid[b][m].unsqueeze(1)

        sol_u = torch.linalg.lstsq(A_u, u).solution.squeeze(1)
        sol_v = torch.linalg.lstsq(A_v, v).solution.squeeze(1)

        fx, cx = sol_u[0], sol_u[1]
        fy, cy = sol_v[0], sol_v[1]

        K[b, 0, 0] = fx
        K[b, 1, 1] = fy
        K[b, 0, 2] = cx
        K[b, 1, 2] = cy

    return K, Z   # Z is the depth map



def remove_homogeneous_row(matrix: torch.Tensor) -> torch.Tensor:
    if len(matrix.shape) == 2:
        # No batch dimension, shape should be (4, 4)
        if matrix.shape != (4, 4):
            raise ValueError("Expected shape (4, 4) for single matrix.")
        return matrix[:3]

    elif len(matrix.shape) == 3:
        # With batch dimension, shape should be (B, 4, 4)
        if matrix.shape[1:] != (4, 4):
            raise ValueError("Expected shape (B, 4, 4) for batched matrix.")
        return matrix[:, :3]

    else:
        raise ValueError("Invalid input shape.")
    

def output_to_colmap(predictions, img_names, output_dir, image_points2D, points3D, idx=None, format="txt"):
    name = "colmap" if idx is None else f"colmap_{idx}"
    quaternions, translations = extrinsic_to_colmap_format(predictions['extrinsic'])
    
    height, width = predictions["depth"].shape[1:3]
    os.makedirs(os.path.join(output_dir, name), exist_ok=True)
    if format == "txt":
        write_colmap_cameras_txt(
        os.path.join(output_dir, name, "cameras.txt"), 
        predictions["intrinsic"], width, height)
        write_colmap_images_txt(
            os.path.join(output_dir, name, "images.txt"), 
            quaternions, translations, image_points2D, img_names)
        write_colmap_points3D_txt(
            os.path.join(output_dir, name, "points3D.txt"), 
            points3D)
    elif format == "bin":
        write_colmap_cameras_bin(
            os.path.join(output_dir, name, "cameras.bin"), 
            predictions["intrinsic"], width, height)
        write_colmap_images_bin(
            os.path.join(output_dir, name, "images.bin"), 
            quaternions, translations, image_points2D, img_names)
        write_colmap_points3D_bin(
            os.path.join(output_dir, name, "points3D.bin"), 
            points3D)


def write_recon_to_colmap(
    output_dir,
    predictions,
    images,
    names,
    stride=100,
    conf_threshold=50.0,
    format="txt",
    max_points_per_frame=0,
    seed=42,
):
    size_hw = images.shape[-2:]
    if "extrinsic" not in predictions.keys() or "intrinsic" not in predictions.keys():
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri
        pose_enc = predictions["pose_enc"]
        if isinstance(pose_enc, np.ndarray):
            pose_enc = torch.from_numpy(pose_enc)
        if pose_enc.ndim == 2:
            pose_enc = pose_enc.unsqueeze(0)
        extrinsic, intrinsic = pose_encoding_to_extri_intri(pose_enc, size_hw)
        predictions.setdefault("extrinsic", extrinsic.squeeze(0))
        predictions.setdefault("intrinsic", intrinsic.squeeze(0))

    _BATCHED_NDIM = {
        "extrinsic": 4,
        "intrinsic": 4,
        "depth": 5,
        "depth_conf": 4,
        "world_points": 5,
        "pose_enc": 3,
    }
    for key in predictions.keys():
        if isinstance(predictions[key], torch.Tensor):
            arr = predictions[key].detach().cpu().numpy()
            if key in _BATCHED_NDIM and arr.ndim == _BATCHED_NDIM[key] and arr.shape[0] == 1:
                arr = arr.squeeze(0)
            predictions[key] = arr

    predictions["original_images"] = images
    depth_map = predictions["depth"]  # (S, H, W, 1)
    expected_pts_shape = depth_map.shape[:3] + (3,)
    existing_world_points = predictions.get("world_points")
    if (
        isinstance(existing_world_points, np.ndarray)
        and existing_world_points.shape == expected_pts_shape
    ):
        world_points = existing_world_points
    else:
        print("[OUTPUT WRITING] Computing 3D points from depth maps...")
        world_points = unproject_depth_map_to_point_map(
            depth_map, predictions["extrinsic"], predictions["intrinsic"]
        )
    predictions["world_points_from_depth"] = world_points

    S, H, W = world_points.shape[:3]
    normalized_images = np.empty((S, H, W, 3), dtype=np.uint8)
    for j, img in enumerate(images):
        arr = img.permute(1, 2, 0).cpu().numpy()
        if arr.shape[:2] != (H, W):
            arr = cv2.resize(arr, (W, H))
        normalized_images[j] = (arr * 255).astype(np.uint8)

    predictions["colmap_images"] = normalized_images

    print(f"[OUTPUT WRITING] Filtering points with confidence threshold {conf_threshold}% and stride {stride}...")
    points3D, image_points2D, dense_vertices, dense_colors = filter_and_prepare_points(
        predictions,
        conf_threshold,
        stride=stride,
        dense_max_points_per_frame=max_points_per_frame,
        dense_seed=seed,
    )
    predictions.pop("colmap_images", None)
    predictions.pop("world_points_from_depth", None)
    predictions.pop("world_points", None)
    del normalized_images
    gc.collect()

    # PLY: confidence-filtered dense points. COLMAP points3D.txt remains stride-sub-sampled.
    # Avoid Open3D here so offline servers do not require libGL/X11 system libraries.
    print(f"[OUTPUT WRITING] Writing PLY: {len(dense_vertices)} points")
    from algos.sim3utils import write_ply_header, write_ply_batch
    ply_path = os.path.join(output_dir, "points.ply")
    ply_start = time.perf_counter()
    total_points = len(dense_vertices)
    if total_points:
        print(f"[EXPORT] PLY 0/{total_points} elapsed=0.000000s")
    with open(ply_path, "wb") as ply_f:
        write_ply_header(ply_f, len(dense_vertices))
        batch_size = 1_000_000
        for i in range(0, len(dense_vertices), batch_size):
            write_ply_batch(
                ply_f,
                dense_vertices[i:i+batch_size],
                dense_colors[i:i+batch_size],
            )

            completed = min(i + batch_size, total_points)
            print(f"[EXPORT] PLY {completed}/{total_points} elapsed={time.perf_counter() - ply_start:.6f}s")

    output_to_colmap(predictions, names, output_dir, image_points2D, points3D, format=format)
    print(f"[OUTPUT WRITING] Exported {len(names):,} cameras to COLMAP ({format})")


def restore_predictions_order(predictions):
    """
    Sort the prediction based on image_ids to restore the order of all the attributes
    to the original order.
    """
    image_ids = predictions['image_ids']

    for key in predictions.keys():
        if isinstance(predictions[key], np.ndarray):
            rearrangement = np.argsort(image_ids)
            if predictions[key].shape[0] == rearrangement.shape[0]:
                predictions[key] = predictions[key][rearrangement]


def process_images(image_dir, model_name):
    """Read a flat directory of images in reconstruction order."""
    image_names = sorted(
        os.fspath(path)
        for path in Path(image_dir).iterdir()
        if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )
    if not image_names:
        raise ValueError(f"No images found in {image_dir}")

    print(f"[MAIN] Reading {len(image_names)} RGB images for {model_name} reconstruction")
    images = load_inputs(image_names, model_name)

    print(f"[MAIN] Preprocessed image tensor: {images.shape}")
    
    return images, image_names
