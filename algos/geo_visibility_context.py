"""
Geo-Visibility-Aware Context Construction for large-scale UAV reconstruction.

Implements Stage 1 (Geo-Visibility Relation Modeling, Eq. 1-5) and Stage 2
(Geo-Visibility Context Formation, Eq. 6 + bounded refinement + bidirectional
anchor sharing) from Aero3R (AAAI 2027):
  - Visual Affinity Estimation (Eq. 1): frozen DINOv3 ViT-L/16 patch features
    aggregated into l2-normalized VLAD descriptors.
  - Adaptive Geographic Gating (Eq. 2-4): density-normalized radius
    R = sqrt(k_rho * A_P / (pi * N)), default k_rho = 35.
  - Geo-Visibility Relation Encoding (Eq. 5): sparse graph A with threshold
    tau = 0.20.
  - Local Context Extraction (Eq. 6): Louvain community detection with
    resolution gamma = 4.5.
  - Bounded Context Refinement & Bidirectional Anchor Frame Sharing: per-context
    caps of 123 base images and 25 shared anchors (<= 148 total).

Usage:
  python main.py --scene lfls --eval
  python algos/geo_visibility_context.py <scene> --meta-csv <csv> --img-dir <dir> --cache-prefix <key> --out-json <chunks.json>
"""
import argparse
import hashlib
import json
import os
import warnings
from tempfile import TemporaryDirectory

if __package__:
    from .descriptor_cache import fingerprint, load_array, save_array
    from .model_path import resolve_dinov3_source
    from .pipeline_stage_timing import timing_event
else:
    from descriptor_cache import fingerprint, load_array, save_array
    from model_path import resolve_dinov3_source
    from pipeline_stage_timing import timing_event

timing_event("setup", "start", "imports", console=False)
import time
from contextlib import nullcontext
from pathlib import Path

import community as community_louvain
import networkx as nx
import numpy as np
import pandas as pd
import torch
import torch.multiprocessing as mp
from PIL import Image
from sklearn.cluster import MiniBatchKMeans
from transformers import AutoImageProcessor, AutoModel



# Fixed chunking protocol.
TAU_GRAPH = 0.20
MIN_SIZE = 20
GPS_MERGE_LAMBDA = 0.3
GPS_MERGE_R = 400.0
MIN_OVERLAP = 10
TAU_OV_TIERS = [0.18, 0.14, 0.10]
GPS_FALLBACK_R = 120.0
GPS_FALLBACK_K = 5
MAX_EDGE_OVERLAP = 25
MAX_EXTRA_PER_CHUNK = 25
MAX_CHUNK = 148
BASE_CHUNK_CAP = MAX_CHUNK - MAX_EXTRA_PER_CHUNK
MIN_KEEP_OVERLAP = 3
LOUVAIN_RESOLUTION = 4.5
RANDOM_SEED = 42

DINO_DIR = resolve_dinov3_source()
IMG_SIZE = 448
BATCH_SIZE = int(os.environ.get("CHUNK_DINO_BATCH", "16"))
DINO_GPUS = int(os.environ.get("CHUNK_DINO_GPUS", "1"))
DINO_DTYPE = os.environ.get("CHUNK_DINO_DTYPE", "fp32").lower()
VLAD_K = 64


def parse_args():
    parser = argparse.ArgumentParser("Construct Geo-Visibility Contexts")
    parser.add_argument("scene", help="scene label stored in the output metadata")
    parser.add_argument("--meta-csv", required=True, help="metadata CSV containing image_name and GPS XY")
    parser.add_argument("--img-dir", required=True, help="directory containing scene images")
    parser.add_argument("--cache-prefix", required=True, help="prefix for DINO/VLAD cache files")
    parser.add_argument("--out-json", required=True, help="output chunk JSON")
    parser.add_argument(
        "--stats-json",
        default=None,
        help="optional timing/memory sidecar JSON (telemetry is also embedded in chunks.json)",
    )
    parser.add_argument("--auto-r", action=argparse.BooleanOptionalAction, default=True,
                        help="derive geographic radius R from scene sampling density; use --no-auto-r with --r-graph")
    parser.add_argument("--k-density", type=float, default=35.0,
                        help="expected GPS neighbors inside Auto-R radius")
    parser.add_argument("--tau-graph", type=float, default=TAU_GRAPH,
                        help="visual similarity threshold for the geo-visibility graph")
    parser.add_argument("--area-percentile", type=float, default=0.0,
                        help="percentile margin for GPS area; default 0 uses full bbox")
    parser.add_argument("--resolution", type=float, default=None,
                        help="override Louvain resolution; default is 4.5")
    parser.add_argument("--r-graph", type=float, default=None,
                        help="fixed geographic radius in meters (used with --no-auto-r)")
    parser.add_argument("--random-seed", type=int, default=RANDOM_SEED,
                        help="algorithmic seed for VLAD clustering and Louvain partitioning")
    parser.add_argument("--max-chunk", type=int, default=MAX_CHUNK,
                        help="maximum expanded context size")
    parser.add_argument("--max-extra-per-chunk", type=int, default=MAX_EXTRA_PER_CHUNK,
                        help="maximum anchor frames added to one context")
    parser.add_argument(
        "--dino-dir",
        default=None,
        help="local DINOv3 directory or Hugging Face repo ID (default: local checkpoints or facebook/dinov3-vitl16-pretrain-lvd1689m)",
    )
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def relabel_by_size(labels):
    labels = np.asarray(labels)
    unique = np.unique(labels)
    sizes = np.array([np.sum(labels == x) for x in unique])
    order = unique[np.argsort(-sizes)]
    remap = {int(old): new for new, old in enumerate(order)}
    return np.array([remap[int(x)] for x in labels], dtype=np.int32)


def gps_bbox_area(gps_xy, percentile):
    """Compute horizontal geotag bounding box area A_P (Aero3R Eq. 2)."""
    q = float(np.clip(percentile, 0.0, 49.0))
    x0, x1 = np.percentile(gps_xy[:, 0], [q, 100.0 - q])
    y0, y1 = np.percentile(gps_xy[:, 1], [q, 100.0 - q])
    return max(float(x1 - x0), 1e-6) * max(float(y1 - y0), 1e-6), f"bbox_p{q:.1f}_{100.0-q:.1f}"


def load_metadata(cfg):
    root = Path(cfg["img_dir"])
    if not root.is_dir():
        raise FileNotFoundError(f"Missing image directory: {root}")
    df = pd.read_csv(cfg["meta_csv"], keep_default_na=False, dtype={"image_name": str})
    required = {"image_name", "gps_x_m", "gps_y_m"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing geotag columns: {sorted(missing)}. Use planar coordinates in meters.")
    if len(df) < 2:
        raise ValueError("Reconstruction needs at least two geotagged images")
    frames = df["image_name"].tolist()
    duplicates = df.loc[df.image_name.duplicated(), "image_name"].tolist()
    if duplicates:
        raise ValueError(f"Duplicate image names: {duplicates[:5]}")
    images = {p.name for p in root.iterdir()
              if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}}
    absent = sorted(set(frames) - images)
    extra = sorted(images - set(frames))
    if absent or extra:
        raise ValueError(f"CSV and image directory must match exactly. Missing or unsupported "
                         f"images: {absent[:5]}. Images without geotags: {extra[:5]}")
    coords = df[["gps_x_m", "gps_y_m"]].apply(pd.to_numeric, errors="coerce")
    with np.errstate(over="ignore"):
        gps_xy = coords.to_numpy(dtype=np.float32)
    invalid = ~np.isfinite(gps_xy).all(axis=1)
    if invalid.any():
        raise ValueError(f"Non-finite or missing coordinates for {df.image_name[invalid].tolist()[:5]}")
    if (np.ptp(gps_xy, axis=0) == 0).any():
        warnings.warn("Zero geographic span on at least one axis. Check meter units and adaptive radius.")
    print(f"  {len(frames)} frames")
    print(f"  GPS range x=[{gps_xy[:,0].min():.1f},{gps_xy[:,0].max():.1f}] y=[{gps_xy[:,1].min():.1f},{gps_xy[:,1].max():.1f}]m")
    return df, frames, gps_xy


def cache_paths(prefix, random_seed=RANDOM_SEED):
    cache_dir = Path(os.environ.get("CHUNK_CACHE_DIR", "cache/vlad"))
    cache_dir.mkdir(parents=True, exist_ok=True)
    if not prefix or Path(prefix).name != prefix:
        raise ValueError("cache prefix must be a filename, without directory components")
    seed_suffix = f"_seed{int(random_seed)}"
    return dict(
        patch=str(cache_dir / f"{prefix}_dino_patch.npz"),
        vlad=str(cache_dir / f"{prefix}_vlad_k{VLAD_K}{seed_suffix}.npz"),
        centers=str(cache_dir / f"{prefix}_vlad_centers_k{VLAD_K}{seed_suffix}.npy"),
    )


def prepare_descriptor_cache(cache, args, frames):
    import transformers
    import sklearn
    from PIL import __version__ as pillow_version

    source = args.dino_dir
    if not Path(source).is_dir():
        from huggingface_hub import snapshot_download
        try:
            source = snapshot_download(source, allow_patterns=[
                "config.json", "preprocessor_config.json", "processor_config.json",
                "model*.safetensors", "model.safetensors.index.json",
            ])
        except Exception as exc:
            raise RuntimeError(f"Cannot resolve DINOv3 {source}. Check access, run hf auth login "
                               "or set AERO3R_DINOV3_CKPT to a local directory.") from exc
    settings = dict(size=IMG_SIZE, dtype=DINO_DTYPE, batch=BATCH_SIZE, workers=DINO_GPUS,
                    device=args.device, transformers=transformers.__version__,
                    torch=torch.__version__, pillow=pillow_version)
    key = fingerprint(frames, args.img_dir, source, settings)
    cache["patch_key"] = key
    cache["vlad_key"] = f"{key}:{args.random_seed}:{VLAD_K}:{sklearn.__version__}"
    return source


def _dino_autocast_context(device, dtype_name):
    if not str(device).startswith("cuda"):
        return nullcontext()
    if dtype_name == "fp16":
        return torch.autocast("cuda", dtype=torch.float16)
    if dtype_name == "bf16":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def _extract_dino_range(indices, frames, img_dir, dino_dir, device, batch_size, dtype_name, log_prefix=""):
    total_start = time.perf_counter()
    timing_event("setup", "start", "descriptor_weights")
    model_load_start = time.perf_counter()
    local_only = os.path.isdir(dino_dir)
    proc = AutoImageProcessor.from_pretrained(dino_dir, local_files_only=local_only)
    model = AutoModel.from_pretrained(dino_dir, local_files_only=local_only).to(device).eval()
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)
    model_load_seconds = time.perf_counter() - model_load_start
    timing_event("setup", "end", "descriptor_weights")
    patch_list = []
    total = len(indices)
    image_decode_resize_seconds = 0.0
    processor_seconds = 0.0
    inference_seconds = 0.0
    for start in range(0, total, batch_size):
        batch_indices = indices[start:start + batch_size]
        image_start = time.perf_counter()
        imgs = []
        for i in batch_indices:
            img_path = os.path.join(img_dir, frames[i])
            if not os.path.exists(img_path):
                raise FileNotFoundError(f"missing image: {img_path}")
            imgs.append(Image.open(img_path).convert("RGB").resize((IMG_SIZE, IMG_SIZE)))
        image_decode_resize_seconds += time.perf_counter() - image_start
        processor_start = time.perf_counter()
        inputs = proc(images=imgs, return_tensors="pt").to(device)
        if str(device).startswith("cuda"):
            torch.cuda.synchronize(device)
        processor_seconds += time.perf_counter() - processor_start
        inference_start = time.perf_counter()
        with torch.no_grad(), _dino_autocast_context(device, dtype_name):
            hs = model(**inputs).last_hidden_state
        if str(device).startswith("cuda"):
            torch.cuda.synchronize(device)
        inference_seconds += time.perf_counter() - inference_start
        patch_list.append(hs[:, 1:, :].detach().cpu().float().numpy())
        completed = start + len(batch_indices)
        if start == 0 or completed * 5 // total > start * 5 // total:
            print(
                f"{log_prefix}[{completed}/{total}] "
                f"elapsed={time.perf_counter() - total_start:.2f}s",
                flush=True,
            )
    del model
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    patches = (
        np.concatenate(patch_list, axis=0)
        if patch_list
        else np.empty((0, 0, 0), dtype=np.float32)
    )
    metrics = {
        "wall_time_seconds": time.perf_counter() - total_start,
        "model_load_time_seconds": model_load_seconds,
        "image_decode_resize_time_seconds": image_decode_resize_seconds,
        "processor_time_seconds": processor_seconds,
        "inference_time_seconds": inference_seconds,
    }
    return patches, metrics


def _dino_worker(rank, device_id, indices, frames, img_dir, dino_dir, batch_size, dtype_name, shard_path, index_path, queue):
    metrics = None
    try:
        torch.set_num_threads(1)
        if torch.cuda.is_available():
            torch.cuda.set_device(device_id)
            torch.cuda.reset_peak_memory_stats(device_id)
            torch.cuda.synchronize(device_id)
        device = f"cuda:{device_id}" if torch.cuda.is_available() else "cpu"
        print(f"[DINO worker {rank}] device={device} frames={len(indices)} batch={batch_size} dtype={dtype_name}", flush=True)
        patches, metrics = _extract_dino_range(
            indices, frames, img_dir, dino_dir, device, batch_size, dtype_name,
            log_prefix=f"[DINO worker {rank}] ",
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize(device_id)
            metrics["peak_gpu_memory_mib"] = (
                torch.cuda.max_memory_allocated(device_id) / (1024 ** 2)
            )
        else:
            metrics["peak_gpu_memory_mib"] = 0.0
        np.save(shard_path, patches)
        json.dump([int(i) for i in indices], open(index_path, "w"))
        queue.put((rank, None, metrics))
    except Exception as exc:
        queue.put((rank, repr(exc), metrics))


def _extract_dino_patches_multi_gpu(frames, img_dir, cache, dino_dir, batch_size, dtype_name, num_gpus, telemetry=None):
    available = torch.cuda.device_count() if torch.cuda.is_available() else 0
    num_workers = min(max(int(num_gpus), 1), max(available, 1), len(frames))
    if num_workers <= 1:
        return None

    cache_dir = Path(cache["patch"]).parent
    with TemporaryDirectory(dir=cache_dir) as scratch:
        cache_dir = Path(scratch)
        stem = Path(cache["patch"]).stem
        print(f"Extracting DINO patches with {num_workers} GPUs, batch={batch_size}, dtype={dtype_name}")

        all_indices = np.arange(len(frames))
        shards = [all_indices[r::num_workers].tolist() for r in range(num_workers)]
        ctx = mp.get_context("spawn")
        queue = ctx.Queue()
        procs = []
        shard_paths = []
        index_paths = []
        for rank, indices in enumerate(shards):
            shard_path = str(cache_dir / f"{stem}.shard{rank}.npy")
            index_path = str(cache_dir / f"{stem}.shard{rank}.indices.json")
            shard_paths.append(shard_path)
            index_paths.append(index_path)
            p = ctx.Process(
                target=_dino_worker,
                args=(rank, rank, indices, frames, img_dir, dino_dir, batch_size, dtype_name, shard_path, index_path, queue),
            )
            p.daemon = False
            p.start()
            procs.append(p)

        errors = []
        worker_metrics = {}
        for _ in procs:
            rank, err, metrics = queue.get()
            if err is not None:
                errors.append((rank, err))
            elif metrics is not None:
                worker_metrics[int(rank)] = metrics
        for p in procs:
            p.join()
        for p in procs:
            if p.exitcode != 0:
                errors.append(("process", f"exitcode={p.exitcode}"))
        if errors:
            raise RuntimeError(f"DINO multi-GPU extraction failed: {errors}")

        patches = None
        for shard_path, index_path in zip(shard_paths, index_paths):
            idx = np.array(json.load(open(index_path)), dtype=np.int64)
            shard = np.load(shard_path)
            if patches is None:
                patches = np.empty((len(frames), shard.shape[1], shard.shape[2]), dtype=np.float32)
            patches[idx] = shard
    save_array(cache["patch"], cache["patch_key"], patches)
    print(f"Saved patches {patches.shape} -> {cache['patch']}")
    if telemetry is not None:
        compute_times = [
            item["wall_time_seconds"] - item["image_decode_resize_time_seconds"]
            for item in worker_metrics.values()
        ]
        telemetry.update({
            "dino_num_workers": num_workers,
            "dino_worker_metrics": {str(k): v for k, v in sorted(worker_metrics.items())},
            "dino_peak_gpu_memory_mib": max(
                (item["peak_gpu_memory_mib"] for item in worker_metrics.values()),
                default=0.0,
            ),
            "dino_compute_time_excluding_image_io_seconds": max(compute_times, default=0.0),
        })
    return patches


def extract_dino_patches(frames, img_dir, cache, dino_dir, device, telemetry=None):
    stage_start = time.perf_counter()
    patches = load_array(cache["patch"], cache["patch_key"], len(frames), 3)
    if patches is not None:
        print(f"Loading cached DINO patches: {cache['patch']}")
        if telemetry is not None:
            telemetry.update({
                "dino_cache_hit": True,
                "dino_wall_time_seconds": time.perf_counter() - stage_start,
                "dino_compute_time_excluding_image_io_seconds": 0.0,
                "dino_peak_gpu_memory_mib": 0.0,
                "dino_num_workers": 0,
            })
        return patches

    batch_size = int(os.environ.get("CHUNK_DINO_BATCH", str(BATCH_SIZE)))
    num_gpus = int(os.environ.get("CHUNK_DINO_GPUS", str(DINO_GPUS)))
    dtype_name = os.environ.get("CHUNK_DINO_DTYPE", DINO_DTYPE).lower()
    print(f"[DINOv3] Read and resize RGB images to {IMG_SIZE}x{IMG_SIZE} for context descriptors")

    if num_gpus > 1:
        patches = _extract_dino_patches_multi_gpu(
            frames, img_dir, cache, dino_dir, batch_size, dtype_name, num_gpus,
            telemetry=telemetry,
        )
        if patches is not None:
            if telemetry is not None:
                telemetry["dino_cache_hit"] = False
                telemetry["dino_wall_time_seconds"] = time.perf_counter() - stage_start
            return patches

    print(f"Extracting DINO patches for {len(frames)} frames on {device}, batch={batch_size}, dtype={dtype_name}")
    if str(device).startswith("cuda"):
        cuda_device = torch.device(device)
        cuda_index = cuda_device.index
        if cuda_index is None:
            cuda_index = torch.cuda.current_device()
        torch.cuda.set_device(cuda_index)
        try:
            torch.cuda.reset_peak_memory_stats(cuda_index)
        except RuntimeError:
            torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    patches, metrics = _extract_dino_range(
        list(range(len(frames))), frames, img_dir, dino_dir, device, batch_size, dtype_name
    )
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
        peak_gpu_memory_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)
    else:
        peak_gpu_memory_mib = 0.0
    save_array(cache["patch"], cache["patch_key"], patches)
    print(f"Saved patches {patches.shape} -> {cache['patch']}")
    if telemetry is not None:
        telemetry.update({
            "dino_cache_hit": False,
            "dino_wall_time_seconds": time.perf_counter() - stage_start,
            "dino_compute_time_excluding_image_io_seconds": (
                metrics["wall_time_seconds"] - metrics["image_decode_resize_time_seconds"]
            ),
            "dino_peak_gpu_memory_mib": peak_gpu_memory_mib,
            "dino_num_workers": 1,
            "dino_worker_metrics": {"0": {**metrics, "peak_gpu_memory_mib": peak_gpu_memory_mib}},
        })
    return patches


def compute_vlad(frames, patches, cache, random_seed=RANDOM_SEED, telemetry=None):
    stage_start = time.perf_counter()
    print(f"Computing VLAD K={VLAD_K}")
    flat = patches.reshape(-1, patches.shape[-1])
    rng = np.random.RandomState(random_seed)
    sub = rng.choice(len(flat), min(300_000, len(flat)), replace=False)
    km = MiniBatchKMeans(
        n_clusters=VLAD_K,
        random_state=random_seed,
        batch_size=4096,
        n_init=3,
    )
    km.fit(flat[sub])
    centers = km.cluster_centers_
    np.save(cache["centers"], centers)
    print(f"[VLAD] Fitted {len(centers)} centers in {time.perf_counter() - stage_start:.2f}s")

    n, _, dim = patches.shape
    vlad_raw = np.zeros((n, VLAD_K * dim), dtype=np.float32)
    for i in range(n):
        desc = patches[i]
        assign = np.linalg.norm(desc[:, None, :] - centers[None, :, :], axis=-1).argmin(1)
        for k in range(VLAD_K):
            mask = assign == k
            if mask.any():
                block = (desc[mask] - centers[k]).sum(0)
                norm = np.linalg.norm(block)
                if norm > 1e-8:
                    block = block / norm
                vlad_raw[i, k * dim:(k + 1) * dim] = block
        completed = i + 1
        if completed == 1 or completed * 5 // n > i * 5 // n:
            print(f"[VLAD] {completed}/{n} elapsed={time.perf_counter() - stage_start:.2f}s", flush=True)
    vlad = vlad_raw / np.linalg.norm(vlad_raw, axis=1, keepdims=True).clip(min=1e-8)
    save_array(cache["vlad"], cache["vlad_key"], vlad)
    print(f"Saved VLAD {vlad.shape} -> {cache['vlad']}")
    if telemetry is not None:
        telemetry.update({
            "vlad_cache_hit": False,
            "vlad_time_seconds": time.perf_counter() - stage_start,
        })
    return vlad


def load_cached_vlad(frames, cache, telemetry=None):
    """Load a valid final descriptor cache without materializing DINO patches."""
    stage_start = time.perf_counter()
    vlad = load_array(cache["vlad"], cache["vlad_key"], len(frames), 2)
    if vlad is None or vlad.shape[1] % VLAD_K:
        return None
    print(f"Loading cached VLAD directly: {vlad.shape} from {cache['vlad']}")
    if telemetry is not None:
        telemetry.update({
            "dino_cache_hit": True,
            "dino_stage_skipped_due_to_vlad_cache": True,
            "dino_wall_time_seconds": 0.0,
            "dino_compute_time_excluding_image_io_seconds": 0.0,
            "dino_peak_gpu_memory_mib": 0.0,
            "dino_num_workers": 0,
            "vlad_cache_hit": True,
            "vlad_time_seconds": time.perf_counter() - stage_start,
        })
    return vlad


def merge_small(labels, graph, gps_xy, vlad, max_size=None):
    labels = relabel_by_size(labels)

    def center(lbl):
        idx = np.where(labels == lbl)[0]
        return gps_xy[idx].mean(0) if len(idx) else np.zeros(2)

    def mean_vlad(lbl):
        if vlad is None:
            return None
        idx = np.where(labels == lbl)[0]
        vec = vlad[idx].mean(0) if len(idx) else np.zeros(vlad.shape[1])
        return vec / max(np.linalg.norm(vec), 1e-8)

    def visual_score(a, b):
        return 0.0 if a is None or b is None else float(a @ b)

    changed = True
    while changed:
        changed = False
        counts = np.bincount(labels)
        small = [i for i, count in enumerate(counts) if 0 < count < MIN_SIZE]
        for small_label in small:
            small_idx = np.where(labels == small_label)[0]
            small_center = center(small_label)
            small_vlad = mean_vlad(small_label)
            neighbor_labels = set()
            for frame_idx in small_idx:
                for _, neighbor in graph.edges(int(frame_idx)):
                    label = int(labels[neighbor])
                    if label != small_label:
                        neighbor_labels.add(label)
            if max_size is not None:
                neighbor_labels = {
                    label for label in neighbor_labels
                    if len(small_idx) + np.sum(labels == label) <= max_size
                }
            if not neighbor_labels:
                candidates = [
                    int(label) for label in np.unique(labels)
                    if label != small_label and np.sum(labels == label) > 0
                ]
                if max_size is not None:
                    candidates = [
                        label for label in candidates
                        if len(small_idx) + np.sum(labels == label) <= max_size
                    ]
                center_distances = {
                    label: np.linalg.norm(center(label) - small_center)
                    for label in candidates
                }
                neighbor_labels = {
                    label for label, distance in center_distances.items()
                    if distance <= GPS_MERGE_R
                } or set(candidates)
            if not neighbor_labels:
                continue
            center_distances = {
                label: np.linalg.norm(center(label) - small_center)
                for label in neighbor_labels
            }
            max_distance = max(center_distances.values()) if center_distances else 1.0
            best_label, best_score = -1, -1e9
            for neighbor_label in sorted(neighbor_labels):
                score = (
                    visual_score(small_vlad, mean_vlad(neighbor_label))
                    - GPS_MERGE_LAMBDA
                    * center_distances[neighbor_label]
                    / max(max_distance, 1.0)
                )
                if score > best_score:
                    best_label, best_score = neighbor_label, score
            if best_label >= 0:
                old_size = int(np.sum(labels == best_label))
                labels[small_idx] = best_label
                print(
                    f"  Merge {small_label} (n={len(small_idx)}) -> {best_label} "
                    f"(score={best_score:.3f}, size {old_size}->{np.sum(labels == best_label)})"
                )
                labels = relabel_by_size(labels)
                changed = True
                break
    return relabel_by_size(labels)


def _split_tree_nodes(tree, nodes, max_size):
    """Recursively cut a tree into deterministic, connected, size-bounded groups."""
    nodes = set(int(node) for node in nodes)
    if len(nodes) <= max_size:
        return [sorted(nodes)]

    subtree = tree.subgraph(nodes)
    root = min(nodes)
    parent = {root: None}
    order = []
    stack = [root]
    while stack:
        node = stack.pop()
        order.append(node)
        for neighbor in sorted(subtree.neighbors(node), reverse=True):
            if neighbor not in parent:
                parent[neighbor] = node
                stack.append(neighbor)

    descendants = {node: {node} for node in nodes}
    for node in reversed(order[1:]):
        descendants[parent[node]].update(descendants[node])

    # Prefer the minimum feasible number of balanced groups.  A valid first
    # group must fit the cap and leave enough aggregate capacity for the
    # remaining groups.  Both sides of every tree edge are connected.
    num_groups = int(np.ceil(len(nodes) / max_size))
    target_size = len(nodes) / num_groups
    feasible = []
    fallback = []
    for child in order[1:]:
        side = descendants[child]
        edge_weight = float(subtree[parent[child]][child].get("weight", 0.0))
        edge_id = (min(parent[child], child), max(parent[child], child))
        for candidate in (set(side), nodes - side):
            candidate_size = len(candidate)
            remaining_size = len(nodes) - candidate_size
            fallback_key = (
                max(candidate_size, remaining_size),
                abs(candidate_size - remaining_size),
                edge_weight,
                edge_id,
            )
            fallback.append((fallback_key, candidate))
            if (
                candidate_size <= max_size
                and remaining_size <= (num_groups - 1) * max_size
            ):
                feasible_key = (
                    abs(candidate_size - target_size),
                    -candidate_size,
                    edge_weight,
                    edge_id,
                )
                feasible.append((feasible_key, candidate))
    if not fallback:
        raise RuntimeError("Cannot split an oversized tree without a cut edge.")

    if feasible:
        _, left = min(feasible, key=lambda item: item[0])
        right = nodes - left
        return [sorted(left)] + _split_tree_nodes(tree, right, max_size)

    # Some tree topologies (e.g. a star) cannot realize ceil(n / cap)
    # connected groups. Fall back to a deterministic balanced cut.
    _, left = min(fallback, key=lambda item: item[0])
    right = nodes - left
    return _split_tree_nodes(tree, left, max_size) + _split_tree_nodes(tree, right, max_size)


def split_oversized_communities(labels, graph, max_size):
    """Split oversized labels along deterministic maximum-spanning-tree cuts."""
    if max_size <= 0:
        raise ValueError("max_size must be positive")
    labels = relabel_by_size(labels)
    groups = []
    for label in sorted(np.unique(labels)):
        community_nodes = sorted(np.where(labels == label)[0].tolist())
        induced = graph.subgraph(community_nodes)
        components = sorted(
            (sorted(component) for component in nx.connected_components(induced)),
            key=lambda component: (component[0], len(component)),
        )
        for component in components:
            if len(component) <= max_size:
                groups.append(component)
                continue
            tree = nx.maximum_spanning_tree(
                induced.subgraph(component), weight="weight", algorithm="kruskal"
            )
            split_groups = _split_tree_nodes(tree, component, max_size)
            print(
                f"  Split label {int(label)} component n={len(component)} "
                f"-> {[len(group) for group in split_groups]}"
            )
            groups.extend(split_groups)

    new_labels = np.full(len(labels), -1, dtype=np.int32)
    for new_label, group in enumerate(groups):
        new_labels[group] = new_label
    if np.any(new_labels < 0):
        raise AssertionError("BUG: oversized-community split dropped frames")
    return relabel_by_size(new_labels)


def build_geo_visibility_graph(sim, gdist, r_graph, tau_graph=TAU_GRAPH):
    """Encode geo-visibility relations A (Aero3R Eq. 4-5) into a sparse graph."""
    n = gdist.shape[0]
    if gdist.shape != (n, n) or sim.shape != (n, n):
        raise ValueError("sim and gdist must be square matrices with matching shapes")

    mask = (sim >= tau_graph) & (gdist <= r_graph)
    rows, cols = np.where(np.triu(mask, k=1))
    graph = nx.Graph()
    graph.add_nodes_from(range(n))
    for row, col in zip(rows, cols):
        graph.add_edge(int(row), int(col), weight=float(sim[row, col]))
    return graph, rows, cols


def build_geo_visibility_contexts(args):
    timing_event("organization", "start", "contexts")
    context_start = time.perf_counter()
    telemetry = {
        "schema_version": 1,
        "scene": args.scene,
        "output_chunks_json": str(Path(args.out_json).expanduser().resolve()),
    }
    cfg = {
        "meta_csv": args.meta_csv,
        "img_dir": args.img_dir,
    }
    args.dino_dir = resolve_dinov3_source(args.dino_dir)
    out_json = args.out_json
    cache = cache_paths(args.cache_prefix, args.random_seed)

    print(f"Scene: {args.scene}")
    print(f"  images: {cfg['img_dir']}")
    print(f"  meta:   {cfg['meta_csv']}")
    metadata_start = time.perf_counter()
    df, frames, gps_xy = load_metadata(cfg)
    telemetry["metadata_time_seconds"] = time.perf_counter() - metadata_start
    n = len(frames)
    n2fi = {name: i for i, name in enumerate(frames)}

    max_chunk = int(args.max_chunk)
    max_extra_per_chunk = int(args.max_extra_per_chunk)
    if max_chunk <= 0:
        raise ValueError("max_chunk must be positive")
    if max_extra_per_chunk < 0 or max_extra_per_chunk >= max_chunk:
        raise ValueError("max_extra_per_chunk must satisfy 0 <= extra < max_chunk")
    base_chunk_cap = max_chunk - max_extra_per_chunk
    if base_chunk_cap < MIN_SIZE:
        raise ValueError(
            f"base context cap {base_chunk_cap} is smaller than MIN_SIZE={MIN_SIZE}"
        )

    # Stage 1: Adaptive Geographic Gating (Aero3R Eq. 2-3).
    r_graph = float(args.r_graph if args.r_graph is not None else 100.0)
    area = None
    area_mode = None
    if args.auto_r:
        area, area_mode = gps_bbox_area(gps_xy, args.area_percentile)
        r_graph = float(np.sqrt(args.k_density * area / (np.pi * max(n, 1))))
        print(f"Auto-R: k_density={args.k_density:g}, area={area:.1f}m^2 ({area_mode}), R={r_graph:.2f}m")
    else:
        print(f"Fixed-R: R={r_graph:.2f}m")

    resolution = float(args.resolution if args.resolution is not None else LOUVAIN_RESOLUTION)
    tau_graph = float(args.tau_graph)
    if not 0.0 <= tau_graph <= 1.0:
        raise ValueError("tau_graph must lie in [0, 1]")
    print(
        f"tau={tau_graph}, resolution={resolution}, base_cap={base_chunk_cap}, "
        f"max_chunk={max_chunk}, max_extra={max_extra_per_chunk}"
    )

    dino_source = prepare_descriptor_cache(cache, args, frames)
    vlad = load_cached_vlad(frames, cache, telemetry=telemetry)
    if vlad is None:
        patches = extract_dino_patches(
            frames, cfg["img_dir"], cache, dino_source, args.device, telemetry=telemetry
        )
        vlad = compute_vlad(
            frames,
            patches,
            cache,
            random_seed=args.random_seed,
            telemetry=telemetry,
        )
        del patches

    print(
        f"[TIME] DINO elapsed={telemetry.get('dino_wall_time_seconds', 0.0):.2f}s "
        f"VLAD elapsed={telemetry['vlad_time_seconds']:.2f}s "
        f"VLAD cache hit={telemetry['vlad_cache_hit']}"
    )

    graph_start = time.perf_counter()
    timing_event("context", "start", "graph", record=False)
    print("[CONTEXT] Computing pairwise geographic distances", flush=True)
    gdist = np.sqrt(((gps_xy[:, None, :] - gps_xy[None, :, :]) ** 2).sum(-1)).astype(np.float32)
    np.fill_diagonal(gdist, np.inf)

    # Stage 1: Visual Affinity Estimation (Eq. 1) and Geo-Visibility Relation Encoding (Eq. 4-5).
    print("Building pairwise VLAD similarity and GPS distances")
    sim = (vlad @ vlad.T).astype(np.float32)
    np.fill_diagonal(sim, 0.0)

    print(f"Building geo-visibility graph (tau={tau_graph}, R={r_graph:.2f}m)")
    graph, anchor_rows, anchor_cols = build_geo_visibility_graph(
        sim, gdist, r_graph, tau_graph
    )
    print(f"  graph: nodes={graph.number_of_nodes()} edges={graph.number_of_edges()}")
    telemetry["graph_construction_time_seconds"] = time.perf_counter() - graph_start
    timing_event("context", "end", "graph", record=False)

    # Stage 2: Local Context Extraction via Louvain (Eq. 6) and Bounded Context Refinement.
    partition_start = time.perf_counter()
    print(f"Running Louvain partition (seed={args.random_seed})")
    timing_event("context", "start", "partition", record=False)
    part = community_louvain.best_partition(
        graph,
        weight="weight",
        resolution=resolution,
        random_state=args.random_seed,
    )
    labels = relabel_by_size(np.array([part[i] for i in range(n)]))
    timing_event("context", "end", "partition", record=False)
    print(f"  raw communities={len(np.bincount(labels))} sizes={sorted(np.bincount(labels), reverse=True)}")

    labels = merge_small(labels, graph, gps_xy, vlad)
    sizes = np.bincount(labels)
    print(
        f"After consolidation: communities={len(sizes)} "
        f"min={sizes.min()} max={sizes.max()} mean={sizes.mean():.1f}"
    )

    labels = split_oversized_communities(labels, graph, base_chunk_cap)
    labels = merge_small(labels, graph, gps_xy, vlad, max_size=base_chunk_cap)
    sizes = np.bincount(labels)
    if sizes.max() > base_chunk_cap:
        raise AssertionError(
            f"BUG: base community size {sizes.max()} exceeds cap {base_chunk_cap}"
        )
    print(
        f"After bounded split/merge: communities={len(sizes)} "
        f"min={sizes.min()} max={sizes.max()} mean={sizes.mean():.1f}"
    )
    telemetry["partition_consolidation_time_seconds"] = (
        time.perf_counter() - partition_start
    )
    print(f"[TIME] Partition and refinement elapsed={telemetry['partition_consolidation_time_seconds']:.2f}s")

    chunks = {int(c): [frames[i] for i in np.where(labels == c)[0]] for c in range(len(sizes))}
    chunks_set = {c: set(v) for c, v in chunks.items()}
    assert set().union(*map(set, chunks.values())) == set(frames), "BUG: dropped frames before expansion"

    adj_pairs = set()
    for row, col in zip(anchor_rows, anchor_cols):
        a, b = int(labels[row]), int(labels[col])
        if a != b:
            adj_pairs.add((min(a, b), max(a, b)))
    print(f"Adjacent chunk pairs: {len(adj_pairs)}")

    extra = {c: 0 for c in chunks}
    adjacency = {str(c): {} for c in chunks}
    fallback_edges = []

    # Stage 2: Bidirectional Anchor Frame Sharing within the per-context anchor budget.
    anchor_start = time.perf_counter()
    print(f"Anchor-preserving expansion (MIN_OVERLAP={MIN_OVERLAP}, tiers={TAU_OV_TIERS})")
    pair_count = len(adj_pairs)
    if pair_count:
        print(f"[ANCHORS] 0/{pair_count} pairs elapsed=0.000000s")
    for processed, (p, q) in enumerate(sorted(adj_pairs)):
        if processed and (processed == 1 or processed * 5 // pair_count > (processed - 1) * 5 // pair_count):
            print(
                f"[ANCHORS] {processed}/{pair_count} pairs elapsed={time.perf_counter() - anchor_start:.6f}s",
                flush=True,
            )
        p_fi = np.array([n2fi[f] for f in chunks[p] if f in n2fi])
        q_fi = np.array([n2fi[f] for f in chunks[q] if f in n2fi])
        if len(p_fi) == 0 or len(q_fi) == 0:
            continue
        dist_pq = gdist[np.ix_(p_fi, q_fi)]
        gps_ok = dist_pq <= r_graph

        from_p, from_q = [], []
        sim_pq = sim[np.ix_(p_fi, q_fi)]
        for tau in TAU_OV_TIERS:
            masked = np.where((sim_pq >= tau) & gps_ok, sim_pq, -1.0)
            best_p = masked.max(axis=1)
            cand_p = np.where(best_p >= tau)[0]
            cand_p = cand_p[np.argsort(-best_p[cand_p])[:MAX_EDGE_OVERLAP]]
            best_q = masked.max(axis=0)
            cand_q = np.where(best_q >= tau)[0]
            cand_q = cand_q[np.argsort(-best_q[cand_q])[:MAX_EDGE_OVERLAP]]
            from_p = [chunks[p][i] for i in cand_p]
            from_q = [chunks[q][i] for i in cand_q]
            if len(set(from_p) | set(from_q)) >= MIN_OVERLAP:
                break

        if len(set(from_p) | set(from_q)) < MIN_OVERLAP:
            md_p = dist_pq.min(axis=1)
            cg_p = np.where(md_p <= GPS_FALLBACK_R)[0]
            cg_p = cg_p[np.argsort(md_p[cg_p])[:GPS_FALLBACK_K]]
            md_q = dist_pq.min(axis=0)
            cg_q = np.where(md_q <= GPS_FALLBACK_R)[0]
            cg_q = cg_q[np.argsort(md_q[cg_q])[:GPS_FALLBACK_K]]
            new_p = [chunks[p][i] for i in cg_p if chunks[p][i] not in set(from_p)]
            new_q = [chunks[q][i] for i in cg_q if chunks[q][i] not in set(from_q)]
            from_p += new_p
            from_q += new_q
            if new_p or new_q:
                fallback_edges.append((p, q))

        added_p2q, added_q2p = [], []
        for f in from_p:
            if (f not in chunks_set[q] and extra[q] < max_extra_per_chunk
                    and len(added_p2q) < MAX_EDGE_OVERLAP and len(chunks[q]) < max_chunk):
                chunks[q].append(f)
                chunks_set[q].add(f)
                extra[q] += 1
                added_p2q.append(f)
        for f in from_q:
            if (f not in chunks_set[p] and extra[p] < max_extra_per_chunk
                    and len(added_q2p) < MAX_EDGE_OVERLAP and len(chunks[p]) < max_chunk):
                chunks[p].append(f)
                chunks_set[p].add(f)
                extra[p] += 1
                added_q2p.append(f)

        shared = sorted(set(added_p2q) | set(added_q2p) | (chunks_set[p] & chunks_set[q]))
        p_n2i = {f: i for i, f in enumerate(chunks[p])}
        q_n2i = {f: i for i, f in enumerate(chunks[q])}
        shared = [f for f in shared if f in p_n2i and f in q_n2i]
        if not shared:
            continue
        poi = [p_n2i[f] for f in shared]
        qoi = [q_n2i[f] for f in shared]
        adjacency[str(p)][str(q)] = {"shared_frames": shared, "parent_overlap_indices": poi, "child_overlap_indices": qoi}
        adjacency[str(q)][str(p)] = {"shared_frames": shared, "parent_overlap_indices": qoi, "child_overlap_indices": poi}

    if pair_count:
        print(f"[ANCHORS] {pair_count}/{pair_count} pairs elapsed={time.perf_counter() - anchor_start:.6f}s")

    removed = 0
    for p in list(adjacency):
        for q in list(adjacency[p]):
            if len(adjacency[p][q]["shared_frames"]) < MIN_KEEP_OVERLAP:
                del adjacency[p][q]
                removed += 1
    print(f"Removed {removed} directed edges with overlap < {MIN_KEEP_OVERLAP}")

    # Safety bridge for disconnected overlap components (dormant when connected).
    connectivity_fallback_edges = []

    def _overlap_components():
        neighbors = {c: set() for c in chunks}
        for p, targets in adjacency.items():
            p_int = int(p)
            for q, edge in targets.items():
                q_int = int(q)
                if edge.get("shared_frames"):
                    neighbors[p_int].add(q_int)
                    neighbors[q_int].add(p_int)
        remaining = set(chunks)
        components = []
        while remaining:
            seed = min(remaining)
            stack = [seed]
            component = set()
            while stack:
                current = stack.pop()
                if current in component:
                    continue
                component.add(current)
                stack.extend(neighbors[current] - component)
            remaining -= component
            components.append(component)
        return components

    def _add_geographic_bridge(p, q):
        p_fi = np.array([n2fi[f] for f in chunks[p] if f in n2fi])
        q_fi = np.array([n2fi[f] for f in chunks[q] if f in n2fi])
        if len(p_fi) == 0 or len(q_fi) == 0:
            return False
        dist_pq = gdist[np.ix_(p_fi, q_fi)]
        nearest_p = np.argsort(dist_pq.min(axis=1), kind="stable")[:GPS_FALLBACK_K]
        nearest_q = np.argsort(dist_pq.min(axis=0), kind="stable")[:GPS_FALLBACK_K]
        from_p = [chunks[p][i] for i in nearest_p]
        from_q = [chunks[q][i] for i in nearest_q]

        added_p2q, added_q2p = [], []
        for relax_extra in (False, True):
            for f in from_p:
                within_q_extra = relax_extra or extra[q] < max_extra_per_chunk
                if f not in chunks_set[q] and within_q_extra and len(chunks[q]) < max_chunk:
                    chunks[q].append(f)
                    chunks_set[q].add(f)
                    extra[q] += 1
                    added_p2q.append(f)
            for f in from_q:
                within_p_extra = relax_extra or extra[p] < max_extra_per_chunk
                if f not in chunks_set[p] and within_p_extra and len(chunks[p]) < max_chunk:
                    chunks[p].append(f)
                    chunks_set[p].add(f)
                    extra[p] += 1
                    added_q2p.append(f)
            shared_so_far = (set(added_p2q) | set(added_q2p) | (chunks_set[p] & chunks_set[q]))
            if len(shared_so_far) >= MIN_KEEP_OVERLAP:
                break

        shared = sorted(
            set(added_p2q) | set(added_q2p) | (chunks_set[p] & chunks_set[q])
        )
        p_n2i = {f: i for i, f in enumerate(chunks[p])}
        q_n2i = {f: i for i, f in enumerate(chunks[q])}
        shared = [f for f in shared if f in p_n2i and f in q_n2i]
        if len(shared) < MIN_KEEP_OVERLAP:
            return False
        poi = [p_n2i[f] for f in shared]
        qoi = [q_n2i[f] for f in shared]
        adjacency[str(p)][str(q)] = {
            "shared_frames": shared,
            "parent_overlap_indices": poi,
            "child_overlap_indices": qoi,
        }
        adjacency[str(q)][str(p)] = {
            "shared_frames": shared,
            "parent_overlap_indices": qoi,
            "child_overlap_indices": poi,
        }
        return True

    while True:
        components = _overlap_components()
        if len(components) <= 1:
            break
        best = None
        for left_index, left in enumerate(components):
            for right in components[left_index + 1:]:
                for p in sorted(left):
                    p_fi = np.array([n2fi[f] for f in chunks[p] if f in n2fi])
                    for q in sorted(right):
                        q_fi = np.array([n2fi[f] for f in chunks[q] if f in n2fi])
                        if len(p_fi) == 0 or len(q_fi) == 0:
                            continue
                        distance = float(gdist[np.ix_(p_fi, q_fi)].min())
                        candidate = (distance, p, q)
                        if best is None or candidate < best:
                            best = candidate
        if best is None or not _add_geographic_bridge(best[1], best[2]):
            break
        connectivity_fallback_edges.append((best[1], best[2]))

    if connectivity_fallback_edges:
        print(
            "Connectivity fallback bridges used: "
            f"{len(connectivity_fallback_edges)}"
        )

    chunk_sizes = [len(chunks[c]) for c in sorted(chunks)]
    overlaps = [len(e["shared_frames"]) for nbrs in adjacency.values() for e in nbrs.values()]
    print(f"Chunk sizes: min={min(chunk_sizes)} max={max(chunk_sizes)} mean={np.mean(chunk_sizes):.1f}")
    if overlaps:
        print(f"Overlap/edge: min={min(overlaps)} mean={np.mean(overlaps):.1f} max={max(overlaps)}")
    print(f"Directed edges: {sum(len(v) for v in adjacency.values())}")
    print(f"GPS fallback used: {len(fallback_edges)} edges")
    telemetry["anchor_expansion_time_seconds"] = time.perf_counter() - anchor_start

    print(f"[TIME] Anchor expansion elapsed={telemetry['anchor_expansion_time_seconds']:.2f}s")

    assert set().union(*map(set, chunks.values())) == set(frames), "BUG: dropped frames after expansion"
    if max(map(len, chunks.values())) > max_chunk:
        raise AssertionError(f"BUG: expanded context exceeds max_chunk={max_chunk}")

    output = {
        "chunks": {str(k): v for k, v in chunks.items()},
        "adjacency": adjacency,
        "meta": {
            "scene": args.scene,
            "method": "geo_visibility_context",
            "random_seed": int(args.random_seed),
            "num_frames": n,
            "num_chunks": len(chunks),
            "auto_r": bool(args.auto_r),
            "k_density": args.k_density,
            "area_percentile": args.area_percentile,
            "gps_area": area,
            "gps_area_mode": area_mode,
            "tau_graph": tau_graph,
            "R_graph": r_graph,
            "graph_edges": graph.number_of_edges(),
            "resolution": resolution,
            "min_size": MIN_SIZE,
            "gps_merge_lambda": GPS_MERGE_LAMBDA,
            "gps_merge_r": GPS_MERGE_R,
            "min_overlap": MIN_OVERLAP,
            "tau_ov_tiers": TAU_OV_TIERS,
            "gps_fallback_r": GPS_FALLBACK_R,
            "gps_fallback_k": GPS_FALLBACK_K,
            "connectivity_fallback_edges": len(connectivity_fallback_edges),
            "max_edge_overlap": MAX_EDGE_OVERLAP,
            "max_extra_per_chunk": max_extra_per_chunk,
            "base_chunk_cap": base_chunk_cap,
            "max_chunk": max_chunk,
            "min_keep_overlap": MIN_KEEP_OVERLAP,
            "dino_model": args.dino_dir,
            "dino_image_size": IMG_SIZE,
            "vlad_k": VLAD_K,
            "chunk_sizes": chunk_sizes,
            "total_frame_assignments": int(sum(chunk_sizes)),
            "duplication_ratio": float(sum(chunk_sizes) / max(n, 1)),
        },
    }
    stats_json = Path(args.stats_json) if args.stats_json else None
    telemetry["num_frames"] = n
    telemetry["num_chunks"] = len(chunks)
    telemetry["context_wall_time_seconds"] = time.perf_counter() - context_start
    worker_metrics = telemetry.get("dino_worker_metrics", {})
    image_io_critical_path = max(
        (
            float(metrics.get("image_decode_resize_time_seconds", 0.0))
            for metrics in worker_metrics.values()
        ),
        default=0.0,
    )
    model_load_critical_path = max(
        (
            float(metrics.get("model_load_time_seconds", 0.0))
            for metrics in worker_metrics.values()
        ),
        default=0.0,
    )
    telemetry["descriptor_image_io_critical_path_seconds"] = image_io_critical_path
    telemetry["descriptor_model_load_critical_path_seconds"] = model_load_critical_path
    telemetry["context_compute_time_excluding_image_io_seconds"] = max(
        telemetry["context_wall_time_seconds"] - image_io_critical_path,
        0.0,
    )
    telemetry["context_algorithm_time_seconds"] = max(
        telemetry["context_wall_time_seconds"]
        - image_io_critical_path
        - model_load_critical_path,
        0.0,
    )
    telemetry["peak_gpu_memory_mib"] = float(
        telemetry.get("dino_peak_gpu_memory_mib", 0.0)
    )
    # Persist telemetry inside chunks.json metadata (and optional explicit sidecar).
    output["meta"]["telemetry"] = telemetry
    serialization_start = time.perf_counter()
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2)
    telemetry["chunk_serialization_time_seconds"] = (
        time.perf_counter() - serialization_start
    )
    print(f"Saved -> {out_json}")
    if stats_json is not None:
        with open(out_json, "rb") as handle:
            telemetry["chunks_sha256"] = hashlib.sha256(handle.read()).hexdigest()
        stats_json.parent.mkdir(parents=True, exist_ok=True)
        stats_json.write_text(json.dumps(telemetry, indent=2) + "\n")
        print(f"Stats -> {stats_json}")
    print(
        f"[TIME] Context wall={telemetry['context_wall_time_seconds']:.2f}s "
        f"algorithm={telemetry['context_algorithm_time_seconds']:.2f}s"
    )
    timing_event("organization", "end", "contexts")


timing_event("setup", "end", "imports", console=False)
if __name__ == "__main__":
    build_geo_visibility_contexts(parse_args())
