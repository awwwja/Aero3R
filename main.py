# Includes code adapted from MERG3R (Cheng et al.), CC BY-NC 4.0.
# See LICENSE and README.md for attribution and license terms.
import argparse
import gc
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path
from queue import Empty
from types import SimpleNamespace

import numpy as np
import torch
import torch.multiprocessing as mp

from algos.alignment import align_extrinsics
from algos.logger import (
    PipelineLogger,
    collect_artifacts,
    fmt_time,
    format_context_summary,
    format_eval_summaries,
    format_reconstruction_summary,
)
from algos.pipeline_stage_timing import timing_event
from algos.scenes import resolve_scene
from algos.sequence import GraphCutSequence
from algos.utils import (
    load_model,
    process_images,
    restore_predictions_order,
    run_inference_step_by_step,
    unproject_depth_map_to_point_map,
    write_recon_to_colmap,
)

timing_event("setup", "start", "imports", console=False)


_BATCHED_NDIM = {
    "extrinsic": 4,
    "intrinsic": 4,
    "depth": 5,
    "depth_conf": 4,
    "world_points": 5,
    "pose_enc": 3,
}


def _prediction_to_numpy(prediction):
    converted = {}
    for key, value in prediction.items():
        if isinstance(value, torch.Tensor):
            arr = value.detach().cpu().numpy()
            if key in _BATCHED_NDIM and arr.ndim == _BATCHED_NDIM[key] and arr.shape[0] == 1:
                arr = arr.squeeze(0)
            converted[key] = arr
        else:
            converted[key] = value
    return converted


def _multi_gpu_inference_worker(rank, visible_device, model_name, shared_images,
                                shard_inputs, size_hw, need_features, out_queue):
    torch.cuda.set_device(visible_device)
    device = f"cuda:{visible_device}"
    print(f"[MULTI-GPU] worker rank={rank} device={device} chunks={len(shard_inputs)}")
    model = None
    completed = 0
    model_load_seconds = 0.0
    inference_compute_seconds = 0.0
    try:
        # Include the model replica and all inference allocations in the peak.
        torch.cuda.reset_peak_memory_stats(visible_device)
        torch.cuda.synchronize(visible_device)
        model_load_start = time.perf_counter()
        model, _ = load_model(model_name, device=device)
        torch.cuda.synchronize(visible_device)
        model_load_seconds = time.perf_counter() - model_load_start
        inference_compute_start = time.perf_counter()
        for idx, item in shard_inputs:
            context_start = time.perf_counter()
            batch = shared_images[item] if shared_images is not None else item
            predictions = run_inference_step_by_step(
                model, [batch], size_hw, device, need_features=need_features, log_progress=False
            )
            del batch
            prediction = _prediction_to_numpy(predictions[0])
            runtime = time.perf_counter() - context_start
            out_queue.put(("prediction", rank, idx, (prediction, runtime, device)))
            del prediction
            completed += 1
            del predictions
            gc.collect()
            torch.cuda.empty_cache()
        torch.cuda.synchronize(visible_device)
        inference_compute_seconds = time.perf_counter() - inference_compute_start
    except Exception as exc:
        out_queue.put(("error", rank, -1, f"rank={rank} device={device}: {repr(exc)}"))
    finally:
        peak_mem_mib = None
        try:
            torch.cuda.synchronize(visible_device)
            peak_mem_mib = torch.cuda.max_memory_allocated(visible_device) / (1024 ** 2)
        except Exception:
            pass
        out_queue.put(("worker_stats", rank, visible_device, {
            "peak_gpu_memory_mib": peak_mem_mib,
            "model_load_time_seconds": model_load_seconds,
            "inference_compute_time_seconds": inference_compute_seconds,
            "assigned_chunks": len(shard_inputs),
            "completed_chunks": completed,
        }))
        if model is not None:
            del model
        gc.collect()
        torch.cuda.empty_cache()


def run_inference_step_by_step_multi_gpu(model_name, batches, size_hw, num_gpus,
                                         need_features=False):
    if num_gpus <= 1:
        raise ValueError("num_gpus must be > 1 for multi-GPU inference")
    available = torch.cuda.device_count()
    if available < num_gpus:
        raise RuntimeError(
            f"Requested {num_gpus} GPUs, but only {available} visible CUDA devices are available."
        )
    if len(batches) == 0:
        return [], {
            "num_workers": 0,
            "peak_gpu_memory_mib": 0.0,
            "worker_peak_gpu_memory_mib": {},
            "inference_wall_time_seconds": 0.0,
            "model_load_critical_path_seconds": 0.0,
            "inference_compute_critical_path_seconds": 0.0,
            "workers": {},
        }

    num_workers = min(num_gpus, len(batches))
    shards = [[] for _ in range(num_workers)]
    for idx in range(len(batches)):
        shards[idx % num_workers].append(idx)

    # Share the single base image tensor across spawned workers instead of eagerly
    # materializing and pickling duplicated per-context batches.
    if hasattr(batches, "_images") and hasattr(batches, "_index_lists") and isinstance(batches._images, torch.Tensor):
        shared_images = batches._images.detach().cpu()
        shared_images.share_memory_()
        shard_payloads = [
            [(idx, batches._index_lists[idx]) for idx in shards[rank]]
            for rank in range(num_workers)
        ]
    else:
        shared_images = None
        shard_payloads = [
            [
                (idx, batches[idx].detach().cpu() if isinstance(batches[idx], torch.Tensor) else batches[idx])
                for idx in shards[rank]
            ]
            for rank in range(num_workers)
        ]

    ctx = mp.get_context("spawn")
    out_queue = ctx.Queue()
    processes = []
    start = time.time()

    print(f"[MULTI-GPU] Starting chunk inference on {num_workers} GPUs for {len(batches)} chunks")
    for rank in range(num_workers):
        p = ctx.Process(
            target=_multi_gpu_inference_worker,
            args=(rank, rank, model_name, shared_images, shard_payloads[rank], size_hw, need_features, out_queue),
        )
        p.daemon = False
        p.start()
        processes.append(p)

    predictions = [None] * len(batches)
    received = 0
    worker_stats = {}
    try:
        while received < len(batches) or len(worker_stats) < num_workers:
            try:
                message_type, rank, key, payload = out_queue.get(timeout=5.0)
            except Empty:
                if all(not process.is_alive() for process in processes):
                    break
                continue
            if message_type == "error":
                raise RuntimeError(payload)
            if message_type == "prediction":
                predictions[key], runtime, device = payload
                received += 1
                chunk_images = predictions[key]["depth"].shape[0]
                print(
                    f"[MULTI-GPU] received chunk {key} ({received}/{len(batches)}) "
                    f"id={key} images={chunk_images} runtime={runtime:.6f}s device={device} "
                    f"elapsed={time.time() - start:.6f}s"
                )
            elif message_type == "worker_stats":
                worker_stats[int(rank)] = {"visible_device": int(key), **payload}
            else:
                raise RuntimeError(f"Unknown multi-GPU worker message: {message_type}")
        if received != len(batches):
            raise RuntimeError(
                f"Multi-GPU inference returned {received}/{len(batches)} chunk predictions."
            )
        if len(worker_stats) != num_workers:
            raise RuntimeError(
                f"Received memory statistics from {len(worker_stats)}/{num_workers} workers."
            )
    except Exception:
        for process in processes:
            if process.is_alive():
                process.terminate()
        raise
    finally:
        for process in processes:
            process.join()

    for process in processes:
        if process.exitcode != 0:
            raise RuntimeError(f"Multi-GPU inference worker exited with code {process.exitcode}")

    elapsed = time.time() - start
    worker_peaks = {
        str(rank): stats["peak_gpu_memory_mib"]
        for rank, stats in sorted(worker_stats.items())
    }
    valid_peaks = [value for value in worker_peaks.values() if value is not None]
    memory_stats = {
        "num_workers": num_workers,
        "peak_gpu_memory_mib": max(valid_peaks, default=0.0),
        "worker_peak_gpu_memory_mib": worker_peaks,
        "workers": {str(rank): stats for rank, stats in sorted(worker_stats.items())},
        "inference_wall_time_seconds": elapsed,
        "model_load_critical_path_seconds": max(
            (stats["model_load_time_seconds"] for stats in worker_stats.values()),
            default=0.0,
        ),
        "inference_compute_critical_path_seconds": max(
            (stats["inference_compute_time_seconds"] for stats in worker_stats.values()),
            default=0.0,
        ),
    }
    print(f"[MULTI-GPU] Inference time used: {elapsed:.2f}s")
    print(f"[MULTI-GPU] Peak allocated memory per worker: {worker_peaks} MiB")
    return predictions, memory_stats


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _inspect_chunk_definition(chunks_json):
    source = Path(chunks_json).expanduser().resolve(strict=True)
    with open(source, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    chunk_lists = list(payload.get("chunks", {}).values())
    unique_frames = set().union(*(set(chunk) for chunk in chunk_lists)) if chunk_lists else set()
    total_assignments = sum(len(chunk) for chunk in chunk_lists)
    chunk_meta = dict(payload.get("meta", {}))
    embedded_telemetry = chunk_meta.pop("telemetry", None)

    return {
        "source_path": str(source),
        "sha256": _sha256_file(source),
        "num_chunks": len(chunk_lists),
        "num_unique_frames": len(unique_frames),
        "total_frame_assignments": total_assignments,
        "duplication_ratio": total_assignments / max(len(unique_frames), 1),
        "chunk_sizes": [len(chunk) for chunk in chunk_lists],
        "chunk_meta": chunk_meta,
    }, embedded_telemetry


def _load_context_stats(chunks_json, chunks_sha256, explicit_stats_json, embedded_telemetry=None):
    """Load optional context-construction telemetry from explicit sidecar, chunks.json, or legacy sidecar."""
    if explicit_stats_json:
        candidate = Path(explicit_stats_json).expanduser()
        if candidate.is_file():
            with open(candidate, "r", encoding="utf-8") as handle:
                return json.load(handle)
    if isinstance(embedded_telemetry, dict):
        return embedded_telemetry
    candidate = Path(chunks_json).expanduser().with_suffix(".stats.json")
    if not candidate.is_file():
        return None
    with open(candidate, "r", encoding="utf-8") as handle:
        stats = json.load(handle)
    recorded_hash = stats.get("chunks_sha256")
    if recorded_hash and recorded_hash != chunks_sha256:
        return None
    return stats


def _set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args():
    parser = argparse.ArgumentParser(
        "Aero3R: Geo-Visibility-Aware Context Construction for Large-Scale UAV Reconstruction"
    )
    # Scene / input selection
    parser.add_argument("--scene", type=str, default=None,
                        help="Registered benchmark scene (e.g., lfls, campus, usegeo1)")
    parser.add_argument("--data_root", type=str, default=None,
                        help="Benchmark dataset root (defaults to $DATA_ROOT or ./data)")
    parser.add_argument("--images", "--dataset", dest="dataset", type=str, default=None,
                        help="Directory containing input UAV images")
    parser.add_argument("--geotags", "--meta_csv", dest="geotags", type=str, default=None,
                        help="Geotag CSV with columns image_name,gps_x_m,gps_y_m")
    parser.add_argument("--chunks_json", type=str, default=None,
                        help="Path to chunks.json (reused automatically if already present; pass --rebuild_chunks to force rebuild)")
    parser.add_argument("--output_dir", type=str, default=None, help="Output directory")
    parser.add_argument("--cache_dir", type=str, default=None,
                        help="Directory for DINOv3/VLAD descriptor cache")
    parser.add_argument("--cache_prefix", type=str, default=None,
                        help="Prefix for descriptor cache files")

    # Backbone & runtime
    parser.add_argument("--model", type=str, default="vggt_omega",
                        choices=["vggt_omega", "vggt", "pi3", "pi3x", "mapanything", "da3"])
    parser.add_argument("--dino_dir", type=str, default=None,
                        help="Local DINOv3 checkpoint dir or Hugging Face repo ID")
    parser.add_argument("--num_gpus", type=int, default=1,
                        help="Number of GPUs for parallel context inference")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")

    # Stage 1-2: Geo-Visibility Context Construction (paper defaults)
    parser.add_argument("--k_density", type=float, default=35.0,
                        help="Expected geographic neighborhood size k_rho for adaptive radius R")
    parser.add_argument("--tau_graph", type=float, default=0.20,
                        help="Visual affinity threshold tau")
    parser.add_argument("--resolution", type=float, default=4.5,
                        help="Louvain community resolution gamma")
    parser.add_argument("--r_graph", type=float, default=None,
                        help="Optional fixed geographic radius in meters (overrides adaptive R)")
    parser.add_argument("--max_chunk", type=int, default=148,
                        help="Maximum images per context including shared anchors")
    parser.add_argument("--max_extra_per_chunk", type=int, default=25,
                        help="Maximum incoming shared anchors per context")

    # Stage 3: Optional global BA & export
    ba = parser.add_mutually_exclusive_group()
    ba.add_argument("--global_ba", dest="no_global_ba", action="store_false",
                    help="Enable LightGlue tracking and global bundle adjustment")
    ba.add_argument("--no_global_ba", action="store_true",
                    help="Disable global bundle adjustment (paper default)")
    parser.set_defaults(no_global_ba=True)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--epoch", type=int, default=300)
    parser.add_argument("--max_reproj", type=float, default=8.0)
    parser.add_argument("--stride", type=int, default=100)
    parser.add_argument("--point_vis_threshold", type=float, default=50.0)
    parser.add_argument("--max_points_per_frame", type=int, default=0,
                        help="Dense PLY cap per frame after confidence filtering; 0 keeps all")
    parser.add_argument("--format", type=str, default="txt", choices=["txt", "bin"])

    # Stage toggles & logging
    parser.add_argument("--eval", dest="run_eval", action="store_true",
                        help="Run pose and LiDAR evaluation after reconstruction (benchmark scenes)")
    build_ctrl = parser.add_mutually_exclusive_group()
    build_ctrl.add_argument("--skip_build", action="store_true",
                            help="Skip Stage 1-2 and require existing --chunks_json")
    build_ctrl.add_argument("--rebuild_chunks", action="store_true",
                            help="Force rebuilding Stage 1-2 contexts even if --chunks_json already exists")
    parser.add_argument("--skip_run", action="store_true",
                        help="Skip Stage 3 reconstruction")
    parser.add_argument("--log_level", choices=["quiet", "standard", "debug"], default=None,
                        help="Terminal verbosity (overrides AERO3R_LOG_LEVEL)")
    return parser.parse_args()


def _resolve_inputs(args):
    """Resolve scene name, images, geotags, chunks_json, output_dir, and cache settings."""
    scene_spec = None
    if args.scene:
        scene_spec = resolve_scene(args.scene, data_root=args.data_root)
        scene_label = scene_spec.key
        images = args.dataset or str(scene_spec.img_dir)
        geotags = args.geotags or str(scene_spec.meta_csv)
        if args.output_dir:
            output_dir = Path(args.output_dir)
        else:
            model_tag = args.model.removeprefix("vggt_")
            ba_tag = "noba" if args.no_global_ba else "ba"
            run_tag = os.environ.get(
                "RUN_TAG",
                f"autoR_overlapMST_{model_tag}_{args.num_gpus}gpu_{ba_tag}_re{args.resolution:g}",
            )
            output_dir = Path(f"{scene_spec.result_prefix}_{run_tag}")
        cache_prefix = args.cache_prefix or scene_spec.cache_prefix
        cache_dir = Path(args.cache_dir) if args.cache_dir else (
            Path(os.environ.get("CHUNK_CACHE_DIR", "cache/vlad"))
        )
    else:
        if not args.dataset or not args.output_dir:
            raise ValueError("Provide --scene <name> or both --images and --output_dir.")
        images = args.dataset
        geotags = args.geotags
        output_dir = Path(args.output_dir)
        scene_label = output_dir.name or "custom"
        cache_prefix = args.cache_prefix or "".join(
            ch if ch.isalnum() or ch in "._-" else "_" for ch in scene_label
        )
        cache_dir = Path(args.cache_dir) if args.cache_dir else (output_dir / ".cache")

    chunks_path = Path(args.chunks_json) if args.chunks_json else (output_dir / "chunks.json")
    explicit_existing_chunks = args.chunks_json is not None and chunks_path.is_file()
    should_build = (not args.skip_build) and (args.rebuild_chunks or not explicit_existing_chunks)
    if args.skip_build and not chunks_path.is_file():
        raise FileNotFoundError(f"--skip_build was set, but chunks_json does not exist: {chunks_path}")
    if should_build and not geotags:
        raise ValueError("Stage 1-2 context construction requires --geotags (or provide an existing --chunks_json).")
    if args.run_eval and scene_spec is None:
        raise ValueError("--eval requires a registered benchmark --scene.")
    if args.run_eval and args.format != "txt":
        raise ValueError("Evaluation requires --format txt.")

    return {
        "scene_spec": scene_spec,
        "scene_label": scene_label,
        "images": images,
        "geotags": geotags,
        "output_dir": output_dir,
        "chunks_path": chunks_path,
        "cache_prefix": cache_prefix,
        "cache_dir": cache_dir,
        "should_build": should_build,
    }


def _run_context_stage(args, resolved):
    from algos.geo_visibility_context import build_geo_visibility_contexts

    os.environ["CHUNK_CACHE_DIR"] = str(resolved["cache_dir"])
    os.environ.setdefault("CHUNK_DINO_GPUS", str(args.num_gpus))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    ctx_args = SimpleNamespace(
        scene=resolved["scene_label"],
        meta_csv=resolved["geotags"],
        img_dir=resolved["images"],
        cache_prefix=resolved["cache_prefix"],
        out_json=str(resolved["chunks_path"]),
        stats_json=None,
        auto_r=(args.r_graph is None),
        k_density=args.k_density,
        tau_graph=args.tau_graph,
        area_percentile=0.0,
        resolution=args.resolution,
        r_graph=args.r_graph,
        random_seed=args.seed,
        max_chunk=args.max_chunk,
        max_extra_per_chunk=args.max_extra_per_chunk,
        dino_dir=args.dino_dir or os.environ.get("AERO3R_DINOV3_CKPT"),
        device="cuda:0",
    )
    build_geo_visibility_contexts(ctx_args)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _run_reconstruction_stage(args, resolved):
    timing_event("setup", "start", "bootstrap")
    device = "cuda"
    if not args.no_global_ba:
        from algos.bundle_adjustment import global_bundle_adjustment
        from algos.tracking import graph_extract_matches_lightglue

    _set_random_seed(args.seed)

    output_dir = str(resolved["output_dir"])
    chunks_path = resolved["chunks_path"].expanduser().resolve()
    dataset = resolved["images"]
    print(f"[MAIN] Output to {output_dir}")

    os.makedirs(output_dir, exist_ok=True)
    chunk_artifact, embedded_telemetry = _inspect_chunk_definition(chunks_path)
    context_stats = _load_context_stats(
        chunks_path,
        chunk_artifact["sha256"],
        None,
        embedded_telemetry=embedded_telemetry,
    )
    args_dict = dict(vars(args))
    args_dict["dataset"] = dataset
    args_dict["output_dir"] = output_dir
    args_dict["chunks_json"] = str(chunks_path)
    args_dict["chunk_artifact"] = chunk_artifact
    args_dict["hardware"] = {
        "gpu_models": [
            torch.cuda.get_device_name(index)
            for index in range(min(args.num_gpus, torch.cuda.device_count()))
        ],
    }
    args_dict["software"] = {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }
    print(f"[RUN] GPUs: {', '.join(args_dict['hardware']['gpu_models']) or 'N/A'}")
    print(f"[RUN] PyTorch {torch.__version__}; CUDA build {torch.version.cuda or 'N/A'}")

    timing_event("setup", "end", "bootstrap")
    total_start = time.time()
    timing_event("input", "start", "images")
    img_load_start = time.time()
    images, image_names = process_images(dataset, args.model)
    img_load_end = time.time()
    timing_event("input", "end", "images")

    size_hw = images.shape[-2:]
    start_time = time.time()

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()

    print("[MAIN] Create sequence. ")
    timing_event("organization", "start", "sequence")
    seq_start = time.time()
    model = None
    sequence = GraphCutSequence(
        images,
        image_names,
        chunks_json=chunks_path,
    )
    seq_end = time.time()
    timing_event("organization", "end", "sequence")
    timing_event("setup", "start", "backbone_weights", console=args.num_gpus <= 1)
    model_load_start = time.time()
    if args.num_gpus <= 1:
        model, _ = load_model(args.model, device=device)
        torch.cuda.synchronize()
    else:
        print("[MAIN] Skip main-process model load; multi-GPU workers will load model replicas.")
    model_load_end = time.time()
    timing_event("setup", "end", "backbone_weights", console=args.num_gpus <= 1)

    if args.model in {"mapanything", "da3"}:
        batches = sequence.names_split
    else:
        batches = sequence.image_split

    print(f"[MAIN] Number of subsets {len(batches)}. ")
    gc.collect()
    torch.cuda.empty_cache()
    timing_event("inference", "start", "geometry")
    inf_start = time.time()

    worker_memory_stats = None
    if args.num_gpus > 1:
        if model is not None:
            del model
            gc.collect()
            torch.cuda.empty_cache()
        sequence.predictions, worker_memory_stats = run_inference_step_by_step_multi_gpu(
            args.model, batches, size_hw, args.num_gpus, need_features=False
        )
    else:
        sequence.predictions = run_inference_step_by_step(model, batches, size_hw, device, need_features=False)
        del model
    if os.environ.get("AERO3R_TIMING_EVENTS"):
        torch.cuda.synchronize()
    inf_end = time.time()
    timing_event("inference", "end", "geometry")

    gc.collect()
    torch.cuda.empty_cache()

    timing_event("assembly", "start", "global")
    merge_start = time.time()
    for prediction in sequence.predictions:
        for key in prediction.keys():
            if isinstance(prediction[key], torch.Tensor):
                arr = prediction[key].detach().cpu().numpy()
                if key in _BATCHED_NDIM and arr.ndim == _BATCHED_NDIM[key] and arr.shape[0] == 1:
                    arr = arr.squeeze(0)
                prediction[key] = arr

    alignment_start = time.time()
    final_predictions, _, _ = align_extrinsics(sequence)
    alignment_end = time.time()

    sequence.predictions = None
    gc.collect()

    restore_predictions_order(final_predictions)
    for key in sequence.subset_to_img_ids.keys():
        if isinstance(sequence.subset_to_img_ids[key], torch.Tensor):
            sequence.subset_to_img_ids[key] = sequence.subset_to_img_ids[key].cpu().numpy()
    merge_end = time.time()
    timing_event("assembly", "end", "global")
    print("[MAIN] DONE MERGING")

    tracking_start = 0
    tracking_end = 0
    ba_start = 0
    ba_end = 0

    if not args.no_global_ba:
        print("START TRACKING")
        final_predictions["world_points"] = unproject_depth_map_to_point_map(
            final_predictions["depth"], final_predictions["extrinsic"], final_predictions["intrinsic"]
        )
        tracking_start = time.time()
        _img_ids = final_predictions["image_ids"]
        if isinstance(_img_ids, torch.Tensor):
            _img_ids = _img_ids.long()
        else:
            _img_ids = torch.from_numpy(_img_ids).long()
        tracking_images = images[_img_ids]
        track, points_id, points_3d, points_conf = graph_extract_matches_lightglue(
            tracking_images, final_predictions["world_points"],
            final_predictions["depth_conf"], final_predictions["extrinsic"],
            final_predictions["intrinsic"], k=5, max_num_keypoints=4096,
            max_reproj_error=args.max_reproj, device=device,
        )
        tracking_end = time.time()
        print(f"[TIME] Tracking elapsed={tracking_end - tracking_start:.2f}s")
        del final_predictions["world_points"]
        final_predictions["track"] = track
        final_predictions["points_id"] = points_id
        final_predictions["points"] = points_3d

        print("START GLOBAL BA")
        ba_start = time.time()
        _, _ = global_bundle_adjustment(
            final_predictions,
            track,
            points_id,
            points_3d,
            points_conf,
            max_reproj_error=args.max_reproj,
            lr=args.lr,
            epoch=args.epoch,
        )
        ba_end = time.time()
        print(f"[TIME] Bundle adjustment elapsed={ba_end - ba_start:.2f}s")

    torch.cuda.synchronize()
    end_time = time.time()

    main_peak_mem = torch.cuda.max_memory_allocated() / (1024**2)
    worker_peak_mem = (
        worker_memory_stats["peak_gpu_memory_mib"] if worker_memory_stats is not None else 0.0
    )
    peak_mem = max(main_peak_mem, worker_peak_mem)

    sequence_time = seq_end - seq_start
    local_model_load_time = model_load_end - model_load_start
    if worker_memory_stats is not None:
        backbone_model_load_time = worker_memory_stats["model_load_critical_path_seconds"]
        inference_compute_time = worker_memory_stats["inference_compute_critical_path_seconds"]
    else:
        backbone_model_load_time = local_model_load_time
        inference_compute_time = inf_end - inf_start
    alignment_time = alignment_end - alignment_start
    merge_time = merge_end - merge_start
    tracking_time = tracking_end - tracking_start
    ba_time = ba_end - ba_start
    context_algorithm_time = (
        float(context_stats.get("context_algorithm_time_seconds", 0.0))
        if context_stats is not None
        else 0.0
    )
    context_wall_time = (
        float(context_stats.get("context_wall_time_seconds", 0.0))
        if context_stats is not None
        else 0.0
    )
    context_peak_mem = (
        float(context_stats.get("peak_gpu_memory_mib", 0.0))
        if context_stats is not None
        else 0.0
    )
    context_model_load_time = (
        float(context_stats.get("descriptor_model_load_critical_path_seconds", 0.0))
        if context_stats is not None
        else 0.0
    )
    model_load_time = backbone_model_load_time + context_model_load_time
    pipeline_compute_time = (
        context_algorithm_time
        + sequence_time
        + inference_compute_time
        + merge_time
        + tracking_time
        + ba_time
    )
    end_to_end_peak_mem = max(peak_mem, context_peak_mem)

    timing_event("output", "start", "prepare")
    timing_event("output", "start", "unproject", record=False)
    final_predictions["world_points"] = unproject_depth_map_to_point_map(
        final_predictions["depth"],
        final_predictions["extrinsic"],
        final_predictions["intrinsic"],
        dtype=np.float32,
    )
    timing_event("output", "end", "unproject", record=False)

    img_ids = final_predictions["image_ids"].astype(int)
    if len(img_ids) == len(sequence.images) and np.array_equal(img_ids, np.arange(len(sequence.images))):
        out_images = sequence.images
        out_names = sequence.image_names
    else:
        out_images = sequence.images[img_ids]
        out_names = [sequence.image_names[i] for i in img_ids]
    sequence.images = None
    sequence.image_split = None
    del images
    gc.collect()
    timing_event("output", "end", "prepare")

    timing_event("output", "start", "write")
    write_start = time.time()
    write_recon_to_colmap(
        output_dir,
        final_predictions,
        out_images,
        out_names,
        stride=args.stride,
        conf_threshold=args.point_vis_threshold,
        format=args.format,
        max_points_per_frame=args.max_points_per_frame,
        seed=args.seed,
    )
    write_end = time.time()
    timing_event("output", "end", "write")
    total_end = time.time()
    print(
        f"[TIME] Reconstruction wall={total_end - total_start:.2f}s "
        f"paper pipeline compute={pipeline_compute_time:.2f}s"
    )

    stats_payload = {
        "schema_version": 2,
        "method": "Aero3R",
        "config": args_dict,
        "protocol": {
            "pipeline_compute_excludes": [
                "checkpoint_loading",
                "image_io",
                "output_serialization",
            ],
            "peak_memory_kind": "max_pytorch_allocated_per_process",
            "image_load_workers": int(
                os.environ.get("AERO3R_IMAGE_LOAD_WORKERS", "8")
            ),
        },
        "timing_seconds": {
            "reconstruction_process_wall": total_end - total_start,
            "combined_context_reconstruction_wall": context_wall_time + total_end - total_start,
            "image_load_initial_preprocess": img_load_end - img_load_start,
            "context_construction_wall": context_wall_time,
            "context_construction_algorithm": context_algorithm_time,
            "model_load_excluded": model_load_time,
            "context_descriptor_model_load_excluded": context_model_load_time,
            "backbone_model_load_excluded": backbone_model_load_time,
            "pipeline_compute": pipeline_compute_time,
            "sequence_assembly": sequence_time,
            "inference_compute": inference_compute_time,
            "merge_alignment": merge_time,
            "alignment_core": alignment_time,
            "tracking": tracking_time,
            "bundle_adjustment": ba_time,
            "output_write": write_end - write_start,
        },
        "memory_mib": {
            "end_to_end_peak": end_to_end_peak_mem,
            "context_construction_peak": context_peak_mem,
            "reconstruction_peak": peak_mem,
            "main_process_peak": main_peak_mem,
            "inference_worker_peak": worker_peak_mem,
        },
        "context_stats_available": context_stats is not None,
        "context_cache": {
            "dino_cache_hit": context_stats.get("dino_cache_hit") if context_stats else None,
            "vlad_cache_hit": context_stats.get("vlad_cache_hit") if context_stats else None,
        },
        "inference_workers": (
            worker_memory_stats.get("workers", {}) if worker_memory_stats else {}
        ),
    }
    with open(os.path.join(output_dir, "stats.json"), "w", encoding="utf-8") as handle:
        json.dump(stats_payload, handle, indent=2)


def main():
    args = parse_args()
    resolved = _resolve_inputs(args)
    output_dir = resolved["output_dir"]
    chunks_path = resolved["chunks_path"]
    scene = resolved["scene_label"]

    if (resolved["should_build"] or not args.skip_run) and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to run Aero3R. No CUDA device was detected.")

    logger = PipelineLogger(output_dir, mode=args.log_level)
    logger.log_session_header(scene, args.model)
    overall_start = time.perf_counter()
    eval_quiet: list[str] = []

    try:
        logger.emit(
            f"Aero3R | scene={scene} | model={args.model} | gpus={args.num_gpus} | seed={args.seed}",
            style="bold cyan",
        )
        logger.emit(f"  images: {resolved['images']}", style="dim")
        logger.emit(f"  output: {output_dir}", style="dim")

        # Stage 1-2: Geo-Visibility Context Construction
        if resolved["should_build"]:
            logger.emit("\n[Stage 1-2] Geo-Visibility Context Construction", style="bold")
            t0 = time.perf_counter()
            with logger.capture_stage("[Stage 1-2] Geo-Visibility Context Construction"):
                _run_context_stage(args, resolved)
            summary = format_context_summary(chunks_path, time.perf_counter() - t0)
            logger.emit(f"  OK    {summary}", style="green", to_log=True)
        else:
            logger.emit(
                f"\n[Stage 1-2] Geo-Visibility Context Construction (reusing {chunks_path})",
                style="dim",
            )

        # Stage 3: Context-Aware Reconstruction and Assembly
        if not args.skip_run:
            logger.emit("\n[Stage 3] Context-Aware Reconstruction", style="bold")
            t0 = time.perf_counter()
            with logger.capture_stage("[Stage 3] Context-Aware Reconstruction"):
                _run_reconstruction_stage(args, resolved)
            summary = format_reconstruction_summary(logger, output_dir, time.perf_counter() - t0)
            logger.emit(f"  OK    {summary}", style="green", to_log=True)
        else:
            logger.emit("\n[Stage 3] Context-Aware Reconstruction (skipped)", style="dim")

        # Evaluation (optional, benchmark scenes)
        if args.run_eval:
            import importlib.util

            eval_path = Path(__file__).resolve().parent / "eval" / "evaluate.py"
            spec = importlib.util.spec_from_file_location("aero3r_eval", eval_path)
            eval_mod = importlib.util.module_from_spec(spec)
            assert spec.loader is not None
            spec.loader.exec_module(eval_mod)

            logger.emit("\n[Eval] Pose & LiDAR Evaluation", style="bold")
            t0 = time.perf_counter()
            with logger.capture_stage("[Eval] Pose & LiDAR Evaluation"):
                eval_mod.run_evaluation(
                    resolved["scene_spec"].key,
                    output_dir,
                    data_root=args.data_root,
                    image_dir=resolved["images"],
                )
            eval_lines, eval_quiet = format_eval_summaries(
                logger, output_dir, scene_family=resolved["scene_spec"].family
            )
            for eval_line in eval_lines:
                logger.emit(eval_line, to_log=True)
            logger.emit(
                f"  OK    Evaluation complete [{fmt_time(time.perf_counter() - t0)}]",
                style="green",
                to_log=True,
            )

        total_wall = time.perf_counter() - overall_start
        artifacts = ", ".join(collect_artifacts(output_dir, chunks_path))
        if logger.mode == "quiet":
            extra = f" | {' | '.join(eval_quiet)}" if eval_quiet else ""
            logger.emit(f"Done ({scene}) in {fmt_time(total_wall)}{extra}", style="bold green", always=True)
        else:
            logger.emit(f"\nDone ({scene}) in {fmt_time(total_wall)}", style="bold green", to_log=True)
            logger.emit(f"  artifacts: {artifacts}", style="dim")
            logger.emit(f"  output:    {output_dir}", style="dim")
    except BaseException as exc:
        logger.clear_tasks()
        if isinstance(exc, KeyboardInterrupt):
            logger.emit("\nInterrupted.", style="bold red", always=True, to_log=True)
            raise SystemExit(130)
        logger.emit(f"  ERR   {type(exc).__name__}: {exc}", style="red", always=True, to_log=True)
        logger.emit(f"  log:  {logger.log_path}", style="red", always=True)
        raise SystemExit(1)
    finally:
        logger.close()
    

timing_event("setup", "end", "imports", console=False)
if __name__ == "__main__":
    main()
