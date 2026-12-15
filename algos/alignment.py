# Includes code adapted from MERG3R (Cheng et al.), CC BY-NC 4.0.
# See LICENSE and README.md for attribution and license terms.
"""Stage 3 (Global Alignment): confidence-weighted IRLS Sim(3) over shared anchor frames."""
from time import perf_counter

import numpy as np
import torch

from algos.sim3utils import weighted_align_point_maps
from algos.utils import unproject_depth_map_to_point_map


_BATCHED_NDIM = {
    "extrinsic": 4,
    "intrinsic": 4,
    "depth": 5,
    "depth_conf": 4,
    "world_points": 5,
    "pose_enc": 3,
}


def align_extrinsics(sequence, device="cuda"):
    _, transforms, scales = weighted_iterative_alignment(
        sequence, device=device
    )
    _validate_tree_transforms(sequence, transforms)
    transformed_results = sequence.transform_to_shared_frame(transforms, scales)

    for key in transformed_results.keys():
        if isinstance(transformed_results[key], torch.Tensor):
            arr = transformed_results[key].detach().cpu().numpy()
            if key in _BATCHED_NDIM and arr.ndim == _BATCHED_NDIM[key] and arr.shape[0] == 1:
                arr = arr.squeeze(0)
            transformed_results[key] = arr

    return transformed_results, transforms, scales


def _validate_tree_transforms(sequence, transforms):
    missing = []
    for parent_id, children in sequence.edges.items():
        for child_id in children:
            if parent_id not in transforms or child_id not in transforms[parent_id]:
                missing.append((parent_id, child_id))
    if missing:
        preview = ", ".join(f"{p}->{c}" for p, c in missing[:10])
        if len(missing) > 10:
            preview += f", ... ({len(missing)} total)"
        raise RuntimeError(f"[ALIGNMENT] Missing Sim3 transform(s) for tree edge(s): {preview}")


def weighted_iterative_alignment(sequence, device="cuda"):
    """Estimate relative Sim(3) transforms across tree edges via shared anchor frames.

    For each tree edge (parent -> child), shared anchor frames reconstructed in
    both local coordinate frames provide direct dense 3D correspondences via
    depth back-projection. Correspondences supported by both normalized
    confidence maps are initialized with geometric-mean weights and aligned via
    Huber IRLS with weighted Umeyama updates (Aero3R Stage 3).
    """
    transforms = {} # Matrices transforming child frames into parent frames
    scales = {}
    total = sum(map(len, sequence.edges.values()))
    completed = 0
    start = perf_counter()
    if total:
        print(f"[ALIGNMENT] completed 0/{total} elapsed=0.000000s")
    for parent_id in sequence.edges:
        parent = sequence.edges[parent_id]
        for child_id in parent:
            edge = parent[child_id]
            transform = torch.zeros((3,4)).to(device)

            parent_overlap_indices, child_overlap_indices = edge['parent_overlap_indices'], edge['child_overlap_indices']
            print(
                f"[ALIGNMENT] Context {child_id} -> {parent_id} "
                f"with {len(parent_overlap_indices)} shared images"
            )
            prev_set = sequence.predictions[parent_id]
            curr_set = sequence.predictions[child_id]
            A_depths, A_intri, A_extri = prev_set['depth'][parent_overlap_indices], prev_set['intrinsic'][parent_overlap_indices], prev_set['extrinsic'][parent_overlap_indices]
            B_depths, B_intri, B_extri = curr_set['depth'][child_overlap_indices], curr_set['intrinsic'][child_overlap_indices], curr_set['extrinsic'][child_overlap_indices]
            A_depth_conf, B_depth_conf = prev_set['depth_conf'][parent_overlap_indices, ..., None], curr_set['depth_conf'][child_overlap_indices, ..., None]
            


            # Proper 0–1 normalization, robust to constant confidence maps.
            range_A = np.max(A_depth_conf) - np.min(A_depth_conf)
            range_B = np.max(B_depth_conf) - np.min(B_depth_conf)
            normalized_depth_confs_A = (A_depth_conf - np.min(A_depth_conf)) / max(range_A, 1e-8)
            normalized_depth_confs_B = (B_depth_conf - np.min(B_depth_conf)) / max(range_B, 1e-8)

            percentile = 70
            conf_threshold = min(np.percentile(normalized_depth_confs_A, percentile), np.percentile(normalized_depth_confs_B, percentile))

            A = unproject_depth_map_to_point_map(A_depths, A_extri, A_intri) # Target frame (y)
            B = unproject_depth_map_to_point_map(B_depths, B_extri, B_intri) # Source frame (x)

            try:
                c, R, t = weighted_align_point_maps(A,
                                        normalized_depth_confs_A.squeeze(-1),
                                        B,
                                        normalized_depth_confs_B.squeeze(-1),
                                        conf_threshold=conf_threshold,
                                        align_method="numba")
            except ValueError as e:
                raise RuntimeError(f"[ALIGNMENT] Failed edge ({parent_id}->{child_id}): {e}") from e

            transform[:3, :3] = torch.from_numpy(R).float().to(device)
            transform[:3, 3] = torch.from_numpy(t).float().to(device)

            if parent_id not in transforms: transforms[parent_id] = {}
            if parent_id not in scales: scales[parent_id] = {}
            # Transform: child -> parent
            transforms[parent_id][child_id] = transform
            scales[parent_id][child_id] = c
            completed += 1
            print(
                f"[ALIGNMENT] completed {completed}/{total} scale={c:.6g} "
                f"elapsed={perf_counter() - start:.6f}s"
            )

    # Caller is responsible for calling sequence.transform_to_shared_frame().
    return None, transforms, scales
