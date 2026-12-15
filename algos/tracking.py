# Includes code adapted from MERG3R (Cheng et al.), CC BY-NC 4.0.
# See LICENSE and README.md for attribution and license terms.
import gc
import os

import numpy as np
import torch
import torch.nn.functional as F
from scipy.cluster.hierarchy import DisjointSet
from lightglue import LightGlue, SuperPoint

from algos.geometry import project_3d_points_to_image_numpy
from algos.model_path import resolve_dinov3_source


def _frame_similarity(images, device="cuda"):
    """Compare mean DINOv3 patch embeddings when choosing tracking pairs."""
    from transformers import AutoModel

    dino_source = resolve_dinov3_source()
    model = (
        AutoModel.from_pretrained(dino_source, local_files_only=os.path.isdir(dino_source))
        .eval()
        .to(device)
    )
    images_cpu = images.cpu()
    height, width = images_cpu.shape[-2:]
    size = (round(height / 16) * 16, round(width / 16) * 16)
    if size != (height, width):
        images_cpu = F.interpolate(images_cpu, size=size, mode="bilinear", align_corners=False)

    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    frame_chunks = []
    with torch.no_grad():
        for batch in images_cpu.split(100):
            inputs = ((batch - mean) / std).to(device)
            output = model(pixel_values=inputs)
            frame_chunks.append(output.last_hidden_state[:, 5:, :].cpu())
            del inputs, output

    features = F.normalize(torch.cat(frame_chunks, dim=0), p=2, dim=-1)
    frame_means = features.mean(dim=1)
    similarity = (frame_means @ frame_means.T).fill_diagonal_(0)
    del model, images_cpu, features
    gc.collect()
    torch.cuda.empty_cache()
    return similarity


def _remove_batch_dimension(data: dict) -> dict:
    """Remove batch dimension from elements in data"""
    return {
        k: v[0] if isinstance(v, (torch.Tensor, np.ndarray, list)) else v
        for k, v in data.items()
    }


@torch.no_grad()
def graph_extract_matches_lightglue(images, points, depth_conf, extrinsic, intrinsic, k=10, sim_thresh=0.9, max_num_keypoints=4096, max_reproj_error=8.0, device='cuda'):
    """
    images: (N, 3, H, W)
    points: (N, H, W, 3)
    depth_conf: (N, H, W, 1)
    extrinsic: (N, 3, 4)
    intrinsic: (N, 3, 3)
    """
    sim_matrix = _frame_similarity(images, device=device)
    extractor = SuperPoint(max_num_keypoints=max_num_keypoints).eval().to(device)  # load the extractor
    matcher = LightGlue(features="superpoint").eval().to(device)

    N = images.shape[0]
    img_h, img_w = images.shape[-2:]
    pts_h, pts_w = points.shape[1], points.shape[2]
    scale_x = pts_w / max(img_w, 1)
    scale_y = pts_h / max(img_h, 1)

    all_features = []
    all_matches = DisjointSet()

    for i in range(N):
        all_features.append(extractor.extract(images[i].to(device)))

    seen_pairs = set()
    pairs = []
    k_eff = min(k, max(N - 1, 0))
    if k_eff > 0:
        for i in range(N):
            sim_row = sim_matrix[i].clone()
            sim_row[i] = float("-inf")
            if N - i - 1 >= k_eff:
                sim_row[: i + 1] = float("-inf")
            top_k_neighbors = torch.topk(sim_row, k_eff)
            for n in top_k_neighbors.indices:
                j = int(n.item())
                if j == i:
                    continue
                pair = (min(i, j), max(i, j))
                if pair not in seen_pairs:
                    seen_pairs.add(pair)
                    pairs.append(pair)

    for i1, i2 in pairs:
        feats0 = all_features[i1]
        feats1 = all_features[i2]

        matches01 = matcher({"image0": feats0, "image1": feats1})
        feats0, feats1, matches01 = [
            _remove_batch_dimension(x) for x in [feats0, feats1, matches01]
        ]  # remove batch dimension
        matches = matches01["matches"]  # (M, 2)
        if matches.numel() == 0:
            continue
        kpts0, kpts1 = feats0["keypoints"], feats1["keypoints"]
        m_kpts0, m_kpts1 = kpts0[matches[..., 0]].cpu().numpy(), kpts1[matches[..., 1]].cpu().numpy()
        # Map SuperPoint pixel coords into depth/point-map grid if resolutions differ.
        m_kpts0_pts = np.stack([m_kpts0[..., 0] * scale_x, m_kpts0[..., 1] * scale_y], axis=-1)
        m_kpts1_pts = np.stack([m_kpts1[..., 0] * scale_x, m_kpts1[..., 1] * scale_y], axis=-1)

        # Geometric verification
        m_kpts0_idx = np.stack([
            np.clip(m_kpts0_pts[..., 0].round().astype(int), 0, pts_w - 1),
            np.clip(m_kpts0_pts[..., 1].round().astype(int), 0, pts_h - 1),
        ], axis=-1)
        m_kpts1_idx = np.stack([
            np.clip(m_kpts1_pts[..., 0].round().astype(int), 0, pts_w - 1),
            np.clip(m_kpts1_pts[..., 1].round().astype(int), 0, pts_h - 1),
        ], axis=-1)
        query_points_3d_1 = points[i1][m_kpts0_idx[..., 1], m_kpts0_idx[..., 0]]
        query_points_3d_2 = points[i2][m_kpts1_idx[..., 1], m_kpts1_idx[..., 0]]

        reproj_pixel_1_on_2, valid_mask_1 = project_3d_points_to_image_numpy(query_points_3d_1, extrinsic[i2, :3, :3], extrinsic[i2, :3, 3:], intrinsic[i2])
        reproj_pixel_2_on_1, valid_mask_2 = project_3d_points_to_image_numpy(query_points_3d_2, extrinsic[i1, :3, :3], extrinsic[i1, :3, 3:], intrinsic[i1])

        error1 = np.linalg.norm(reproj_pixel_1_on_2 - m_kpts1_pts, axis=-1)
        error2 = np.linalg.norm(reproj_pixel_2_on_1 - m_kpts0_pts, axis=-1)

        # Relaxed: passing reproj in either direction is enough (was AND of both).
        # Initial pose for edge frames can be off by 10–20px; strict bidirectional
        # check filters out many true matches. BA's robust loss will prune real outliers.
        valid_matches = ((error1 < max_reproj_error) | (error2 < max_reproj_error)) & valid_mask_1 & valid_mask_2
        matches = matches[valid_matches]

        for j in range(matches.shape[0]):
            pt1 = (i1, matches[j, 0].cpu().item())
            pt2 = (i2, matches[j, 1].cpu().item())
            all_matches.add(pt1)
            all_matches.add(pt2)
            all_matches.merge(pt1, pt2)
            
    print("End tracking.")
    final_track = [[] for _ in range(N)]
    points_id = [[] for _ in range(N)]
    final_points = []
    final_points_conf = []
    for subset in all_matches.subsets():
        point_weighted = np.zeros((3), dtype=np.float64)
        point_unweighted = np.zeros((3), dtype=np.float64)
        conf_sum = 0.0
        kept_count = 0
        curr_point_id = len(final_points)
        for img, point_id in subset:
            kpts = all_features[img]['keypoints'].reshape(-1, 2)
            query_point = kpts[point_id].detach().cpu().numpy()
            scaled_pt = np.array([query_point[0] * scale_x, query_point[1] * scale_y], dtype=np.float32)
            if len(points_id[img]) == 0 or points_id[img][-1] != curr_point_id:
                final_track[img].append(scaled_pt)
                points_id[img].append(curr_point_id)

                px = int(np.clip(round(float(scaled_pt[0])), 0, pts_w - 1))
                py = int(np.clip(round(float(scaled_pt[1])), 0, pts_h - 1))
                query_points_3d = points[img][py, px]
                query_points_3d_conf = float(np.asarray(depth_conf[img][py, px]).squeeze())

                point_unweighted += query_points_3d
                if np.isfinite(query_points_3d_conf) and query_points_3d_conf > 0.0:
                    point_weighted += query_points_3d * query_points_3d_conf
                    conf_sum += query_points_3d_conf
                kept_count += 1

        if kept_count == 0:
            continue
        if conf_sum > 1e-12:
            point = point_weighted / conf_sum
            conf = conf_sum / kept_count
        else:
            point = point_unweighted / kept_count
            conf = 0.0

        final_points.append(point.astype(np.float32))
        final_points_conf.append(np.float32(conf))

    final_track = [np.stack(track) if track else np.empty((0, 2), dtype=np.float32) for track in final_track]
    print("Num of Final Track: ", len(final_track))

    points_id = [np.stack(idx) if idx else np.empty((0,), dtype=np.int64) for idx in points_id]

    if final_points:
        final_points = np.stack(final_points)
        final_points_conf = np.stack(final_points_conf)
    else:
        final_points = np.empty((0, 3), dtype=np.float32)
        final_points_conf = np.empty((0,), dtype=np.float32)

    return final_track, points_id, final_points, final_points_conf
