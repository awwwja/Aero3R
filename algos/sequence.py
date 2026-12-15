# Includes code adapted from MERG3R (Cheng et al.), CC BY-NC 4.0.
# See LICENSE and README.md for attribution and license terms.
import json
import os
from collections import deque

import numpy as np
import torch


class _LazyImageSplit:
    """Slice context image batches on demand without duplicating the full image tensor in RAM."""

    def __init__(self, images, index_lists):
        self._images = images
        self._index_lists = index_lists

    def __len__(self):
        return len(self._index_lists)

    def __getitem__(self, idx):
        indices = self._index_lists[idx]
        if isinstance(self._images, torch.Tensor):
            return self._images[indices]
        return torch.stack([self._images[i] for i in indices])

    def __iter__(self):
        for idx in range(len(self._index_lists)):
            yield self[idx]


class GraphCutSequence:
    """Load Aero3R contexts and assemble their overlapping reconstructions."""

    def __init__(self, image_list, image_names, chunks_json: str, device="cuda"):
        self.images = image_list
        self.image_names = image_names
        self.device = device
        with open(chunks_json) as f:
            data = json.load(f)

        # name → local index. JSON usually stores basenames, but some tools may
        # store relative paths; normalize both sides to basenames.
        self._name2idx = {os.path.basename(name): idx for idx, name in enumerate(image_names)}

        # Parse chunks: JSON keys are strings
        self._chunks_names  = {
            int(k): [os.path.basename(n) for n in v]
            for k, v in data["chunks"].items()
        }
        self._adjacency_raw = {int(k): {int(kk): vv for kk, vv in v.items()}
                               for k, v in data["adjacency"].items()}
        self.num_subsets = len(self._chunks_names)

        self.split()
        self.generate_edges()
        rows = [
            [child, parent, len(edge["parent_overlap_indices"])]
            for parent, children in self.edges.items()
            for child, edge in children.items()
        ]
        print(f"[TABLE] assembly {json.dumps(rows)}")
        print("SUBSET SIZES: ", [len(idx) for idx in self._subset_indices])

    @staticmethod
    def similarity_transform(extri, transform, scale):
        """Apply a similarity (rotation + translation + scale) transform.

        Args:
            extri (torch.Tensor):
                Tensor of shape (N, 3, 4) containing N extrinsic matrices.
            transform (np.ndarray or torch.Tensor):
                4 x 4 homogeneous transformation matrix.
            scale (float):
                Scale factor to apply to translation components.

        Returns:
            torch.Tensor:
                Transformed extrinsic matrices of shape (N, 3, 4).
        """
        extri = extri.to(device=transform.device)
        converted_curr_R = (extri[..., :3] @ transform[:3, :3].T)            # N, 3, 3
        converted_curr_t = scale * extri[:, :3, 3:] - converted_curr_R @ transform[None, :3, 3:] # N, 3, 1
        converted_extri = torch.cat([converted_curr_R, converted_curr_t], dim=-1)

        return converted_extri
    
    def transform_to_shared_frame(self, transforms, scales, node_id=None, parent_id=None):
        """Recursively merge local reconstructions into a shared global frame.

        Traverses the tree of local reconstruction clusters (defined by
        `self.edges`) and applies the given relative transforms and scales
        to produce a single global reconstruction. Updates
        `self.predictions` and `self.image_names`.

        Args:
            transforms (Dict[int, Dict[int, np.ndarray]]):
                Nested mapping from parent cluster ID to child cluster ID to
                4x4 transformation matrices.
            scales (Dict[int, Dict[int, float]]):
                Nested mapping from parent cluster ID to child cluster ID to
                scale factors.
            node_id (int, optional):
                Current cluster ID being processed. Defaults to the sequence
                alignment root, or 0 for sequence types that do not set one.
            parent_id (int, optional):
                Parent cluster ID. If None, treats `node_id` as the global root.

        Returns:
            Dict[str, np.ndarray or torch.Tensor]:
                Transformed prediction data for the subtree rooted at `node_id`.
        """
        if node_id is None:
            node_id = getattr(self, "alignment_root", 0)

        predictions = self.predictions
        edges = self.edges
        curr_node = predictions[node_id]
        transformed_node = {}
        from_numpy_alias = lambda x: torch.from_numpy(x).float().to(device='cpu')

        # True when the current node is the root node
        is_top_root = (parent_id is None) or (parent_id == node_id)
        # True when current node has no children in the tree
        is_leaf = node_id not in edges

        # ---------------- Overlap Handling ----------------
        # Indices of images that are in this cluster as well as parent cluster
        overlap_indices = []
        if not is_top_root: 
            overlap_indices = edges[parent_id][node_id]['child_overlap_indices']

        # Get the non overlapping indices so that we can propogate only the necessary information upwards the tree
        total_len = curr_node['extrinsic'].shape[0]
        total_indices = torch.arange(total_len, device='cpu')

        overlap_indices_tensor = torch.tensor(overlap_indices, dtype=torch.int, device='cpu')
        non_overlap_mask = torch.ones(total_len, dtype=torch.bool, device='cpu')
        non_overlap_mask[overlap_indices_tensor] = False
        non_overlap_indices = total_indices[non_overlap_mask]
        
        # Collect only the information that is in this node but not the parent node
        for key in curr_node.keys():
            if not isinstance(curr_node[key], np.ndarray) and not isinstance(curr_node[key], torch.Tensor): continue
            transformed_node[key] = from_numpy_alias(curr_node[key])[non_overlap_indices]
        # Collect image ids to make image_name reordering easier later
        transformed_node['image_ids'] = (self.subset_to_img_ids[node_id][non_overlap_indices]).to(device='cpu')
        
        # Root is a leaf so there is only one frame and nothing to do
        if is_leaf and is_top_root: return transformed_node
        
        if not is_leaf:
            # ---------------- Recursive Case ----------------
            # Collect each child's subtree extrinsics after transforming them into this node's frame
            for child_id in edges[node_id]:
                converted_child  = self.transform_to_shared_frame(transforms, scales, node_id=child_id, parent_id=node_id)
                for key in converted_child.keys():
                    if key not in ["tracks", "vis_scores", "points", "tracker_conf"]:
                        converted_child[key] = converted_child[key].to(device='cpu')
                        transformed_node[key] = torch.cat([transformed_node[key], converted_child[key]], dim=0)
            # Root is the global frame, no transformations to do from here
            if is_top_root:
                img_ids = transformed_node['image_ids'].numpy()
                _, first_occ = np.unique(img_ids, return_index=True)
                if len(first_occ) < len(img_ids):
                    keep = np.sort(first_occ)
                    for key in transformed_node:
                        if isinstance(transformed_node[key], torch.Tensor):
                            transformed_node[key] = transformed_node[key][keep]
                self.merged_predictions = transformed_node
                return self.merged_predictions

        # Transform entire subtree (including current node) into parent frame
        T = transforms[parent_id][node_id]
        scale = scales[parent_id][node_id]
        subtree_extri = transformed_node['extrinsic']

        converted_extri = self.similarity_transform(subtree_extri, T, scale)

        transformed_node['extrinsic'] = converted_extri
        transformed_node['depth'] *= scale
        intrinsic = transformed_node['intrinsic']
        # intrinsic[:, 0, 0], intrinsic[:, 1, 1] = intrinsic[:, 0, 0] / scale, intrinsic[:, 1, 1] / scale
        transformed_node['intrinsic'] = intrinsic
        
        for key in ["tracks", "vis_scores", "points", "tracker_conf"]:
            transformed_node.pop(key, None)

        return transformed_node
    

    def split(self):
        # Verify that chunks.json covers the exact set of input images (shared anchors across chunks are expected).
        dataset_names = set(self._name2idx)
        chunk_union = set().union(*(set(names) for names in self._chunks_names.values())) if self._chunks_names else set()
        missing_in_dataset = sorted(chunk_union - dataset_names)
        missing_in_chunks = sorted(dataset_names - chunk_union)
        if missing_in_dataset or missing_in_chunks:
            details = []
            if missing_in_dataset:
                details.append(
                    f"{len(missing_in_dataset)} frame(s) in chunks.json not found in image directory "
                    f"(e.g. {missing_in_dataset[:5]})"
                )
            if missing_in_chunks:
                details.append(
                    f"{len(missing_in_chunks)} input image(s) missing from chunks.json "
                    f"(e.g. {missing_in_chunks[:5]})"
                )
            raise ValueError(
                "Input image set does not match chunks.json: "
                + "; ".join(details)
                + ". Rebuild contexts from the current image directory."
            )

        subset_indices    = []
        names_split       = []
        subset_to_img_ids = {}
        # Remap original JSON chunk IDs → contiguous 0-based list positions
        self._old2new = {}   # original_ci → list_position
        self._chunk_names_by_new = {}

        new_ci = 0
        for ci in sorted(self._chunks_names):
            frame_names = self._chunks_names[ci]
            if not frame_names:
                raise ValueError(f"Empty context {ci} in chunks.json; rebuild contexts.")
            if len(frame_names) != len(set(frame_names)):
                seen = set()
                dupes = []
                for name in frame_names:
                    if name in seen and name not in dupes:
                        dupes.append(name)
                    seen.add(name)
                raise ValueError(
                    f"Duplicate frame(s) inside context {ci} in chunks.json: {dupes[:5]}"
                )
            indices = [self._name2idx[n] for n in frame_names]
            self._old2new[ci] = new_ci
            subset_indices.append(indices)
            names_split.append([self.image_names[i] for i in indices])
            self._chunk_names_by_new[new_ci] = list(frame_names)
            subset_to_img_ids[new_ci] = torch.tensor(indices, dtype=torch.int,
                                                      device=self.device)
            new_ci += 1

        self._subset_indices  = subset_indices
        self.image_split      = _LazyImageSplit(self.images, subset_indices)
        self.names_split      = names_split
        self.num_subsets      = new_ci
        self.subset_to_img_ids = subset_to_img_ids

    def generate_edges(self):
        def _resolve_overlap_indices(ci_new, cj_new, info):
            parent_names = self._chunk_names_by_new[ci_new]
            child_names = self._chunk_names_by_new[cj_new]
            parent_pos = {n: i for i, n in enumerate(parent_names)}
            child_pos = {n: i for i, n in enumerate(child_names)}

            shared = info.get("shared_frames", None)
            if shared is not None:
                shared = [os.path.basename(n) for n in shared]
                valid_shared = [n for n in shared if n in parent_pos and n in child_pos]
                return ([parent_pos[n] for n in valid_shared],
                        [child_pos[n] for n in valid_shared])

            # Backward-compatible fallback for older JSONs that only store
            # overlap indices. Validate bounds because chunks may have been
            # filtered against the current dataset.
            pai = list(info.get("parent_overlap_indices", []))
            cai = list(info.get("child_overlap_indices", []))
            if len(pai) != len(cai):
                return [], []
            valid_pairs = [
                (p, c) for p, c in zip(pai, cai)
                if 0 <= p < len(parent_names) and 0 <= c < len(child_names)
            ]
            if not valid_pairs:
                return [], []
            return [p for p, _ in valid_pairs], [c for _, c in valid_pairs]

        # Build full bidirectional adjacency using remapped IDs
        full_adj = {}
        for ci, neighbours in self._adjacency_raw.items():
            if ci not in self._old2new:
                continue
            ci_new = self._old2new[ci]
            for cj, info in neighbours.items():
                if cj not in self._old2new:
                    continue
                cj_new = self._old2new[cj]
                pai, cai = _resolve_overlap_indices(ci_new, cj_new, info)
                if not pai:
                    continue
                full_adj.setdefault(ci_new, {})[cj_new] = {
                    "parent_overlap_indices": pai,
                    "child_overlap_indices":  cai,
                }

        self.full_edges = full_adj
        self.edges = self._maximum_overlap_tree(full_adj)

    def _maximum_overlap_tree(self, full_adj):
        """Construct the overlap-weighted maximum spanning tree for Stage 3 global assembly.

        Edge weights equal the number of shared anchor frames between neighboring
        contexts. The tree is rooted at the context with the largest weighted
        degree, and pairwise Sim(3) transforms are composed along the tree to
        map all local reconstructions into the root coordinate frame.
        """
        if self.num_subsets == 0:
            raise RuntimeError("[GRAPH_CUT] no non-empty contexts remain after matching image names")
        if self.num_subsets == 1:
            self.alignment_root = 0
            print("[GRAPH_CUT] single context: no cross-context alignment edges required")
            return {}

        def _edge_info(parent, child):
            if parent in full_adj and child in full_adj[parent]:
                return full_adj[parent][child]
            if child in full_adj and parent in full_adj[child]:
                rev = full_adj[child][parent]
                return {
                    "parent_overlap_indices": rev["child_overlap_indices"],
                    "child_overlap_indices": rev["parent_overlap_indices"],
                }
            return None

        edge_by_pair = {}
        for src, neighbours in full_adj.items():
            for dst, info in neighbours.items():
                if src == dst:
                    continue
                pair = tuple(sorted((src, dst)))
                shared = len(info["parent_overlap_indices"])
                if shared <= 0:
                    continue
                if pair not in edge_by_pair or shared > edge_by_pair[pair]["shared"]:
                    edge_by_pair[pair] = {"shared": shared, "src": src, "dst": dst}

        candidates = [
            (meta["shared"], pair[0], pair[1])
            for pair, meta in edge_by_pair.items()
        ]
        if not candidates and self.num_subsets > 1:
            raise RuntimeError("[GRAPH_CUT] no valid overlap edges found")

        def _build_mst(min_shared):
            parent = list(range(self.num_subsets))
            rank = [0] * self.num_subsets

            def find(x):
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            def union(a, b):
                ra, rb = find(a), find(b)
                if ra == rb:
                    return False
                if rank[ra] < rank[rb]:
                    ra, rb = rb, ra
                parent[rb] = ra
                if rank[ra] == rank[rb]:
                    rank[ra] += 1
                return True

            selected = []
            usable = [e for e in candidates if e[0] >= min_shared]
            for shared, a, b in sorted(usable, key=lambda x: (-x[0], x[1], x[2])):
                if union(a, b):
                    selected.append((shared, a, b))
                    if len(selected) == self.num_subsets - 1:
                        break

            roots = {find(i) for i in range(self.num_subsets)}
            return selected, roots

        selected = None
        selected_min_shared = None
        roots = None
        for min_shared in (10, 5, 3, 1):
            selected_try, roots_try = _build_mst(min_shared)
            if len(roots_try) == 1:
                selected = selected_try
                selected_min_shared = min_shared
                roots = roots_try
                break

        if selected is None:
            selected, roots = _build_mst(1)
            raise RuntimeError(
                f"[GRAPH_CUT] overlap graph is disconnected: {len(roots)} components; "
                "regenerate chunks with connectivity-preserving overlap"
            )

        tree_adj = {i: {} for i in range(self.num_subsets)}
        weighted_degree = {i: 0 for i in range(self.num_subsets)}
        for shared, a, b in selected:
            tree_adj[a][b] = shared
            tree_adj[b][a] = shared
            weighted_degree[a] += shared
            weighted_degree[b] += shared

        root = max(range(self.num_subsets), key=lambda i: (weighted_degree[i], -i))
        self.alignment_root = root
        edges = {}
        visited = {root}
        q = deque([root])
        while q:
            parent = q.popleft()
            children = sorted(tree_adj[parent], key=lambda c: (-tree_adj[parent][c], c))
            for child in children:
                if child in visited:
                    continue
                info = _edge_info(parent, child)
                if info is None:
                    raise RuntimeError(f"[GRAPH_CUT] missing directed edge info for {parent}->{child}")
                visited.add(child)
                q.append(child)
                edges.setdefault(parent, {})[child] = {
                    "parent":                 parent,
                    "child":                  child,
                    "parent_overlap_indices": info["parent_overlap_indices"],
                    "child_overlap_indices":  info["child_overlap_indices"],
                }

        if len(visited) < self.num_subsets:
            missed = sorted(set(range(self.num_subsets)) - visited)
            raise RuntimeError(
                f"[GRAPH_CUT] maximum-overlap tree covers {len(visited)}/{self.num_subsets} nodes; "
                f"unreachable chunks (first 10): {missed[:10]}"
            )

        tree_overlaps = [shared for shared, _, _ in selected]
        print(
            "[GRAPH_CUT] alignment tree: "
            f"root={root}, min_shared_filter={selected_min_shared}, "
            f"edges={len(selected)}, overlap min/mean/max="
            f"{min(tree_overlaps)}/{np.mean(tree_overlaps):.1f}/{max(tree_overlaps)}"
        )
        return edges
