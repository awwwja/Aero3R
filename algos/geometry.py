# Includes code adapted from MERG3R (Cheng et al.), CC BY-NC 4.0.
# See LICENSE and README.md for attribution and license terms.
"""Camera projection helpers for tracking and bundle adjustment."""

import numpy as np
import torch


def project_3d_points_to_image_numpy(
        points: np.ndarray, rotation: np.ndarray, translation: np.ndarray, intrinsic: np.ndarray
    ):
    """
    Project the points using extrinsic and intrinsic to the image plane. 

    points: (P, 3) in world coordinate
    extrinsic:
      - rotation (3, 3)
      - translation (3, 1)
    intrinsic: (3, 3)

    return: 2d points (P, 2)
    """
    points_camera = rotation @ points.T + translation  # (3, P)

    points_img = intrinsic @ points_camera

    # Normalize the pixel coordinates
    z_coord = points_img[2, :].clip(1e-3)
    x = points_img[0, :] / z_coord
    y = points_img[1, :] / z_coord
    pixel_coords = np.stack([x, y], axis=1)  # (P, 2)

    # Mask: valid only if in front of camera
    valid_mask = points_camera[2, :] > 0

    return pixel_coords, valid_mask


def project_3d_points_to_image_torch(
        points: torch.Tensor, rotation: torch.Tensor, translation: torch.Tensor, intrinsic: torch.Tensor
    ):
    """
    Project the points using extrinsic and intrinsic to the image plane. 

    points: (P, 3) in world coordinate
    extrinsic:
      - rotation (3, 3)
      - translation (3, 1)
    intrinsic: (3, 3)

    return: 2d points (P, 2)
    """
    points_camera = rotation @ points.T + translation  # (3, P)

    points_img = intrinsic @ points_camera   # (3, P)

    # Normalize the pixel coordinates
    z_coord = points_img[2:3, :].clip(1e-3)
    xy = points_img[:2, :] / z_coord
    pixel_coords = xy.transpose(0, 1)

    # Mask: valid only if in front of camera
    valid_mask = points_camera[2, :] > 0

    return pixel_coords, valid_mask


def project_3d_points_to_image_batch(
        points: torch.Tensor, rotation: torch.Tensor, translation: torch.Tensor, intrinsic: torch.Tensor
    ):
    """
    Project the points using extrinsic and intrinsic to the image plane. 

    points: (N, P, 3) in world coordinate
    extrinsic:
      - rotation (N, 3, 3)
      - translation (N, 3, 1)
    intrinsic: (N, 3, 3)

    return: 2d points (N, P, 2)
    """
    points_camera = torch.einsum('nij,npj->npi', rotation, points).transpose(1, 2) + translation  # (N, 3, P)

    points_img = intrinsic @ points_camera

    # Normalize the pixel coordinates
    z_coord = points_img[:, 2:3, :].clip(1e-3)
    xy = points_img[:, :2, :] / z_coord
    pixel_coords = xy.permute(0, 2, 1)

    # Mask: valid only if in front of camera
    valid_mask = points_camera[:, 2, :] > 0

    return pixel_coords, valid_mask
