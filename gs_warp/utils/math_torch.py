import torch


def quat_rotate_inverse(quat: torch.Tensor, vec: torch.Tensor):
    """Apply an inverse quaternion rotation to a vector.

    Args:
        quat: The quaternion in (w, x, y, z). Shape is (..., 4).
        vec: The vector in (x, y, z). Shape is (..., 3).

    Returns:
        The rotated vector in (x, y, z). Shape is (..., 3).
    """
    xyz = quat[..., 1:]
    t = xyz.cross(vec, dim=-1) * 2
    return (vec - quat[..., 0:1] * t + xyz.cross(t, dim=-1))


def world2camera(
    x_world: torch.Tensor, # [N, 3]
    camera_position: torch.Tensor, # [N, 3]
    camera_wxyz: torch.Tensor, # [N, 4]
) -> torch.Tensor: # [N, 3]
    return quat_rotate_inverse(camera_wxyz, x_world - camera_position)


def camera2screen(
    x_camera: torch.Tensor, # [N, 3]
    K: torch.Tensor, # [N, 3, 3]
) -> torch.Tensor: # [N, 2]
    fx = K[..., 0, 0]
    fy = K[..., 1, 1]
    cx = K[..., 0, 2]
    cy = K[..., 1, 2]
    u = cx + fx * x_camera[..., 0] / x_camera[..., 2]
    v = cy + fy * x_camera[..., 1] / x_camera[..., 2]
    return torch.stack([u, v], dim=-1)

