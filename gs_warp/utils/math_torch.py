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


def matrix_from_quat(quaternions: torch.Tensor) -> torch.Tensor:
    """Convert rotations given as quaternions to rotation matrices.

    Args:
        quaternions: The quaternion orientation in (w, x, y, z). Shape is (..., 4).

    Returns:
        Rotation matrices. The shape is (..., 3, 3).

    Reference:
        https://github.com/facebookresearch/pytorch3d/blob/main/pytorch3d/transforms/rotation_conversions.py#L41-L70
    """
    r, i, j, k = torch.unbind(quaternions, -1)
    # pyre-fixme[58]: `/` is not supported for operand types `float` and `Tensor`.
    two_s = 2.0 / (quaternions * quaternions).sum(-1)

    o = torch.stack(
        (
            1 - two_s * (j * j + k * k),
            two_s * (i * j - k * r),
            two_s * (i * k + j * r),
            two_s * (i * j + k * r),
            1 - two_s * (i * i + k * k),
            two_s * (j * k - i * r),
            two_s * (i * k - j * r),
            two_s * (j * k + i * r),
            1 - two_s * (i * i + j * j),
        ),
        -1,
    )
    return o.reshape(quaternions.shape[:-1] + (3, 3))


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


def compute_cov3d_world(quat: torch.Tensor, scale: torch.Tensor):
    R = matrix_from_quat(quat)
    S2 = torch.diag_embed(scale.square())
    return R @ S2 @ R.transpose(-1, -2)


def compute_cov2d_screen(
    mean_camera: torch.Tensor,
    cov3d_camera: torch.Tensor,
    K: torch.Tensor,
):
    x, y, z = mean_camera.unbind(-1)
    fx = K[..., 0, 0, None]
    fy = K[..., 1, 1, None]
    # cx = K[..., 0, 2]
    # cy = K[..., 1, 2]

    z_inv = 1.0 / z
    z_inv_2 = z_inv.square()
    J = torch.stack([
        fx * z_inv, torch.zeros_like(x), -fx * x * z_inv_2,
        torch.zeros_like(x), fy * z_inv, -fy * y * z_inv_2,
    ], dim=-1).unflatten(-1, (2, 3))
    cov2d = J @ cov3d_camera @ J.transpose(-1, -2)
    return cov2d

