import torch
import os
from torchvision.utils import (
    draw_keypoints as _draw_keypoints,
    draw_bounding_boxes as _draw_bounding_boxes,
)
from typing import Optional, List
from .math_torch import world2camera, camera2screen


def _find_system_font() -> Optional[str]:
    """Find a valid system font path for torchvision."""
    # Common font paths to try
    font_candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/ubuntu/Ubuntu-Regular.ttf",
        "/usr/share/fonts/truetype/ubuntu/Ubuntu-Bold.ttf",
    ]
    
    for font_path in font_candidates:
        if os.path.exists(font_path):
            return font_path
    
    # Fallback: try to find any font using fc-list
    try:
        import subprocess
        result = subprocess.run(
            ["fc-list", ":", "file"],
            capture_output=True,
            text=True,
            timeout=1
        )
        if result.returncode == 0 and result.stdout:
            # Get first available font file
            for line in result.stdout.split('\n'):
                if line.strip() and os.path.exists(line.strip()):
                    return line.strip()
    except Exception:
        pass
    
    return None

FONT_PATH = _find_system_font()


def draw_keypoints(
    image_hwc: torch.Tensor,
    keypoints_2d: torch.Tensor,
    colors: str = "red",
    radius: int = 3,
):
    # torchvision takes image in (C, H, W) format
    image_chw = image_hwc.permute(2, 0, 1)
    image_chw = _draw_keypoints(image_chw, keypoints_2d, colors=colors, radius=radius)
    image_hwc = image_chw.permute(1, 2, 0)
    return image_hwc


def draw_bounding_boxes(
    image_hwc: torch.Tensor,
    bounding_boxes: torch.Tensor,
    labels: Optional[List[str]] = None,
    colors: str = "red",
    width: int = 2,
    font_size: Optional[int] = None,
):
    """
    Draw bounding boxes on an image.
    
    Args:
        image_hwc: Image tensor in (H, W, C) format
        bounding_boxes: Bounding boxes tensor
        labels: Optional list of labels for each bounding box
        colors: Color for bounding boxes
        width: Width of bounding box lines
        font_size: Font size for labels. If None, uses default.
    """
    image_chw = image_hwc.permute(2, 0, 1)
    
    image_chw = _draw_bounding_boxes(
        image_chw,
        bounding_boxes,
        labels,
        colors=colors,
        width=width,
        font=FONT_PATH,
        font_size=font_size,
    )
    image_hwc = image_chw.permute(1, 2, 0)
    return image_hwc


def draw_cov3d_samples(
    image_hwc: torch.Tensor,
    means_world: torch.Tensor, # [num_gaussians, 3]
    cov3d_world: torch.Tensor, # [num_gaussians, 3, 3]
    camera_position: torch.Tensor,
    camera_quat: torch.Tensor,
    K: torch.Tensor,
    color: str = "white",
    num_samples: int = 128,
):
    samples_world = torch.distributions.MultivariateNormal(means_world, cov3d_world).sample((num_samples,))
    samples_camera = world2camera(
        samples_world, # [num_samples, num_gaussians, 3]
        camera_position.reshape(1, 1, 3),
        camera_quat.reshape(1, 1, 4),
    )
    samples_screen = camera2screen(
        samples_camera, # [num_samples, num_gaussians, 2]
        K.reshape(1, 1, 3, 3),
    )
    image_hwc = draw_keypoints(image_hwc, samples_screen.reshape(1, -1, 2), colors=color, radius=2)
    return image_hwc


def draw_cov2d_samples(
    image_hwc: torch.Tensor,
    means_screen: torch.Tensor, # [num_gaussians, 2]
    cov2d_screen: torch.Tensor, # [num_gaussians, 2, 2]
    color: str = "purple",
    num_samples: int = 128,
):
    samples_screen = torch.distributions.MultivariateNormal(means_screen, cov2d_screen).sample((num_samples,))
    image_hwc = draw_keypoints(image_hwc, samples_screen, colors=color, radius=2)
    return image_hwc

