import torch
import numpy as np
import json

from pathlib import Path
from plyfile import PlyData
from scipy.spatial.transform import Rotation as R

from dataclasses import dataclass

@dataclass
class Gaussians:
  means: torch.Tensor
  scales: torch.Tensor
  quats: torch.Tensor
  colors: torch.Tensor
  colors_viser: torch.Tensor
  opacities: torch.Tensor
  sh_degree: int
  _numpy: bool

  def numpy(self):
    if self._numpy:
      return self
    return Gaussians(
      means=self.means.cpu().numpy(),
      scales=self.scales.cpu().numpy(),
      quats=self.quats.cpu().numpy(),
      colors=self.colors.cpu().numpy(),
      colors_viser=self.colors_viser.cpu().numpy(),
      opacities=self.opacities.cpu().numpy(),
      sh_degree=self.sh_degree,
      _numpy=True,
    )
  
  def torch(self, device: str = 'cpu'):
    if self._numpy:
      def to_torch(x):
        return torch.from_numpy(x).float().to(device)
    else:
      def to_torch(x):
        return x.float().to(device)
    return Gaussians(
      means=to_torch(self.means),
      scales=to_torch(self.scales),
      quats=to_torch(self.quats),
      colors=to_torch(self.colors),
      colors_viser=to_torch(self.colors_viser),
      opacities=to_torch(self.opacities),
      sh_degree=self.sh_degree,
      _numpy=False,
    )


def load_ply_gaussians(ply_path: Path):
    """
    Load Gaussian parameters from a PLY file.
    Adopted from https://github.com/escontra/gauss_gym/blob/main/gauss_gym/utils/batch_gs_renderer.py
    
    """
    ply_path = Path(ply_path)
    with ply_path.open('rb') as f:
      plydata = PlyData.read(f)
      v = plydata['vertex']

    # Load positions
    means = np.stack([v['x'], v['y'], v['z']], axis=-1, dtype=np.float32)

    # Load scales
    scales = np.stack([v['scale_0'], v['scale_1'], v['scale_2']], axis=-1, dtype=np.float32)
    scales = np.exp(scales)  # Convert from log-space

    # Load rotations
    quats = np.stack([v['rot_0'], v['rot_1'], v['rot_2'], v['rot_3']], axis=-1, dtype=np.float32)
    quats = quats / np.linalg.norm(quats, axis=-1, keepdims=True)

    SH_C0 = 0.28209479177387814
    colors_viser = np.stack([v['f_dc_0'], v['f_dc_1'], v['f_dc_2']], axis=1, dtype=np.float32)
    colors_viser = 0.5 + SH_C0 * colors_viser

    # Load spherical harmonics
    sh_components = [np.stack([v[f'f_dc_{i}'] for i in range(3)], axis=-1)]

    num_rest_coeffs = sum(1 for name in v.dtype().names if name.startswith('f_rest_'))
    num_bases = num_rest_coeffs // 3
    for i in range(num_bases):
      sh_3chan = np.zeros((len(v), 3))
      for j in range(3):
        sh_3chan[:, j] = v[f'f_rest_{i + num_bases * j}']
      sh_components.append(sh_3chan)

    colors = np.stack(sh_components, axis=1)
    # Load opacity
    opacities = v['opacity']
    # INSERT_YOUR_CODE
    # Use sigmoid to map opacities (logit/linear) to (0, 1) range.
    def np_sigmoid(x):
        return 1 / (1 + np.exp(-x))
    opacities = np_sigmoid(opacities)  # Convert from logit-space

    # Calculate SH degree
    sh_degree = int(np.sqrt(colors.shape[1]) - 1)
    return Gaussians(means, scales, quats, colors, colors_viser, opacities, sh_degree, _numpy=True)


def load_splatfacto_gaussians(ply_path: Path):
  gaussians = load_ply_gaussians(ply_path)
  with open(ply_path.parent / "dataparser_transforms.json", "r") as f:
    dataparser_transforms = json.load(f)
  dataparser_scale = dataparser_transforms["scale"]
  dataparser_transform = np.array(dataparser_transforms["transform"])
  
  # Apply scale
  gaussians.means = gaussians.means / dataparser_scale
  gaussians.scales = gaussians.scales / dataparser_scale
  
  # Apply transform matrix
  # Extract rotation and translation from 4x4 transform matrix
  transform_mat = dataparser_transform[:3, :3]
  transform_rot = R.from_matrix(transform_mat)
  transform_trans = dataparser_transform[:3, 3]

  frame_rot = R.from_euler("x", np.pi)

  # option 1 (wrong): apply the transform
  # gaussians.means = np.ascontiguousarray(transform_rot.apply(gaussians.means) + transform_trans)
  # gaussians.quats = (transform_rot * R.from_quat(gaussians.quats, scalar_first=True)).as_quat(scalar_first=True)
  
  # option 2 (correct): apply the inverse transform
  gaussians.means = np.ascontiguousarray(transform_rot.inv().apply(gaussians.means - transform_trans))
  gaussians.quats = (transform_rot.inv() * R.from_quat(gaussians.quats, scalar_first=True)).as_quat(scalar_first=True)
  
  gaussians.means = np.ascontiguousarray(frame_rot.apply(gaussians.means))
  gaussians.quats = (frame_rot * R.from_quat(gaussians.quats, scalar_first=True)).as_quat(scalar_first=True)
  return gaussians

