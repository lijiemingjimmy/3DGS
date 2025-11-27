import torch
import warp as wp
import viser
import nerfview
import time
import numpy as np

from scipy.spatial.transform import Rotation as R

from gs_warp.utils import math_torch, math_warp
from gs_warp.utils.vis import (
    draw_bounding_boxes,
    draw_cov3d_samples,
    draw_cov2d_samples,
)

wp.init()

ALPHA_THRESHOLD = 1.0 / 255.0

@wp.kernel(enable_backward=False)
def project_kernel(
    # inputs
    means_world: wp.array(dtype=wp.vec3),
    quats: wp.array(dtype=wp.quat),
    scales: wp.array(dtype=wp.vec3),
    opacities: wp.array(dtype=wp.float32), # [n_gaussians]
    Ks: wp.array(dtype=wp.mat33), # [num_cameras]
    camera_positions: wp.array(dtype=wp.vec3),
    camera_quats: wp.array(dtype=wp.quat),
    width: int,
    height: int,
    # outputs
    means_camera: wp.array(dtype=wp.vec3, ndim=2), # [n_cameras, n_gaussians]
    means_screen: wp.array(dtype=wp.vec2, ndim=2), # [n_cameras, n_gaussians]
    cov3ds_world: wp.array(dtype=wp.mat33, ndim=2), # [n_cameras, n_gaussians]
    cov2ds_screen: wp.array(dtype=wp.mat22, ndim=2), # [n_cameras, n_gaussians]
    # isotropic bboxes from eigenvalues of cov2d_screen
    bbox_mins1: wp.array(dtype=wp.vec2, ndim=2), # [n_cameras, n_gaussians]
    bbox_maxs1: wp.array(dtype=wp.vec2, ndim=2), # [n_cameras, n_gaussians]
    # tight bboxes from gsplat (https://arxiv.org/pdf/2402.00525)
    bbox_mins2: wp.array(dtype=wp.vec2, ndim=2), # [n_cameras, n_gaussians]
    bbox_maxs2: wp.array(dtype=wp.vec2, ndim=2), # [n_cameras, n_gaussians]
    # tight bboxes with opacity awareness from gsplat
    bbox_mins3: wp.array(dtype=wp.vec2, ndim=2), # [n_cameras, n_gaussians]
    bbox_maxs3: wp.array(dtype=wp.vec2, ndim=2), # [n_cameras, n_gaussians]
):
    cid, gid = wp.tid()
    mean_world = means_world[gid]
    quat = quats[gid]
    scale = scales[gid]
    opacity = opacities[gid]

    camera_position = camera_positions[cid]
    camera_quat = camera_quats[cid]
    camera_mat = wp.quat_to_matrix(camera_quat)
    K = Ks[cid]
    fx = K[0, 0]
    fy = K[1, 1]
    tan_half_fov_x = wp.atan(wp.float32(width) / (2.0 * fx))
    tan_half_fov_y = wp.atan(wp.float32(height) / (2.0 * fy))

    cov3d_world = math_warp.compute_cov3d_world(quat, scale)
    cov3d_camera = wp.transpose(camera_mat) @ cov3d_world @ camera_mat
    # order matters. uncomment the next line to see the difference
    # cov3d_camera = camera_mat @ cov3d_world @ wp.transpose(camera_mat)
    mean_camera = wp.quat_rotate_inv(camera_quat, mean_world - camera_position)
    mean_screen = math_warp.camera2screen(mean_camera, K)
    cov2d_screen = math_warp.compute_cov2d_screen(
        mean_camera,
        cov3d_camera,
        K,
        tan_half_fov_x,
        tan_half_fov_y,
        width, height,
    )
    
    # write outputs
    means_camera[cid, gid] = mean_camera
    means_screen[cid, gid] = mean_screen
    cov3ds_world[cid, gid] = cov3d_world
    cov2ds_screen[cid, gid] = cov2d_screen

    extend = 3.33

    # compute screen-space radius to find bounding boxes
    # method 1: from eigenvalues of cov2d_screen, may OVER- OR UNDER-estimate the radius
    eigvals = math_warp.eigvals22(cov2d_screen)
    radius_x = extend * wp.sqrt(eigvals[0])
    radius_y = extend * wp.sqrt(eigvals[0])
    bbox_mins1[cid, gid] = mean_screen - wp.vec2(radius_x, radius_y)
    bbox_maxs1[cid, gid] = mean_screen + wp.vec2(radius_x, radius_y)

    # method 2: from gsplat (https://arxiv.org/pdf/2402.00525), tight
    radius_x = wp.ceil(extend * wp.sqrt(cov2d_screen[0, 0]))
    radius_y = wp.ceil(extend * wp.sqrt(cov2d_screen[1, 1]))
    bbox_mins2[cid, gid] = mean_screen - wp.vec2(radius_x, radius_y)
    bbox_maxs2[cid, gid] = mean_screen + wp.vec2(radius_x, radius_y)

    # method 3: with opacity awareness, even tighter
    opacity_ratio = wp.max(opacity, ALPHA_THRESHOLD) / ALPHA_THRESHOLD # avoid sqrt of negative number
    extend = wp.min(extend, wp.sqrt(2.0 * wp.log(opacity_ratio + 1e-6)))
    radius_x = wp.ceil(extend * wp.sqrt(cov2d_screen[0, 0]))
    radius_y = wp.ceil(extend * wp.sqrt(cov2d_screen[1, 1]))
    bbox_mins3[cid, gid] = mean_screen - wp.vec2(radius_x, radius_y)
    bbox_maxs3[cid, gid] = mean_screen + wp.vec2(radius_x, radius_y)


class GaussianSplattingRenderer:
    def __init__(
        self,
        means: torch.Tensor,
        quats: torch.Tensor,
        scales: torch.Tensor,
        colors: torch.Tensor,
        opacities: torch.Tensor,
        device: torch.device = torch.device("cuda"),
    ):
        self.means = means.to(device)
        self.quats = quats.to(device).reshape(self.num_gaussians, 4)
        self.scales = scales.to(device).reshape(self.num_gaussians, 3)
        self.colors = colors.to(device).reshape(self.num_gaussians, 3)
        self.opacities = opacities.to(device).reshape(self.num_gaussians)
        self.device = device

    @property
    def num_gaussians(self):
        return self.means.shape[0]
    
    def render(
        self,
        camera_positions: torch.Tensor,
        camera_quats: torch.Tensor,
        Ks: torch.Tensor,
        width: int,
        height: int,
    ):
        num_cameras = camera_positions.shape[0]
        
        means_camera = torch.zeros((num_cameras, self.num_gaussians, 3), device=self.device)
        means_screen = torch.zeros((num_cameras, self.num_gaussians, 2), device=self.device)
        cov3ds_world = torch.zeros((num_cameras, self.num_gaussians, 3, 3), device=self.device)
        cov2ds_screen = torch.zeros((num_cameras, self.num_gaussians, 2, 2), device=self.device)
        bbox_mins1 = torch.zeros((num_cameras, self.num_gaussians, 2), device=self.device)
        bbox_maxs1 = torch.zeros((num_cameras, self.num_gaussians, 2), device=self.device)
        bbox_mins2 = torch.zeros((num_cameras, self.num_gaussians, 2), device=self.device)
        bbox_maxs2 = torch.zeros((num_cameras, self.num_gaussians, 2), device=self.device)
        bbox_mins3 = torch.zeros((num_cameras, self.num_gaussians, 2), device=self.device)
        bbox_maxs3 = torch.zeros((num_cameras, self.num_gaussians, 2), device=self.device)

        wp.launch(
            project_kernel,
            dim=[num_cameras, self.num_gaussians],
            inputs=[
                wp.from_torch(self.means, dtype=wp.vec3),
                wp.from_torch(self.quats.roll(-1, 1), dtype=wp.quat), # wxyz -> xyzw
                wp.from_torch(self.scales, dtype=wp.vec3),
                wp.from_torch(self.opacities, dtype=wp.float32),
                wp.from_torch(Ks, dtype=wp.mat33),
                wp.from_torch(camera_positions, dtype=wp.vec3),
                wp.from_torch(camera_quats.roll(-1, 1), dtype=wp.quat), # wxyz -> xyzw
                wp.int32(width),
                wp.int32(height),
            ],
            outputs=[
                wp.from_torch(means_camera, dtype=wp.vec3),
                wp.from_torch(means_screen, dtype=wp.vec2),
                wp.from_torch(cov3ds_world, dtype=wp.mat33),
                wp.from_torch(cov2ds_screen, dtype=wp.mat22),
                wp.from_torch(bbox_mins1, dtype=wp.vec2),
                wp.from_torch(bbox_maxs1, dtype=wp.vec2),
                wp.from_torch(bbox_mins2, dtype=wp.vec2),
                wp.from_torch(bbox_maxs2, dtype=wp.vec2),
                wp.from_torch(bbox_mins3, dtype=wp.vec2),
                wp.from_torch(bbox_maxs3, dtype=wp.vec2),
            ],
        )
        image = torch.zeros((num_cameras, height, width, 3), device=self.device)
        # we visualize the gaussians by sampling M points from the gaussian 
        # and projecting them to the screen
        image[0] = draw_cov3d_samples(image[0], self.means, cov3ds_world[0], camera_positions[0], camera_quats[0], Ks[0])
        image[0] = draw_cov2d_samples(image[0], means_screen[0], cov2ds_screen[0])
        bboxes1 = torch.cat([bbox_mins1[0], bbox_maxs1[0]], dim=1)
        image[0] = draw_bounding_boxes(image[0], bboxes1, colors="red", width=2)
        bboxes2 = torch.cat([bbox_mins2[0], bbox_maxs2[0]], dim=1)
        image[0] = draw_bounding_boxes(image[0], bboxes2, colors="green", width=2)
        bboxes3 = torch.cat([bbox_mins3[0], bbox_maxs3[0]], dim=1)
        image[0] = draw_bounding_boxes(image[0], bboxes3, colors="blue", width=2)
        return image
    
    @classmethod
    def debug_scene(cls, seed: int = 42):
        np.random.seed(seed)
        torch.manual_seed(seed)
        means = torch.tensor([
            [0., 0., 0.],
            [3., 0., 0.],
            [0., 2., 0.],
            [0., -2., 0.],
            [0., 0., 1.],
            [10., 0., 0.], # not in frustum
        ])
        # quats = torch.tensor([
        #     [1., 0., 0., 0.],
        #     [1., 0., 0., 0.],
        #     [1., 0., 0., 0.],
        #     [1., 0., 0., 0.],
        #     [1., 0., 0., 0.],
        # ])
        quats = torch.tensor(R.random(len(means)).as_quat(scalar_first=True), dtype=torch.float32)
        scales = torch.tensor([
            [3., 3., 1.],
            [1., 3., 3.],
            [4., 1., 1.],
            [4., 1., 1.],
            [1., 1., 1.],
            [1., 1., 1.],
        ]) * 0.1
        colors = torch.tensor([
            [1., 0., 0.],
            [0., 1., 0.],
            [0., 0., 1.],
            [0., 0., 1.],
            [1., 1., 1.],
            [1., 1., 1.],
        ])
        opacities = torch.exp(-torch.rand(len(means), dtype=torch.float32))
        return cls(means, quats, scales, colors, opacities, device="cuda")


if __name__ == "__main__":
    server = viser.ViserServer(title="Gaussian Splatting Renderer")
    gs = GaussianSplattingRenderer.debug_scene()

    def render_fn(camera_state: nerfview.CameraState, render_tab_state: nerfview.RenderTabState):
        
        if render_tab_state.preview_render:
            width = render_tab_state.render_width
            height = render_tab_state.render_height
        else:
            width = render_tab_state.viewer_width
            height = render_tab_state.viewer_height
        
        K = camera_state.get_K([width, height])
        
        camera = server.get_clients()[0].camera
        camera_rot = R.from_quat(camera.wxyz, scalar_first=True)
        # camera_rot = camera_rot * R.from_rotvec(np.pi * np.array([1., 0., 0.]))
        camera_position = camera.position
        camera_quat = camera_rot.as_quat(scalar_first=True)
        image = gs.render(
            torch.tensor(camera_position, dtype=torch.float32, device=gs.device).unsqueeze(0),
            torch.tensor(camera_quat, dtype=torch.float32, device=gs.device).unsqueeze(0),
            torch.tensor(K, dtype=torch.float32, device=gs.device).unsqueeze(0),
            width,
            height,
        )[0]
        return image.cpu().numpy()

    viewer = nerfview.Viewer(server, render_fn=render_fn)


    while True:
        time.sleep(0.01)

