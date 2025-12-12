import torch
import warp as wp
import viser
import nerfview
import numpy as np
import time

from scipy.spatial.transform import Rotation as R
from gsplat.rendering import rasterization

from gs_warp.utils import math_torch, math_warp, data
from gs_warp.utils.vis import draw_bounding_boxes

wp.init()

evaluate_sh = math_warp.make_evaluate_sh(sh_degree=3)

ALPHA_THRESHOLD = 1.0 / 255.0
RADIUS_CLIP = 3.0
EPS2D = 0.3

@wp.kernel(enable_backward=False)
def project_cull_and_count_kernel(
    # inputs
    means_world: wp.array(dtype=wp.vec3),
    quats: wp.array(dtype=wp.quat),
    scales: wp.array(dtype=wp.vec3),
    opacities: wp.array(dtype=wp.float32), # [n_gaussians]
    Ks: wp.array(dtype=wp.mat33), # intrinsic matrix
    camera_positions: wp.array(dtype=wp.vec3),
    camera_quats: wp.array(dtype=wp.quat),
    width: int,
    height: int,
    tile_size: int,
    # outputs
    means_camera: wp.array(dtype=wp.vec3, ndim=2), # [n_cameras, n_gaussians]
    means_screen: wp.array(dtype=wp.vec2, ndim=2), # [n_cameras, n_gaussians]
    cov3ds_world: wp.array(dtype=wp.mat33, ndim=2), # [n_cameras, n_gaussians]
    cov2ds_screen: wp.array(dtype=wp.mat22, ndim=2), # [n_cameras, n_gaussians]
    conics: wp.array(dtype=wp.vec3, ndim=2), # [n_cameras, n_gaussians]
    view_directions: wp.array(dtype=wp.vec3, ndim=2), # [n_cameras, n_gaussians]
    bbox_mins: wp.array(dtype=wp.vec2, ndim=2), # [n_cameras, n_gaussians]
    bbox_maxs: wp.array(dtype=wp.vec2, ndim=2), # [n_cameras, n_gaussians]
    tiles_touched: wp.array(dtype=wp.int32, ndim=2), # [n_cameras, n_gaussians]
    tile_mins: wp.array(dtype=wp.vec2i, ndim=2), # [n_cameras, n_gaussians]
    tile_maxs: wp.array(dtype=wp.vec2i, ndim=2), # [n_cameras, n_gaussians]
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
    tan_half_fov_x = wp.float32(width) / (2.0 * fx)
    tan_half_fov_y = wp.float32(height) / (2.0 * fy)

    cov3d_world = math_warp.compute_cov3d_world(quat, scale)
    cov3d_camera = wp.transpose(camera_mat) @ cov3d_world @ camera_mat
    mean_camera = wp.quat_rotate_inv(camera_quat, mean_world - camera_position)

    # beyond near/far plane
    if mean_camera.z < 0.01 or mean_camera.z > 1e10:
        tiles_touched[cid, gid] = 0
        return
    
    mean_screen = math_warp.camera2screen(mean_camera, K)
    cov2d_screen = math_warp.compute_cov2d_screen(
        mean_camera,
        cov3d_camera,
        K,
        tan_half_fov_x,
        tan_half_fov_y,
        width,
        height,
    )
    
    means_camera[cid, gid] = mean_camera
    means_screen[cid, gid] = mean_screen
    cov3ds_world[cid, gid] = cov3d_world
    cov2ds_screen[cid, gid] = cov2d_screen

    # det_orig = cov2d_screen[0, 0] * cov2d_screen[1, 1] - cov2d_screen[0, 1] * cov2d_screen[1, 0]
    # cov2d_screen[0, 0] += 10.0
    # cov2d_screen[1, 1] += 10.0
    # det_blur = cov2d_screen[0, 0] * cov2d_screen[1, 1] - cov2d_screen[0, 1] * cov2d_screen[1, 0]
    # compensation = wp.sqrt(wp.max(0.0, det_orig / det_blur))

    # method 3: with opacity awareness, even tighter
    extend = 3.33
    opacity_ratio = wp.max(opacity, ALPHA_THRESHOLD) / ALPHA_THRESHOLD # avoid sqrt of negative number
    extend = wp.min(extend, wp.sqrt(2.0 * wp.log(opacity_ratio + 1e-6)))
    radius_x = wp.ceil(extend * wp.sqrt(cov2d_screen[0, 0]))
    radius_y = wp.ceil(extend * wp.sqrt(cov2d_screen[1, 1]))

    if radius_x <= RADIUS_CLIP and radius_y <= RADIUS_CLIP:
        tiles_touched[cid, gid] = 0
        return
    
    bbox_min = mean_screen - wp.vec2(radius_x, radius_y)
    bbox_max = mean_screen + wp.vec2(radius_x, radius_y)
    bbox_mins[cid, gid] = bbox_min
    bbox_maxs[cid, gid] = bbox_max

    if (mean_screen.x + radius_x <= 0 
        or mean_screen.x - radius_x >= width 
        or mean_screen.y + radius_y <= 0 
        or mean_screen.y - radius_y >= height):
        tiles_touched[cid, gid] = 0 
        return
    
    tile_size_f = wp.float32(tile_size)
    num_tiles_x = wp.int32((width + tile_size - 1) / tile_size)
    num_tiles_y = wp.int32((height + tile_size - 1) / tile_size)

    tile_x_start = wp.max(0, wp.int32(bbox_min.x / tile_size_f))
    tile_x_end = wp.min(num_tiles_x, wp.int32((bbox_max.x + tile_size_f - 1.0) / tile_size_f))
    tile_y_start = wp.max(0, wp.int32(bbox_min.y / tile_size_f))
    tile_y_end = wp.min(num_tiles_y, wp.int32((bbox_max.y + tile_size_f - 1.0) / tile_size_f))
    
    tiles_touched[cid, gid] = (tile_x_end - tile_x_start) * (tile_y_end - tile_y_start)
    tile_mins[cid, gid] = wp.vec2i(tile_x_start, tile_y_start)
    tile_maxs[cid, gid] = wp.vec2i(tile_x_end, tile_y_end)

    cov2d_inv = wp.inverse(cov2d_screen)
    conics[cid, gid] = wp.vec3(cov2d_inv[0, 0], cov2d_inv[0, 1], cov2d_inv[1, 1])
    # conics[cid, gid] = math_warp.compute_conics(cov2d_screen)
    # used for spherical harmonics evaluation
    # note that this is the world-frame view direction
    view_directions[cid, gid] = wp.normalize(mean_world - camera_position)


@wp.kernel
def assign_kernel(
    # inputs
    means_camera: wp.array(dtype=wp.vec3, ndim=2), # [n_cameras, n_gaussians]
    tiles_touched: wp.array(dtype=wp.int32, ndim=2), # [n_cameras, n_gaussians]
    write_starts: wp.array(dtype=wp.int32, ndim=2), # [n_cameras, n_gaussians]
    tile_starts: wp.array(dtype=wp.vec2i, ndim=2), # [n_cameras, n_gaussians]
    tile_ends: wp.array(dtype=wp.vec2i, ndim=2), # [n_cameras, n_gaussians]
    width: int,
    height: int,
    tile_size: int,
    # outputs
    gaussian_indices: wp.array(dtype=wp.int32), # [n_gaussians_rendered]
    gaussian_depths: wp.array(dtype=wp.float32), # [n_gaussians_rendered]
    tile_indices: wp.array(dtype=wp.int32), # [n_gaussians_rendered]
):
    cid, gid = wp.tid()
    if tiles_touched[cid, gid] == 0:
        return

    tile_x_start = tile_starts[cid, gid].x
    tile_x_end = tile_ends[cid, gid].x
    tile_y_start = tile_starts[cid, gid].y
    tile_y_end = tile_ends[cid, gid].y
    num_tiles_x = wp.int32((width + tile_size - 1) / tile_size)
    num_tiles_y = wp.int32((height + tile_size - 1) / tile_size)
    num_tiles = num_tiles_x * num_tiles_y
    depth = means_camera[cid, gid].z

    write_offset = wp.int32(write_starts[cid, gid])
    for y in range(tile_y_start, tile_y_end):
        for x in range(tile_x_start, tile_x_end):
            tile_id = cid * num_tiles + y * num_tiles_x + x
            gaussian_indices[write_offset] = gid
            tile_indices[write_offset] = tile_id
            gaussian_depths[write_offset] = depth
            write_offset += 1


@wp.kernel(enable_backward=False)
def render_kernel(
    # inputs
    lookup: wp.array(dtype=wp.vec2i), # [num_cameras * num_tiles]
    gaussian_indices: wp.array(dtype=wp.int32), # [num_gaussians_rendered]
    conics: wp.array(dtype=wp.vec3, ndim=2), # [num_cameras, num_gaussians]
    means_screen: wp.array(dtype=wp.vec2, ndim=2), # [num_cameras, num_gaussians]
    view_directions: wp.array(dtype=wp.vec3, ndim=2), # [num_cameras, num_gaussians]
    opacities: wp.array(dtype=wp.float32), # [num_gaussians],
    sh_coeffs: wp.array(dtype=wp.vec3, ndim=2), # [num_gaussians, num_sh_coeffs],
    width: int,
    height: int,
    tile_size: int,
    # outputs
    results: wp.array(dtype=wp.vec3, ndim=3), # [num_cameras, height, width]
    results_alpha: wp.array(dtype=wp.float32, ndim=3), # [num_cameras, height, width]
):
    cid, pid_y, pid_x = wp.tid()
    
    num_tiles_x = wp.int32((width + tile_size - 1) / tile_size)
    num_tiles_y = wp.int32((height + tile_size - 1) / tile_size)
    num_tiles = num_tiles_x * num_tiles_y

    tile_x = wp.int32(pid_x / tile_size)
    tile_y = wp.int32(pid_y / tile_size)
    tile_id = cid * num_tiles + tile_y * num_tiles_x + tile_x
    
    start_count = lookup[tile_id]
    start = start_count[0]
    count = start_count[1]

    if count < 0:
        results[cid, pid_y, pid_x] = wp.vec3(0., 0., 0.)
        results_alpha[cid, pid_y, pid_x] = 0.0
        return
    
    T = wp.float32(1.0) # transmittance

    pixel_color = wp.vec3(0., 0., 0.)

    for adr in range(start, start + count):
        gid = gaussian_indices[adr]
        opacity = opacities[gid]
        view_direction = view_directions[cid, gid]
        mean_screen = means_screen[cid, gid]

        xy = wp.vec2(wp.float32(pid_x) + 0.5, wp.float32(pid_y) + 0.5)
        value = math_warp.evaluate_gaussian(xy - mean_screen, conics[cid, gid])
        
        alpha = wp.min(0.999, opacity * value)
        if alpha < ALPHA_THRESHOLD:
            continue

        next_T = T * (1.0 - alpha)
        if next_T <= 1e-4:
            break

        color_sh = evaluate_sh(view_direction, sh_coeffs[gid]) + wp.vec3(0.5, 0.5, 0.5)
        pixel_color += color_sh * alpha * T
        T = next_T
    
    results[cid, pid_y, pid_x] = pixel_color
    results_alpha[cid, pid_y, pid_x] = 1.0 - T


class GaussianSplattingRenderer:
    def __init__(
        self,
        means: torch.Tensor,
        quats: torch.Tensor,
        scales: torch.Tensor,
        colors: torch.Tensor,
        opacities: torch.Tensor,
        sh_degree: int = 3,
        device: torch.device = torch.device("cuda"),
    ):
        self.means = means.to(device)
        self.quats = quats.to(device).reshape(self.num_gaussians, 4)
        self.scales = scales.to(device).reshape(self.num_gaussians, 3)
        self.colors = colors.to(device).reshape(self.num_gaussians, -1, 3)
        self.opacities = opacities.to(device).reshape(self.num_gaussians)
        self.sh_degree = sh_degree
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
        tile_size: int=16,
    ):
        num_cameras = camera_positions.shape[0]
        
        num_tiles_x = (width + tile_size - 1) // tile_size
        num_tiles_y = (height + tile_size - 1) // tile_size
        num_tiles = num_tiles_x * num_tiles_y

        # we use 31-bit to store the (camera, tile) pair id
        # so the maximum number of (camera, tile) pairs is 2^31-1
        if num_cameras * num_tiles > (1<<31)-1: 
            raise ValueError("Number of cameras * number of tiles exceeds the maximum supported by the kernel")
        
        means_camera = torch.zeros((num_cameras, self.num_gaussians, 3), device=self.device)
        means_screen = torch.zeros((num_cameras, self.num_gaussians, 2), device=self.device)
        cov3ds_world = torch.zeros((num_cameras, self.num_gaussians, 3, 3), device=self.device)
        cov2ds_screen = torch.zeros((num_cameras, self.num_gaussians, 2, 2), device=self.device)
        conics = torch.zeros((num_cameras, self.num_gaussians, 3), device=self.device)
        view_directions = torch.zeros((num_cameras, self.num_gaussians, 3), device=self.device)
        bbox_mins = torch.zeros((num_cameras, self.num_gaussians, 2), device=self.device)
        bbox_maxs = torch.zeros((num_cameras, self.num_gaussians, 2), device=self.device)
        tiles_touched = torch.zeros((num_cameras, self.num_gaussians), dtype=torch.int32, device=self.device)
        tile_starts = torch.zeros((num_cameras, self.num_gaussians, 2), dtype=torch.int32, device=self.device)
        tile_ends = torch.zeros((num_cameras, self.num_gaussians, 2), dtype=torch.int32, device=self.device)


        wp.launch(
            project_cull_and_count_kernel,
            dim=[num_cameras, self.num_gaussians],
            inputs=[
                wp.from_torch(self.means, dtype=wp.vec3, return_ctype=True),
                wp.from_torch(self.quats.roll(-1, 1), dtype=wp.quat, return_ctype=True), # wxyz -> xyzw
                wp.from_torch(self.scales, dtype=wp.vec3, return_ctype=True),
                wp.from_torch(self.opacities, dtype=wp.float32, return_ctype=True),
                wp.from_torch(Ks, dtype=wp.mat33, return_ctype=True),
                wp.from_torch(camera_positions, dtype=wp.vec3, return_ctype=True),
                wp.from_torch(camera_quats.roll(-1, 1), dtype=wp.quat, return_ctype=True), # wxyz -> xyzw
                width,
                height,
                tile_size,
            ],
            outputs=[
                wp.from_torch(means_camera, dtype=wp.vec3, return_ctype=True),
                wp.from_torch(means_screen, dtype=wp.vec2, return_ctype=True),
                wp.from_torch(cov3ds_world, dtype=wp.mat33, return_ctype=True),
                wp.from_torch(cov2ds_screen, dtype=wp.mat22, return_ctype=True),
                wp.from_torch(conics, dtype=wp.vec3, return_ctype=True),
                wp.from_torch(view_directions, dtype=wp.vec3, return_ctype=True),
                wp.from_torch(bbox_mins, dtype=wp.vec2, return_ctype=True),
                wp.from_torch(bbox_maxs, dtype=wp.vec2, return_ctype=True),
                wp.from_torch(tiles_touched, dtype=wp.int32, return_ctype=True),
                wp.from_torch(tile_starts, dtype=wp.vec2i, return_ctype=True),
                wp.from_torch(tile_ends, dtype=wp.vec2i, return_ctype=True),
            ],
        )
        
        write_starts = torch.zeros_like(tiles_touched).flatten()
        write_ends = tiles_touched.flatten().cumsum(dim=0)
        write_starts[1:] = write_ends[:-1]
        write_starts = write_starts.reshape(num_cameras, self.num_gaussians)
        total_assigned = write_ends[-1].item()
        del write_ends

        gaussian_indices = torch.zeros(total_assigned, dtype=torch.int32, device=self.device)
        gaussian_depths = torch.zeros(total_assigned, dtype=torch.float32, device=self.device)
        tile_indices = torch.zeros(total_assigned, dtype=torch.int32, device=self.device)
        
        wp.launch(
            assign_kernel,
            dim=[num_cameras, self.num_gaussians],
            inputs=[
                wp.from_torch(means_camera, dtype=wp.vec3, return_ctype=True),
                wp.from_torch(tiles_touched, dtype=wp.int32, return_ctype=True),
                wp.from_torch(write_starts, dtype=wp.int32, return_ctype=True),
                wp.from_torch(tile_starts, dtype=wp.vec2i, return_ctype=True),
                wp.from_torch(tile_ends, dtype=wp.vec2i, return_ctype=True),
                width,
                height,
                tile_size,
            ],
            outputs=[
                wp.from_torch(gaussian_indices, dtype=wp.int32, return_ctype=True),
                wp.from_torch(gaussian_depths, dtype=wp.float32, return_ctype=True),
                wp.from_torch(tile_indices, dtype=wp.int32, return_ctype=True),
            ],
        )
        # sort and group by (camera, tile, depth)
        keys = (
            (tile_indices.long() << 32) # (31-bit tile id)
            | (gaussian_depths.view(torch.uint32).long()) # (32-bit depth)
        )
        indices = torch.argsort(keys, stable=True)

        gaussian_indices = gaussian_indices[indices]
        tile_indices = tile_indices[indices]
        gaussian_depths = gaussian_depths[indices]

        unique_tile_indices, gaussian_counts = torch.unique_consecutive(tile_indices, return_counts=True)
        gaussian_starts = torch.zeros(len(unique_tile_indices), dtype=torch.int32, device=self.device)
        gaussian_starts[1:] = gaussian_counts.cumsum(dim=0)[:-1]

        # for each (camera, tile) pair, where to find the gaussians assigned to this tile
        lookup = torch.full((num_cameras * num_tiles, 2), -1, dtype=torch.int32, device=self.device)
        lookup[unique_tile_indices, 0] = gaussian_starts
        lookup[unique_tile_indices, 1] = gaussian_counts.to(torch.int32)
        
        results_rgb = torch.zeros((num_cameras, height, width, 3), device=self.device)
        results_alpha = torch.zeros((num_cameras, height, width, 1), device=self.device)
        wp.launch(
            render_kernel,
            dim=[num_cameras, height, width],
            inputs=[
                wp.from_torch(lookup, dtype=wp.vec2i, return_ctype=True),
                wp.from_torch(gaussian_indices, dtype=wp.int32, return_ctype=True),
                wp.from_torch(conics, dtype=wp.vec3, return_ctype=True),
                wp.from_torch(means_screen, dtype=wp.vec2, return_ctype=True),
                wp.from_torch(view_directions, dtype=wp.vec3, return_ctype=True),
                wp.from_torch(self.opacities, dtype=wp.float32, return_ctype=True),
                wp.from_torch(self.colors, dtype=wp.vec3, return_ctype=True),
                width,
                height,
                tile_size,
            ],
            outputs=[
                wp.from_torch(results_rgb, dtype=wp.vec3, return_ctype=True),
                wp.from_torch(results_alpha, dtype=wp.float32, return_ctype=True),
            ],
        )
        return results_rgb[0], results_alpha[0]
    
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
        quats = torch.tensor(R.random(len(means)).as_quat(scalar_first=True), dtype=torch.float32)
        scales = torch.tensor([
            [3., 3., 1.],
            [1., 3., 3.],
            [4., 1., 1.],
            [4., 1., 1.],
            [1., 1., 1.],
            [1., 1., 1.],
        ]) * 0.1
        # Generate random SH coefficients for degree 3 (16 coefficients per channel)
        # Shape: [num_gaussians, 16, 3] for RGB
        # Use larger scale to get more vibrant colors (sigmoid activation compresses values)
        num_gaussians = len(means)
        sh_degree = 3
        num_sh_coeffs = (sh_degree + 1) ** 2  # 16 for degree 3
        sh_coeffs = torch.randn(num_gaussians, 3, num_sh_coeffs) * 2.0
        opacities = torch.exp(-torch.rand(num_gaussians, dtype=torch.float32))
        return cls(means, quats, scales, sh_coeffs, opacities, sh_degree=sh_degree, device="cuda")


if __name__ == "__main__":
    server = viser.ViserServer(title="Gaussian Splatting Renderer")

    # gaussians = data.load_ply_gaussians("")
    # gaussians = gaussians.torch(device="cuda")

    # gs = GaussianSplattingRenderer(
    #     means=gaussians.means,
    #     quats=gaussians.quats,
    #     scales=gaussians.scales,
    #     colors=gaussians.colors,
    #     opacities=gaussians.opacities,
    #     sh_degree=3,
    #     device="cuda"
    # )
    gs = GaussianSplattingRenderer.debug_scene()

    def render_fn(camera_state: nerfview.CameraState, render_tab_state: nerfview.RenderTabState):
        
        if render_tab_state.preview_render:
            width = render_tab_state.render_width
            height = render_tab_state.render_height
        else:
            width = render_tab_state.viewer_width
            height = render_tab_state.viewer_height
        
        width_half = width // 2
        height_half = height // 2
        K = camera_state.get_K([width_half, height_half])
        
        camera = server.get_clients()[0].camera
        camera_rot = R.from_quat(camera.wxyz, scalar_first=True)
        # camera_rot = camera_rot * R.from_rotvec(np.pi * np.array([1., 0., 0.]))
        camera_position = camera.position
        camera_quat = camera_rot.as_quat(scalar_first=True)
        
        image = torch.zeros((height, width, 3), device=gs.device)

        image_ours, alpha_ours = gs.render(
            torch.tensor(camera_position, dtype=torch.float32, device=gs.device).unsqueeze(0),
            torch.tensor(camera_quat, dtype=torch.float32, device=gs.device).unsqueeze(0),
            torch.tensor(K, dtype=torch.float32, device=gs.device).unsqueeze(0),
            width_half,
            height_half,
        )
        image[:height_half, :width_half] = image_ours
        image[height_half: height_half+height_half, :width_half] = alpha_ours

        image_gspalt, alpha_gsplat, meta_gsplat = rasterization(
            means=gs.means,
            quats=gs.quats,
            scales=gs.scales,
            opacities=gs.opacities,
            colors=gs.colors,
            viewmats=torch.tensor(camera_state.c2w, dtype=torch.float32, device=gs.device).inverse().unsqueeze(0),
            Ks=torch.tensor(K, dtype=torch.float32, device=gs.device).unsqueeze(0),
            width=width_half,
            height=height_half,
            sh_degree=gs.sh_degree,
            radius_clip=RADIUS_CLIP,
            packed=False
        )
        image[:height_half, width_half: width_half+width_half] = image_gspalt
        image[height_half: height_half+height_half, width_half: width_half+width_half] = alpha_gsplat

        return image.cpu().numpy()


    viewer = nerfview.Viewer(server, render_fn=render_fn)


    while True:
        time.sleep(0.01)

