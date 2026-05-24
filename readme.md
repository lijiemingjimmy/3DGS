# gs-warp：用 NVIDIA Warp 实现的 3D Gaussian Splatting Renderer

`gs-warp` 是一个教学型 3D Gaussian Splatting rasterizer 项目。它的核心目标不是训练 3DGS，也不是提出新的 Gaussian 表示，而是用 [NVIDIA Warp](https://github.com/NVIDIA/warp) 从零写出一条 tile-based 3D Gaussian Splatting rendering pipeline。

简单说，这个项目实现的是：

```text
3D Gaussian 参数
→ 投影到相机坐标
→ 3D covariance 投影成 2D covariance
→ 计算屏幕空间 bbox
→ 判断覆盖哪些 tile
→ 给每个 tile 分配 Gaussian
→ 按 tile + depth 排序
→ 每个 pixel 遍历本 tile 的 Gaussian
→ evaluate 2D Gaussian
→ alpha blending
→ 输出 RGB / alpha 图像
```

它适合用来学习：

1. 3DGS renderer 到底如何从 Gaussian 参数变成图像；
2. tile-based rasterization 为什么需要 duplicate + sort；
3. conic / covariance / alpha blending 在代码里怎么落地；
4. `gsplat` 这类高性能库底层大概在做什么；
5. 如何用 NVIDIA Warp 写 CUDA-like kernel。

---

## 1. 项目定位

这个 repo 不是完整的 3DGS 训练框架，而是一个 **Gaussian Splatting renderer using NVIDIA Warp**。

更具体地说，它实现了一个教学版的 3DGS software rasterizer：

```text
projection
culling
tile counting
tile assignment
depth sorting
lookup construction
per-pixel alpha compositing
spherical harmonics color
comparison with gsplat
```

其中 `warp` 指的是 **NVIDIA Warp kernel 编程框架**，不是图像 warping 或物理形变里的 warp。

---

## 2. 环境要求

建议环境：

- Python >= 3.8
- NVIDIA GPU
- CUDA 可用的 PyTorch
- `warp-lang`
- `viser`
- `nerfview`
- `numpy`
- `scipy`
- `torchvision`

项目的 `pyproject.toml` 中依赖包括：

```toml
dependencies = [
    "torch",
    "numpy",
    "scipy",
    "warp-lang",
    "viser",
    "nerfview",
    "torchvision",
]
```

注意：tutorial 代码里默认使用 `device="cuda"`，所以如果没有 NVIDIA GPU 或 CUDA 配置不正确，大概率会运行失败。

---

## 3. 安装方法

### 3.1 克隆项目

```bash
git clone https://github.com/Agent-3154/gs-warp.git
cd gs-warp
```

### 3.2 创建虚拟环境

Linux / macOS：

```bash
python -m venv .venv
source .venv/bin/activate
```

Windows PowerShell：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3.3 安装 PyTorch

建议先根据你自己的 CUDA 版本安装 PyTorch。可以去 PyTorch 官方安装页面选择对应 CUDA 版本。

如果你已经有可用的 CUDA PyTorch 环境，可以跳过这一步。

检查 PyTorch CUDA：

```bash
python - <<'PY'
import torch
print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device:", torch.cuda.get_device_name(0))
PY
```

### 3.4 安装本项目

```bash
pip install -U pip
pip install -e .
```

### 3.5 检查 NVIDIA Warp

```bash
python - <<'PY'
import warp as wp
wp.init()
print("warp initialized")
PY
```

---

## 4. 如何运行

这个 repo 的主要代码在 `tutorial/` 目录下。每个文件代表 renderer pipeline 的一个阶段。

推荐按顺序运行：

```bash
python tutorial/0_projection.py
python tutorial/1_cull_and_count.py
python tutorial/2_assign_and_sort.py
python tutorial/3_render.py
python tutorial/4_spherical_harmonics.py
python tutorial/5_test_scene.py
```

运行后会启动一个基于 `viser` 和 `nerfview` 的交互式 viewer。你可以在浏览器里移动相机，观察当前 renderer 的输出。

如果 viewer 没有自动打开，可以查看终端里打印的本地地址，通常类似：

```text
http://localhost:xxxx
```

---

## 5. Tutorial 文件说明

| 文件                                | 作用                                                         |
| ----------------------------------- | ------------------------------------------------------------ |
| `tutorial/0_projection.py`          | 只做 3D Gaussian 到 2D screen-space ellipse 的投影，并可视化 covariance / bbox |
| `tutorial/1_cull_and_count.py`      | 加入 near/far plane culling、screen culling、radius clipping，并统计每个 Gaussian 覆盖多少 tile |
| `tutorial/2_assign_and_sort.py`     | 把每个 Gaussian duplicate 到它覆盖的 tile，构造 `(tile_id, depth, gaussian_id)` entry，并按 tile + depth 排序 |
| `tutorial/3_render.py`              | 加入真正的 per-pixel rendering：evaluate 2D Gaussian + alpha blending |
| `tutorial/4_spherical_harmonics.py` | 用 spherical harmonics 计算 view-dependent color             |
| `tutorial/5_test_scene.py`          | 和 `gsplat.rendering.rasterization` 的结果做对照，比较 RGB 和 alpha |

---

## 6. 核心实现笔记

### 6.1 Gaussian 参数

一个 3D Gaussian 可以理解为：

```text
G_i = (mean, rotation, scale, opacity, color)
```

代码中主要参数是：

```python
means_world
quats
scales
opacities
colors / sh_coeffs
```

其中：

- `means_world`：Gaussian 中心位置；
- `quats`：Gaussian 的旋转；
- `scales`：三轴尺度；
- `opacities`：不透明度；
- `colors` 或 `sh_coeffs`：颜色，后期 tutorial 中使用 spherical harmonics 表示 view-dependent color。

3D covariance 的计算方式是：

`$ \Sigma_{3D} = R \operatorname{diag}(s^2) R^T $`

代码位置：

```python
cov3d_world = math_warp.compute_cov3d_world(quat, scale)
```

---

### 6.2 从 world space 到 camera space

每个 Gaussian 中心先从 world 坐标变到 camera 坐标：

```python
mean_camera = wp.quat_rotate_inv(camera_quat, mean_world - camera_position)
```

直观理解：

```text
世界坐标中的 Gaussian
→ 从当前相机视角看
→ 得到 camera 坐标下的位置
```

这一步后，`mean_camera.z` 就可以作为深度使用。

---

### 6.3 从 camera space 投影到 screen space

中心投影：

```python
mean_screen = math_warp.camera2screen(mean_camera, K)
```

对应 pinhole camera projection：

`$ u = c_x + f_x x / z $`

`$ v = c_y + f_y y / z $`

这里 `K` 是相机内参矩阵：

```text
[fx  0 cx]
[ 0 fy cy]
[ 0  0  1]
```

---

### 6.4 3D covariance 投影成 2D covariance

Gaussian 不只是一个点，它是一个 3D ellipsoid。因此除了投影中心，还要把 3D covariance 投影成 2D covariance。

代码位置：

```python
cov2d_screen = math_warp.compute_cov2d_screen(
    mean_camera,
    cov3d_camera,
    K,
    tan_half_fov_x,
    tan_half_fov_y,
    width,
    height,
)
```

数学上使用局部线性化：

`$ \Sigma_{2D} \approx J \Sigma_{3D} J^T $`

其中 `J` 是 perspective projection 的 Jacobian。

直观理解：

```text
3D 椭球 Gaussian
→ 从当前相机看过去
→ 屏幕上变成一个 2D 椭圆 Gaussian
```

---

### 6.5 bbox 计算

投影后，Gaussian 在屏幕上有一个 2D ellipse footprint。为了高效判断它影响哪些 pixel，先算一个 bbox。

代码中使用 opacity-aware 的 bbox：

```python
extend = 3.33
opacity_ratio = wp.max(opacity, ALPHA_THRESHOLD) / ALPHA_THRESHOLD
extend = wp.min(extend, wp.sqrt(2.0 * wp.log(opacity_ratio + 1e-6)))

radius_x = wp.ceil(extend * wp.sqrt(cov2d_screen[0, 0]))
radius_y = wp.ceil(extend * wp.sqrt(cov2d_screen[1, 1]))

bbox_min = mean_screen - wp.vec2(radius_x, radius_y)
bbox_max = mean_screen + wp.vec2(radius_x, radius_y)
```

这里的核心想法是：

```text
opacity 越低，Gaussian 远离中心后的贡献越快低于阈值，
所以 bbox 可以更小。
```

---

### 6.6 Culling

`1_cull_and_count.py` 开始加入 culling。

#### near/far plane culling

```python
if mean_camera.z < 0.2 or mean_camera.z > 50.0:
    tiles_touched[cid, gid] = 0
    return
```

#### radius clipping

```python
if radius_x <= RADIUS_CLIP and radius_y <= RADIUS_CLIP:
    tiles_touched[cid, gid] = 0
    return
```

#### screen culling

```python
if (mean_screen.x + radius_x <= 0 
    or mean_screen.x - radius_x >= width 
    or mean_screen.y + radius_y <= 0 
    or mean_screen.y - radius_y >= height):
    tiles_touched[cid, gid] = 0 
    return
```

这些操作的目的都是减少后续参与 rasterization 的 Gaussian 数量。

---

### 6.7 tile counting

屏幕被切成 tile，例如默认 `tile_size=16`。

每个 Gaussian 的 bbox 会被转换成 tile range：

```python
tile_x_start = ...
tile_x_end = ...
tile_y_start = ...
tile_y_end = ...
```

然后统计覆盖 tile 数量：

```python
tiles_touched[cid, gid] = (tile_x_end - tile_x_start) * (tile_y_end - tile_y_start)
tile_mins[cid, gid] = wp.vec2i(tile_x_start, tile_y_start)
tile_maxs[cid, gid] = wp.vec2i(tile_x_end, tile_y_end)
```

这一步得到的是：

```text
Gaussian i 覆盖了多少 tile
Gaussian i 覆盖的 tile 范围是什么
```

还没有真正把 Gaussian 放进 tile list。

---

### 6.8 prefix sum：计算写入位置

因为不同 Gaussian 覆盖的 tile 数不同，所以要先用 prefix sum 计算每个 Gaussian 在全局 entry buffer 里从哪里开始写。

代码：

```python
write_starts = torch.zeros_like(tiles_touched).flatten()
write_ends = tiles_touched.flatten().cumsum(dim=0)
write_starts[1:] = write_ends[:-1]
write_starts = write_starts.reshape(num_cameras, self.num_gaussians)
total_assigned = write_ends[-1].item()
```

例子：

```text
tiles_touched = [2, 0, 3, 1]
cumsum        = [2, 2, 5, 6]
write_starts  = [0, 2, 2, 5]
```

含义：

```text
Gaussian 0 写 2 个 entry，从 index 0 开始
Gaussian 1 写 0 个 entry
Gaussian 2 写 3 个 entry，从 index 2 开始
Gaussian 3 写 1 个 entry，从 index 5 开始
```

---

### 6.9 assign：把 Gaussian duplicate 到 tile entries

核心 kernel：

```python
@wp.kernel
def assign_kernel(...):
    cid, gid = wp.tid()
    ...
    for y in range(tile_y_start, tile_y_end):
        for x in range(tile_x_start, tile_x_end):
            tile_id = cid * num_tiles + y * num_tiles_x + x
            gaussian_indices[write_offset] = gid
            tile_indices[write_offset] = tile_id
            gaussian_depths[write_offset] = depth
            write_offset += 1
```

如果一个 Gaussian 覆盖 4 个 tile，就会写出 4 条记录：

```text
(tile_id=10, depth=z, gaussian_id=i)
(tile_id=11, depth=z, gaussian_id=i)
(tile_id=18, depth=z, gaussian_id=i)
(tile_id=19, depth=z, gaussian_id=i)
```

这就是 tile-based Gaussian splatting 的核心操作之一：

```text
one Gaussian → multiple tile entries
```

---

### 6.10 sort：按 tile + depth 排序

代码构造排序 key：

```python
keys = (
    (tile_indices.long() << 32)
    | (gaussian_depths.view(torch.uint32).long())
)
indices = torch.argsort(keys, stable=True)
```

排序目标：

```text
先按 tile_id 排序
同一个 tile 内按 depth 排序
```

排序后数据变成：

```text
tile 0: Gaussian a, Gaussian b, Gaussian c, ...
tile 1: Gaussian d, Gaussian e, ...
tile 2: Gaussian f, Gaussian g, ...
```

并且每个 tile 内部的 Gaussian 基本按照深度顺序排列。

这是透明 alpha blending 必须要做的事情，因为半透明 primitive 不能只靠 z-buffer。

---

### 6.11 lookup table：为每个 tile 找 start/count

排序后，同一个 tile 的 Gaussian 是连续的，因此可以用：

```python
unique_tile_indices, gaussian_counts = torch.unique_consecutive(
    tile_indices, return_counts=True
)
```

然后计算每个 tile 的起始位置：

```python
gaussian_starts = torch.zeros(len(unique_tile_indices), dtype=torch.int32, device=self.device)
gaussian_starts[1:] = gaussian_counts.cumsum(dim=0)[:-1]
```

最后建立 lookup：

```python
lookup = torch.full((num_cameras * num_tiles, 2), -1, dtype=torch.int32, device=self.device)
lookup[unique_tile_indices, 0] = gaussian_starts
lookup[unique_tile_indices, 1] = gaussian_counts.to(torch.int32)
```

所以：

```text
lookup[tile_id] = [start, count]
```

后面每个 pixel 只要知道自己属于哪个 tile，就能找到这个 tile 相关的 Gaussian list。

---

### 6.12 conic：用 inverse covariance evaluate Gaussian

渲染时需要计算当前 pixel 到 Gaussian 中心的 2D Gaussian 权重。

为了高效计算，代码把 2D covariance 转成 conic：

```python
conics[cid, gid] = math_warp.compute_conics(cov2d_screen)
```

本质是保存 `$ \Sigma_{2D}^{-1} $` 的三个元素：

```text
[a b]
[b d]
```

然后 evaluate：

```python
value = math_warp.evaluate_gaussian(xy - mean_screen, conics[cid, gid])
```

对应公式：

`$ \exp(-0.5(a x^2 + 2bxy + d y^2)) $`

这一步得到的是 Gaussian 对当前 pixel 的局部贡献强度。

---

### 6.13 render kernel：per-pixel alpha blending

`3_render.py` 开始真正渲染。

每个 Warp thread 负责一个 pixel：

```python
cid, pixel_y, pixel_x = wp.tid()
```

先找到当前 pixel 属于哪个 tile：

```python
tile_x = pixel_x // tile_size
tile_y = pixel_y // tile_size
tile_id = cid * num_tiles + tile_y * num_tiles_x + tile_x
```

再查 lookup：

```python
start_count = lookup[tile_id]
start = start_count[0]
count = start_count[1]
```

然后遍历该 tile 的 Gaussian：

```python
T = wp.float32(1.0)
pixel_color = wp.vec3(0., 0., 0.)

for adr in range(start, start + count):
    gid = gaussian_indices[adr]
    opacity = opacities[gid]
    color = colors[gid]
    mean_screen = means_screen[cid, gid]

    xy = wp.vec2(wp.float32(pixel_x), wp.float32(pixel_y))
    value = math_warp.evaluate_gaussian(xy - mean_screen, conics[cid, gid])

    alpha = opacity * value
    pixel_color += color * alpha * T
    T *= 1.0 - alpha

    if T < 0.01:
        break
```

这就是 front-to-back alpha compositing：

`$ C = \sum_i T_i \alpha_i c_i $`

其中：

`$ T_i = \prod_{j<i}(1-\alpha_j) $`

`T` 是 transmittance。如果 `T` 已经很小，说明前面的 Gaussian 基本挡住了后面的贡献，可以 early stop。

---

### 6.14 spherical harmonics：view-dependent color

`4_spherical_harmonics.py` 把颜色从固定 RGB 升级成 SH 颜色。

初始化：

```python
evaluate_sh = math_warp.make_evaluate_sh(sh_degree=3)
```

degree 3 的 SH 有：

`$ (3+1)^2 = 16 $`

个 coefficient。

projection 阶段额外计算 view direction：

```python
view_directions[cid, gid] = wp.normalize(mean_world - camera_position)
```

render 阶段计算颜色：

```python
color = evaluate_sh(view_direction, sh_coeffs[gid]) + wp.vec3(0.5, 0.5, 0.5)
```

所以颜色变成：

```text
Gaussian SH coefficients + camera view direction → RGB
```

这和标准 3DGS 的 view-dependent appearance 是一致的。

---

### 6.15 和 gsplat 对比

`5_test_scene.py` 会调用：

```python
from gsplat.rendering import rasterization
```

然后分别渲染：

```text
左上：自己的 Warp renderer RGB
左下：自己的 Warp renderer alpha
右上：gsplat rasterization RGB
右下：gsplat rasterization alpha
```

代码大致是：

```python
image_ours, alpha_ours = gs.render(...)

image_gsplat, alpha_gsplat, meta_gsplat = rasterization(
    means=gs.means,
    quats=gs.quats,
    scales=gs.scales,
    opacities=gs.opacities,
    colors=gs.colors,
    viewmats=...,
    Ks=...,
    width=width_half,
    height=height_half,
    sh_degree=gs.sh_degree,
    radius_clip=RADIUS_CLIP,
    packed=False,
)
```

这个文件的意义是验证：

```text
自己写的 Warp renderer 是否和 gsplat 的结果接近
```

---

## 7. 如何加载真实 3DGS PLY

`gs_warp/utils/data.py` 提供了加载 `.ply` Gaussian 的工具。

主要函数：

```python
from gs_warp.utils import data

gaussians = data.load_ply_gaussians("path/to/point_cloud.ply")
gaussians = gaussians.torch(device="cuda")
```

然后可以构造 renderer：

```python
gs = GaussianSplattingRenderer(
    means=gaussians.means,
    quats=gaussians.quats,
    scales=gaussians.scales,
    colors=gaussians.colors,
    opacities=gaussians.opacities,
    sh_degree=gaussians.sh_degree,
    device="cuda",
)
```

`load_ply_gaussians` 会读取：

```text
x, y, z
scale_0, scale_1, scale_2
rot_0, rot_1, rot_2, rot_3
f_dc_*
f_rest_*
opacity
```

并做标准处理：

```python
scales = np.exp(scales)
quats = quats / np.linalg.norm(quats, axis=-1, keepdims=True)
opacities = sigmoid(opacities)
```

因为常见 3DGS checkpoint 中：

- scale 存在 log-space；
- opacity 存在 logit-space；
- rotation 要归一化为 quaternion；
- `f_dc` / `f_rest` 是 spherical harmonics coefficients。

如果是 Nerfstudio / splatfacto 导出的结果，可以尝试：

```python
gaussians = data.load_splatfacto_gaussians("path/to/point_cloud.ply")
```

这个函数还会读取同目录下的 `dataparser_transforms.json`，处理坐标系变换。

---

## 8. 常见问题

### 8.1 运行时报 CUDA 错

先检查 PyTorch：

```bash
python - <<'PY'
import torch
print(torch.__version__)
print(torch.cuda.is_available())
PY
```

如果 `torch.cuda.is_available()` 是 `False`，说明 PyTorch CUDA 没配好，或者当前机器没有可用 NVIDIA GPU。

---

### 8.2 `warp` 初始化失败

检查：

```bash
python - <<'PY'
import warp as wp
wp.init()
print("ok")
PY
```

如果失败，优先检查：

1. Python 版本；
2. CUDA driver；
3. `warp-lang` 是否安装成功；
4. 当前虚拟环境是否和 PyTorch 环境一致。

---

### 8.3 viewer 打不开

运行 tutorial 后，查看终端输出的本地 URL。通常 viewer 会绑定在 localhost 的某个端口。

如果端口冲突，可以换一个终端重新运行，或者检查是否有旧进程占用了端口。

---

### 8.4 为什么画面是黑的

可能原因：

1. camera 没看向 Gaussian；
2. Gaussian 被 near/far plane culling 掉；
3. Gaussian 太小，被 `RADIUS_CLIP` 裁掉；
4. opacity 太低；
5. bbox 完全在屏幕外；
6. `lookup[tile_id]` 没有有效 Gaussian。

可以先运行：

```bash
python tutorial/0_projection.py
python tutorial/1_cull_and_count.py
```

确认投影和 tile counting 是正常的。

---

## 9. 代码阅读顺序建议

建议不要直接从 `5_test_scene.py` 开始看。更好的顺序是：

```text
gs_warp/utils/math_warp.py
↓
tutorial/0_projection.py
↓
tutorial/1_cull_and_count.py
↓
tutorial/2_assign_and_sort.py
↓
tutorial/3_render.py
↓
tutorial/4_spherical_harmonics.py
↓
tutorial/5_test_scene.py
↓
gs_warp/utils/data.py
```

理由：

1. `math_warp.py` 定义了 covariance、projection、conic、Gaussian evaluate、SH evaluate；
2. `0_projection.py` 只关心投影和 bbox，最容易理解；
3. `1_cull_and_count.py` 加入 tile range；
4. `2_assign_and_sort.py` 是 tile-based rasterization 的核心；
5. `3_render.py` 才开始真正输出图像；
6. `4_spherical_harmonics.py` 加入 view-dependent color；
7. `5_test_scene.py` 和 `gsplat` 对齐；
8. `data.py` 负责真实 checkpoint 加载。

---

## 10. 最核心的一句话

`gs-warp` 是一个用 NVIDIA Warp 写的教学版 3D Gaussian Splatting renderer。它把标准 3DGS rasterization 拆成了清晰的几步：投影、裁剪、tile counting、duplicate assignment、tile-depth sorting、lookup construction、per-pixel Gaussian evaluation、alpha blending 和 spherical harmonics color evaluation。

如果你想理解 3DGS 为什么能实时渲染，这个 repo 的价值就在于它把高性能库里封装起来的 tile-based splatting pipeline 展开给你看了。