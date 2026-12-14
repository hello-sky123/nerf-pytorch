import torch
# torch.autograd.set_detect_anomaly(True)
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


# Misc
img2mse = lambda x, y: torch.mean((x - y) ** 2)
# NOTE: the log(10) constant is built on x's own device/dtype, so this works
# whichever device x is on.
mse2psnr = lambda x: -10. * \
    torch.log(x) / torch.log(torch.tensor([10.], dtype=x.dtype, device=x.device))
to8b = lambda x: (255 * np.clip(x, 0, 1)).astype(np.uint8)


# Positional encoding (section 5.1)
class Embedder:
    """NeRF 的位置编码：把 [..., input_dims] 的输入映射成 [..., out_dim] 的正余弦特征。

    构造时按配置生成一列函数 embed_fns，embed() 把它们依次作用在输入上，再沿最后一维拼接。
    每个函数都输出 input_dims 维，所以 out_dim = input_dims * len(embed_fns)。
    get_embedder 的默认配置下有 1 + 10 * 2 = 21 个函数，位置编码输出 63 维。

    配置项（通过关键字参数传入）：
      include_input: 为 True 时第一个函数原样返回输入
      input_dims:    输入最后一维的大小，位置和视角方向都是 3
      max_freq_log2: 最高频率的 log2
      num_freqs:     频率个数 L
      log_sampling:  True 时频率取 2^0, 2^1, ..., 2^max_freq_log2；False 时在 1 到 2^max_freq_log2
                     之间线性均匀取
      periodic_fns:  每个频率依次使用的周期函数，通常是 [torch.sin, torch.cos]
    """

    def __init__(self, **kwargs):
        self.out_dim = None
        self.embed_fns = None
        self.kwargs = kwargs
        self.create_embedding_fn()

    # 返回 x -> p_fn(x * freq)。若在循环里直接写 lambda x: p_fn(x * freq)，所有 lambda 引用同一对
    # 循环变量，调用时才取值，结果全都变成最后一个频率的 cos。经这个函数传参后，每个 lambda 绑定的是
    # 本轮的 p_fn 和 freq
    @staticmethod
    def make_band_fn(p_fn, freq):
        return lambda x: p_fn(x * freq)

    # 按配置生成 embed_fns 并算出 out_dim。函数顺序决定输出通道顺序：
    # [x, sin(f0 x), cos(f0 x), sin(f1 x), cos(f1 x), ...]，已训练权重依赖这个顺序
    def create_embedding_fn(self):
        embed_fns = []
        d = self.kwargs['input_dims']
        out_dim = 0
        if self.kwargs['include_input']:
            embed_fns.append(lambda x: x)  # 原样输出输入
            out_dim += d

        max_freq = self.kwargs['max_freq_log2']
        N_freqs = self.kwargs['num_freqs']

        # tolist() 把频率转成 Python float，x * freq 就是张量乘标量，不会混入另一个设备上的张量
        if self.kwargs['log_sampling']:
            freq_bands = (2. ** torch.linspace(0., max_freq, steps=N_freqs)).tolist()
        else:
            freq_bands = torch.linspace(2. ** 0., 2. ** max_freq, steps=N_freqs).tolist()

        # 外层是频率、内层是周期函数，所以同一频率的 sin 和 cos 相邻
        for freq in freq_bands:
            for p_fn in self.kwargs['periodic_fns']:
                embed_fns.append(self.make_band_fn(p_fn, freq))
                out_dim += d

        self.embed_fns = embed_fns
        self.out_dim = out_dim

    # inputs: [..., input_dims]，返回 [..., out_dim]，前面的维度保持不变
    def embed(self, inputs):
        return torch.cat([fn(inputs) for fn in self.embed_fns], -1)


# 返回编码函数和编码后的维度 3 + 3 * 2 * multi_res（位置默认 63，方向默认 27），
# 输出排列为 [x, sin(x), cos(x), sin(2x), cos(2x), ..., sin(2^(L-1) x), cos(2^(L-1) x)]
def get_embedder(multi_res, embed_type=0):
    # 编码类型，-1 表示不编码，直接返回原始输入；其他值都用下面的正余弦编码
    if embed_type == -1:
        return nn.Identity(), 3

    # 映射器配置
    embed_kwargs = {
        'include_input': True,                   # 编码后的向量里是否保留原始的 x, y, z
        'input_dims': 3,                         # 输入维度（位置和视角方向都是 3 维）
        'max_freq_log2': multi_res - 1,          # 最高频率的 log2，最高频率为 2^(L-1)
        'num_freqs': multi_res,                  # 频率个数，即论文里的 L
        'log_sampling': True,                    # True：频率取 1, 2, 4, ..., 2^(L-1)，在对数尺度上均匀；
                                                 # False：在 1 到 2^(L-1) 之间线性均匀取
        'periodic_fns': [torch.sin, torch.cos],  # 每个频率依次用的周期函数
    }

    embedder_obj = Embedder(**embed_kwargs)
    return embedder_obj.embed, embedder_obj.out_dim


# Model
class NeRF(nn.Module):
    """NeRF 的 MLP：把编码后的位置（和视角方向）映射为颜色和体密度。

    输入 x 的形状为 [N, input_ch + input_ch_views]，前 input_ch 维是位置编码，
    后 input_ch_views 维是方向编码。输出形状为 [N, 4]（不用视角时为 [N, output_ch]），
    依次为 (r, g, b, σ)，都是激活前的原始值，sigmoid 和 relu 在 raw2outputs 里施加。

    D 层宽度为 W 的线性层处理位置，第 i 层（i 属于 skips）之后把位置编码拼接回来。
    use_view_dirs=True 时，σ 只由位置决定，颜色还取决于视角方向；
    否则 output_linear 直接从位置特征输出 output_ch 个值。
    """

    def __init__(self, D=8, W=256, input_ch=3, input_ch_views=0, output_ch=4, skips=None,
                 use_view_dirs=False):
        if use_view_dirs != (input_ch_views > 0):
            raise ValueError(f'use_view_dirs={use_view_dirs} needs input_ch_views '
                             f'{"> 0" if use_view_dirs else "= 0"}, got {input_ch_views}')
        super().__init__()  # 调用父类的初始化方法
        self.D = D
        self.W = W
        self.input_ch = input_ch
        self.input_ch_views = input_ch_views
        self.skips = [4] if skips is None else skips
        # 第 i 层之后拼接，加宽的是第 i+1 层，所以 i 必须小于 D-1
        if not all(0 <= s < D - 1 for s in self.skips):
            raise ValueError(f'skips must lie in [0, {D - 2}] for D={D}, got {self.skips}')
        self.use_view_dirs = use_view_dirs

        # nn.ModuleList 把各层注册为子模块，.parameters()、.to(device) 和 state_dict() 才能找到它们，
        # 普通 Python 列表做不到。nn.Linear 是全连接层（线性变换层）
        # 沿用 DeepSDF 的结构：第 5 层（下标 4）的输出与位置编码拼接后作为第 6 层的输入，
        # 让深层也能直接看到输入坐标
        self.pts_linears = nn.ModuleList(
            [nn.Linear(input_ch, W)]
            + [nn.Linear(W, W) if i not in self.skips else nn.Linear(input_ch + W, W)
               for i in range(D - 1)])

        if use_view_dirs:
            # 与视角相关的颜色预测
            self.views_linears = nn.ModuleList([nn.Linear(W + input_ch_views, W // 2)])

            self.feature_linear = nn.Linear(W, W)   # 无激活，把位置特征映射为颜色分支的输入
            self.alpha_linear = nn.Linear(W, 1)     # 输出体密度 σ（激活前）
            self.rgb_linear = nn.Linear(W // 2, 3)  # 输出颜色 RGB（激活前）
        else:
            self.output_linear = nn.Linear(W, output_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 沿着最后一个维度切分成两块，两块大小由列表指定
        input_pts, input_views = torch.split(x, [self.input_ch, self.input_ch_views], dim=-1)
        h = input_pts
        for i, layer in enumerate(self.pts_linears):
            h = F.relu(layer(h))        # 线性层 + ReLU 激活
            if i in self.skips:         # 跳跃连接：拼回位置编码，作为下一层的输入
                h = torch.cat([input_pts, h], dim=-1)

        if self.use_view_dirs:
            alpha = self.alpha_linear(h)          # 体密度只取决于位置
            feature = self.feature_linear(h)      # 颜色分支的位置特征
            h = torch.cat([feature, input_views], dim=-1)  # 注入视角信息

            for layer in self.views_linears:
                h = F.relu(layer(h))

            rgb = self.rgb_linear(h)  # 颜色取决于位置和视角
            outputs = torch.cat([rgb, alpha], dim=-1)
        else:
            outputs = self.output_linear(h)

        return outputs


# 获取光线，模拟真实相机的光学原理，从相机的中心出发，穿过照片上的每一个像素，向三维世界发射几十万条虚拟射线
def get_rays(H, W, K, c2w):
    # 生成尺寸为 W 行 H 列的二维网格，indexing='ij' 表示第一个输入沿输出的第 0 维变化，第二个输入沿第 1 维变化
    i, j = torch.meshgrid(torch.linspace(0, W - 1, W, device=c2w.device),
                          torch.linspace(0, H - 1, H, device=c2w.device),
                          indexing='ij')  # PyTorch's meshgrid has indexing='ij'
    i = i.t()
    j = j.t()
    # 求各像素的归一化坐标，OpenGL的坐标系是右手坐标系，x 轴向右，y 轴向上，z 轴朝后
    dirs = torch.stack([(i - K[0][2]) / K[0][0], -(j - K[1][2]) /
                       K[1][1], -torch.ones_like(i)], -1)
    # Rotate ray directions from camera frame to the world frame
    # dot product, equals to: [c2w.dot(dir) for dir in dirs]
    # 广播 (H, W, 1, 3) * (3, 3) -> (H, W, 3, 3)，再沿最后一维求和得 (H, W, 3)
    rays_d = torch.sum(dirs[:, :, None, :] * c2w[:3, :3], -1)
    # Translate camera frame's origin to the world frame. It is the origin of all rays.
    rays_o = c2w[:3, -1].expand(rays_d.shape)
    return rays_o, rays_d


def get_rays_at(K, c2w, rows, cols):
    """只给指定的像素算光线。rows、cols 是像素的行号和列号，形状相同的整数张量。
    结果与 get_rays(H, W, K, c2w) 再按 [rows, cols] 取出的逐位相同，但不必先算出整张图的光线"""
    i = cols.to(c2w.dtype)  # 列号对应 get_rays 里的 i（沿 x）
    j = rows.to(c2w.dtype)  # 行号对应 j（沿 y）
    # 求各像素的归一化坐标，OpenGL的坐标系是右手坐标系，x 轴向右，y 轴向上，z 轴朝后
    # stack 会在 dim 指定的位置新增一维
    dirs = torch.stack([(i - K[0][2]) / K[0][0], -(j - K[1][2]) / K[1][1], -torch.ones_like(i)],
                       dim=-1)
    rays_d = torch.sum(dirs[..., None, :] * c2w[:3, :3], dim=-1)
    rays_o = c2w[:3, -1].expand(rays_d.shape)
    return rays_o, rays_d


def get_rays_np(H, W, K, c2w):
    i, j = np.meshgrid(np.arange(W, dtype=np.float32),
                       np.arange(H, dtype=np.float32), indexing='xy')  # i 沿着 x 轴变化，j 沿着 y 轴变化
    K = np.asarray(K, dtype=np.float32)
    dirs = np.stack([(i - K[0][2]) / K[0][0], -(j - K[1][2]) / K[1][1], -np.ones_like(i)], axis=-1)
    # Rotate ray directions from camera frame to the world frame
    # dot product, equals to: [c2w.dot(dir) for dir in dirs]
    rays_d = np.sum(dirs[:, :, None, :] * c2w[:3, :3], axis=-1)
    # Translate camera frame's origin to the world frame. It is the origin of all rays.
    rays_o = np.broadcast_to(c2w[:3, -1], np.shape(rays_d))
    return rays_o, rays_d


def ndc_rays(H, W, focal, near, rays_o, rays_d):
    # Shift ray origins to near plane
    t = -(near + rays_o[..., 2]) / rays_d[..., 2]
    rays_o = rays_o + t[..., None] * rays_d

    # Projection
    o0 = -1. / (W / (2. * focal)) * rays_o[..., 0] / rays_o[..., 2]
    o1 = -1. / (H / (2. * focal)) * rays_o[..., 1] / rays_o[..., 2]
    o2 = 1. + 2. * near / rays_o[..., 2]

    d0 = -1. / (W / (2. * focal)) * (rays_d[..., 0] /
                                     rays_d[..., 2] - rays_o[..., 0] / rays_o[..., 2])
    d1 = -1. / (H / (2. * focal)) * (rays_d[..., 1] /
                                     rays_d[..., 2] - rays_o[..., 1] / rays_o[..., 2])
    d2 = -2. * near / rays_o[..., 2]

    rays_o = torch.stack([o0, o1, o2], -1)
    rays_d = torch.stack([d0, d1, d2], -1)

    return rays_o, rays_d


# Hierarchical sampling (section 5.2)
def sample_pdf(bins, weights, n_samples, det=False, pytest=False):
    # Get pdf
    weights = weights + 1e-5  # prevent nans
    pdf = weights / torch.sum(weights, -1, keepdim=True)
    cdf = torch.cumsum(pdf, -1)
    cdf = torch.cat([torch.zeros_like(cdf[..., :1]), cdf], -1)  # (batch, len(bins))

    # Take uniform samples
    if det:
        u = torch.linspace(0., 1., steps=n_samples, device=cdf.device)
        u = u.expand(list(cdf.shape[:-1]) + [n_samples])
    else:
        u = torch.rand(list(cdf.shape[:-1]) + [n_samples], device=cdf.device)

    # Pytest, overwrite u with NumPy's fixed random numbers
    if pytest:
        np.random.seed(0)
        new_shape = list(cdf.shape[:-1]) + [n_samples]
        if det:
            u = np.linspace(0., 1., n_samples)
            u = np.broadcast_to(u, new_shape)
        else:
            u = np.random.rand(*new_shape)
        # match cdf's device/dtype; torch.tensor copies, so the read-only
        # broadcast view from the det branch is fine.
        u = torch.tensor(u, dtype=cdf.dtype, device=cdf.device)

    # Invert CDF
    u = u.contiguous()
    indices = torch.searchsorted(cdf, u, right=True)
    below = torch.max(torch.zeros_like(indices - 1), indices - 1)
    above = torch.min((cdf.shape[-1] - 1) * torch.ones_like(indices), indices)
    gather_indices = torch.stack([below, above], -1)  # (batch, n_samples, 2)

    matched_shape = [gather_indices.shape[0], gather_indices.shape[1], cdf.shape[-1]]
    cdf_g = torch.gather(cdf.unsqueeze(1).expand(matched_shape), 2, gather_indices)
    bins_g = torch.gather(bins.unsqueeze(1).expand(matched_shape), 2, gather_indices)

    den = (cdf_g[..., 1] - cdf_g[..., 0])
    den = torch.where(den < 1e-5, torch.ones_like(den), den)
    t = (u - cdf_g[..., 0]) / den
    samples = bins_g[..., 0] + t * (bins_g[..., 1] - bins_g[..., 0])

    return samples
