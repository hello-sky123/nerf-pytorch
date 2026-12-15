import os
from functools import partial
from typing import Any

import configargparse
import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm, trange

from load_blender import load_blender_data
from load_deepvoxels import load_dv_data
from load_LINEMOD import load_LINEMOD_data
from load_llff import load_llff_data
from run_nerf_helpers import (NeRF, get_embedder, get_rays, get_rays_at, get_rays_np, img2mse,
                              mse2psnr, ndc_rays, sample_pdf, to8b)


# current_accelerator() 只反映 PyTorch 编译时带的后端，要先用 is_available() 确认运行时可用
if hasattr(torch, 'accelerator'):
    if torch.accelerator.is_available():
        device = torch.accelerator.current_accelerator()
    else:
        device = torch.device('cpu')
else:
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# 把一个一次处理全部数据的函数 fn，包装成分批（分块）处理的版本，防止数据量太大时显存溢出
def batchify(fn, chunk):
    """Constructs a version of 'fn' that applies to smaller batches.
    """
    if chunk is None:
        return fn

    def ret(inputs):
        return torch.cat([fn(inputs[i: i + chunk]) for i in range(0, inputs.shape[0], chunk)], dim=0)
    return ret


def run_network(inputs, view_dirs, fn, embed_fn, embed_dirs_fn, net_chunk=1024 * 64):
    """Prepares inputs and applies network 'fn'.
    inputs 的维度是 [N_rays, N_samples, 3]，view_dirs 的维度是 [N_rays, 3]，
    fn 是 NeRF 模型，embed_fn 是位置编码函数，embed_dirs_fn 是方向编码函数。
    """
    # 将 inputs 展平为 [N_rays * N_samples, 3] 的形状
    inputs_flat = torch.reshape(inputs, [-1, inputs.shape[-1]])
    embedded = embed_fn(inputs_flat)  # 位置编码

    if view_dirs is not None:
        # 同一条光线上所有采样点的方向相同，所以每条光线只编码一次（[N_rays, C]），
        # 再用零步长的 expand 广播到每个采样点，不必对 N_rays * N_samples 个重复方向逐个算 sin/cos。
        # 两边都整理成 [N_rays, N_samples, C] 再拼接，cat 只复制这一次，之后展平是视图
        embedded_dirs = embed_dirs_fn(view_dirs)
        embedded_dirs = embedded_dirs[:, None].expand(*inputs.shape[:-1], embedded_dirs.shape[-1])
        embedded = torch.cat([embedded.reshape(*inputs.shape[:-1], -1), embedded_dirs], -1)
        embedded = embedded.reshape(-1, embedded.shape[-1])

    outputs_flat = batchify(fn, net_chunk)(embedded)
    outputs = torch.reshape(outputs_flat, list(inputs.shape[: -1]) + [outputs_flat.shape[-1]])
    return outputs


def batchify_rays(rays_flat, chunk=1024 * 32, **kwargs):
    """Render rays in smaller minibatches to avoid OOM.
    """
    all_ret = {}
    # 按 chunk 分块处理 rays_flat，每次处理 chunk 条光线，调用 render_rays 渲染，最后把结果拼接起来
    for i in range(0, rays_flat.shape[0], chunk):
        ret = render_rays(rays_flat[i: i + chunk], **kwargs)
        for k in ret:
            if k not in all_ret:
                all_ret[k] = []
            all_ret[k].append(ret[k])

    all_ret = {k: torch.cat(all_ret[k], dim=0) for k in all_ret}
    return all_ret


def render(H, W, K, chunk=1024 * 32, rays=None, c2w=None, ndc=True,
           near=0., far=1.,
           use_view_dirs=False, c2w_static_cam=None,
           **kwargs):
    """Render rays
      两种用法：训练时传 rays，渲染这一步采样的 n_rand 条光线，得到的颜色再和 target_s 算损失；
      render_path 传 c2w，渲染一整张图，用于测试集评估和视频，不算损失。
    Args:
      H: int. Height of image in pixels.
      W: int. Width of image in pixels.
      K: array of shape [3, 3]. Intrinsics of pinhole camera.
      chunk: int. Maximum number of rays to process simultaneously. Used to
        control maximum memory usage. Does not affect final results.
      rays: array of shape [2, batch_size, 3]. Ray origin and direction for
        each example in batch.
      c2w: array of shape [3, 4]. Camera-to-world transformation matrix.
      ndc: bool. If True, represent ray origin, direction in NDC coordinates.
      near: float or tensor of shape [batch_size, 1]. Nearest distance for a ray.
      far: float or tensor of shape [batch_size, 1]. Farthest distance for a ray.
      use_view_dirs: bool. If True, use viewing direction of a point in space in model.
      c2w_static_cam: array of shape [3, 4]. If not None, use this transformation matrix for
       camera while using other c2w argument for viewing directions.
    Returns:
      rgb_map: [batch_size, 3]. Predicted RGB values for rays.
      disp_map: [batch_size]. Disparity map. Inverse of depth.
      acc_map: [batch_size]. Accumulated opacity (alpha) along a ray.
      extras: dict with everything returned by render_rays().
    """
    if c2w is not None:
        # 测试/推理阶段：渲染一整张完整的图
        rays_o, rays_d = get_rays(H, W, K, c2w)
    elif rays is not None:
        # use provided ray batch
        rays_o, rays_d = rays
    else:
        raise ValueError('render needs either rays or c2w')

    # provide ray directions as input
    view_dirs = rays_d
    if use_view_dirs:
        if c2w_static_cam is not None:
            # special case to visualize effect of view_dirs
            rays_o, rays_d = get_rays(H, W, K, c2w_static_cam)
        view_dirs = view_dirs / torch.norm(view_dirs, dim=-1, keepdim=True)
        view_dirs = torch.reshape(view_dirs, [-1, 3])

    sh = rays_d.shape  # [..., 3]
    if ndc:
        # for forward facing scenes
        rays_o, rays_d = ndc_rays(H, W, K[0][0], 1., rays_o, rays_d)

    # Create ray batch
    rays_o = torch.reshape(rays_o, [-1, 3])
    rays_d = torch.reshape(rays_d, [-1, 3])

    # rays_d[..., :1] 切片，... 表示匹配剩余所有维度，最后的切片 :1 --> 保留这个维度，整数索引 0 --> 删除这个维度
    near, far = near * torch.ones_like(rays_d[..., :1]), far * torch.ones_like(rays_d[..., :1])
    rays = torch.cat([rays_o, rays_d, near, far], dim=-1)
    if use_view_dirs:
        rays = torch.cat([rays, view_dirs], dim=-1)

    # Render and reshape
    all_ret = batchify_rays(rays, chunk, **kwargs)
    for k in all_ret:
        k_sh = list(sh[:-1]) + list(all_ret[k].shape[1:])
        all_ret[k] = torch.reshape(all_ret[k], k_sh)

    k_extract = ['rgb_map', 'disp_map', 'acc_map']
    ret_dict = {k: all_ret[k] for k in all_ret if k not in k_extract}
    # 返回元组而不是列表，类型检查器才能分别推断出前三项是张量、最后一项是字典
    return all_ret['rgb_map'], all_ret['disp_map'], all_ret['acc_map'], ret_dict


def render_path(render_poses: torch.Tensor, H, W, K, chunk, render_kwargs, gt_imgs=None,
                save_dir=None, render_factor=0, split='test'):

    if render_factor != 0:
        # Render downsampled for speed
        H = H // render_factor
        W = W // render_factor
        # 焦距和主点要跟着画面一起缩小，否则只是裁掉画面中心一块
        K = K.copy()
        K[:2] /= render_factor
        if gt_imgs is not None:
            # 渲染结果是 H/render_factor 大小，和真值对不上，没法逐像素比
            tqdm.write(f'[Warning] no PSNR with --render_factor {render_factor}: '
                       f'the render is {H}x{W} but the ground truth is not')

    # 真值在循环里逐帧转 numpy 会重复拷贝，先整体转换一次；降采样时不计算 PSNR，不必转
    if gt_imgs is not None and render_factor == 0:
        gt_imgs = [g.cpu().numpy() if isinstance(g, torch.Tensor) else np.asarray(g)
                   for g in gt_imgs]

    # 按最终大小一次分配，逐帧写入；先攒成列表再 np.stack 会同时持有两份全部帧
    rgbs = np.empty((len(render_poses), H, W, 3), dtype=np.float32)
    disps = np.empty((len(render_poses), H, W), dtype=np.float32)
    psnrs = []

    for i, c2w in enumerate(tqdm(render_poses)):
        rgb, disp, _, _ = render(H, W, K, chunk=chunk, c2w=c2w[:3, :4], **render_kwargs)
        rgbs[i] = rgb.cpu().numpy()
        disps[i] = disp.cpu().numpy()

        # 有真值时逐帧算 PSNR；降采样渲染的分辨率与真值不同，不算（上面已提示过）
        if gt_imgs is not None and render_factor == 0:
            psnrs.append(-10. * np.log10(np.mean(np.square(rgbs[i] - gt_imgs[i]))))

        if save_dir is not None:
            rgb8 = to8b(rgbs[i])
            filename = os.path.join(save_dir, f'{i:03d}.png')
            imageio.imwrite(filename, rgb8)

    if psnrs:
        tqdm.write(f"[{split.upper()}] PSNR mean {np.mean(psnrs):.2f} over {len(psnrs)} views: "
                   f"{' '.join(f'{p:.2f}' for p in psnrs)}")

    return rgbs, disps


def create_nerf(args):
    """Build the encoders, the coarse and fine NeRF models and their optimizer, and reload the
    latest checkpoint unless --no_reload.

    Returns:
      render_kwargs_train, render_kwargs_test: keyword arguments for render(). They share the
        same model objects; the test copy turns off perturb and raw_noise_std. near and far are
        not set here, the caller adds them once the data is loaded.
      start: number of steps already trained (the checkpoint's global_step), 0 when nothing
        is reloaded. Training resumes at step start + 1.
      optimizer: Adam over the parameters of both models.
    """
    # 空间坐标位置编码函数和编码后的维度
    embed_fn, input_ch = get_embedder(args.multi_res, args.embed_type)

    # 视角方向编码函数和编码后的维度
    input_ch_views = 0
    embed_dirs_fn = None
    if args.use_view_dirs:
        embed_dirs_fn, input_ch_views = get_embedder(args.multi_res_views, args.embed_type)

    model = NeRF(D=args.net_depth, W=args.net_width, input_ch=input_ch,
                 input_ch_views=input_ch_views, use_view_dirs=args.use_view_dirs).to(device)
    # 把神经网络内部所有需要被训练的参数（也就是权重和偏置）全部提取出来，打包成一个列表，准备交给“优化器”去更新
    grad_vars = list(model.parameters())

    model_fine = None
    if args.n_importance > 0:
        model_fine = NeRF(D=args.net_depth_fine, W=args.net_width_fine, input_ch=input_ch,
                          input_ch_views=input_ch_views, use_view_dirs=args.use_view_dirs).to(device)
        grad_vars += list(model_fine.parameters())

    # 用 partial 预先绑定 embed_fn、embed_dirs_fn 和 net_chunk，
    # 之后调用 network_query_fn(inputs, view_dirs, network_fn) 即可
    network_query_fn = partial(run_network, embed_fn=embed_fn, embed_dirs_fn=embed_dirs_fn,
                               net_chunk=args.net_chunk)

    # Create optimizer
    optimizer = torch.optim.Adam(params=grad_vars, lr=args.learning_rate, betas=(0.9, 0.999))

    start = 0
    base_dir = args.base_dir
    exp_name = args.exp_name

    ##########################

    # Load checkpoints
    if args.ft_path is not None and args.ft_path != 'None':
        ckpt_paths = [args.ft_path]
    else:
        ckpt_paths = [os.path.join(base_dir, exp_name, f) for f in sorted(
            os.listdir(os.path.join(base_dir, exp_name))) if f.endswith('.tar')]

    print('Found ckpts', ckpt_paths)
    if len(ckpt_paths) > 0 and not args.no_reload:
        ckpt_path = ckpt_paths[-1]  # 最新的权重
        print('Reloading from', ckpt_path)
        # torch.save 保存的字典，包含步数、优化器状态和两个网络的权重。
        # map_location 把张量放到当前设备，GPU 上保存的 checkpoint 也能在只有 CPU 的机器上加载
        ckpt = torch.load(ckpt_path, weights_only=True, map_location=device)

        start = ckpt['global_step']
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])

        # Load model
        model.load_state_dict(ckpt['network_fn_state_dict'])
        if model_fine is not None:
            model_fine.load_state_dict(ckpt['network_fine_state_dict'])

    ##########################

    # 训练时的前向传播过程就是体渲染，将渲染过程中不变的参数（如网络对象、采样点数、是否使用视角方向等）打包成字典，方便后续调用
    render_kwargs_train: dict[str, Any] = {
        'network_query_fn': network_query_fn,
        'perturb': args.perturb,
        'n_importance': args.n_importance,
        'network_fine': model_fine,
        'n_samples': args.n_samples,
        'network_fn': model,
        'use_view_dirs': args.use_view_dirs,
        'white_bkgd': args.white_bkgd,
        'raw_noise_std': args.raw_noise_std,
        'debug': args.debug,
    }

    # NDC only good for LLFF-style forward facing data
    if args.dataset_type != 'llff' or args.no_ndc:
        print('Not ndc!')
        render_kwargs_train['ndc'] = False
        render_kwargs_train['lin_disp'] = args.lin_disp

    # 浅复制，测试时与训练共用同一组网络对象，只关闭随机扰动和密度噪声
    render_kwargs_test = {**render_kwargs_train, 'perturb': False, 'raw_noise_std': 0.}

    return render_kwargs_train, render_kwargs_test, start, optimizer


def raw2outputs(raw, z_vals, rays_d, raw_noise_std=0., white_bkgd=False):
    """Transforms model's predictions to semantically meaningful values.
       体渲染的积分步骤
    Args:
        raw: [num_rays, num_samples along ray, 4]. Prediction from model.
        z_vals: [num_rays, num_samples along ray]. Depth of each sample along the camera axis.
        rays_d: [num_rays, 3]. Direction of each ray, not normalised.
        raw_noise_std: float. Std of the Gaussian noise added to the raw density before
          activation; 0 turns it off.
        white_bkgd: bool. If True, composite the light no sample absorbed onto white.
    Returns:
        rgb_map: [num_rays, 3]. Estimated RGB color of a ray.
        disp_map: [num_rays]. Disparity map, 1 / (depth_map / acc_map); 0 for empty rays.
        acc_map: [num_rays]. Sum of weights along each ray.
        weights: [num_rays, num_samples]. Weights assigned to each sampled color.
    """
    # 采样点间距
    dists = z_vals[..., 1:] - z_vals[..., :-1]
    dists = torch.cat([dists, torch.tensor([1e10], dtype=dists.dtype, device=dists.device).expand(
        dists[..., :1].shape)], dim=-1)  # [N_rays, n_samples]

    dists = dists * torch.norm(rays_d[..., None, :], dim=-1)

    rgb = torch.sigmoid(raw[..., :3])  # [N_rays, n_samples, 3]
    noise = 0.
    if raw_noise_std > 0.:
        noise = torch.randn_like(raw[..., 3]) * raw_noise_std

    # 体密度 --> 不透明度 α 的转换，relu 保证密度不为负
    alpha = 1. - torch.exp(-F.relu(raw[..., 3] + noise) * dists)  # [N_rays, n_samples]
    # 计算每个采样点对像素颜色的贡献（权重）
    weights = alpha * \
        torch.cumprod(torch.cat([torch.ones_like(alpha[..., :1]),
                      1. - alpha], dim=-1), dim=-1)[..., :-1]
    rgb_map = torch.sum(weights[..., None] * rgb, dim=-2)  # [N_rays, 3]

    # 和 rgb_map 一样按权重加权，只是把颜色换成深度。没有除以 acc_map，光线没被完全挡住时会偏小
    depth_map = torch.sum(weights * z_vals, dim=-1)
    # 光线被吸收的总比例，在 [0, 1] 之间：打到物体上接近 1，背景接近 0。1 - acc_map 是穿出采样范围的光
    acc_map = torch.sum(weights, dim=-1)
    # 视差是归一化平均深度 depth_map / acc_map 的倒数
    disp_map = 1. / torch.clamp(depth_map / acc_map, min=1e-10)
    # 完全落空的光线权重全为 0，depth / acc 是 0/0 = nan。一个 nan 就会让后面的
    # disps / np.max(disps) 把整段视差视频变成 nan，所以把它当作无穷远，视差取 0
    disp_map = torch.nan_to_num(disp_map, nan=0.)

    if white_bkgd:
        rgb_map = rgb_map + (1. - acc_map[..., None])

    return rgb_map, disp_map, acc_map, weights


def render_rays(ray_batch,
                network_fn,
                network_query_fn,
                n_samples,
                lin_disp=False,
                perturb=0.,
                n_importance=0,
                network_fine=None,
                white_bkgd=False,
                raw_noise_std=0.,
                debug=False):
    """Volumetric rendering.
    Args:
      ray_batch: array of shape [batch_size, ...]. All information necessary
        for sampling along a ray, including: ray origin, ray direction, min
        dist, max dist, and unit-magnitude viewing direction.
      network_fn: function. Model for predicting RGB and density at each point
        in space.
      network_query_fn: function used for passing queries to network_fn.
      n_samples: int. Number of different times to sample along each ray.
      lin_disp: bool. If True, sample linearly in inverse depth rather than in depth.
      perturb: float, 0 or 1. If non-zero, each ray is sampled at stratified
        random points in time.
      n_importance: int. Number of additional times to sample along each ray.
        These samples are only passed to network_fine.
      network_fine: "fine" network with same spec as network_fn.
      white_bkgd: bool. If True, assume a white background.
      raw_noise_std: float. Std of the Gaussian noise added to the raw density before
        activation, a regulariser against floaters. 0 turns it off; testing always uses 0.
      debug: bool. If True, report outputs that contain nan or inf.
    Returns:
      rgb_map: [num_rays, 3]. Estimated RGB color of a ray. Comes from fine model.
      disp_map: [num_rays]. Disparity map. 1 / depth.
      acc_map: [num_rays]. Accumulated opacity along each ray. Comes from fine model.
      rgb0: See rgb_map. Output for coarse model.
      disp0: See disp_map. Output for coarse model.
      acc0: See acc_map. Output for coarse model.
    """
    N_rays = ray_batch.shape[0]
    rays_o, rays_d = ray_batch[:, 0:3], ray_batch[:, 3:6]  # [N_rays, 3] each
    view_dirs = ray_batch[:, -3:] if ray_batch.shape[-1] > 8 else None
    bounds = torch.reshape(ray_batch[..., 6:8], [-1, 1, 2])
    near, far = bounds[..., 0], bounds[..., 1]  # [N_rays, 1] each

    # 在 [n, f] 均匀划分深度
    t_vals = torch.linspace(0., 1., steps=n_samples, device=ray_batch.device)
    if not lin_disp:
        z_vals = near * (1. - t_vals) + far * t_vals
    else:
        z_vals = 1. / (1. / near * (1. - t_vals) + 1. / far * t_vals)

    z_vals = z_vals.expand([N_rays, n_samples])

    # 分层随机扰动
    if perturb > 0.:
        # get intervals between samples
        mids = 0.5 * (z_vals[..., 1:] + z_vals[..., :-1])
        upper = torch.cat([mids, z_vals[..., -1:]], dim=-1)
        lower = torch.cat([z_vals[..., :1], mids], dim=-1)
        # stratified samples in those intervals
        t_rand = torch.rand_like(z_vals)
        z_vals = lower + (upper - lower) * t_rand

    pts = rays_o[..., None, :] + rays_d[..., None, :] * \
        z_vals[..., :, None]  # [N_rays, n_samples, 3]

    # 对点做位置编码和方向编码，送入 coarse 网络预测颜色和密度
    raw = network_query_fn(pts, view_dirs, network_fn)
    rgb_map, disp_map, acc_map, weights = raw2outputs(
        raw, z_vals, rays_d, raw_noise_std, white_bkgd)

    ret: dict[str, torch.Tensor] = {}
    if n_importance > 0:
        ret['rgb0'], ret['disp0'], ret['acc0'] = rgb_map, disp_map, acc_map

        z_vals_mid = .5 * (z_vals[..., 1:] + z_vals[..., :-1])
        # 相邻中点围成 n_samples-2 个区间，各含一个采样点 z_vals[1:-1]；首尾两个采样点在中点范围之外，
        # 没有对应区间，所以去掉 weights 的首尾两项，使 weights 与区间一一对应
        z_samples = sample_pdf(
            z_vals_mid, weights[..., 1:-1], n_importance, det=(perturb == 0.))
        z_samples = z_samples.detach()  # 采样位置不向 coarse 网络回传梯度，coarse 网络只靠 rgb0 的损失训练

        z_vals, _ = torch.sort(torch.cat([z_vals, z_samples], dim=-1), dim=-1)
        pts = rays_o[..., None, :] + rays_d[..., None, :] * \
            z_vals[..., :, None]  # [N_rays, n_samples + n_importance, 3]

        run_fn = network_fn if network_fine is None else network_fine
        raw = network_query_fn(pts, view_dirs, run_fn)

        rgb_map, disp_map, acc_map, weights = raw2outputs(
            raw, z_vals, rays_d, raw_noise_std, white_bkgd)

    ret['rgb_map'] = rgb_map
    ret['disp_map'] = disp_map
    ret['acc_map'] = acc_map

    for k in ret:
        if debug and not torch.isfinite(ret[k]).all():
            print(f"! [Numerical Error] {k} contains nan or inf.")

    return ret


def config_parser():

    # 创建一个参数解析器对象，比 argparse 更强大，支持从 txt 文本配置文件中读取参数
    parser = configargparse.ArgumentParser()
    # 添加一个命令行参数 --config，用于指定配置文件的路径，优先级顺序为： 命令行显式指定 > 配置文件中的值 > 代码中的 default
    parser.add_argument('--config', is_config_file=True,
                        help='config file path')
    parser.add_argument("--exp_name", type=str,
                        help='experiment name')
    parser.add_argument("--base_dir", type=str, default='./logs/',
                        help='where to store checkpoints and logs')
    parser.add_argument("--data_dir", type=str, default='./data/llff/fern',
                        help='input data directory')

    # training options
    parser.add_argument("--net_depth", type=int, default=8,
                        help='layers in network')
    parser.add_argument("--net_width", type=int, default=256,
                        help='channels per layer')
    parser.add_argument("--net_depth_fine", type=int, default=8,
                        help='layers in fine network')
    parser.add_argument("--net_width_fine", type=int, default=256,
                        help='channels per layer in fine network')
    parser.add_argument("--n_rand", type=int, default=32 * 32 * 4,
                        help='batch size (number of random rays per gradient step)')
    parser.add_argument("--learning_rate", type=float, default=5e-4,
                        help='learning rate')
    parser.add_argument("--learning_rate_decay", type=int, default=250,
                        help='exponential learning rate decay (in 1000 steps)')
    parser.add_argument("--chunk", type=int, default=1024 * 32,
                        help='number of rays processed in parallel, '
                             'decrease if running out of memory')
    parser.add_argument("--net_chunk", type=int, default=1024 * 64,
                        help='number of pts sent through network in parallel, '
                             'decrease if running out of memory')
    parser.add_argument("--no_batching", action='store_true',  # 开关参数，出现即为 True，未出现即为 False
                        help='only take random rays from 1 image at a time')
    parser.add_argument("--no_reload", action='store_true',
                        help='do not reload weights from saved ckpt')
    parser.add_argument("--ft_path", type=str, default=None,
                        help='specific weights npy file to reload for coarse network')

    # rendering options
    parser.add_argument("--n_samples", type=int, default=64,
                        help='number of coarse samples per ray')
    parser.add_argument("--n_importance", type=int, default=0,
                        help='number of additional fine samples per ray')
    parser.add_argument("--perturb", type=float, default=1.,
                        help='set to 0. for no jitter, 1. for jitter')
    parser.add_argument("--use_view_dirs", action='store_true',
                        help='use full 5D input instead of 3D')
    parser.add_argument("--embed_type", type=int, default=0,
                        help='set 0 for default positional encoding, -1 for none')
    parser.add_argument("--multi_res", type=int, default=10,
                        help='number of frequencies L for positional encoding of the 3D location; '
                             'the highest frequency is 2^(L-1)')
    parser.add_argument("--multi_res_views", type=int, default=4,
                        help='number of frequencies L for positional encoding of the 3D view '
                             'direction; the highest frequency is 2^(L-1)')
    parser.add_argument("--raw_noise_std", type=float, default=0.,
                        help='std dev of noise added to regularize sigma_a output, '
                             '1e0 recommended')

    parser.add_argument("--render_only", action='store_true',
                        help='do not optimize, reload weights and render out render_poses path')
    parser.add_argument("--render_test", action='store_true',
                        help='render the test set instead of render_poses path')
    parser.add_argument("--render_factor", type=int, default=0,
                        help='downsampling factor to speed up rendering, '
                             'set 4 or 8 for fast preview')

    # center crop options (training, --no_batching only)
    parser.add_argument("--pre_crop_iters", type=int, default=0,
                        help='number of steps to train on central crops; '
                             'requires --no_batching, otherwise it has no effect')
    parser.add_argument("--pre_crop_frac", type=float,
                        default=.5, help='fraction of img taken for central crops')

    # dataset options
    parser.add_argument("--dataset_type", type=str, default='llff',
                        help='options: llff / blender / LINEMOD / deepvoxels')
    parser.add_argument("--test_skip", type=int, default=8,
                        help='will load 1/N images from test/val sets, '
                             'useful for large datasets like deepvoxels')

    # deepvoxels flags
    parser.add_argument("--shape", type=str, default='greek',
                        help='options : armchair / cube / greek / vase')

    # blender flags
    parser.add_argument("--white_bkgd", action='store_true',
                        help='set to render synthetic data on a white bkgd '
                             '(always use for dvoxels)')
    parser.add_argument("--half_res", action='store_true',
                        help='load blender synthetic data at 400x400 instead of 800x800')

    # llff flags
    parser.add_argument("--factor", type=int, default=8,
                        help='downsample factor for LLFF images')
    parser.add_argument("--no_ndc", action='store_true',
                        help='do not use normalized device coordinates '
                             '(set for non-forward facing scenes)')
    parser.add_argument("--lin_disp", action='store_true',
                        help='sampling linearly in disparity rather than depth')
    parser.add_argument("--spherify", action='store_true',
                        help='set for spherical 360 scenes')
    parser.add_argument("--llff_hold", type=int, default=8,
                        help='will take every 1/N images as LLFF test set, paper uses 8')

    # logging/saving options
    parser.add_argument("--n_iters", type=int, default=200000,
                        help='number of training iterations')
    parser.add_argument("--print_interval", type=int, default=100,
                        help='frequency of console printout and metric loggin')
    parser.add_argument("--weights_interval", type=int, default=10000,
                        help='frequency of weight ckpt saving')
    parser.add_argument("--testset_interval", type=int, default=50000,
                        help='frequency of test set saving')
    parser.add_argument("--valset_interval", type=int, default=0,
                        help='frequency of validation set rendering, 0 to never run it. '
                             'Watch this during training and keep the test set for the end')
    parser.add_argument("--eval_views", type=int, default=0,
                        help='render at most this many views when evaluating a split, '
                             'picked at an even stride; 0 renders all of them. A full split '
                             'can take longer than the training itself (deepvoxels: 125 '
                             'views at 512x512, around 14 s each)')
    parser.add_argument("--video_interval", type=int, default=50000,
                        help='frequency of render_poses video saving')

    parser.add_argument("--seed", type=int, default=0,
                        help='seed for NumPy and PyTorch random number generators')
    parser.add_argument("--debug", action='store_true',
                        help='report nan or inf in rendering outputs and enable autograd anomaly detection')

    return parser


def train():

    parser = config_parser()  # 只完成了参数注册，还没有读命令行，也没有读配置文件
    args = parser.parse_args()  # 解析命令行参数、配置文件参数

    # 固定随机种子：torch.manual_seed 覆盖 CPU 和所有 CUDA 设备，rng 用于训练中的 NumPy 随机操作
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    # 反向传播出现 nan 时定位到产生它的前向操作，会明显拖慢训练，只在调试时打开
    if args.debug:
        torch.autograd.set_detect_anomaly(True)

    # Load data
    # 只有 blender 和 LINEMOD 的加载器接 half_res，llff 用 --factor 控制分辨率，deepvoxels
    # 则把 512x512 写死在加载器里
    if args.half_res and args.dataset_type not in ('blender', 'LINEMOD'):
        print(f'[Warning] --half_res is ignored for {args.dataset_type}'
              + (' (use --factor instead)' if args.dataset_type == 'llff' else ''))

    if args.dataset_type == 'llff':
        scene = load_llff_data(args.data_dir, args.factor, spherify=args.spherify,
                               no_ndc=args.no_ndc, llff_hold=args.llff_hold)
    elif args.dataset_type == 'blender':
        scene = load_blender_data(args.data_dir, args.half_res, args.test_skip)
    elif args.dataset_type == 'LINEMOD':
        scene = load_LINEMOD_data(args.data_dir, args.half_res, args.test_skip)
    elif args.dataset_type == 'deepvoxels':
        scene = load_dv_data(scene=args.shape, base_dir=args.data_dir, test_skip=args.test_skip)
    else:
        print('Unknown dataset type', args.dataset_type, 'exiting')
        return

    images, poses, render_poses = scene.images, scene.poses, scene.render_poses
    H, W, K = scene.H, scene.W, scene.K
    i_train, i_val, i_test = scene.i_train, scene.i_val, scene.i_test
    near, far = scene.near, scene.far
    print(f'Loaded {args.dataset_type}', images.shape, render_poses.shape, (H, W), args.data_dir)
    # 各加载器的 K 都是 [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]，只打印这四个有用的数
    print(f'K: fx = {K[0, 0]:.2f}, fy = {K[1, 1]:.2f}, cx = {K[0, 2]:.2f}, cy = {K[1, 2]:.2f}; '
          f'near = {near:.4g}, far = {far:.4g}')

    # 带 alpha 通道（blender、LINEMOD）时去掉 alpha：要么按 R = αR_f + (1−α)R_b 合成到白色背景上，
    # 要么直接丢弃
    if images.shape[-1] == 4:
        rgb, alpha = images[..., :3], images[..., -1:]
        if args.white_bkgd:
            # 在原数组上就地合成，不另建一份 [N, H, W, 3] 的结果和乘法的中间结果
            rgb *= alpha
            rgb += 1. - alpha
        images = rgb
    elif args.white_bkgd:
        # 没有 alpha 通道就没法把真值合成到白底上，但 raw2outputs 仍会把落空的光线渲染成白色，
        # 于是渲染往白背景收敛、真值却是原本的背景色，两边对不上
        print('[Warning] --white_bkgd renders onto white but these images have no alpha '
              'channel to composite, so the target keeps its own background')

    if args.render_test:
        render_poses = np.array(poses[i_test])

    # Create log dir and copy the config file
    base_dir: str = args.base_dir
    exp_name: str = args.exp_name
    os.makedirs(os.path.join(base_dir, exp_name), exist_ok=True)
    f = os.path.join(base_dir, exp_name, 'args.txt')
    # 把当前这次训练用到的所有参数以文本形式备份保存下来，以保证实验的“可重复性”
    with open(f, 'w') as file:
        # args 是一个 Namespace 对象（通过属性访问的纯数据容器），vars 将对象转为字典，sorted 排序
        for arg in sorted(vars(args)):
            attr = getattr(args, arg)
            file.write(f'{arg} = {attr}\n')
    if args.config is not None:
        f = os.path.join(base_dir, exp_name, 'config.txt')
        with open(f, 'w') as file:
            file.write(open(args.config, 'r').read())

    # Create nerf model
    render_kwargs_train, render_kwargs_test, start, optimizer = create_nerf(args)

    bds_dict = {
        'near': near,
        'far': far,
    }
    render_kwargs_train.update(bds_dict)
    render_kwargs_test.update(bds_dict)

    # Move testing data to GPU
    render_poses = torch.as_tensor(render_poses, dtype=torch.float32, device=device)

    # Short circuit if only rendering out from trained model
    if args.render_only:
        print('RENDER ONLY')
        # 仅渲染（推理时），不需要记录梯度信息
        with torch.no_grad():
            if args.render_test:
                # render_test switches to test poses
                images = images[i_test]
            else:
                # Default is smoother render_poses path
                images = None

            which = 'test' if args.render_test else 'path'
            test_save_dir = os.path.join(base_dir, exp_name,
                                         f'render_only_{which}_{start:06d}')
            os.makedirs(test_save_dir, exist_ok=True)
            print('test poses shape', render_poses.shape)

            rgbs, _ = render_path(render_poses, H, W, K, args.chunk, render_kwargs_test,
                                  gt_imgs=images, save_dir=test_save_dir,
                                  render_factor=args.render_factor)
            print('Done rendering', test_save_dir)
            imageio.mimwrite(os.path.join(test_save_dir, 'video.mp4'), to8b(rgbs), fps=30, quality=8)

            return

    # Prepare ray batch tensor if batching random rays
    n_rand = args.n_rand
    use_batching = not args.no_batching
    # 中心裁剪只在逐图采样那条分支里实现，批采样时给了 pre_crop_iters 也不会生效，
    # 所以明确提示一声，免得以为裁剪已经起作用
    if use_batching and args.pre_crop_iters > 0:
        print('[Warning] --pre_crop_iters is ignored unless --no_batching is set')
    i_batch = 0
    rays_rgb = torch.empty(0, 3, 3, device=device)
    # 控制一批光线从哪里来，True 表示从所有训练图像中随机采样，False 表示从一张训练图像中随机采样
    if use_batching:
        # 只给训练视图一次分配 [len(i_train) * H * W, ro + rd + rgb, 3]，再逐图写进去。
        # 原来先给全部视图求光线、再 concatenate/transpose/stack/reshape，每一步都复制一遍，
        # 峰值是结果的三倍多（deepvoxels 的 479 张 512x512 实测 14.5 GB -> 6.1 GB）
        print('get rays')
        rays_rgb = np.empty((len(i_train) * H * W, 3, 3), dtype=np.float32)
        view = rays_rgb.reshape(len(i_train), H, W, 3, 3)
        for n, i in enumerate(i_train):
            rays_o, rays_d = get_rays_np(H, W, K, poses[i, :3, :4])
            view[n, ..., 0, :] = rays_o
            view[n, ..., 1, :] = rays_d
            view[n, ..., 2, :] = images[i]
        print('shuffle rays')
        rng.shuffle(rays_rgb)

        print('done')
        rays_rgb = torch.tensor(rays_rgb, dtype=torch.float32, device=device)
        images = torch.tensor(images, dtype=torch.float32, device=device)

    poses = torch.tensor(poses, dtype=torch.float32, device=device)

    def evaluate_split(split, indices, step):
        """渲染一个划分并打印 PSNR。--eval_views 可按等间距抽取若干视图。"""
        if len(indices) == 0:
            tqdm.write(f'[Warning] {split} split is empty, nothing to evaluate')
            return
        picked = indices
        if 0 < args.eval_views < len(indices):
            # 等间距抽取，覆盖整个划分而不是只看开头几张
            picked = indices[np.linspace(0, len(indices) - 1, args.eval_views).astype(int)]
        save_dir = os.path.join(base_dir, exp_name, f'{split}_set_{step:06d}')
        os.makedirs(save_dir, exist_ok=True)
        tqdm.write(f'{split} poses shape {poses[picked].shape}')
        with torch.no_grad():
            render_path(poses[picked], H, W, K, args.chunk, render_kwargs_test,
                        gt_imgs=images[picked], save_dir=save_dir, split=split)
        tqdm.write(f'Saved {split} set')

    # 循环区间是左闭右开，而 i 从 start + 1 开始计数，所以加一才能跑满 n_iters 步
    n_iters = args.n_iters + 1
    print('Begin')
    print('TRAIN views are', i_train)
    print('TEST views are', i_test)
    print('VAL views are', i_val)

    train_log = open_train_log(os.path.join(base_dir, exp_name, 'train_log.csv'), start)
    # 两次记录之间各步 fine 网络的 MSE 之和。留在设备上累加，记录时才 .item()，
    # 不必每步都等 GPU 同步
    mse_sum, mse_count = torch.zeros((), device=device), 0

    start = start + 1
    for i in trange(start, n_iters):

        # Sample random ray batch
        if use_batching:
            # Random over all images
            batch = rays_rgb[i_batch: i_batch + n_rand]
            batch = torch.transpose(batch, 0, 1)
            batch_rays, target_s = batch[:2], batch[2]

            i_batch += n_rand
            if i_batch >= rays_rgb.shape[0]:
                tqdm.write("Shuffle data after an epoch!")
                rand_idx = torch.randperm(rays_rgb.shape[0], device=device)
                rays_rgb = rays_rgb[rand_idx]
                i_batch = 0

        else:
            # Random from one image
            img_i = rng.choice(i_train)  # 从训练集的图像中随机选择一张图像
            pose = poses[img_i, :3, :4]

            # 控制训练最初若干次迭代只从图像中心区域采样光线，之后才放开到全图（blender 合成数据的物体只占画面一小部分，周围全是空背景）
            # 采样区域是左上角 (r0, c0)、大小 nr x nc 的矩形
            if i < args.pre_crop_iters:
                dH = int(H // 2 * args.pre_crop_frac)
                dW = int(W // 2 * args.pre_crop_frac)
                r0, c0, nr, nc = H // 2 - dH, W // 2 - dW, 2 * dH, 2 * dW
                if i == start:
                    tqdm.write(f"[Config] Center cropping of size {2 * dH} x {2 * dW} "
                               f"is enabled until iter {args.pre_crop_iters}")
            else:
                r0, c0, nr, nc = 0, 0, H, W

            # 在区域里不重复地抽 n_rand 个像素，按行优先的编号换算成行号和列号。
            # 只给这些像素算光线、取真值，不必先算出整张图的光线再从中挑（select 是一个索引数组）
            select = rng.choice(nr * nc, size=n_rand, replace=False)  # (n_rand,)
            rows, cols = r0 + select // nc, c0 + select % nc
            # 两个整数数组的高级索引会复制数据
            target_s = torch.as_tensor(images[img_i][rows, cols], dtype=torch.float32,
                                       device=device)  # (n_rand, 3)
            rays_o, rays_d = get_rays_at(K, pose, torch.as_tensor(rows, device=device),
                                         torch.as_tensor(cols, device=device))  # (n_rand, 3)
            batch_rays = torch.stack([rays_o, rays_d], dim=0)  # (2, n_rand, 3) 在前面增加一个维度

        # ----- Core optimization loop -----
        # **dict 先展开为关键字参数，再按名字匹配，形参表里找不到名字，最后都收进 **kwargs 里
        rgb, _, _, extras = render(H, W, K, chunk=args.chunk, rays=batch_rays,
                                   **render_kwargs_train)

        # 把优化器管理的所有参数的梯度清空，为这一步的 loss.backward() 做准备
        optimizer.zero_grad()
        img_loss = img2mse(rgb, target_s)
        loss = img_loss
        psnr = mse2psnr(img_loss)

        # 把 coarse 网络的颜色误差加进总损失，这样 coarse 网络也会被训练
        if 'rgb0' in extras:
            img_loss0 = img2mse(extras['rgb0'], target_s)
            loss = loss + img_loss0

        loss.backward()  # 从 loss 沿计算图反向传播，算出每个参数的梯度并存到参数的 .grad 属性里
        optimizer.step()  # 根据参数的 .grad 属性更新参数值
        lr = optimizer.param_groups[0]['lr']  # 这一步实际用的学习率，下面会改成下一步的
        mse_sum += img_loss.detach()
        mse_count += 1

        # 学习率衰减，算出的是下一步用的学习率。指数用 i - 1，与原来单独计数的 global_step
        # （第 i 步时等于 i - 1）一致，保持学习率曲线不变
        decay_rate = 0.1
        decay_steps = args.learning_rate_decay * 1000
        new_learning_rate = args.learning_rate * (decay_rate ** ((i - 1) / decay_steps))
        for param_group in optimizer.param_groups:
            param_group['lr'] = new_learning_rate

        # Rest is logging
        # 每隔 weights_interval 步保存一次模型参数，续训时从第 i + 1 步开始
        if i % args.weights_interval == 0:
            path = os.path.join(base_dir, exp_name, f'{i:06d}.tar')
            # n_importance 为 0 时没有 fine 网络，存 None；读取时同样只在有 fine 网络时才加载
            network_fine = render_kwargs_train['network_fine']
            # 第 i 步的更新已经完成，存 i，续训从第 i + 1 步开始
            torch.save({
                'global_step': i,
                'network_fn_state_dict': render_kwargs_train['network_fn'].state_dict(),
                'network_fine_state_dict':
                    None if network_fine is None else network_fine.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
            }, path)
            tqdm.write(f'Saved checkpoints at {path}')

        if i % args.video_interval == 0 and i > 0:
            # Turn on testing mode
            with torch.no_grad():
                rgbs, disps = render_path(render_poses, H, W, K, args.chunk, render_kwargs_test)
            tqdm.write(f'Done, saving {rgbs.shape} {disps.shape}')
            movie_base = os.path.join(base_dir, exp_name, f'{exp_name}_spiral_{i:06d}_')
            imageio.mimwrite(movie_base + 'rgb.mp4', to8b(rgbs), fps=30, quality=8)
            # 网络收敛到处处空密度时整段视差都是 0，再除以最大值就是 0/0
            disp_max = np.max(disps)
            imageio.mimwrite(movie_base + 'disp.mp4',
                             to8b(disps / disp_max if disp_max > 0 else disps),
                             fps=30, quality=8)

        if args.valset_interval > 0 and i % args.valset_interval == 0 and i > 0:
            evaluate_split('val', i_val, i)

        if i % args.testset_interval == 0 and i > 0:
            evaluate_split('test', i_test, i)

        if i % args.print_interval == 0:
            # 单个批次只有 n_rand 条光线，PSNR 波动大；psnr_avg 用两次记录之间的平均 MSE 换算，
            # 先平均 MSE 再取对数，而不是平均各步的 PSNR
            psnr_avg = mse2psnr(mse_sum / mse_count).item()
            mse_sum.zero_()
            mse_count = 0
            tqdm.write(f"[TRAIN] Iter: {i} Loss: {loss.item()}  PSNR: {psnr.item()}  "
                       f"PSNR avg: {psnr_avg:.2f}")
            train_log.write(f'{i},{loss.item():.6g},{psnr.item():.4f},{psnr_avg:.4f},{lr:.6g}\n')

    train_log.close()


TRAIN_LOG_FIELDS = ('step', 'loss', 'psnr', 'psnr_avg', 'lr')


def open_train_log(path, start):
    """打开训练日志 CSV，返回行缓冲的文件对象：每写一行就落盘，训练中途就能查看，进程崩溃也不丢。

    每隔 print_interval 步一行，列为 TRAIN_LOG_FIELDS：步数、总损失（fine + coarse）、
    这一批的 PSNR、上次记录以来的平均 PSNR、这一步的学习率。PSNR 只算 fine 网络。
    续训时只保留 step <= start 的行：上次在最后一个 checkpoint 之后记下的步，
    这次会从 start + 1 重新训练、重新记录，不删就会出现重复的步数。start 为 0 时从头写。
    """
    kept = []
    if os.path.exists(path):
        with open(path) as f:
            lines = f.read().splitlines()
        kept = [line for line in lines[1:] if line and int(line.split(',', 1)[0]) <= start]
    f = open(path, 'w', buffering=1)
    f.write(','.join(TRAIN_LOG_FIELDS) + '\n')
    f.writelines(line + '\n' for line in kept)
    return f


if __name__ == '__main__':
    train()
