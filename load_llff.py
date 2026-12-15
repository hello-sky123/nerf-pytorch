import numpy as np
import os
import imageio.v2 as imageio

from scene_data import SceneData, intrinsics


# Slightly modified version of LLFF data loading code
# see https://github.com/Fyusion/LLFF for original

def _minify(base_dir, factors=None, resolutions=None):
    # List defaults would be created once at definition time and shared across
    # calls, so a caller mutating one would affect later calls.
    factors = [] if factors is None else factors
    resolutions = [] if resolutions is None else resolutions
    needtoload = False
    for r in factors:
        imgdir = os.path.join(base_dir, f'images_{r}')
        if not os.path.exists(imgdir):
            needtoload = True
    for r in resolutions:
        imgdir = os.path.join(base_dir, f'images_{r[1]}x{r[0]}')
        if not os.path.exists(imgdir):
            needtoload = True
    if not needtoload:
        return

    import shutil
    import subprocess

    # mogrify is ImageMagick, an external non-Python dependency that is often
    # absent. Check up front and say so, rather than dying further down with a
    # bare CalledProcessError exit status 127.
    if shutil.which('mogrify') is None:
        raise RuntimeError(
            f'ImageMagick (mogrify) is required to resize the LLFF images in {base_dir!r} '
            'but was not found. Either install it (e.g. `sudo apt install '
            'imagemagick`) or pre-create the resized image directory '
            'yourself.')

    imgdir_orig = os.path.join(base_dir, 'images')
    # 只用第一张图的扩展名，决定让 mogrify 处理哪些文件
    first = next((f for f in sorted(os.listdir(imgdir_orig))
                  if f.endswith(('JPG', 'jpg', 'png', 'jpeg', 'PNG'))), None)
    if first is None:
        raise FileNotFoundError(f'no images to minify in {imgdir_orig!r}')
    ext = first.split('.')[-1]

    # 不经过 shell：路径里有空格或 && 时，拼成的命令会被 shell 拆开（本仓库的路径就是这样）
    for r in factors + resolutions:
        if isinstance(r, int):
            name = f'images_{r}'
            resizearg = f'{100. / r}%'
        else:
            name = f'images_{r[1]}x{r[0]}'
            resizearg = f'{r[1]}x{r[0]}'
        imgdir = os.path.join(base_dir, name)
        if os.path.exists(imgdir):
            continue

        print('Minifying', r, base_dir)

        # 复制 images/ 里的全部文件（不含子目录），再在副本上原地缩放
        os.makedirs(imgdir)
        for f in sorted(os.listdir(imgdir_orig)):
            if os.path.isfile(os.path.join(imgdir_orig, f)):
                shutil.copy2(os.path.join(imgdir_orig, f), imgdir)

        # -format png 另存为 PNG；源文件不是 PNG 时会留下原图，随后删掉
        srcs = sorted(f for f in os.listdir(imgdir) if f.endswith(f'.{ext}'))
        args = ['mogrify', '-resize', resizearg, '-format', 'png', *srcs]
        print(' '.join(args[:5]), f'<{len(srcs)} *.{ext} files>')
        subprocess.run(args, cwd=imgdir, check=True)

        if ext != 'png':
            for f in srcs:
                os.remove(os.path.join(imgdir, f))
            print('Removed duplicates')
        print('Done')


def _load_data(base_dir, factor=None, width=None, height=None, load_imgs=True):

    poses_arr = np.load(os.path.join(base_dir, 'poses_bounds.npy'))
    poses = poses_arr[:, :-2].reshape([-1, 3, 5]).transpose([1, 2, 0])
    bds = poses_arr[:, -2:].transpose([1, 0])

    img0 = [os.path.join(base_dir, 'images', f)
            for f in sorted(os.listdir(os.path.join(base_dir, 'images')))
            if f.endswith('JPG') or f.endswith('jpg') or f.endswith('png')][0]
    sh = imageio.imread(img0).shape

    sfx = ''

    if factor is not None:
        sfx = f'_{factor}'
        _minify(base_dir, factors=[factor])
    elif height is not None:
        factor = sh[0] / float(height)
        width = int(sh[1] / factor)
        _minify(base_dir, resolutions=[[height, width]])
        sfx = f'_{width}x{height}'
    elif width is not None:
        factor = sh[1] / float(width)
        height = int(sh[0] / factor)
        _minify(base_dir, resolutions=[[height, width]])
        sfx = f'_{width}x{height}'
    else:
        factor = 1

    # 出错时直接抛异常：原来 print 后返回 None，调用方解包时只报 cannot unpack NoneType，看不出原因
    imgdir = os.path.join(base_dir, 'images' + sfx)
    if not os.path.exists(imgdir):
        raise FileNotFoundError(f'LLFF image directory {imgdir!r} does not exist')

    imgfiles = [os.path.join(imgdir, f) for f in sorted(os.listdir(imgdir))
                if f.endswith('JPG') or f.endswith('jpg') or f.endswith('png')]
    if poses.shape[-1] != len(imgfiles):
        raise RuntimeError(f'{imgdir!r} has {len(imgfiles)} images but poses_bounds.npy has '
                           f'{poses.shape[-1]} poses')

    sh = imageio.imread(imgfiles[0]).shape
    poses[:2, 4, :] = np.array(sh[:2]).reshape([2, 1])
    poses[2, 4, :] = poses[2, 4, :] * 1. / factor

    if not load_imgs:
        return poses, bds

    def imread(f):
        # NOTE: the legacy `ignoregamma=True` kwarg belonged to imageio's old
        # FreeImage PNG plugin. Modern imageio routes PNGs to Pillow, which
        # rejects it (TypeError). Pillow does not apply gamma correction here,
        # so plain imread already matches the intended behaviour.
        return imageio.imread(f)

    # 按最终形状一次分配，逐张写入，避免同时持有 N 张图的列表和堆叠后的副本。
    # 直接存成 float32（调用方随后也会转成 float32），逐个元素的舍入结果与先堆叠再 astype 相同
    # 内存按 [N, H, W, 3] 排布，再以 [H, W, 3, N] 的视图返回，调用方 moveaxis 回来时不必复制
    imgs = np.moveaxis(np.empty((len(imgfiles), *sh[:2], 3), dtype=np.float32), 0, -1)
    for i, f in enumerate(imgfiles):
        # 直接按 float32 除进目标位置；写成 imread(f) / 255. 会先生成一份 float64 的整张图
        np.divide(imread(f)[..., :3], 255., out=imgs[..., i], dtype=np.float32)

    print('Loaded image data', imgs.shape, poses[:, -1, 0])
    return poses, bds, imgs


def normalize(x):
    return x / np.linalg.norm(x)


def viewmatrix(z, up, pos):
    vec2 = normalize(z)
    vec1_avg = up
    vec0 = normalize(np.cross(vec1_avg, vec2))
    vec1 = normalize(np.cross(vec2, vec0))
    m = np.stack([vec0, vec1, vec2, pos], 1)
    return m


def ptstocam(pts, c2w):
    tt = np.matmul(c2w[:3, :3].T, (pts - c2w[:3, 3])[..., np.newaxis])[..., 0]
    return tt


def poses_avg(poses):

    hwf = poses[0, :3, -1:]

    center = poses[:, :3, 3].mean(0)
    vec2 = normalize(poses[:, :3, 2].sum(0))
    up = poses[:, :3, 1].sum(0)
    c2w = np.concatenate([viewmatrix(vec2, up, center), hwf], 1)

    return c2w


def render_path_spiral(c2w, up, rads, focal, zdelta, zrate, rots, N):
    render_poses = []
    rads = np.array(list(rads) + [1.])
    hwf = c2w[:, 4:5]

    for theta in np.linspace(0., 2. * np.pi * rots, N + 1)[:-1]:
        c = np.dot(c2w[:3, :4],
                   np.array([np.cos(theta), -np.sin(theta),
                             -np.sin(theta * zrate), 1.]) * rads)
        z = normalize(c - np.dot(c2w[:3, :4], np.array([0, 0, -focal, 1.])))
        render_poses.append(np.concatenate([viewmatrix(z, up, c), hwf], 1))
    return render_poses


def recenter_poses(poses):

    poses_ = poses + 0
    bottom = np.reshape([0, 0, 0, 1.], [1, 4])
    c2w = poses_avg(poses)
    c2w = np.concatenate([c2w[:3, :4], bottom], -2)
    bottom = np.tile(np.reshape(bottom, [1, 1, 4]), [poses.shape[0], 1, 1])
    poses = np.concatenate([poses[:, :3, :4], bottom], -2)

    poses = np.linalg.inv(c2w) @ poses
    poses_[:, :3, :4] = poses[:, :3, :4]
    poses = poses_
    return poses


#####################


def spherify_poses(poses, bds):

    p34_to_44 = lambda p: np.concatenate(
        [p, np.tile(np.reshape(np.eye(4)[-1, :], [1, 1, 4]), [p.shape[0], 1, 1])], 1)

    rays_d = poses[:, :3, 2:3]
    rays_o = poses[:, :3, 3:4]

    def min_line_dist(rays_o, rays_d):
        A_i = np.eye(3) - rays_d * np.transpose(rays_d, [0, 2, 1])
        b_i = -A_i @ rays_o
        pt_mindist = np.squeeze(-np.linalg.inv((np.transpose(A_i,
                                [0, 2, 1]) @ A_i).mean(0)) @ (b_i).mean(0))
        return pt_mindist

    pt_mindist = min_line_dist(rays_o, rays_d)

    center = pt_mindist
    up = (poses[:, :3, 3] - center).mean(0)

    vec0 = normalize(up)
    vec1 = normalize(np.cross([.1, .2, .3], vec0))
    vec2 = normalize(np.cross(vec0, vec1))
    pos = center
    c2w = np.stack([vec1, vec2, vec0, pos], 1)

    poses_reset = np.linalg.inv(p34_to_44(c2w[None])) @ p34_to_44(poses[:, :3, :4])

    rad = np.sqrt(np.mean(np.sum(np.square(poses_reset[:, :3, 3]), -1)))

    sc = 1. / rad
    poses_reset[:, :3, 3] *= sc
    # bds is float32 while sc is float64. numpy 2.0 would evaluate this in double
    # and round; numpy < 2.0 narrowed the scalar first, so narrow it explicitly.
    # (poses_reset and rad are float64, so they need no such cast.)
    bds *= np.float32(sc)
    rad *= sc

    centroid = np.mean(poses_reset[:, :3, 3], 0)
    zh = centroid[2]
    radcircle = np.sqrt(rad**2 - zh**2)
    new_poses = []

    for th in np.linspace(0., 2. * np.pi, 120):

        camorigin = np.array([radcircle * np.cos(th), radcircle * np.sin(th), zh])
        up = np.array([0, 0, -1.])

        vec2 = normalize(camorigin)
        vec0 = normalize(np.cross(vec2, up))
        vec1 = normalize(np.cross(vec2, vec0))
        pos = camorigin
        p = np.stack([vec0, vec1, vec2, pos], 1)

        new_poses.append(p)

    new_poses = np.stack(new_poses, 0)

    new_poses = np.concatenate([new_poses, np.broadcast_to(
        poses[0, :3, -1:], new_poses[:, :3, -1:].shape)], -1)
    poses_reset = np.concatenate([poses_reset[:, :3, :4], np.broadcast_to(
        poses[0, :3, -1:], poses_reset[:, :3, -1:].shape)], -1)

    return poses_reset, new_poses, bds


def load_llff_data(base_dir, factor=8, recenter=True, bd_factor=.75, spherify=False,
                   path_zflat=False, no_ndc=False, llff_hold=8):

    # factor=8 downsamples original imgs by 8x
    poses, bds, imgs = _load_data(base_dir, factor=factor)
    print('Loaded', base_dir, bds.min(), bds.max())

    # Correct rotation matrix ordering and move variable dim to axis 0
    poses = np.concatenate([poses[:, 1:2, :], -poses[:, 0:1, :], poses[:, 2:, :]], 1)
    poses = np.moveaxis(poses, -1, 0).astype(np.float32)
    imgs = np.moveaxis(imgs, -1, 0).astype(np.float32, copy=False)  # 已是连续的 float32，不复制
    images = imgs
    bds = np.moveaxis(bds, -1, 0).astype(np.float32)

    # Rescale if bd_factor is provided
    # Both casts reproduce numpy < 2.0 exactly: the inner float64 because NEP 50
    # no longer promotes float32-scalar * python-float to double, the outer float32
    # because numpy 2.0 evaluates the in-place scaling below in double and rounds,
    # where numpy 1.x narrowed the scalar first.
    sc = 1. if bd_factor is None else np.float32(1. / (np.float64(bds.min()) * bd_factor))
    poses[:, :3, 3] *= sc
    bds *= sc

    if recenter:
        poses = recenter_poses(poses)

    if spherify:
        poses, render_poses, bds = spherify_poses(poses, bds)

    else:

        c2w = poses_avg(poses)
        print('recentered', c2w.shape)
        print(c2w[:3, :4])

        # Get spiral
        # Get average pose
        up = normalize(poses[:, :3, 1].sum(0))

        # Find a reasonable "focus depth" for this dataset
        # np.float64() casts preserve the pre-NEP-50 (numpy < 2.0) double-precision
        # promotion, which sets the spiral's focus depth and zdelta below.
        close_depth, inf_depth = np.float64(bds.min()) * .9, np.float64(bds.max()) * 5.
        dt = .75
        mean_dz = 1. / (((1. - dt) / close_depth + dt / inf_depth))
        focal = mean_dz

        # Get radii for spiral path
        shrink_factor = .8
        zdelta = close_depth * .2
        tt = poses[:, :3, 3]  # ptstocam(poses[:3,3,:].T, c2w).T
        # numpy < 2.0 returned float64 here even for a float32 input; keep that.
        rads = np.percentile(np.abs(tt), 90, 0).astype(np.float64)
        c2w_path = c2w
        N_views = 120
        N_rots = 2
        if path_zflat:
            #             zloc = np.percentile(tt, 10, 0)[2]
            zloc = -close_depth * .1
            c2w_path[:3, 3] = c2w_path[:3, 3] + zloc * c2w_path[:3, 2]
            rads[2] = 0.
            N_rots = 1
            N_views //= 2  # keep this an int: np.linspace() rejects a float count

        # Generate poses for spiral path
        render_poses = render_path_spiral(
            c2w_path, up, rads, focal, zdelta, zrate=.5, rots=N_rots, N=N_views)

    render_poses = np.array(render_poses).astype(np.float32)

    c2w = poses_avg(poses)
    print('Data:')
    print(poses.shape, images.shape, bds.shape)

    dists = np.sum(np.square(c2w[:3, 3] - poses[:, :3, 3]), -1)
    i_test = np.argmin(dists)
    print('HOLDOUT view is', i_test)

    images = images.astype(np.float32, copy=False)
    poses = poses.astype(np.float32)

    # llff 把 H、W、焦距放在位姿矩阵的最后一列里，摊开后位姿只留 [N, 3, 4]
    H, W, focal = poses[0, :3, -1]
    H, W = int(H), int(W)
    poses = poses[:, :3, :4]

    # 每隔 llff_hold 张留出一张，llff_hold <= 0 时只留上面那一张
    i_hold = np.arange(len(images))[::llff_hold] if llff_hold > 0 else np.array([i_test])
    if llff_hold > 0:
        print('Auto LLFF holdout,', llff_hold)
    i_train = np.array([i for i in np.arange(len(images)) if i not in i_hold])

    # 留出的视图交错分给验证集和测试集，两边互不重叠：训练中反复看验证集，测试集留到最后。
    # 训练集本来就排除了全部留出视图，所以这样分不影响训练用的数据。
    # 只留出一张时没法再分，两者只能共用它
    i_val, i_test = (i_hold[::2], i_hold[1::2]) if len(i_hold) > 1 else (i_hold, i_hold)

    # 用 NDC 时光线被压缩到 [0, 1]，近远平面是固定的；不用 NDC 才按场景的深度范围取
    print('DEFINING BOUNDS')
    near, far = (float(bds.min() * 0.9), float(bds.max())) if no_ndc else (0., 1.)
    print('NEAR FAR', near, far)

    return SceneData(images, poses, render_poses, H, W, intrinsics(float(focal), W, H),
                     i_train, i_val, i_test, near=near, far=far)
