import numpy as np
import os

from scene_data import SceneData, intrinsics, read_image, resize_area


# Slightly modified version of LLFF data loading code
# see https://github.com/Fyusion/LLFF for original

def _load_data(base_dir, factor=None):

    # 形状为 [N, 17]：前 15 个元素是 3x5 的位姿矩阵（3x3 旋转、3 平移，最后一列是 H、W、焦距），
    # 最后 2 个元素是每张图的 near/far 深度界
    poses_arr = np.load(os.path.join(base_dir, 'poses_bounds.npy')).astype(np.float32)
    poses = poses_arr[:, :-2].reshape([-1, 3, 5]).transpose([1, 2, 0])  # 将视角维挪到最后
    bds = poses_arr[:, -2:].transpose([1, 0])

    if factor is None:
        factor = 1

    # 出错时直接抛异常：原来 print 后返回 None，调用方解包时只报 cannot unpack NoneType，看不出原因
    image_dir = os.path.join(base_dir, 'images')
    if not os.path.exists(image_dir):
        raise FileNotFoundError(f'LLFF image directory {image_dir!r} does not exist')

    image_files = [os.path.join(image_dir, f) for f in sorted(os.listdir(image_dir))
                if f.endswith('JPG') or f.endswith('jpg') or f.endswith('png')]
    if poses.shape[-1] != len(image_files):
        raise RuntimeError(f'{image_dir!r} has {len(image_files)} images but poses_bounds.npy has '
                           f'{poses.shape[-1]} poses')

    # 读第一张图得到分辨率，与 blender 一样在内存里按 factor 缩小，不依赖预先生成的 images_{factor}
    first_img = read_image(image_files[0])[..., :3]
    H, W = first_img.shape[:2]
    if factor != 1:
        H //= factor
        W //= factor
    if H == 0 or W == 0:
        raise ValueError(f'factor={factor} is too large for images of size {first_img.shape[:2]}')
    poses[:2, 4, :] = np.array([H, W]).reshape([2, 1])
    poses[2, 4, :] = poses[2, 4, :] * 1. / factor

    # 按最终形状一次分配，逐张缩放后写入，避免同时持有多张全分辨率图像
    imgs = np.empty((len(image_files), H, W, 3), dtype=np.float32)
    for i, f in enumerate(image_files):
        img = first_img if i == 0 else read_image(f)[..., :3]
        if factor != 1:
            img = resize_area(img, W, H)
        imgs[i] = img

    print(f'Loaded {len(image_files)} images: {H}x{W} (H x W), focal {poses[2, 4, 0]:.2f}')
    return poses, bds, imgs


def normalize(x):
    return x / np.linalg.norm(x)


def view_matrix(z, up, pos):
    vec2 = normalize(z)
    vec1_avg = up
    vec0 = normalize(np.cross(vec1_avg, vec2))
    vec1 = normalize(np.cross(vec2, vec0))
    m = np.stack([vec0, vec1, vec2, pos], axis=1)
    return m


def poses_avg(poses):

    hwf = poses[0, :3, -1:]

    # 切片和求均值以后都会少一个维度，得到沿视角平均的相机中心
    center = poses[:, :3, 3].mean(axis=0)
    vec2 = poses[:, :3, 2].sum(axis=0)
    up = poses[:, :3, 1].sum(axis=0)
    c2w = np.concatenate([view_matrix(vec2, up, center), hwf], axis=1)

    return c2w


def render_path_spiral(c2w, up, rads, focal, zrate, rots, N):
    render_poses = []
    rads = np.array(list(rads) + [1.])  # 转为齐次坐标
    hwf = c2w[:, 4:5]

    for theta in np.linspace(0., 2. * np.pi * rots, N + 1)[:-1]:
        c = np.dot(c2w[:3, :4],
                   np.array([np.cos(theta), -np.sin(theta),
                             -np.sin(theta * zrate), 1.]) * rads)
        z = normalize(c - np.dot(c2w[:3, :4], np.array([0, 0, -focal, 1.])))
        render_poses.append(np.concatenate([view_matrix(z, up, c), hwf], axis=1))
    return render_poses


def recenter_poses(poses):

    poses_ = poses.copy()
    bottom = np.reshape([0, 0, 0, 1.], [1, 4])
    c2w = poses_avg(poses)
    c2w = np.concatenate([c2w[:3, :4], bottom], axis=0)
    bottom = np.tile(np.reshape(bottom, [1, 1, 4]), [poses.shape[0], 1, 1])  # [N, 1, 4]
    poses = np.concatenate([poses[:, :3, :4], bottom], axis=1)

    # 把世界坐标系换到平均相机的坐标系里
    poses = np.linalg.inv(c2w) @ poses
    poses_[:, :3, :4] = poses[:, :3, :4]
    poses = poses_
    return poses


def spherify_poses(poses, bds):

    # 把位姿矩阵从 [N, 3, 4] 扩展到 [N, 4, 4]，方便后续矩阵运算
    p34_to_44 = lambda p: np.concatenate(
        [p, np.tile(np.reshape(np.eye(4)[-1, :], [1, 1, 4]), [p.shape[0], 1, 1])], axis=1)

    rays_d = poses[:, :3, 2:3]  # [N, 3, 1]，相机 +z 轴方向（相机朝 -z 看，与光轴所在直线平行）
    rays_o = poses[:, :3, 3:4]  # [N, 3, 1]，相机光心位置

    # 求到所有光轴距离平方和最小的点，作为场景中心
    def min_line_dist(rays_o, rays_d):
        # dist(x) = ‖ (I − d dᵀ)(x − o) ‖
        A_i = np.eye(3) - rays_d * np.transpose(rays_d, [0, 2, 1])
        b_i = -A_i @ rays_o
        pt_mindist = np.squeeze(-np.linalg.inv((np.transpose(A_i,
                                [0, 2, 1]) @ A_i).mean(axis=0)) @ (b_i).mean(axis=0))
        return pt_mindist

    pt_mindist = min_line_dist(rays_o, rays_d)

    # 建立以场景中心为原点的新坐标系
    center = pt_mindist
    up = (poses[:, :3, 3] - center).mean(axis=0)  # 相机中心相对于场景中心的平均方向
    vec0 = normalize(up)
    vec1 = normalize(np.cross([.1, .2, .3], vec0))
    vec2 = normalize(np.cross(vec0, vec1))
    pos = center
    c2w = np.stack([vec1, vec2, vec0, pos], axis=1)

    # 把所有相机位姿变换到新坐标系（原点在场景中心）
    poses_reset = np.linalg.inv(p34_to_44(c2w[None])) @ p34_to_44(poses[:, :3, :4])

    # 归一化尺度
    rad = np.sqrt(np.mean(np.sum(np.square(poses_reset[:, :3, 3]), axis=-1)))
    sc = 1. / rad  # rad：相机到场景中心的均方根距离
    poses_reset[:, :3, 3] *= sc
    bds *= sc
    rad *= sc

    # 在半径为 rad（归一化后为 1）、以场景中心为球心的球面上，取高度 zh 的水平圆（半径 rad_circle）
    # 环绕一圈，生成 120 个渲染位姿
    centroid = np.mean(poses_reset[:, :3, 3], axis=0)
    zh = centroid[2]  # 相机质心的高度 zh；半径为 rad(≈1) 的球面与该高度水平面的交圆半径 rad_circle
    rad_circle = np.sqrt(rad**2 - zh**2)
    new_poses = []

    for th in np.linspace(0., 2. * np.pi, 120):

        cam_origin = np.array([rad_circle * np.cos(th), rad_circle * np.sin(th), zh])
        up = np.array([0, 0, -1.])

        vec2 = normalize(cam_origin)  # 相机 Z 轴，沿球心指向外
        vec0 = normalize(np.cross(vec2, up))
        vec1 = normalize(np.cross(vec2, vec0))
        pos = cam_origin
        p = np.stack([vec0, vec1, vec2, pos], axis=1)

        new_poses.append(p)

    new_poses = np.stack(new_poses, axis=0)

    new_poses = np.concatenate([new_poses, np.broadcast_to(
        poses[0, :3, -1:], new_poses[:, :3, -1:].shape)], axis=-1)
    poses_reset = np.concatenate([poses_reset[:, :3, :4], np.broadcast_to(
        poses[0, :3, -1:], poses_reset[:, :3, -1:].shape)], axis=-1)

    return poses_reset, new_poses, bds


def load_llff_data(base_dir, factor=8, recenter=True, bd_factor=.75, spherify=False,
                   path_zflat=False, no_ndc=False, llff_hold=8):

    # factor=8 downsamples original imgs by 8x
    poses, bds, imgs = _load_data(base_dir, factor=factor)
    print(f'LLFF scene {base_dir!r}: {imgs.shape[0]} views, '
          f'depth bounds [{bds.min():.4f}, {bds.max():.4f}]')

    # Correct rotation matrix ordering and move variable dim to axis 0
    # LLFF 存的位姿是 [down, right, back] 约定
    poses = np.concatenate([poses[:, 1:2, :], -poses[:, 0:1, :], poses[:, 2:, :]], axis=1)
    poses = np.moveaxis(poses, -1, 0)
    images = imgs
    bds = np.moveaxis(bds, -1, 0)

    sc = 1. if bd_factor is None else np.float32(1. / (bds.min() * bd_factor))
    poses[:, :3, 3] *= sc
    bds *= sc

    if recenter:
        poses = recenter_poses(poses)

    # spherify 模式（360° 环绕拍摄的场景，例如 flower）：把相机位姿变换到以场景中心为原点的新坐标系，
    # 归一化尺度（相机到场景中心的均方根距离为 1），并生成 120 个圆形环绕的渲染轨迹
    if spherify:
        poses, render_poses, bds = spherify_poses(poses, bds)

    else:
        # recenter 后，平均相机位姿变成了单位阵
        c2w = poses_avg(poses)
        print('Average camera pose (3x4, recentered frame):')
        print(c2w[:3, :4])

        # Get spiral
        # Get average pose
        up = normalize(poses[:, :3, 1].sum(axis=0))

        # 从所有视角的 near/far 深度界（bds 里的 min/max）得到场景整体的“最近最远深度”估计
        close_depth, inf_depth = bds.min() * .9, bds.max() * 5.
        dt = .75  # 融合比例，偏向“无穷远”一侧
        # 在逆深度上加权平均
        mean_dz = 1. / ((1. - dt) / close_depth + dt / inf_depth)
        focal = mean_dz

        # Get radii for spiral path
        tt = poses[:, :3, 3]  # 每个相机的世界坐标位置
        # 对每个坐标轴分别沿视角维求 90% 分位数，得到场景的“半径”估计
        rads = np.percentile(np.abs(tt), 90, axis=0)
        c2w_path = c2w
        N_views = 120  # 轨迹上采样的相机位姿数
        N_rots = 2     # 轨迹上旋转的圈数

        # 把螺旋轨迹压扁成一个平面内的椭圆，并减少采样量
        if path_zflat:
            zloc = -close_depth * .1
            c2w_path[:3, 3] = c2w_path[:3, 3] + zloc * c2w_path[:3, 2]
            rads[2] = 0.
            N_rots = 1
            N_views //= 2

        # Generate poses for spiral path
        render_poses = render_path_spiral(
            c2w_path, up, rads, focal, zrate=.5, rots=N_rots, N=N_views)

    render_poses = np.array(render_poses).astype(np.float32)

    c2w = poses_avg(poses)
    print(f'Data: poses {poses.shape}, images {images.shape}, depth bounds {bds.shape}')

    dists = np.sum(np.square(c2w[:3, 3] - poses[:, :3, 3]), axis=-1)
    i_test = np.argmin(dists)
    print(f'View nearest to the average camera: {i_test}')

    images = images.astype(np.float32, copy=False)
    poses = poses.astype(np.float32)

    # llff 把 H、W、焦距放在位姿矩阵的最后一列里，取出后位姿只保留 [N, 3, 4]
    H, W, focal = poses[0, :3, -1]
    H, W = int(H), int(W)
    poses = poses[:, :3, :4]

    # 每隔 llff_hold 张留出一张，llff_hold <= 0 时只留上面那一张
    i_hold = np.arange(len(images))[::llff_hold] if llff_hold > 0 else np.array([i_test])
    if llff_hold > 0:
        print(f'Auto LLFF holdout: every {llff_hold} views -> {i_hold.tolist()}')
    i_train = np.array([i for i in np.arange(len(images)) if i not in i_hold])

    # 留出的视图交错分给验证集和测试集，两边互不重叠：训练中反复看验证集，测试集留到最后。
    # 训练集本来就排除了全部留出视图，所以这样分不影响训练用的数据。
    # 只留出一张时没法再分，两者只能共用它
    i_val, i_test = (i_hold[::2], i_hold[1::2]) if len(i_hold) > 1 else (i_hold, i_hold)

    # 用 NDC 时 near/far 固定为 (0, 1)，表示沿 NDC 光线从近平面到无穷远的参数范围；
    # 不用 NDC 才按场景的深度范围取
    near, far = (float(bds.min() * 0.9), float(bds.max())) if no_ndc else (0., 1.)
    print(f'Depth bounds: near {near:.4f}, far {far:.4f}'
          + (' (no NDC)' if no_ndc else ' (NDC)'))

    return SceneData(images, poses, render_poses, H, W, intrinsics(float(focal), W, H),
                     i_train, i_val, i_test, near=near, far=far)
