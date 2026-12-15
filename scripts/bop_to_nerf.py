"""把 BOP 格式的 LINEMOD 训练数据转成 load_LINEMOD.py 需要的 NeRF 格式。

BOP 的约定（见 bop_toolkit/docs/bop_datasets_format.md）：
  - scene_gt.json 给出 cam_R_m2c（3x3，行优先）和 cam_t_m2c（3x1），是“物体 -> 相机”，
    即 p_cam = R @ p_model + t
  - 相机系是 OpenCV 约定：x 右、y 下、沿 +Z 观察
  - 长度单位是毫米
  - scene_camera.json 给出每帧的 cam_K（行优先）

NeRF 这边要的：
  - transforms_{train,val,test}.json，每帧有 file_path（绝对路径）、transform_matrix（4x4 c2w）、
    intrinsic_matrix（3x3）
  - 顶层有 near、far
  - 相机系是 OpenGL 约定：x 右、y 上、沿 -z 观察

所以每帧做两件事：
  1. 位姿求逆得到“相机 -> 物体”（把物体系当作世界系），这样物体就固定在原点附近
  2. 相机系从 OpenCV 翻到 OpenGL：绕 x 轴转 180°，即 y 和 z 取反
平移乘 --scale 做单位换算，默认 1e-2 把相机距离放到 4.0，和 load_LINEMOD.py 里
pose_spherical 硬编码的轨道半径对齐（详见 --scale 的说明）。

用法，以 lm 的 ape（obj_id 1）为例：

    python scripts/bop_to_nerf.py --bop_dir <lm>/train --obj_id 1 \
        --out_dir data/LINEMOD/ape --max_view_level 3 --rgba

训练时 --rgba 要配合 --white_bkgd，且必须加 --no_batching 才能让 --pre_crop_iters
生效。物体只占约 3% 像素，不裁剪到画面中心的话，随机采的 1024 条光线里只有约 31 条
命中物体，网络会收敛到“处处空密度”的平凡解，渲染出纯色图。
"""
import argparse
import json
import os

import imageio.v2 as imageio
import numpy as np

# 相机系 OpenCV -> OpenGL：y、z 取反（绕 x 轴 180°）
CV_TO_GL = np.diag([1., -1., -1.])


def c2w_from_bop(R_m2c, t_m2c, scale):
    """BOP 的 w2c（物体当世界）转成 NeRF 的 c2w，并换算单位、翻转相机系"""
    R = np.asarray(R_m2c, dtype=np.float64).reshape(3, 3)
    t = np.asarray(t_m2c, dtype=np.float64).reshape(3) * scale
    # w2c 求逆：R_c2w = R^T，C = -R^T @ t（相机中心在世界系里的位置）
    R_c2w = R.T
    C = -R_c2w @ t
    c2w = np.eye(4)
    c2w[:3, :3] = R_c2w @ CV_TO_GL   # 右乘：改的是相机系的轴向，不动世界系
    c2w[:3, 3] = C
    return c2w


def write_rgba(scene, key, ann_idx, rgb_path, out_dir):
    """把 mask_visib 当 alpha 拼到 RGB 上，写出 RGBA 图，返回新路径。

    BOP 的掩膜文件名是 {帧号}_{该帧标注序号}.png，所以要用物体在 scene_gt 里的下标。
    """
    mask_path = os.path.join(scene, 'mask_visib', f'{int(key):06d}_{ann_idx:06d}.png')
    if not os.path.exists(mask_path):
        raise FileNotFoundError(mask_path)
    rgb = imageio.imread(rgb_path)
    mask = imageio.imread(mask_path)
    if mask.ndim == 3:
        mask = mask[..., 0]
    if mask.shape != rgb.shape[:2]:
        raise ValueError(f'掩膜和图像尺寸不一致: {mask.shape} vs {rgb.shape[:2]}')
    rgba = np.dstack([rgb[..., :3], (mask > 0).astype(np.uint8) * 255])
    out = os.path.join(out_dir, os.path.basename(rgb_path))
    imageio.imwrite(out, rgba)
    return os.path.abspath(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bop_dir', required=True, help='BOP 的 lm/train 目录')
    ap.add_argument('--obj_id', type=int, default=1, help='物体 ID，lm 的 1 是 ape')
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--scale', type=float, default=1e-2,
                    help='长度换算系数，乘在 BOP 的毫米平移上。默认 1e-2 把相机距离放到 '
                         '4.0，和 load_LINEMOD.py 里 pose_spherical 硬编码的轨道半径一致，'
                         '渲染视频的相机才会落在训练视球上。换成 1e-3（真实的毫米->米）'
                         '相机距离只有 0.4，near/far 约 0.25/0.55，与那个半径差一个数量级')
    ap.add_argument('--val_every', type=int, default=10, help='每隔几帧取一张做 val')
    ap.add_argument('--test_every', type=int, default=10, help='每隔几帧取一张做 test')
    ap.add_argument('--max_view_level', type=int, default=None,
                    help='只保留 view_level <= 这个值的帧。BOP 的视点来自递归细分的'
                         '二十面体，level 越小视点越稀疏，用它抽帧能保持视球上的均匀分布')
    ap.add_argument('--rgba', action='store_true',
                    help='把 mask_visib 作为 alpha 通道写出 RGBA 图到 <out_dir>/rgba/。'
                         '否则 file_path 直接指向 BOP 的原始 RGB，背景是整幅真实桌面场景。'
                         'LINEMOD 的物体只占约 3% 像素，没有 alpha 时 NeRF 无法把物体'
                         '和背景分开；有了 alpha 才能配合 --white_bkgd 做合成')
    ap.add_argument('--margin_mm', type=float, default=150.,
                    help='near/far 在相机距离两侧各留的余量，单位毫米，换算时同样乘 --scale。'
                         '要不小于物体半径才能把物体包进来；默认 150 覆盖 LINEMOD 最大的物体'
                         '（直径约 283 mm）')
    args = ap.parse_args()

    scene = os.path.join(args.bop_dir, f'{args.obj_id:06d}')
    with open(os.path.join(scene, 'scene_gt.json')) as fp:
        gt = json.load(fp)
    with open(os.path.join(scene, 'scene_camera.json')) as fp:
        cam = json.load(fp)

    os.makedirs(args.out_dir, exist_ok=True)
    rgba_dir = os.path.join(args.out_dir, 'rgba')
    if args.rgba:
        os.makedirs(rgba_dir, exist_ok=True)

    frames = []
    dists = []
    for key in sorted(gt, key=int):
        anns = [a for a in gt[key] if a['obj_id'] == args.obj_id]
        if not anns:
            continue
        if (args.max_view_level is not None
                and cam[key].get('view_level', 0) > args.max_view_level):
            continue
        ann = anns[0]
        img = os.path.abspath(os.path.join(scene, 'rgb', f'{int(key):06d}.png'))
        if not os.path.exists(img):
            raise FileNotFoundError(img)
        c2w = c2w_from_bop(ann['cam_R_m2c'], ann['cam_t_m2c'], args.scale)
        if args.rgba:
            img = write_rgba(scene, key, gt[key].index(ann), img, rgba_dir)
        frames.append({
            'file_path': img,
            'transform_matrix': c2w.tolist(),
            'intrinsic_matrix': np.asarray(
                cam[key]['cam_K'], dtype=np.float64).reshape(3, 3).tolist(),
        })
        dists.append(np.linalg.norm(c2w[:3, 3]))

    if not frames:
        raise SystemExit(f'物体 {args.obj_id} 在 {scene} 里没有标注')

    # 相机都在以物体为心的球面上，near/far 取球半径两侧各留 margin_mm 的余量。
    # 余量和平移一样乘 scale：原来写死 0.15，按 1e-3 的米制算是 150 mm，换成默认的 1e-2
    # 后只剩 15 mm，比 ape 的半径（约 51 mm）还小，near/far 会切进物体
    dists = np.asarray(dists)
    margin = args.margin_mm * args.scale
    near = float(max(dists.min() - margin, 1e-3))
    far = float(dists.max() + margin)

    # 均匀抽帧划分，保证三个子集都覆盖整个视球
    idx = np.arange(len(frames))
    i_test = set(idx[::args.test_every].tolist())
    i_val = set(idx[args.val_every // 2::args.val_every].tolist()) - i_test
    splits = {'train': [], 'val': [], 'test': []}
    for i, f in enumerate(frames):
        name = 'test' if i in i_test else ('val' if i in i_val else 'train')
        splits[name].append(f)

    for name, fr in splits.items():
        out = {'frames': fr, 'near': near, 'far': far}
        with open(os.path.join(args.out_dir, f'transforms_{name}.json'), 'w') as fp:
            json.dump(out, fp)
        print(f'  {name}: {len(fr)} 帧')
    print(f'  相机距离 {dists.min():.3f} ~ {dists.max():.3f}（已乘 --scale），'
          f'near/far = {near:.3f} / {far:.3f}')
    print(f'  K[0,0] = {frames[0]["intrinsic_matrix"][0][0]:.4f}, '
          f'主点 = ({frames[0]["intrinsic_matrix"][0][2]:.2f}, '
          f'{frames[0]["intrinsic_matrix"][1][2]:.2f})')


if __name__ == '__main__':
    main()
