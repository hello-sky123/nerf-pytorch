import json
import os

import numpy as np

from scene_data import SceneData, intrinsics, pose_spherical, read_image, resize_area


def load_blender_data(base_dir, half_res=False, test_skip=1):
    splits = ['train', 'val', 'test']
    metas = {}
    for s in splits:
        with open(os.path.join(base_dir, f'transforms_{s}.json'), 'r') as fp:
            metas[s] = json.load(fp)  # 读取 JSON 文本，解析 JSON，将其转换为 Python 对象（各数据类型一一映射过来）

    # 先确定每个子集读哪些帧（按步长 skip 取帧：train 固定全部读取，val/test 用 test_skip），
    # 统计累计帧数，为三个子集生成索引区间
    split_frames = []
    for s in splits:
        skip = 1 if s == 'train' or test_skip == 0 else test_skip
        split_frames.append(metas[s]['frames'][::skip])
    counts = np.cumsum([0] + [len(f) for f in split_frames])  # 累计帧数
    # 将边界变成索引区间，为三个子集分别生成索引列表
    i_split = [np.arange(counts[i], counts[i + 1]) for i in range(len(splits))]
    # 将三个子集的帧列表拼接成一个总帧列表，方便后续统一处理（相当于一个两层循环）
    frames = [frame for f in split_frames for frame in f]

    def frame_path(frame):
        # JSON 里的 file_path 不带扩展名，blender 的图都是 PNG
        return os.path.join(base_dir, frame['file_path'] + '.png')

    # 读第一张图得到分辨率，blender 的 JSON 里没有记录图像尺寸
    first_img = read_image(frame_path(frames[0]))
    H, W = first_img.shape[:2]

    # camera_angle_x 是相机的水平视场角，三个子集用的是同一台相机，取哪个子集都一样
    camera_angle_x = float(metas['train']['camera_angle_x'])
    # float() 让焦距是 Python float 而不是 np.float64，与 H、W 一致，打印出来也不带 np.float64(...)
    focal = float(0.5 * W / np.tan(0.5 * camera_angle_x))

    if half_res:
        H //= 2
        W //= 2
        focal /= 2.

    # 按最终尺寸一次分配，逐张缩放后写入，避免同时持有多份全分辨率副本
    imgs = np.empty((len(frames), H, W, first_img.shape[-1]), dtype=np.float32)
    for i, frame in enumerate(frames):
        img = first_img if i == 0 else read_image(frame_path(frame))
        if half_res:
            img = resize_area(img, W, H)
        imgs[i] = img
    # 读位姿，float32 类型的 ndarray, [N, 4, 4]
    poses = np.array([frame['transform_matrix'] for frame in frames], dtype=np.float32)

    # 测试时渲染的相机轨迹：相机在半径为 4 的球面上，高出水平面 30°（视线俯角 30°，指向原点），
    # 绕 z 轴转一圈，均匀取 40 个方位角
    n_views, phi, radius = 40, -30.0, 4.0
    render_poses = np.stack([pose_spherical(angle, phi, radius)
                             for angle in np.linspace(-180, 180, n_views + 1)[:-1]], axis=0)

    # blender 合成场景的物体都在原点附近，相机在半径约 4 的球面上，取 [2, 6] 覆盖整个物体
    return SceneData(imgs, poses, render_poses, H, W, intrinsics(focal, W, H), *i_split,
                     near=2., far=6.)
