import json
import os

import numpy as np

from scene_data import SceneData, intrinsics, read_image


def _area_weights(src, dst):
    """缩小一个轴时的面积权重矩阵，[dst, src]，float32。
    输出像素 i 覆盖输入坐标 [i * src / dst, (i + 1) * src / dst)，输入像素 j 覆盖 [j, j + 1)。
    w[i, j] 是两者的重叠长度占输出像素宽度 src / dst 的比例，每行之和为 1"""
    edges = np.arange(dst + 1) * (src / dst)  # 输出像素的边界在输入坐标系里的位置
    idx = np.arange(src)  # 输入像素的左边界，右边界是 idx + 1
    # 重叠长度 = 两个右边界的较小者 - 两个左边界的较大者。edges[1:, None] 是 [dst, 1] 的列，
    # 与 [src] 广播成 [dst, src]。原地相减、裁剪，不另建中间数组
    w = np.minimum(edges[1:, None], idx + 1)
    w -= np.maximum(edges[:-1, None], idx)
    # 不相交时上式 < 0，恰好相邻时等于 0，都裁成 0
    np.clip(w, 0., None, out=w)
    # 每行（每个输出像素）沿输入像素求和，结果就是 src / dst。除以它让每行权重和为 1，
    # 缩小后亮度不变。商直接写进 float32，不先生成 float64 的商再转换
    out = np.empty(w.shape, dtype=np.float32)
    np.divide(w, w.sum(axis=1, keepdims=True), out=out, casting='same_kind')
    return out


def resize_area(img, W, H):
    """把 [H_in, W_in, C] 的图像按面积平均缩小到 (H, W)，等价于
    cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)（逐元素差 float32 的最后一位），
    这样就不必为这一处缩放引入 OpenCV。只用于缩小，放大的权重不对"""
    h, w = img.shape[:2]
    if h % H == 0 and w % W == 0:
        # 整数倍缩小（数据集都是这种情况，例如 half_res 的 800 -> 400）：
        # 每个输出像素就是一个 fy * fx 的块的平均值，按块内偏移切片累加即可
        fy, fx = h // H, w // W
        acc = np.zeros((H, W, img.shape[-1]), dtype=np.float32)
        for dy in range(fy):
            for dx in range(fx):
                acc += img[dy::fy, dx::fx]
        acc /= fy * fx
        return acc
    # 非整数倍：输出像素的边界落在输入像素内部，要按重叠面积加权。
    # 权重沿两个轴可分离，先竖后横各做一次矩阵乘
    rows = np.tensordot(_area_weights(h, H), img, axes=(1, 0))  # [H, W_in, C]
    return np.tensordot(_area_weights(w, W), rows, axes=(1, 1)).transpose(1, 0, 2)


def trans_t(t):
    return np.array([
        [1., 0., 0., 0.],
        [0., 1., 0., 0.],
        [0., 0., 1., t],
        [0., 0., 0., 1.]], dtype=np.float32)


def rot_phi(phi):
    return np.array([
        [1., 0., 0., 0.],
        [0., np.cos(phi), -np.sin(phi), 0.],
        [0., np.sin(phi), np.cos(phi), 0.],
        [0., 0., 0., 1.]], dtype=np.float32)


# 矩阵是标准绕 y 轴旋转 R_y(-th)。换到 blender 世界系后，th 增大时相机从 +Y 转向 +X，
# 从 +Z 往下看是顺时针，和地图方位角的方向相同
def rot_theta(th):
    return np.array([
        [np.cos(th), 0., -np.sin(th), 0.],
        [0., 1., 0., 0.],
        [np.sin(th), 0., np.cos(th), 0.],
        [0., 0., 0., 1.]], dtype=np.float32)


# 世界系是 blender 约定：Z 朝上的右手系。相机系是 OpenGL 约定：x 朝右、y 朝上，沿 -z 观察。
# 前三步在 Y 朝上的中间系 W' 中进行：trans_t 后相机坐标轴与 W' 平行，中心在 W' 的 (0, 0, radius)。
# 最后左乘常数矩阵，把坐标从 W' 换写到 blender 世界系（x' -> -X，y' -> Z，z' -> Y）。
# phi 取负值时相机在水平面上方
def pose_spherical(theta, phi, radius):
    c2w = trans_t(radius)
    c2w = rot_phi(phi / 180. * np.pi) @ c2w
    c2w = rot_theta(theta / 180. * np.pi) @ c2w
    c2w = np.array([[-1., 0., 0., 0.],
                    [0., 0., 1., 0.],
                    [0., 1., 0., 0.],
                    [0., 0., 0., 1.]], dtype=np.float32) @ c2w
    return c2w


def load_blender_data(base_dir, half_res=False, test_skip=1):
    splits = ['train', 'val', 'test']
    metas = {}
    for s in splits:
        with open(os.path.join(base_dir, f'transforms_{s}.json'), 'r') as fp:
            metas[s] = json.load(fp)  # 读取 JSON 文本，解析 JSON，将其转换为 Python 对象（各数据类型一一映射过来

    # 先确定每个子集读哪些帧（隔 skip 帧读取），算出总帧数，以便一次性分配最终大小的图像数组
    split_frames = []
    for s in splits:
        skip = 1 if s == 'train' or test_skip == 0 else test_skip
        split_frames.append(metas[s]['frames'][::skip])
    counts = np.cumsum([0] + [len(f) for f in split_frames])  # 累计帧数
    # 将边界变成索引区间，为三个子集分别生成索引列表
    i_split = [np.arange(counts[i], counts[i + 1]) for i in range(len(splits))]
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
