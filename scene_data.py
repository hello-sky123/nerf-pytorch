from typing import NamedTuple

import imageio.v2 as imageio
import numpy as np


class SceneData(NamedTuple):
    """各数据集加载器的统一返回值。
    images: [N, H, W, C]，取值 0~1，C 为 3（RGB）或 4（RGBA）
    poses、render_poses: [N, 3, 4] 或 [N, 4, 4] 的 c2w 位姿
    K: [3, 3] 的 float32 内参；near、far: 沿光线采样的深度范围"""
    images: np.ndarray
    poses: np.ndarray
    render_poses: np.ndarray
    H: int
    W: int
    K: np.ndarray
    i_train: np.ndarray
    i_val: np.ndarray
    i_test: np.ndarray
    near: float
    far: float


def read_image(path):
    """读一张图，归一化到 0~1 的 float32，保留原有通道数（RGB 或 RGBA）"""
    # 直接按 float32 做除法，只分配结果这一份；先 astype 再除会多一份同样大小的中间数组
    return np.divide(imageio.imread(path), 255., dtype=np.float32)


def intrinsics(focal, W, H):
    """针孔相机的内参矩阵，假设方形像素、主点在画面中心"""
    return np.array([
        [focal, 0., 0.5 * W],
        [0., focal, 0.5 * H],
        [0., 0., 1.]], dtype=np.float32)


def _area_weights(src, dst):
    """缩小一个轴时的面积权重矩阵，[dst, src]，float32。
    输出像素 i 覆盖输入坐标 [i * src / dst, (i + 1) * src / dst)，输入像素 j 覆盖 [j, j + 1)。
    w[i, j] 是两者的重叠长度占输出像素宽度 src / dst 的比例，每行之和为 1"""
    edges = np.arange(dst + 1) * (src / dst)  # 输出像素的边界在输入坐标系里的位置
    idx = np.arange(src)  # 输入像素的左边界，右边界是 idx + 1
    # 重叠长度 = 两个右边界的较小者 - 两个左边界的较大者。edges[1:, None] 是 [dst, 1] 的列，
    # 与 [src] 广播成 [dst, src]。减法和裁剪都原地写回 w，不另外分配结果数组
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
    这样就不必为这一处缩放引入 OpenCV。只用于缩小，放大只会退化成最近邻复制"""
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
