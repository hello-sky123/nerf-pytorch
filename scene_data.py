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
