"""相机光线、NDC 和位姿的几何测试。在仓库根目录运行：python -m unittest discover -s tests"""
import os
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from load_blender import pose_spherical  # noqa: E402
from run_nerf_helpers import get_rays, get_rays_at, get_rays_np, ndc_rays  # noqa: E402
from scene_data import intrinsics  # noqa: E402


def random_c2w(seed):
    """随机的刚体变换 [4, 4]：QR 分解得到正交阵，翻转使行列式为 +1"""
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    q *= np.sign(np.linalg.det(q))
    c2w = np.eye(4, dtype=np.float32)
    c2w[:3, :3] = q
    c2w[:3, 3] = rng.normal(size=3)
    return c2w


class TestRays(unittest.TestCase):
    H, W = 6, 8
    # 非方形像素、主点偏离中心，能暴露 fx/fy、cx/cy 用混的错误
    K = np.array([[7., 0., 3.5], [0., 9., 2.25], [0., 0., 1.]], dtype=np.float32)

    def setUp(self):
        self.c2w = random_c2w(0)

    def test_torch_matches_numpy(self):
        rays_o, rays_d = get_rays(self.H, self.W, self.K, torch.from_numpy(self.c2w))
        rays_o_np, rays_d_np = get_rays_np(self.H, self.W, self.K, self.c2w)
        self.assertEqual(tuple(rays_d.shape), (self.H, self.W, 3))
        np.testing.assert_allclose(rays_o.numpy(), rays_o_np, atol=1e-6)
        np.testing.assert_allclose(rays_d.numpy(), rays_d_np, atol=1e-6)

    def test_rays_at_matches_full_image(self):
        c2w = torch.from_numpy(self.c2w)
        rays_o, rays_d = get_rays(self.H, self.W, self.K, c2w)
        rows = torch.tensor([0, 5, 2, 3])
        cols = torch.tensor([0, 7, 4, 1])
        rays_o_at, rays_d_at = get_rays_at(self.K, c2w, rows, cols)
        # get_rays_at 的文档承诺与整图结果逐位相同
        self.assertTrue(torch.equal(rays_o_at, rays_o[rows, cols]))
        self.assertTrue(torch.equal(rays_d_at, rays_d[rows, cols]))

    def test_principal_point_ray_is_optical_axis(self):
        # 用单位位姿，穿过主点的光线就是相机的 -z 轴
        rows, cols = torch.tensor([0]), torch.tensor([0])
        K = self.K.copy()
        K[0, 2], K[1, 2] = 0., 0.
        _, rays_d = get_rays_at(K, torch.eye(4), rows, cols)
        self.assertTrue(torch.equal(rays_d[0], torch.tensor([0., 0., -1.])))

    def test_pixel_projects_back_to_itself(self):
        # 光线上任一点按 OpenGL 约定（沿 -z 观察、y 朝上）投影，应回到出发的像素
        c2w = torch.from_numpy(self.c2w)
        rows, cols = torch.tensor([1, 4]), torch.tensor([6, 2])
        rays_o, rays_d = get_rays_at(self.K, c2w, rows, cols)
        pts = rays_o + 2.5 * rays_d
        p_cam = (pts - c2w[:3, 3]) @ c2w[:3, :3]  # 世界 -> 相机：R^T (p - t)
        u = self.K[0, 0] * p_cam[:, 0] / -p_cam[:, 2] + self.K[0, 2]
        v = -self.K[1, 1] * p_cam[:, 1] / -p_cam[:, 2] + self.K[1, 2]
        torch.testing.assert_close(u, cols.float(), atol=1e-5, rtol=0)
        torch.testing.assert_close(v, rows.float(), atol=1e-5, rtol=0)


class TestNDC(unittest.TestCase):
    H, W, focal, near = 30., 40., 35., 1.

    def setUp(self):
        g = torch.Generator().manual_seed(0)
        # 前向场景的光线：从原点附近出发，大致沿 -z
        self.rays_o = torch.randn(16, 3, generator=g, dtype=torch.float64) * .1
        self.rays_d = torch.randn(16, 3, generator=g, dtype=torch.float64) * .2
        self.rays_d[:, 2] = -1.

    def test_near_plane_maps_to_minus_one(self):
        o, _ = ndc_rays(self.H, self.W, self.focal, self.near, self.rays_o, self.rays_d)
        torch.testing.assert_close(o[:, 2], torch.full_like(o[:, 2], -1.))

    def test_infinity_maps_to_plus_one(self):
        o, d = ndc_rays(self.H, self.W, self.focal, self.near, self.rays_o, self.rays_d)
        torch.testing.assert_close(o[:, 2] + d[:, 2], torch.ones_like(o[:, 2]))

    def test_points_follow_the_projection(self):
        # 论文附录 C：射线上的点 p 在 NDC 里落在 o' + t' d'，t' = 1 - o_z / p_z（o 已移到近平面）
        o, d = ndc_rays(self.H, self.W, self.focal, self.near, self.rays_o, self.rays_d)
        t_near = -(self.near + self.rays_o[:, 2]) / self.rays_d[:, 2]
        o_shift = self.rays_o + t_near[:, None] * self.rays_d
        p = o_shift + 3. * self.rays_d
        expected = torch.stack([-2. * self.focal / self.W * p[:, 0] / p[:, 2],
                                -2. * self.focal / self.H * p[:, 1] / p[:, 2],
                                1. + 2. * self.near / p[:, 2]], -1)
        t_ndc = 1. - o_shift[:, 2] / p[:, 2]
        torch.testing.assert_close(o + t_ndc[:, None] * d, expected)


class TestPoses(unittest.TestCase):

    def test_pose_spherical(self):
        for theta in (-180., -45., 0., 90.):
            c2w = pose_spherical(theta, -30., 4.)
            R, t = c2w[:3, :3].astype(np.float64), c2w[:3, 3].astype(np.float64)
            np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-6)
            self.assertAlmostEqual(np.linalg.det(R), 1., places=5)
            self.assertAlmostEqual(np.linalg.norm(t), 4., places=5)
            # 相机看向原点：视线 -z 轴与“相机指向原点”的方向一致
            np.testing.assert_allclose(-R[:, 2], -t / np.linalg.norm(t), atol=1e-6)
            # phi = -30 时相机在水平面上方 30°（blender 世界系 Z 朝上）
            self.assertAlmostEqual(t[2], 4. * np.sin(np.radians(30.)), places=5)

    def test_intrinsics(self):
        K = intrinsics(100., 64, 48)
        self.assertEqual(K.dtype, np.float32)
        np.testing.assert_array_equal(K, [[100., 0., 32.], [0., 100., 24.], [0., 0., 1.]])


if __name__ == '__main__':
    unittest.main()
