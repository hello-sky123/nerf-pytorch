"""位置编码、网络查询、体渲染和分层采样的测试。在仓库根目录运行：python -m unittest discover -s tests"""
import os
import sys
import unittest
from functools import partial

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from run_nerf import batchify, raw2outputs, render, run_network  # noqa: E402
from run_nerf_helpers import NeRF, get_embedder, sample_pdf  # noqa: E402


def small_nerf_kwargs(use_view_dirs=True, n_importance=8):
    """很小的网络和 render 参数，几毫秒就能渲染完"""
    torch.manual_seed(0)
    embed_fn, input_ch = get_embedder(4)
    embed_dirs_fn, input_ch_views = get_embedder(2) if use_view_dirs else (None, 0)
    make = lambda: NeRF(D=3, W=16, input_ch=input_ch, input_ch_views=input_ch_views,  # noqa: E731
                        skips=[1], use_view_dirs=use_view_dirs)
    return {
        'network_query_fn': partial(run_network, embed_fn=embed_fn, embed_dirs_fn=embed_dirs_fn,
                                    net_chunk=100),
        'network_fn': make(),
        'network_fine': make() if n_importance > 0 else None,
        'n_samples': 8, 'n_importance': n_importance, 'perturb': 0., 'raw_noise_std': 0.,
        'use_view_dirs': use_view_dirs, 'white_bkgd': False, 'ndc': False,
        'near': 2., 'far': 6.,
    }


class TestEmbedder(unittest.TestCase):

    def test_dims_and_channel_order(self):
        embed, out_dim = get_embedder(10)
        self.assertEqual(out_dim, 63)
        self.assertEqual(get_embedder(4)[1], 27)
        x = torch.randn(5, 3)
        out = embed(x)
        self.assertEqual(tuple(out.shape), (5, 63))
        # 已训练的权重依赖这个顺序：[x, sin(x), cos(x), sin(2x), cos(2x), ...]
        self.assertTrue(torch.equal(out[:, 0:3], x))
        for k in range(10):
            self.assertTrue(torch.equal(out[:, 3 + 6 * k: 6 + 6 * k], torch.sin(x * 2. ** k)))
            self.assertTrue(torch.equal(out[:, 6 + 6 * k: 9 + 6 * k], torch.cos(x * 2. ** k)))

    def test_identity(self):
        embed, out_dim = get_embedder(10, embed_type=-1)
        x = torch.randn(4, 3)
        self.assertEqual(out_dim, 3)
        self.assertTrue(torch.equal(embed(x), x))


class TestRunNetwork(unittest.TestCase):

    def test_per_ray_direction_encoding_matches_per_sample(self):
        # run_network 每条光线只编码一次方向再广播；结果必须与逐采样点编码逐位相同
        kw = small_nerf_kwargs()
        q, net = kw['network_query_fn'], kw['network_fn']
        embed_fn, embed_dirs_fn = q.keywords['embed_fn'], q.keywords['embed_dirs_fn']
        pts = torch.randn(7, 5, 3)
        dirs = torch.nn.functional.normalize(torch.randn(7, 3), dim=-1)
        per_sample = torch.cat([embed_fn(pts.reshape(-1, 3)),
                                embed_dirs_fn(dirs[:, None].expand(pts.shape).reshape(-1, 3))], -1)
        expected = batchify(net, 100)(per_sample).reshape(7, 5, -1)
        self.assertTrue(torch.equal(q(pts, dirs, net), expected))

    def test_without_view_dirs(self):
        kw = small_nerf_kwargs(use_view_dirs=False)
        out = kw['network_query_fn'](torch.randn(7, 5, 3), None, kw['network_fn'])
        self.assertEqual(tuple(out.shape), (7, 5, 4))

    def test_batchify_matches_one_pass(self):
        net = small_nerf_kwargs()['network_fn']
        x = torch.randn(250, net.input_ch + net.input_ch_views)
        torch.testing.assert_close(batchify(net, 64)(x), net(x))


class TestRaw2Outputs(unittest.TestCase):

    def setUp(self):
        self.z_vals = torch.linspace(2., 6., 9).expand(3, 9)
        self.rays_d = torch.tensor([[0., 0., -1.], [0., 0., -2.], [1., 1., -1.]])

    def test_opaque_sample_takes_all_weight(self):
        raw = torch.full((3, 9, 4), -1e3)  # σ 经 relu 后为 0，全透明
        raw[:, 4, 3] = 1e3                 # 第 4 个采样点完全不透明
        raw[:, 4, :3] = torch.tensor([0., 2., -2.])
        rgb, disp, acc, weights = raw2outputs(raw, self.z_vals, self.rays_d)
        expected_w = torch.zeros(3, 9)
        expected_w[:, 4] = 1.
        torch.testing.assert_close(weights, expected_w)
        torch.testing.assert_close(acc, torch.ones(3))
        torch.testing.assert_close(rgb, torch.sigmoid(torch.tensor([0., 2., -2.])).expand(3, 3))
        torch.testing.assert_close(disp, torch.full((3,), 1. / self.z_vals[0, 4].item()))

    def test_empty_ray(self):
        raw = torch.full((3, 9, 4), -1e3)
        rgb, disp, acc, weights = raw2outputs(raw, self.z_vals, self.rays_d)
        self.assertTrue(torch.equal(weights, torch.zeros(3, 9)))
        self.assertTrue(torch.equal(acc, torch.zeros(3)))
        self.assertTrue(torch.equal(rgb, torch.zeros(3, 3)))
        # depth / acc 是 0/0，视差按无穷远处理为 0，不能是 nan
        self.assertTrue(torch.equal(disp, torch.zeros(3)))
        rgb_white, _, _, _ = raw2outputs(raw, self.z_vals, self.rays_d, white_bkgd=True)
        self.assertTrue(torch.equal(rgb_white, torch.ones(3, 3)))

    def test_weights_are_a_partial_distribution(self):
        g = torch.Generator().manual_seed(0)
        raw = torch.randn(3, 9, 4, generator=g) * 3.
        rgb, disp, acc, weights = raw2outputs(raw, self.z_vals, self.rays_d)
        self.assertTrue((weights >= 0).all())
        torch.testing.assert_close(acc, weights.sum(-1))
        self.assertTrue((acc <= 1. + 1e-6).all())
        self.assertTrue(((rgb >= 0) & (rgb <= 1)).all())


class TestSamplePdf(unittest.TestCase):

    def setUp(self):
        self.bins = torch.linspace(2., 6., 11).expand(4, 11)  # 4 条光线、10 个区间

    def test_uniform_weights_give_even_samples(self):
        s = sample_pdf(self.bins, torch.ones(4, 10), 9, det=True)
        torch.testing.assert_close(s, torch.linspace(2., 6., 9).expand(4, 9))

    def test_deterministic_endpoints(self):
        w = torch.rand(4, 10, generator=torch.Generator().manual_seed(0))
        s = sample_pdf(self.bins, w, 16, det=True)
        torch.testing.assert_close(s[:, 0], self.bins[:, 0])
        torch.testing.assert_close(s[:, -1], self.bins[:, -1])
        self.assertTrue((s[:, 1:] >= s[:, :-1]).all())  # 同一组升序的 u，结果也升序

    def test_samples_concentrate_on_heavy_interval(self):
        w = torch.zeros(4, 10)
        w[:, 6] = 1.  # 区间 [bins[6], bins[7]] = [4.4, 4.8]
        s = sample_pdf(self.bins, w, 64, det=False)
        inside = ((s >= 4.4) & (s <= 4.8)).float().mean()
        self.assertGreater(inside.item(), 0.95)

    def test_zero_weights_fall_back_to_uniform(self):
        s = sample_pdf(self.bins, torch.zeros(4, 10), 9, det=True)
        self.assertTrue(torch.isfinite(s).all())
        torch.testing.assert_close(s, torch.linspace(2., 6., 9).expand(4, 9))

    def test_random_samples_stay_in_range(self):
        torch.manual_seed(0)
        w = torch.rand(4, 10)
        s = sample_pdf(self.bins, w, 200, det=False)
        self.assertEqual(tuple(s.shape), (4, 200))
        self.assertTrue(((s >= 2.) & (s <= 6.)).all())


class TestRender(unittest.TestCase):
    K = np.array([[5., 0., 2.], [0., 5., 1.5], [0., 0., 1.]], dtype=np.float32)

    def test_ray_batch(self):
        kw = small_nerf_kwargs()
        rays = torch.stack([torch.zeros(10, 3),
                            torch.nn.functional.normalize(torch.randn(10, 3), dim=-1)])
        rgb, disp, acc, extras = render(3, 4, self.K, chunk=4, rays=rays, **kw)
        self.assertEqual(tuple(rgb.shape), (10, 3))
        self.assertEqual(tuple(disp.shape), (10,))
        self.assertEqual(tuple(acc.shape), (10,))
        self.assertEqual(sorted(extras), ['acc0', 'disp0', 'rgb0'])

    def test_full_image(self):
        kw = small_nerf_kwargs(n_importance=0)
        c2w = torch.eye(4)[:3]
        c2w[2, 3] = 4.
        rgb, disp, acc, extras = render(3, 4, self.K, chunk=5, c2w=c2w, **kw)
        self.assertEqual(tuple(rgb.shape), (3, 4, 3))
        self.assertEqual(tuple(disp.shape), (3, 4))
        self.assertEqual(extras, {})

    def test_chunk_does_not_change_result(self):
        kw = small_nerf_kwargs()
        rays = torch.stack([torch.zeros(10, 3),
                            torch.nn.functional.normalize(torch.randn(10, 3), dim=-1)])
        a = render(3, 4, self.K, chunk=3, rays=rays, **kw)
        b = render(3, 4, self.K, chunk=10, rays=rays, **kw)
        for x, y in zip(a[:3], b[:3]):
            torch.testing.assert_close(x, y)

    def test_needs_rays_or_c2w(self):
        with self.assertRaises(ValueError):
            render(3, 4, self.K, **small_nerf_kwargs())


if __name__ == '__main__':
    unittest.main()
