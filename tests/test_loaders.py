"""数据加载工具的测试，不需要下载数据集。在仓库根目录运行：python -m unittest discover -s tests"""
import os
import sys
import tempfile
import unittest

import imageio.v2 as imageio
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from load_blender import _area_weights, resize_area  # noqa: E402
from load_llff import _load_data  # noqa: E402
from scene_data import read_image  # noqa: E402


class TestResizeArea(unittest.TestCase):

    def setUp(self):
        self.img = np.random.default_rng(0).random((12, 18, 4), dtype=np.float32)

    def test_integer_factor_is_block_mean(self):
        out = resize_area(self.img, 6, 4)  # 18x12 -> 6x4，每个输出像素是 3x3 块的均值
        expected = self.img.reshape(4, 3, 6, 3, 4).mean(axis=(1, 3))
        self.assertEqual(out.shape, (4, 6, 4))
        np.testing.assert_allclose(out, expected, rtol=1e-6)

    def test_weights_rows_sum_to_one(self):
        w = _area_weights(18, 7)
        self.assertEqual(w.shape, (7, 18))
        self.assertEqual(w.dtype, np.float32)
        np.testing.assert_allclose(w.sum(axis=1), np.ones(7), rtol=1e-6)
        self.assertTrue((w >= 0).all())

    def test_non_integer_factor_keeps_constant_and_mean(self):
        flat = np.full((12, 18, 3), 0.25, dtype=np.float32)
        np.testing.assert_allclose(resize_area(flat, 7, 5), 0.25, rtol=1e-6)
        # 每个输入像素的面积都被完整分给输出像素，所以整体均值不变
        out = resize_area(self.img, 7, 5)
        self.assertEqual(out.shape, (5, 7, 4))
        np.testing.assert_allclose(out.mean(axis=(0, 1)), self.img.mean(axis=(0, 1)), rtol=1e-5)


class TestReadImage(unittest.TestCase):

    def test_range_and_channels(self):
        rgba = np.zeros((2, 3, 4), dtype=np.uint8)
        rgba[0, 0] = [255, 0, 51, 255]
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'a.png')
            imageio.imwrite(path, rgba)
            img = read_image(path)
        self.assertEqual(img.dtype, np.float32)
        self.assertEqual(img.shape, (2, 3, 4))
        np.testing.assert_allclose(img[0, 0], [1., 0., .2, 1.], rtol=1e-6)


class TestLLFFErrors(unittest.TestCase):

    def make_scene(self, d, n_images, n_poses):
        os.makedirs(os.path.join(d, 'images'))
        os.makedirs(os.path.join(d, 'images_8'))
        for i in range(n_images):
            for sub in ('images', 'images_8'):
                imageio.imwrite(os.path.join(d, sub, f'{i:03d}.png'), np.zeros((4, 6, 3), np.uint8))
        np.save(os.path.join(d, 'poses_bounds.npy'), np.zeros((n_poses, 17)))

    def test_image_pose_count_mismatch(self):
        with tempfile.TemporaryDirectory() as d:
            self.make_scene(d, n_images=2, n_poses=3)
            with self.assertRaisesRegex(RuntimeError, '2 images but poses_bounds.npy has 3 poses'):
                _load_data(d, factor=8)

    def test_matching_counts_load(self):
        with tempfile.TemporaryDirectory() as d:
            self.make_scene(d, n_images=3, n_poses=3)
            poses, bds, imgs = _load_data(d, factor=8)
        self.assertEqual(imgs.shape, (4, 6, 3, 3))
        self.assertEqual(poses.shape, (3, 5, 3))


if __name__ == '__main__':
    unittest.main()
