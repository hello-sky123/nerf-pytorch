import os
import numpy as np
from scene_data import SceneData, intrinsics, read_image


def load_dv_data(scene='cube', base_dir='/data/deepvoxels', test_skip=8):

    def parse_focal(filepath, trgt_sidelength):
        """读 intrinsics.txt，返回缩放到 trgt_sidelength 分辨率后的焦距。
        第 1 行是 f cx cy ...，第 5 行是原始的 height width。文件里还有主点、网格中心、
        近平面、尺度等，这里都用不到：主点按画面中心算，近远平面由相机分布决定"""
        with open(filepath, 'r') as file:
            lines = file.read().splitlines()
        f = float(lines[0].split()[0])
        height = float(lines[4].split()[0])
        return trgt_sidelength / height * f

    def load_pose(filename):
        assert os.path.isfile(filename)
        nums = open(filename).read().split()
        return np.array([float(x) for x in nums]).reshape([4, 4]).astype(np.float32)

    H = 512
    W = 512
    deepvoxels_base = f'{base_dir}/train/{scene}/'

    focal = parse_focal(os.path.join(deepvoxels_base, 'intrinsics.txt'), H)

    def dir2poses(posedir):
        poses = np.stack([load_pose(os.path.join(posedir, f))
                         for f in sorted(os.listdir(posedir)) if f.endswith('txt')], 0)
        transf = np.array([
            [1, 0, 0, 0],
            [0, -1, 0, 0],
            [0, 0, -1, 0],
            [0, 0, 0, 1.],
        ])
        poses = poses @ transf
        poses = poses[:, :3, :4].astype(np.float32)
        return poses

    posedir = os.path.join(deepvoxels_base, 'pose')
    poses = dir2poses(posedir)
    testposes = dir2poses(f'{base_dir}/test/{scene}/pose')
    testposes = testposes[::test_skip]
    valposes = dir2poses(f'{base_dir}/validation/{scene}/pose')
    valposes = valposes[::test_skip]

    def rgb_files(dir_path, skip=1):
        files = [f for f in sorted(os.listdir(dir_path)) if f.endswith('png')]
        return [os.path.join(dir_path, f) for f in files[::skip]]

    # train / validation / test 的顺序与下面 poses 的拼接顺序一致
    split_files = [rgb_files(os.path.join(deepvoxels_base, 'rgb')),
                   rgb_files(f'{base_dir}/validation/{scene}/rgb', test_skip),
                   rgb_files(f'{base_dir}/test/{scene}/rgb', test_skip)]
    counts = np.cumsum([0] + [len(f) for f in split_files])
    i_split = [np.arange(counts[i], counts[i + 1]) for i in range(3)]
    img_files = [f for files in split_files for f in files]

    # 按最终尺寸一次分配，逐张写入，避免同时持有每个子集的副本和拼接后的副本
    first_img = read_image(img_files[0])
    imgs = np.empty((len(img_files), *first_img.shape), dtype=np.float32)
    for i, path in enumerate(img_files):
        imgs[i] = first_img if i == 0 else read_image(path)

    poses = np.concatenate([poses, valposes, testposes], 0)

    render_poses = testposes

    # 相机分布在一个球面上，hemi_R 是球半径，物体在球心附近，取 [R-1, R+1]
    hemi_R = float(np.mean(np.linalg.norm(poses[:, :3, -1], axis=-1)))
    return SceneData(imgs, poses, render_poses, H, W, intrinsics(focal, W, H), *i_split,
                     near=hemi_R - 1., far=hemi_R + 1.)
