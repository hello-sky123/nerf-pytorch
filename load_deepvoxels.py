import os
import numpy as np
import imageio.v2 as imageio

from scene_data import SceneData, intrinsics


def load_dv_data(scene='cube', base_dir='/data/deepvoxels', test_skip=8):

    def parse_intrinsics(filepath, trgt_sidelength, invert_y=False):
        # Get camera intrinsics
        with open(filepath, 'r') as file:
            f, cx, cy = list(map(float, file.readline().split()))[:3]
            grid_barycenter = np.array(list(map(float, file.readline().split())))
            near_plane = float(file.readline())
            scale = float(file.readline())
            height, width = map(float, file.readline().split())

            try:
                world2cam_poses = int(file.readline())
            except ValueError:
                world2cam_poses = None

        if world2cam_poses is None:
            world2cam_poses = False

        world2cam_poses = bool(world2cam_poses)

        print(cx, cy, f, height, width)

        cx = cx / width * trgt_sidelength
        cy = cy / height * trgt_sidelength
        f = trgt_sidelength / height * f

        fx = f
        if invert_y:
            fy = -f
        else:
            fy = f

        # Build the intrinsic matrices
        full_intrinsic = np.array([[fx, 0., cx, 0.],
                                   [0., fy, cy, 0],
                                   [0., 0, 1, 0],
                                   [0, 0, 0, 1]])

        return full_intrinsic, grid_barycenter, scale, near_plane, world2cam_poses

    def load_pose(filename):
        assert os.path.isfile(filename)
        nums = open(filename).read().split()
        return np.array([float(x) for x in nums]).reshape([4, 4]).astype(np.float32)

    H = 512
    W = 512
    deepvoxels_base = f'{base_dir}/train/{scene}/'

    full_intrinsic, grid_barycenter, scale, near_plane, world2cam_poses = parse_intrinsics(
        os.path.join(deepvoxels_base, 'intrinsics.txt'), H)
    print(full_intrinsic, grid_barycenter, scale, near_plane, world2cam_poses)
    # full_intrinsic 里也有主点，但沿用原来的做法：只取焦距，主点按画面中心算
    focal = float(full_intrinsic[0, 0])
    print(H, W, focal)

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

    def read_image(path):
        return (imageio.imread(path) / 255.).astype(np.float32)

    # 按最终尺寸一次分配，逐张写入，避免同时持有每个子集的副本和拼接后的副本
    first_img = read_image(img_files[0])
    imgs = np.empty((len(img_files), *first_img.shape), dtype=np.float32)
    for i, path in enumerate(img_files):
        imgs[i] = first_img if i == 0 else read_image(path)

    poses = np.concatenate([poses, valposes, testposes], 0)

    render_poses = testposes

    print(poses.shape, imgs.shape)

    # 相机分布在一个球面上，hemi_R 是球半径，物体在球心附近，取 [R-1, R+1]
    hemi_R = float(np.mean(np.linalg.norm(poses[:, :3, -1], axis=-1)))
    return SceneData(imgs, poses, render_poses, H, W, intrinsics(focal, W, H), *i_split,
                     near=hemi_R - 1., far=hemi_R + 1.)
