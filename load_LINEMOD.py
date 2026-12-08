import json
import os

import cv2
import imageio.v2 as imageio
import numpy as np
import torch


def trans_t(t):
    return torch.tensor([
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 1, t],
        [0, 0, 0, 1]], dtype=torch.float32)


def rot_phi(phi):
    return torch.tensor([
        [1, 0, 0, 0],
        [0, np.cos(phi), -np.sin(phi), 0],
        [0, np.sin(phi), np.cos(phi), 0],
        [0, 0, 0, 1]], dtype=torch.float32)


def rot_theta(th):
    return torch.tensor([
        [np.cos(th), 0, -np.sin(th), 0],
        [0, 1, 0, 0],
        [np.sin(th), 0, np.cos(th), 0],
        [0, 0, 0, 1]], dtype=torch.float32)


def pose_spherical(theta, phi, radius):
    c2w = trans_t(radius)
    c2w = rot_phi(phi / 180. * np.pi) @ c2w
    c2w = rot_theta(theta / 180. * np.pi) @ c2w
    c2w = torch.tensor([[-1., 0., 0., 0.], [0., 0., 1., 0.],
                        [0., 1., 0., 0.], [0., 0., 0., 1.]]) @ c2w
    return c2w


def load_LINEMOD_data(base_dir, half_res=False, test_skip=1):
    splits = ['train', 'val', 'test']
    metas = {}
    for s in splits:
        with open(os.path.join(base_dir, f'transforms_{s}.json'), 'r') as fp:
            metas[s] = json.load(fp)

    # 先确定每个子集读哪些帧，算出总帧数，以便一次性分配最终大小的图像数组
    split_frames = []
    for s in splits:
        skip = 1 if s == 'train' or test_skip == 0 else test_skip
        frames = metas[s]['frames'][::skip]
        if s == 'test':
            for idx_test, frame in enumerate(frames):
                print(f"{idx_test}th test frame: {frame['file_path']}")
        split_frames.append(frames)
    counts = np.cumsum([0] + [len(f) for f in split_frames])
    i_split = [np.arange(counts[i], counts[i + 1]) for i in range(3)]
    frames = [frame for f in split_frames for frame in f]

    def read_image(frame):
        return (imageio.imread(frame['file_path']) / 255.).astype(np.float32)  # keep all 4 channels (RGBA)

    # 读第一张图得到分辨率，JSON 里没有记录图像尺寸
    first_img = read_image(frames[0])
    H, W = first_img.shape[:2]
    # Read the split explicitly instead of relying on `meta` leaking out of the
    # loop above. 'test' is the last split, so this is the value the leaked
    # variable held.
    focal = float(metas['test']['frames'][0]['intrinsic_matrix'][0][0])
    K = metas['test']['frames'][0]['intrinsic_matrix']
    print(f"Focal: {focal}")

    render_poses = torch.stack([pose_spherical(angle, -30.0, 4.0)
                               for angle in np.linspace(-180, 180, 40 + 1)[:-1]], 0)

    if half_res:
        H = H // 2
        W = W // 2
        focal = focal / 2.

    # 按最终尺寸一次分配，逐张缩放后写入，避免同时持有多份全分辨率副本。
    # half_res 时沿用原来的输出格式：float64、3 通道
    if half_res:
        imgs = np.empty((len(frames), H, W, 3), dtype=np.float64)
    else:
        imgs = np.empty((len(frames), *first_img.shape), dtype=np.float32)
    for i, frame in enumerate(frames):
        img = first_img if i == 0 else read_image(frame)
        if half_res:
            img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
        imgs[i] = img
    poses = np.array([frame['transform_matrix'] for frame in frames], dtype=np.float32)

    near = np.floor(min(metas['train']['near'], metas['test']['near']))
    far = np.ceil(max(metas['train']['far'], metas['test']['far']))
    return imgs, poses, render_poses, [H, W, focal], K, i_split, near, far
