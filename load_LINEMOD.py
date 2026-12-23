import json
import os

import numpy as np

from scene_data import SceneData, pose_spherical, read_image, resize_area


def load_LINEMOD_data(base_dir, half_res=False, test_skip=1):
    splits = ['train', 'val', 'test']
    metas = {}
    for s in splits:
        with open(os.path.join(base_dir, f'transforms_{s}.json'), 'r') as fp:
            metas[s] = json.load(fp)

    # 先确定每个子集读哪些帧（按步长 skip 取帧：train 固定全部读取，val/test 用 test_skip），
    # 统计累计帧数，为三个子集生成索引区间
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

    # 读第一张图得到分辨率，JSON 里没有记录图像尺寸
    first_img = read_image(frames[0]['file_path'])
    H, W = first_img.shape[:2]
    # LINEMOD 的 JSON 带了完整的 K，主点不一定在画面中心，所以直接用它而不是只取焦距
    K = np.array(metas['test']['frames'][0]['intrinsic_matrix'], dtype=np.float32)
    print(f"Focal: {float(K[0, 0])}")

    render_poses = np.stack([pose_spherical(angle, -30.0, 4.0)
                             for angle in np.linspace(-180, 180, 40 + 1)[:-1]], 0)

    if half_res:
        H = H // 2
        W = W // 2
        # 图像缩小一半，焦距和主点都要跟着减半，否则 get_rays 会按原分辨率的内参取光线方向。
        # 原来只缩了单独返回的 focal，而真正送进 get_rays 的是这个 K，缩放被漏掉了
        K = K.copy()
        K[:2] /= 2.

    # 按最终尺寸一次分配，逐张缩放后写入，避免同时持有多份全分辨率副本
    imgs = np.empty((len(frames), H, W, first_img.shape[-1]), dtype=np.float32)
    for i, frame in enumerate(frames):
        img = first_img if i == 0 else read_image(frame['file_path'])
        if half_res:
            img = resize_area(img, W, H)
        imgs[i] = img
    poses = np.array([frame['transform_matrix'] for frame in frames], dtype=np.float32)

    near = float(np.floor(min(metas['train']['near'], metas['test']['near'])))
    far = float(np.ceil(max(metas['train']['far'], metas['test']['far'])))
    return SceneData(imgs, poses, render_poses, H, W, K, *i_split, near=near, far=far)
