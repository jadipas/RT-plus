import os
import numpy as np
import random
# import torch
import skimage.transform


# def set_random_seed(seed=0):
#     random.seed(seed)
#     os.environ["PYTHONHASHSEED"] = str(seed)
#     np.random.seed(seed)
#     torch.manual_seed(seed)
#     if torch.cuda.is_available():
#         torch.cuda.manual_seed(seed)
#         torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.
#         torch.backends.cudnn.benchmark = False
#         torch.backends.cudnn.deterministic = True


def apply_noise(img, noise_type):
    if noise_type == "dex":
        return apply_dex_noise(img)
    elif noise_type == "trans":
        return apply_translational_noise(img)
    elif noise_type == "norm":
        return apply_gaussian_noise(img)
    else:
        return img


def apply_dex_noise(
    img, gamma_shape=1000, gamma_scale=0.001, gp_sigma=0.005, gp_scale=4.0, gp_rate=0.5
):
    gamma_noise = np.random.gamma(gamma_shape, gamma_scale)
    img = img * gamma_noise
    if np.random.rand() < gp_rate:
        h, w = img.shape[:2]
        gp_sample_height = int(h / gp_scale)
        gp_sample_width = int(w / gp_scale)
        gp_num_pix = gp_sample_height * gp_sample_width
        gp_noise = np.random.randn(gp_sample_height, gp_sample_width) * gp_sigma
        gp_noise = skimage.transform.resize(
            gp_noise, img.shape[:2], order=1, anti_aliasing=False, mode="constant"
        )

        img += gp_noise
    return img


def apply_translational_noise(img, sigma_p=1, sigma_d=0.005):
    h, w = img.shape[:2]
    hs = np.arange(h)
    ws = np.arange(w)
    ww, hh = np.meshgrid(ws, hs)
    hh = hh + np.random.randn(*hh.shape) * sigma_p
    ww = ww + np.random.randn(*ww.shape) * sigma_p
    hh = np.clip(np.round(hh), 0, h - 1).astype(int)
    ww = np.clip(np.round(ww), 0, w - 1).astype(int)
    new_img = img[hh, ww]
    new_img += np.random.randn(*new_img.shape) * sigma_d
    return new_img


def apply_gaussian_noise(img, sigma=0.005):
    img += np.random.randn(*img.shape) * sigma
    return img


def make_continuous_copy(alpha):
    alpha = (alpha + np.pi) % (2.0 * np.pi) - np.pi
    continuous_x = np.zeros_like(alpha)
    continuous_x[0] = alpha[0]
    for i in range(1, len(alpha)):
        if (
            not (np.sign(alpha[i]) == np.sign(alpha[i - 1]))
            and np.abs(alpha[i]) > np.pi / 2
        ):
            continuous_x[i] = (
                continuous_x[i - 1]
                + (alpha[i] - alpha[i - 1])
                - np.sign((alpha[i] - alpha[i - 1])) * 2 * np.pi
            )
        else:
            continuous_x[i] = continuous_x[i - 1] + (alpha[i] - alpha[i - 1])
    return continuous_x


def derivative_of(x, dt=1, radian=False):
    if radian:
        x = make_continuous_copy(x)
    not_nan_mask = ~np.isnan(x)
    masked_x = x[not_nan_mask]
    if masked_x.shape[-1] < 2:
        return np.zeros_like(x)
    dx = np.full_like(x, np.nan)
    dx[not_nan_mask] = np.ediff1d(masked_x, to_begin=(masked_x[1] - masked_x[0])) / dt
    return dx


def derivatives_of(x, dt=1, radian=False):
    timestep, dim = x.shape
    dxs = np.stack([derivative_of(x[:, d], dt, radian) for d in range(dim)], axis=-1)
    return dxs


def transform(cur_sequence, trans_idx, scale=1):
    if trans_idx == 1:
        idx = np.random.randint(0, 3)
        cur_sequence[:, idx] *= 0.1
    if trans_idx == 2:
        cur_sequence[:, 1] = cur_sequence[:, 1][::-1]
        if np.random.rand() > 0.5:
            trans_idx = 4
    if trans_idx == 3:
        cur_sequence[:, 1] *= -1
        if np.random.rand() > 0.5:
            trans_idx = 4
    if trans_idx == 4:
        x_seq = cur_sequence[:, 0]
        x_seq = (
            ((x_seq - x_seq.min()) / (x_seq.max() - x_seq.min()))
            * np.random.uniform(0.1, 0.7)
            + np.random.uniform(0.1, 0.3)
        ) * scale
        cur_sequence[:, 0] = x_seq
        if np.random.rand() > 0.5:
            trans_idx = 6
    if trans_idx == 5:
        y_seq = cur_sequence[:, 1]
        y_seq = (y_seq / np.abs(y_seq).max()) * np.random.uniform(0.0, 0.4) * scale
        cur_sequence[:, 1] = y_seq
        if np.random.rand() > 0.5:
            trans_idx = 6
    if trans_idx == 6:
        z_seq = cur_sequence[:, 2]
        z_seq = (
            ((z_seq - z_seq.min()) / (z_seq.max() - z_seq.min()))
            * np.random.uniform(0.3, 0.7)
            + np.random.uniform(-0.2, 0.04)
        ) * scale
        cur_sequence[:, 2] = z_seq
    if np.random.rand() > 0.5:
        cur_sequence += (
            np.random.rand(cur_sequence.shape[0], cur_sequence.shape[1]) - 0.5
        ) * 0.2
    return cur_sequence
