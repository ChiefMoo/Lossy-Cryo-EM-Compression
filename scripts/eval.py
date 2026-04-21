import numpy as np

from skimage.metrics import peak_signal_noise_ratio
from skimage.metrics import structural_similarity
# pip install scikit-image


def cal_psnr(gt_vol, dec_vol):
    return peak_signal_noise_ratio(gt_vol, dec_vol, data_range=np.max(gt_vol) - np.min(gt_vol))

def cal_ssim(gt_vol, dec_vol):
    return structural_similarity(gt_vol, dec_vol, data_range=np.max(gt_vol) - np.min(gt_vol))



