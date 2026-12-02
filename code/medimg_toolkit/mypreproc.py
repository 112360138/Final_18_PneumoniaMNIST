import numpy as np
from skimage import exposure, filters, morphology, transform, util


def normalize(img, mode='minmax'):
    """把影像轉成 float64；mode='minmax' 時線性拉到 0~1（B1 用法）"""
    x = np.asarray(img, dtype=np.float64)
    if mode == 'minmax':
        lo, hi = x.min(), x.max()
        return (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)
    return x


def enhance(img, method='clahe', clip_limit=0.01):
    """對比增強：'hist' = 全域直方圖等化（B2），'clahe' = 自適應等化（Part C）"""
    if method == 'hist':
        return exposure.equalize_hist(img)
    if method == 'clahe':
        return exposure.equalize_adapthist(img, clip_limit=clip_limit)
    raise ValueError(f"未知的 method: {method}")


def add_noise(img, var=0.01, seed=0):
    """加高斯雜訊（B3），固定 seed 讓結果可重現"""
    return util.random_noise(img, mode='gaussian', var=var, rng=seed)


def denoise(img, method='median', size=2, sigma=1.0):
    """去噪（B3）：'median' / 'gaussian' / 'mean'，輸入輸出皆為 0~1 float"""
    if method == 'median':
        return filters.median(img, footprint=morphology.disk(size))
    if method == 'gaussian':
        return filters.gaussian(img, sigma=sigma)
    if method == 'mean':
        return filters.rank.mean(util.img_as_ubyte(img), morphology.disk(size)) / 255.0
    raise ValueError(f"未知的 method: {method}")


def augment(img, seed=None, max_angle=15):
    """資料擴增：50% 機率水平翻轉 + 隨機小角度旋轉（HW2 起訓練用）"""
    rng = np.random.default_rng(seed)
    x = np.fliplr(img) if rng.random() < 0.5 else img
    angle = rng.uniform(-max_angle, max_angle)
    return transform.rotate(x, angle, mode='reflect', preserve_range=True)
