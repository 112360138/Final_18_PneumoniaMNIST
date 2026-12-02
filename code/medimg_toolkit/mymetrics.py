import numpy as np
from scipy import linalg
from scipy.ndimage import binary_dilation
from scipy.stats import rankdata
from skimage import morphology
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def compute_psnr(ref, target, data_range=1.0):
    """PSNR (dB)，越高越好（HW1）"""
    return peak_signal_noise_ratio(ref, target, data_range=data_range)


def compute_ssim(ref, target, data_range=1.0):
    """SSIM，越接近 1 越好（HW1）"""
    return structural_similarity(ref, target, data_range=data_range)


def edge_dice(pred, ref, tol=1):
    """兩張二值邊緣圖的 Dice，允許 tol 像素誤差（HW1 Part C）"""
    pred, ref = np.asarray(pred, bool), np.asarray(ref, bool)
    total = pred.sum() + ref.sum()
    if total == 0:
        return 1.0
    fp = morphology.disk(tol)
    hit = (pred & binary_dilation(ref, structure=fp)).sum() + (ref & binary_dilation(pred, structure=fp)).sum()
    return hit / total


def auroc(y_true, score):
    """二分類 AUROC = P(s+ > s-) + 0.5·P(s+ = s-)，秩和法（HW2）"""
    y = np.asarray(y_true).ravel()
    s = np.asarray(score, dtype=np.float64).ravel()
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return float('nan')
    r = rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def dice(pred, gt, thr=0.5):
    """逐圖 hard Dice（HW3）。pred 可為機率或二值，> thr 視為前景。
    輸入 (H,W) 回傳純量；(N,...) 回傳長度 N 的陣列。預測與真值都空時 Dice 記為 1.0。"""
    p = np.asarray(pred) > thr
    g = np.asarray(gt) > 0.5
    single = p.ndim == 2
    p = p.reshape(1 if single else len(p), -1); g = g.reshape(1 if single else len(g), -1)
    inter = (p & g).sum(1); s = p.sum(1) + g.sum(1)
    d = np.where(s == 0, 1.0, 2 * inter / np.maximum(s, 1))
    return float(d[0]) if single else d


def soft_dice(prob, gt, smooth=1e-5, reduction='per-image'):
    """Soft Dice（不二值化）。reduction='per-image' 逐圖算再平均；'batch' 整批攤平算一個。"""
    p = np.asarray(prob, dtype=np.float64); g = np.asarray(gt, dtype=np.float64)
    if reduction == 'batch':
        return float((2 * (p * g).sum() + smooth) / (p.sum() + g.sum() + smooth))
    p = p.reshape(len(p), -1); g = g.reshape(len(g), -1)
    return float(np.mean((2 * (p * g).sum(1) + smooth) / (p.sum(1) + g.sum(1) + smooth)))


def frechet_distance(feat_a, feat_b):
    """HW5：兩組特徵 (N,d) 各擬合一個高斯，算 Fréchet 距離
    ||mu_a - mu_b||^2 + Tr(S_a + S_b - 2 (S_a S_b)^{1/2})。特徵來自哪個網路由呼叫端決定。"""
    a = np.asarray(feat_a, dtype=np.float64); b = np.asarray(feat_b, dtype=np.float64)
    mu_a, mu_b = a.mean(0), b.mean(0)
    s_a, s_b = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    covmean = linalg.sqrtm(s_a @ s_b)
    if isinstance(covmean, tuple): covmean = covmean[0]       # 舊版 scipy 可能回傳 (矩陣, 誤差)
    if not np.isfinite(covmean).all():                       # 數值不穩時對角加一點點
        eps = np.eye(len(s_a)) * 1e-6
        covmean = linalg.sqrtm((s_a + eps) @ (s_b + eps))
        if isinstance(covmean, tuple): covmean = covmean[0]
    covmean = np.real(covmean)
    return float(((mu_a - mu_b) ** 2).sum() + np.trace(s_a) + np.trace(s_b) - 2 * np.trace(covmean))


def kid(feat_a, feat_b, n_subsets=50, subset_size=None, seed=0):
    """HW5：Kernel Inception Distance 的同款算法（kernel 換成任意特徵）：
    多項式 kernel k(x,y) = (x·y/d + 1)^3 的無偏 MMD²，取 n_subsets 個子集平均。回傳 (mean, std)。"""
    a = np.asarray(feat_a, dtype=np.float64); b = np.asarray(feat_b, dtype=np.float64)
    d = a.shape[1]; m = subset_size or min(len(a), len(b), 500)
    rng = np.random.default_rng(seed); vals = []
    for _ in range(n_subsets):
        x = a[rng.choice(len(a), m, replace=False)]; y = b[rng.choice(len(b), m, replace=False)]
        kxx = (x @ x.T / d + 1) ** 3; kyy = (y @ y.T / d + 1) ** 3; kxy = (x @ y.T / d + 1) ** 3
        vals.append((kxx.sum() - np.trace(kxx)) / (m * (m - 1)) + (kyy.sum() - np.trace(kyy)) / (m * (m - 1)) - 2 * kxy.mean())
    return float(np.mean(vals)), float(np.std(vals))


def bootstrap_ci(stat_fn, feat_a, feat_b, n_boot=200, alpha=0.05, seed=0):
    """HW5：兩組樣本各自有放回重抽，重算 stat_fn(a, b)，回傳 (點估計, 下界, 上界)"""
    a = np.asarray(feat_a); b = np.asarray(feat_b); rng = np.random.default_rng(seed)
    boots = [stat_fn(a[rng.integers(0, len(a), len(a))], b[rng.integers(0, len(b), len(b))]) for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(stat_fn(a, b)), float(lo), float(hi)
