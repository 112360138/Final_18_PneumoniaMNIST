"""期末專題共用函式：資料載入、訓練迴圈、評估（含 bootstrap 95% CI）、盛行率校正。
沿用課程工具庫：mypreproc（HW1）、mymetrics（HW1–HW5）、mymodels（HW2 SmallCNN）。"""
import os, sys, copy, time, random
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLKIT = os.path.join(HERE, 'medimg_toolkit')
if TOOLKIT not in sys.path:
    sys.path.insert(0, TOOLKIT)
import mypreproc, mymetrics, mymodels          # noqa: E402  課程作業工具庫
from medmnist_models import ResNet18           # noqa: E402  MedMNIST 官方 ResNet（28×28 版）

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
CLASSES = ['normal', 'pneumonia']


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


# ---------------------------------------------------------------- 資料
def find_npz(extra=()):
    for base in list(extra) + ['data', '/content', '/content/drive/My Drive/Medical_Image_HW', os.path.expanduser('~/.medmnist')]:
        p = os.path.join(base, 'pneumoniamnist.npz')
        if os.path.exists(p):
            return p
    return None


def load_pneumoniamnist(root='data'):
    """官方 MedMNIST 切分（train 4708 / val 524 / test 624）。先試 medmnist 下載，失敗再找本機 npz。
    回傳 dict：{split: (images uint8 (N,28,28), labels int (N,))}"""
    p = find_npz([root])
    if p is None:
        from medmnist import PneumoniaMNIST
        os.makedirs(root, exist_ok=True)
        PneumoniaMNIST(split='train', download=True, root=root, size=28)
        p = os.path.join(root, 'pneumoniamnist.npz')
    d = np.load(p)
    return {s: (d[f'{s}_images'], d[f'{s}_labels'].ravel().astype(int)) for s in ('train', 'val', 'test')}


def prep(imgs, mode):
    """前處理（HW1 工具庫）。回傳 float32 (N,1,28,28)
    'official'：÷255 後 (x−0.5)/0.5（MedMNIST 官方程式）
    'minmax'  ：逐圖 min-max（HW2 用法）
    'clahe'   ：逐圖 min-max → CLAHE（HW1 Part C）"""
    x = imgs.astype(np.float64) / 255.0
    if mode == 'official':
        out = (x - 0.5) / 0.5
    elif mode == 'minmax':
        out = np.stack([mypreproc.normalize(a, mode='minmax') for a in x])
    elif mode == 'clahe':
        out = np.stack([mypreproc.enhance(mypreproc.normalize(a, mode='minmax'), method='clahe', clip_limit=0.01) for a in x])
    else:
        raise ValueError(mode)
    return out.astype(np.float32)[:, None]


def augment(x):
    """HW2 的擴增：±8° 旋轉、±4% 平移、亮度／對比微擾（不翻轉：胸片左右有解剖意義）。x 在 [0,1]"""
    n = len(x); th = (torch.rand(n, device=x.device) * 2 - 1) * np.deg2rad(8)
    t = (torch.rand(n, 2, device=x.device) * 2 - 1) * 0.08
    A = torch.stack([torch.stack([th.cos(), -th.sin(), t[:, 0]], 1), torch.stack([th.sin(), th.cos(), t[:, 1]], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(A, x.shape, align_corners=False), align_corners=False)
    c = 1 + (torch.rand(n, 1, 1, 1, device=x.device) * 2 - 1) * .1; b = (torch.rand(n, 1, 1, 1, device=x.device) * 2 - 1) * .1
    m = x.mean((1, 2, 3), keepdim=True)
    return ((x - m) * c + m + b).clamp(0, 1)


# ---------------------------------------------------------------- 模型
def build(name):
    if name == 'resnet18':                      # MedMNIST 官方：灰階複製成 3 通道
        return ResNet18(in_channels=3, num_classes=2)
    if name == 'smallcnn':                      # HW2
        return mymodels.SmallCNN()
    raise ValueError(name)


def to_input(x, name):
    return x.repeat(1, 3, 1, 1) if name == 'resnet18' else x


@torch.no_grad()
def predict(net, X, name, bs=512):
    net.eval(); P = []
    for i in range(0, len(X), bs):
        xb = to_input(torch.as_tensor(X[i:i + bs]).to(DEV), name)
        P.append(torch.softmax(net(xb), 1)[:, 1].cpu())
    return torch.cat(P).numpy()


def train(name, Xtr, ytr, Xva, yva, seed=0, epochs=100, bs=128, lr=1e-3, wd=0.0, milestones=(0.5, 0.75),
          aug=False, log_every=10, tag=''):
    """選最佳 val AUROC 的 epoch（MedMNIST 官方的 early-stopping 規則）。回傳 (net, hist)"""
    set_seed(seed)
    net = build(name).to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    sch = torch.optim.lr_scheduler.MultiStepLR(opt, [int(m * epochs) for m in milestones], 0.1)
    crit = nn.CrossEntropyLoss()
    Xtr_t, ytr_t = torch.as_tensor(Xtr), torch.as_tensor(ytr).long()
    g = torch.Generator().manual_seed(seed)
    hist = {'loss': [], 'va_auc': [], 'sec': []}; best, best_auc = None, -1
    for ep in range(1, epochs + 1):
        net.train(); t0 = time.time(); tl, n = 0.0, 0
        perm = torch.randperm(len(Xtr_t), generator=g)
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]; x = Xtr_t[idx].to(DEV); y = ytr_t[idx].to(DEV)
            if aug: x = augment(x)
            opt.zero_grad(); loss = crit(net(to_input(x, name)), y); loss.backward(); opt.step()
            tl += loss.item() * len(y); n += len(y)
        sch.step()
        va = mymetrics.auroc(yva, predict(net, Xva, name))
        hist['loss'].append(tl / n); hist['va_auc'].append(va); hist['sec'].append(time.time() - t0)
        if va > best_auc: best_auc, best = va, copy.deepcopy(net.state_dict())
        if ep % log_every == 0 or ep == 1:
            print(f'{tag}ep {ep:03d} | loss {tl / n:.4f} | val AUROC {va:.4f} | {hist["sec"][-1]:.1f}s')
    net.load_state_dict(best)
    hist['best_ep'] = int(np.argmax(hist['va_auc'])) + 1
    return net, hist


# ---------------------------------------------------------------- 評估
def acc_at(y, p, thr=0.5):
    return float(((np.asarray(p) > thr).astype(int) == np.asarray(y)).mean())


def sens_spec(y, p, thr=0.5):
    y = np.asarray(y); pr = (np.asarray(p) > thr).astype(int)
    tp = int(((pr == 1) & (y == 1)).sum()); fn = int(((pr == 0) & (y == 1)).sum())
    tn = int(((pr == 0) & (y == 0)).sum()); fp = int(((pr == 1) & (y == 0)).sum())
    return dict(sens=tp / max(tp + fn, 1), spec=tn / max(tn + fp, 1), tp=tp, fn=fn, tn=tn, fp=fp)


def boot_ci(y, p, fn, n_boot=2000, seed=0, alpha=0.05):
    """以病例（影像）為單位有放回重抽 test set，回傳 (點估計, 下界, 上界)"""
    y = np.asarray(y); p = np.asarray(p); rng = np.random.default_rng(seed); vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max(): continue
        vals.append(fn(y[i], p[i]))
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(fn(y, p)), float(lo), float(hi)


def summarize(y, p, thr=0.5, n_boot=2000):
    auc = boot_ci(y, p, mymetrics.auroc, n_boot)
    acc = boot_ci(y, p, lambda a, b: acc_at(a, b, thr), n_boot)
    return dict(auc=auc, acc=acc, **sens_spec(y, p, thr))


# ---------------------------------------------------------------- 盛行率校正（Chap 12 p.22，Saerens et al. 2002）
def prior_correct(p, pi_train, pi_new):
    """p'(y=1|x) ∝ (π'/π)·p(y=1|x)，再對兩類正規化"""
    p = np.asarray(p, np.float64)
    a = p * pi_new / pi_train; b = (1 - p) * (1 - pi_new) / (1 - pi_train)
    return a / (a + b)


def em_prior(p, pi_train, iters=100, tol=1e-8):
    """Saerens EM：只用未標註的部署資料估計新盛行率"""
    pi = pi_train
    for _ in range(iters):
        q = prior_correct(p, pi_train, pi); new = float(q.mean())
        if abs(new - pi) < tol: break
        pi = new
    return pi
