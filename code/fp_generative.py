"""HW5 的條件式 VAE（cVAE），用於合成資料擴增實驗。重建項為高斯似然（σ = 0.1），β = 1。"""
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from fp_common import DEV, set_seed


class CVAE(nn.Module):
    def __init__(self, zdim=16, n_cls=2, hidden=128):
        super().__init__()
        self.zdim, self.n_cls = zdim, n_cls
        self.enc = nn.Sequential(nn.Conv2d(1 + n_cls, 32, 4, 2, 1), nn.ReLU(), nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(),
                                 nn.Flatten(), nn.Linear(64 * 7 * 7, hidden), nn.ReLU())
        self.mu, self.logvar = nn.Linear(hidden, zdim), nn.Linear(hidden, zdim)
        self.dec_fc = nn.Sequential(nn.Linear(zdim + n_cls, hidden), nn.ReLU(), nn.Linear(hidden, 64 * 7 * 7), nn.ReLU())
        self.dec = nn.Sequential(nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(), nn.ConvTranspose2d(32, 1, 4, 2, 1))

    def onehot(self, y): return F.one_hot(y.long(), self.n_cls).float()

    def encode(self, x, y):
        c = self.onehot(y)[:, :, None, None].expand(-1, -1, x.shape[2], x.shape[3])
        h = self.enc(torch.cat([x, c], 1)); return self.mu(h), self.logvar(h)

    def decode(self, z, y):
        return torch.sigmoid(self.dec(self.dec_fc(torch.cat([z, self.onehot(y)], 1)).view(-1, 64, 7, 7)))

    def forward(self, x, y):
        mu, lv = self.encode(x, y); z = mu + torch.exp(0.5 * lv) * torch.randn_like(mu)
        return self.decode(z, y), mu, lv

    @torch.no_grad()
    def sample(self, y, seed=0):
        g = torch.Generator().manual_seed(seed)
        z = torch.randn(len(y), self.zdim, generator=g).to(DEV)
        return self.decode(z, torch.as_tensor(y).to(DEV)).cpu().numpy()


def train_cvae(X01, y, epochs=30, seed=0, bs=128, lr=1e-3, sigma=0.1, log_every=10):
    """X01：(N,1,28,28) 在 [0,1]"""
    set_seed(seed); net = CVAE().to(DEV); opt = torch.optim.Adam(net.parameters(), lr)
    X = torch.as_tensor(X01); Y = torch.as_tensor(y).long(); g = torch.Generator().manual_seed(seed)
    for ep in range(1, epochs + 1):
        net.train(); perm = torch.randperm(len(X), generator=g); tot = 0.0
        for i in range(0, len(X), bs):
            idx = perm[i:i + bs]; x, yy = X[idx].to(DEV), Y[idx].to(DEV)
            xr, mu, lv = net(x, yy)
            rec = ((xr - x) ** 2).sum() / (2 * sigma ** 2) / len(x)
            kl = -0.5 * torch.sum(1 + lv - mu ** 2 - lv.exp()) / len(x)
            opt.zero_grad(); (rec + kl).backward(); opt.step(); tot += (rec + kl).item() * len(x)
        if ep % log_every == 0 or ep == 1:
            print(f'[cVAE] ep {ep:02d} | -ELBO {tot / len(X):.1f}')
    net.eval()
    return net
