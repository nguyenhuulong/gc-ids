"""Diffusion and label-free generative views (revision round 2).

* ``TabDDPM``: a Gaussian denoising diffusion model on the preprocessed [0, 1] feature vector (scaled to [-1, 1]),
  with an MLP-residual denoiser, a cosine noise schedule, class conditioning with a null token (classifier-free
  dropout) and DDIM sampling. One-hot blocks are snapped to the arg-max category after sampling. It is a compact
  re-implementation in the spirit of TabDDPM (Kotelnikov et al., 2023), which uses multinomial diffusion for
  categorical columns; here all columns use Gaussian diffusion.
* ``C2-DDPM``: class-conditional samples from a per-class pool (as for CTGAN), used as view A of GC.
* ``G-DDPM-edit``: a LABEL-FREE generative view. x is noised to step t* = edit_frac * T and denoised with the
  unconditional model (SDEdit, Meng et al., 2022): a realistic sample that stays close to x.
* ``G-VAE-recon``: a LABEL-FREE generative view: the reconstruction of x through an unconditional VAE, with
  a latent sample from q(z|x).

All models are trained on the TRAIN part only and cached per (dataset, config, seed). Training checkpoints are written
every ``ckpt_every`` steps so that an interrupted run resumes instead of restarting.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .generators import PoolGen, class_aware_weights, gen_tag, get_generator
from .utils import atomic_save, get_logger

log = get_logger()


def _cosine_alphas(T: int, s: float = 0.008) -> torch.Tensor:
    t = torch.linspace(0, T, T + 1, dtype=torch.float64)
    f = torch.cos(((t / T) + s) / (1 + s) * math.pi / 2) ** 2
    ab = f / f[0]
    return ab[1:].clamp(1e-5, 1.0).float()          # alpha_bar_t for t = 1..T


def _temb(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    fr = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    a = t.float()[:, None] * fr[None]
    return torch.cat([a.sin(), a.cos()], 1)


class Denoiser(nn.Module):
    def __init__(self, x_dim: int, K: int, hidden: int = 512, blocks: int = 4, emb: int = 128, dropout: float = 0.0):
        super().__init__()
        self.K, self.emb = K, emb
        self.cls = nn.Embedding(K + 1, emb)            # index K = null class (unconditional)
        self.t_mlp = nn.Sequential(nn.Linear(emb, emb), nn.SiLU(), nn.Linear(emb, emb))
        self.inp = nn.Linear(x_dim + emb, hidden)
        self.blocks = nn.ModuleList([nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.SiLU(),
                                                   nn.Dropout(dropout), nn.Linear(hidden, hidden)) for _ in range(blocks)])
        self.out = nn.Sequential(nn.LayerNorm(hidden), nn.SiLU(), nn.Linear(hidden, x_dim))

    def forward(self, x: torch.Tensor, t: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        e = self.t_mlp(_temb(t, self.emb)) + self.cls(c)
        h = self.inp(torch.cat([x, e], 1))
        for b in self.blocks:
            h = h + b(h)
        return self.out(h)


class TabDDPM:
    def __init__(self, net: Denoiser, T: int, groups: list[np.ndarray], device: torch.device):
        self.net, self.T, self.dev = net, T, device
        self.ab = _cosine_alphas(T).to(device)
        self.groups = [torch.as_tensor(g, device=device, dtype=torch.long) for g in groups]

    def n_params(self) -> int:
        return int(sum(p.numel() for p in self.net.parameters()))

    def _post(self, x: torch.Tensor) -> torch.Tensor:
        x = ((x + 1) / 2).clamp(0, 1)
        for g in self.groups:
            blk = x[:, g]
            x[:, g] = F.one_hot(blk.argmax(1), len(g)).float()
        return x

    @torch.no_grad()
    def _ddim(self, x: torch.Tensor, c: torch.Tensor, t_start: int, steps: int, w: float) -> torch.Tensor:
        self.net.eval()
        ts = torch.linspace(t_start, 1, max(2, steps), device=self.dev).round().long().unique_consecutive()
        null = torch.full_like(c, self.net.K)
        for i, t in enumerate(ts):
            tt = torch.full((len(x),), int(t), device=self.dev, dtype=torch.long)
            eps = self.net(x, tt, c)
            if w != 1.0:
                e_u = self.net(x, tt, null)
                eps = e_u + w * (eps - e_u)
            a = self.ab[t - 1]
            a_prev = self.ab[ts[i + 1] - 1] if i + 1 < len(ts) else torch.tensor(1.0, device=self.dev)
            x0 = ((x - (1 - a).sqrt() * eps) / a.sqrt()).clamp(-1, 1)
            x = a_prev.sqrt() * x0 + (1 - a_prev).sqrt() * eps
        return x

    @torch.no_grad()
    def sample(self, y: torch.Tensor, steps: int = 50, w: float = 1.0, bs: int = 8192) -> torch.Tensor:
        out = []
        for i in range(0, len(y), bs):
            c = y[i:i + bs].to(self.dev)
            x = torch.randn(len(c), self.net.inp.in_features - self.net.emb, device=self.dev)
            out.append(self._post(self._ddim(x, c, self.T, steps, w)))
        return torch.cat(out)

    @torch.no_grad()
    def edit(self, x01: torch.Tensor, frac: float, steps: int) -> torch.Tensor:
        """SDEdit: noise x to t* = frac * T, then denoise with the unconditional model."""
        t0 = max(1, int(round(frac * self.T)))
        a = self.ab[t0 - 1]
        x = a.sqrt() * (x01 * 2 - 1) + (1 - a).sqrt() * torch.randn_like(x01)
        c = torch.full((len(x),), self.net.K, device=self.dev, dtype=torch.long)
        return self._post(self._ddim(x, c, t0, max(2, int(math.ceil(steps * frac))), 1.0))


def _train_ddpm(X: torch.Tensor, y: torch.Tensor | None, K: int, groups, cfg: dict, seed: int, ckpt_path: Path,
                device: torch.device) -> tuple[TabDDPM, dict]:
    torch.manual_seed(seed)
    g = torch.Generator(device="cpu").manual_seed(seed)
    net = Denoiser(X.shape[1], K, cfg.get("hidden", 512), cfg.get("blocks", 4), cfg.get("emb", 128),
                   cfg.get("dropout", 0.0)).to(device)
    T, steps, bs = cfg.get("T", 1000), cfg.get("steps", 30000), cfg.get("batch", 1024)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.get("lr", 1e-3), weight_decay=cfg.get("weight_decay", 1e-4))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    model = TabDDPM(net, T, groups, device)
    start, hist = 0, []
    if ckpt_path.exists():                          # resume an interrupted training run
        st = torch.load(ckpt_path, map_location=device, weights_only=False)
        net.load_state_dict(st["net"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        start, hist = st["step"], st["hist"]
        g.set_state(st["rng"])
        log.info("resuming DDPM training at step %d", start)
    cond = y is not None
    w = class_aware_weights(y, K, cfg.get("sampling_power", 0.5)).cpu() if cond else torch.ones(len(X))
    p_unc = cfg.get("p_uncond", 0.1) if cond else 1.0
    X2 = X * 2 - 1
    every = cfg.get("ckpt_every", 5000)
    net.train()
    for s in range(start, steps):
        idx = torch.multinomial(w, bs, replacement=True, generator=g).to(device)
        x0 = X2[idx]
        c = y[idx] if cond else torch.full((bs,), K, device=device, dtype=torch.long)
        if p_unc < 1.0:
            c = torch.where(torch.rand(bs, device=device) < p_unc, torch.full_like(c, K), c)
        t = torch.randint(1, T + 1, (bs,), device=device)
        a = model.ab[t - 1][:, None]
        eps = torch.randn_like(x0)
        loss = F.mse_loss(net(a.sqrt() * x0 + (1 - a).sqrt() * eps, t, c), eps)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sched.step()
        if s % 1000 == 0 or s == steps - 1:
            hist.append({"step": s, "loss": float(loss.item())})
        if (s + 1) % every == 0 and s + 1 < steps:
            atomic_save({"net": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": s + 1,
                        "hist": hist, "rng": g.get_state()}, ckpt_path)
    net.eval()
    ckpt_path.unlink(missing_ok=True)
    return model, {"history": hist}


def get_ddpm(dataset: str, seed: int, X: np.ndarray, y: np.ndarray | None, K: int, groups, cfg: dict,
             cache_dir: str | Path, device: torch.device) -> TabDDPM:
    """Train or load a DDPM. ``y=None`` trains the unconditional model (label-free)."""
    from .cost import Stage
    cache_dir = Path(cache_dir) / "gen"
    cache_dir.mkdir(parents=True, exist_ok=True)
    kind = "ddpm" if y is not None else "uddpm"
    keep = {k: v for k, v in cfg.items() if k not in ("pool_per_class", "sample_steps", "guidance", "edit_frac",
                                                        "edit_steps", "ckpt_every")}
    tag = gen_tag(kind, keep)
    path = cache_dir / f"{dataset}_{kind}_{tag}_{seed}.pt"
    net = Denoiser(X.shape[1], K, cfg.get("hidden", 512), cfg.get("blocks", 4), cfg.get("emb", 128),
                   cfg.get("dropout", 0.0)).to(device)
    if path.exists():
        blob = torch.load(path, map_location=device, weights_only=False)
        net.load_state_dict(blob["state"]); net.eval()
        m = TabDDPM(net, cfg.get("T", 1000), groups, device)
        m.meta = blob["meta"]
        return m
    Xt = torch.as_tensor(X, device=device)
    yt = torch.as_tensor(y, device=device) if y is not None else None
    log.info("training %s for %s seed %d (tag %s, %d rows)", kind, dataset, seed, tag, len(X))
    st = Stage("generator_train")
    with st:
        m, extra = _train_ddpm(Xt, yt, K, groups, cfg, seed, path.with_suffix(".ckpt"), device)
    m.meta = {"cost": st.result(n_params=m.n_params()), "history": extra["history"], "cfg": keep, "tag": tag}
    atomic_save({"state": m.net.state_dict(), "meta": m.meta}, path)
    return m


def ddpm_pool(m: TabDDPM, dataset: str, seed: int, K: int, present: np.ndarray, cfg: dict, cache_dir: str | Path,
              device: torch.device) -> PoolGen:
    """Per-class pool of conditional DDPM samples behind the usual ``sample(y)`` interface (cached)."""
    from .cost import Stage
    per, steps, w = int(cfg.get("pool_per_class", 10000)), int(cfg.get("sample_steps", 50)), float(cfg.get("guidance", 1.0))
    path = Path(cache_dir) / "gen" / f"{dataset}_ddpmpool_{m.meta['tag']}_{per}_{steps}_{w:g}_{seed}.pt"
    if path.exists():
        b = torch.load(path, map_location=device, weights_only=False)
        return PoolGen(b["pool"].to(device), b["pool_y"].to(device), K, b["meta"], m.n_params())
    torch.manual_seed(seed + 7)
    st = Stage("generator_pool")
    with st:
        ys = torch.cat([torch.full((per,), int(k), device=device, dtype=torch.long) for k in present])
        pool = m.sample(ys, steps, w)
    meta = {"cost": m.meta["cost"], "pool_cost": st.result(), "tag": m.meta["tag"], "history": m.meta["history"],
            "pool_counts": {int(k): per for k in present}}
    atomic_save({"pool": pool.cpu(), "pool_y": ys.cpu(), "meta": meta}, path)
    return PoolGen(pool, ys, K, meta, m.n_params())


class LabelFreeView:
    """Instance-conditional generative view that never sees a label: DDPM edit or VAE reconstruction."""

    def __init__(self, kind: str, model, cfg: dict):
        self.kind, self.model, self.cfg = kind, model, cfg
        self.meta = getattr(model, "meta", {}) if kind == "ddpmedit" else model.meta

    @torch.no_grad()
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if self.kind == "ddpmedit":
            return self.model.edit(x, float(self.cfg.get("edit_frac", 0.25)), int(self.cfg.get("edit_steps", 50)))
        vae = self.model.model
        vae.eval()
        yh = torch.zeros(len(x), 1, device=x.device)
        yh[:, 0] = 1.0
        mu, lv = vae.encode(x, yh)
        return vae.decode(mu + torch.randn_like(mu) * torch.exp(0.5 * lv), yh)

    def n_params(self) -> int:
        return self.model.n_params()


def get_labelfree_view(kind: str, dataset: str, seed: int, X: np.ndarray, groups, cfg: dict, cache_dir, device):
    """kind 'ddpmedit' (cfg = ddpm section) or 'vaerecon' (cfg = vae section; an unconditional VAE, K = 1)."""
    if kind == "ddpmedit":
        return LabelFreeView(kind, get_ddpm(dataset, seed, X, None, 0, groups, cfg, cache_dir, device), cfg)
    gcfg = {k: v for k, v in cfg.items() if k != "snapshots"}
    w = get_generator("vae", f"{dataset}_uncond", seed, X, np.zeros(len(X), dtype=np.int64), 1, gcfg, cache_dir, device)
    return LabelFreeView(kind, w, cfg)
