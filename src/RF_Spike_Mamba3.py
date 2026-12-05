"""Mamba-3 SISO language model whose hidden state is made of BRF neurons, trained on WikiText-2.

A one-file test of balanced resonate-and-fire (BRF) neurons inside Mamba-3. It holds the BRF
neuron code, the `BRFMamba3` layer, the data loading, training and evaluation.

- BRF code: copied from https://github.com/Karthik-Sai-Pasupuleti/brf-neurons (commit 1a42b8c,
  MIT license, Copyright (c) 2024 Adaptive AI Lab), files snn/functional/base.py,
  snn/functional/autograd.py and snn/modules/rf.py. Paper: Higuchi et al., "Balanced
  Resonate-and-Fire Neurons", ICML 2024.
- `BRFMamba3`: the repo's `Mamba3` layer with one change. The SSM hidden state h[head, p, n] is
  replaced by one BRF neuron per element, with membrane (u, v) and refractory value q. Each token:
      dt = Delta_t (Mamba-3 step size),  b_offset = |A_t| (Mamba-3 data-dependent decay)
      b  = p(omega) - |A_t| - q,         current I = B_t[n] * x_t[p]
      z, u, v, q = brf_update(I, u, v, q, b, omega, dt)
      y_t[p] = sum_n C_t[n] * z[p, n] + D * x_t[p],  then y * silu(gate), then out_proj
  omega is a learned frequency per (head, n). Everything else (in_proj, B/C norms and biases,
  Delta, A, D, gate, out_proj, MLP, norms) is the unchanged Mamba-3 block. Mamba-3's rotary
  angles and trapezoid term are not used: omega rotates the state and BRF uses an Euler step.
- Two guards, not in BRF: dt * omega <= 0.99 keeps p(omega) real, and dt * b >= -1 keeps the
  Euler step from flipping sign when dt * |A_t| is large.
- `--mode dense` trains the same model with the plain Mamba-3 layer (Triton kernel) as baseline.

Run from the repo root:
    .venv/bin/python src/RF_Spike_Mamba3.py --mode brf [--smoke]
    .venv/bin/python src/RF_Spike_Mamba3.py --mode dense
Outputs go to runs/rf-spike-mamba3-<mode>-<timestamp>/: config.json, train.log, metrics.json.
"""

import argparse
import json
import logging
import math
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor, nn

from models.backbone import SSM_LAYERS
from models.layers.mamba3 import Mamba3, heavy_tail_activation
from models.model import MambaConfig, MambaLMHeadModel

REPO_ROOT = Path(__file__).resolve().parents[1]
log = logging.getLogger("rf_spike_mamba3")

################################################################
# BRF neuron, copied from brf-neurons (snn/functional, snn/modules/rf.py)
################################################################

DEFAULT_RF_THETA = 1.0
DEFAULT_RF_ADAPTIVE_OMEGA_a = 5.0
DEFAULT_RF_ADAPTIVE_OMEGA_b = 10.0
OMEGA_DT_MAX = 0.99


def gaussian(x: Tensor, mu: float = 0.0, sigma: float = 1.0) -> Tensor:
    """Normal density with mean `mu` and std `sigma`, evaluated at `x`."""
    return (1 / (sigma * torch.sqrt(2 * torch.tensor(math.pi)))) * torch.exp(
        -((x - mu) ** 2) / (2.0 * (sigma**2))
    )


class StepDoubleGaussianGrad(torch.autograd.Function):
    """Heaviside step forward; double-Gaussian surrogate gradient backward (BRF paper)."""

    @staticmethod
    def forward(ctx: Any, x: Tensor) -> Tensor:
        ctx.save_for_backward(x)
        return x.gt(0.0).float()

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor) -> Tensor:
        (x,) = ctx.saved_tensors
        p = 0.15
        scale = 6.0
        length = 0.5
        sigma1 = length
        sigma2 = scale * length
        gamma = 0.5
        dfd = (1.0 + p) * gaussian(x, mu=0.0, sigma=sigma1) - 2.0 * p * gaussian(
            x, mu=0.0, sigma=sigma2
        )
        return grad_output * dfd * gamma


def sustain_osc(omega: Tensor, dt: Tensor | float) -> Tensor:
    """Divergence boundary p(omega): the largest damping b for which the Euler step is stable."""
    return (-1 + torch.sqrt(1 - torch.square(dt * omega))) / dt


def brf_update(
    x: Tensor,
    u: Tensor,
    v: Tensor,
    q: Tensor,
    b: Tensor,
    omega: Tensor,
    dt: Tensor | float,
    theta: float = DEFAULT_RF_THETA,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """One Euler step of the BRF neuron. Returns (spikes z, real part u, imaginary part v, q).

    x is the input current. The threshold is theta + q (refractory), and q decays by 0.9 per
    step. Unchanged from the repo except that `dt` may be a tensor (Mamba-3's Delta_t).
    """
    u_ = u + b * u * dt - omega * v * dt + x * dt
    v = v + omega * u * dt + b * v * dt
    z = StepDoubleGaussianGrad.apply(u_ - theta - q)
    q = q.mul(0.9) + z
    return z, u_, v, q


################################################################
# Mamba-3 layer with a BRF hidden state
################################################################


class BRFMamba3(Mamba3):
    """Mamba-3 SISO layer whose hidden state is a grid of BRF neurons read out by spikes.

    Takes the arguments of `Mamba3` plus `omega_init_low`, `omega_init_high` (uniform init of
    the learned BRF frequencies) and `brf_theta` (spike threshold). Set `track = True` to add up
    spikes and neuron-steps in `spikes` and `neuron_steps`.
    """

    def __init__(
        self,
        d_model: int,
        *args: Any,
        omega_init_low: float = DEFAULT_RF_ADAPTIVE_OMEGA_a,
        omega_init_high: float = DEFAULT_RF_ADAPTIVE_OMEGA_b,
        brf_theta: float = DEFAULT_RF_THETA,
        **kwargs: Any,
    ) -> None:
        super().__init__(d_model, *args, **kwargs)
        if self.is_mimo:
            raise ValueError("BRFMamba3 supports SISO only")
        device = self.in_proj.weight.device
        omega = torch.empty(self.nheads, self.d_state, device=device)
        torch.nn.init.uniform_(omega, omega_init_low, omega_init_high)
        self.omega = nn.Parameter(omega)
        self.omega._no_weight_decay = True  # type: ignore[attr-defined]
        self.brf_theta = brf_theta
        self.track = False
        self.spikes = 0.0
        self.neuron_steps = 0

    def forward(self, u: Tensor, seq_idx: Any = None, cu_seqlens: Any = None,
                inference_params: Any = None) -> Tensor:
        """u: (batch, seqlen, d_model) -> (batch, seqlen, d_model). No caching or decoding."""
        if inference_params is not None or cu_seqlens is not None:
            raise NotImplementedError("BRFMamba3 has no inference cache or varlen support")
        zxBCdtAtrap = self.in_proj(u)
        z, x, B, C, dd_dt, dd_A, _trap, _angles = torch.split(
            zxBCdtAtrap,
            [
                self.d_inner, self.d_inner,
                self.d_state * self.num_bc_heads,
                self.d_state * self.num_bc_heads,
                self.nheads, self.nheads, self.nheads,
                self.num_rope_angles,
            ],
            dim=-1,
        )
        z = rearrange(z, "b l (h p) -> b l h p", p=self.headdim)
        x = rearrange(x, "b l (h p) -> b l h p", p=self.headdim)
        B = rearrange(B, "b l (g n) -> b l g n", g=self.num_bc_heads)
        C = rearrange(C, "b l (g n) -> b l g n", g=self.num_bc_heads)

        A = torch.clamp(-heavy_tail_activation(dd_A.float()), max=-self.A_floor)
        DT = F.softplus(dd_dt.float() + self.dt_bias)

        heads_per_group = self.nheads // self.num_bc_heads
        B = self.B_norm(B).repeat_interleave(heads_per_group, dim=2) + self.B_bias.squeeze(1)
        C = self.C_norm(C).repeat_interleave(heads_per_group, dim=2) + self.C_bias.squeeze(1)

        with torch.autocast(device_type=u.device.type, enabled=False):
            y = self._brf_scan(x.float(), B.float(), C.float(), DT, -A)
            y = y + x.float() * self.D[:, None]
            y = y * F.silu(z.float())
        y = rearrange(y, "b l h p -> b l (h p)")
        return self.out_proj(y.to(u.dtype))

    def _brf_scan(self, x: Tensor, B: Tensor, C: Tensor, DT: Tensor, A_abs: Tensor) -> Tensor:
        """Run the BRF state over the tokens, one Python step per token, in float32.

        x: (b, l, h, p); B, C: (b, l, h, n); DT, A_abs: (b, l, h). Returns y: (b, l, h, p).
        """
        batch, seqlen, nheads, headdim = x.shape
        state_shape = (batch, nheads, headdim, self.d_state)
        u = x.new_zeros(state_shape)
        v = torch.zeros_like(u)
        q = torch.zeros_like(u)
        omega = self.omega.abs()[None, :, None, :]
        ys = []
        spike_sum = x.new_zeros(())
        for t in range(seqlen):
            dt = DT[:, t, :, None, None]
            omega_t = torch.minimum(omega, OMEGA_DT_MAX / dt)
            b = sustain_osc(omega_t, dt) - A_abs[:, t, :, None, None] - q
            b = torch.maximum(b, -1.0 / dt)
            current = x[:, t, :, :, None] * B[:, t, :, None, :]
            z, u, v, q = brf_update(current, u, v, q, b, omega_t, dt, self.brf_theta)
            ys.append((z * C[:, t, :, None, :]).sum(-1))
            if self.track:
                spike_sum = spike_sum + z.detach().sum()
        if self.track:
            self.spikes += float(spike_sum)
            self.neuron_steps += seqlen * u.numel()
        return torch.stack(ys, dim=1)


SSM_LAYERS["BRFMamba3"] = BRFMamba3


def brf_layers(model: nn.Module) -> list[BRFMamba3]:
    """All BRFMamba3 layers of `model` (empty for the dense model)."""
    return [m for m in model.modules() if isinstance(m, BRFMamba3)]


def set_spike_tracking(model: nn.Module, on: bool) -> None:
    """Turn spike counting on or off in every BRF layer; turning it on resets the counters."""
    for layer in brf_layers(model):
        layer.track = on
        if on:
            layer.spikes, layer.neuron_steps = 0.0, 0


def spike_rate(model: nn.Module) -> float | None:
    """Spikes per neuron per token since tracking was turned on; None for the dense model."""
    layers = brf_layers(model)
    steps = sum(layer.neuron_steps for layer in layers)
    if steps == 0:
        return None
    return sum(layer.spikes for layer in layers) / steps


################################################################
# Model, data, training, evaluation
################################################################


def build_model(args: argparse.Namespace, device: torch.device) -> MambaLMHeadModel:
    """The tiny Mamba-3 LM: BRF layers for --mode brf, upstream Mamba3 layers for --mode dense."""
    ssm_cfg: dict[str, Any] = {
        "layer": "BRFMamba3" if args.mode == "brf" else "Mamba3",
        "d_state": args.d_state,
        "expand": 2,
        "headdim": args.headdim,
        "ngroups": 1,
        "rope_fraction": 0.5,
        "chunk_size": 64,
        "is_mimo": False,
        "is_outproj_norm": False,
    }
    if args.mode == "brf":
        ssm_cfg["omega_init_low"] = args.omega_low
        ssm_cfg["omega_init_high"] = args.omega_high
        ssm_cfg["brf_theta"] = args.theta
    config = MambaConfig(
        d_model=args.d_model,
        d_intermediate=2 * args.d_model,
        n_layer=args.n_layer,
        vocab_size=128256,
        ssm_cfg=ssm_cfg,
        pad_vocab_size_multiple=16,
    )
    return MambaLMHeadModel(config, device=device)


def load_tokens(path: Path) -> np.ndarray:
    """Memory-map a uint32 token file made with the Llama-3.1 tokenizer."""
    return np.memmap(path, dtype=np.uint32, mode="r")


def random_batch(tokens: np.ndarray, batch: int, seq_len: int, rng: np.random.Generator,
                 device: torch.device) -> tuple[Tensor, Tensor]:
    """`batch` random windows of seq_len + 1 tokens, split into inputs and next-token targets."""
    starts = rng.integers(0, len(tokens) - seq_len - 1, size=batch)
    windows = np.stack([tokens[s : s + seq_len + 1] for s in starts]).astype(np.int64)
    data = torch.from_numpy(windows).to(device)
    return data[:, :-1], data[:, 1:]


@torch.no_grad()
def evaluate(model: nn.Module, tokens: np.ndarray, seq_len: int, batch: int,
             device: torch.device, max_batches: int | None = None) -> dict[str, float]:
    """Mean next-token loss over non-overlapping windows of `tokens`; also perplexity and spike rate."""
    model.eval()
    n_windows = (len(tokens) - 1) // seq_len
    total_loss, total_tokens = 0.0, 0
    set_spike_tracking(model, True)
    for i, start in enumerate(range(0, n_windows, batch)):
        if max_batches is not None and i >= max_batches:
            break
        rows = range(start, min(start + batch, n_windows))
        windows = np.stack([tokens[r * seq_len : r * seq_len + seq_len + 1] for r in rows])
        data = torch.from_numpy(windows.astype(np.int64)).to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(data[:, :-1])
        loss = F.cross_entropy(logits.float().flatten(0, 1), data[:, 1:].flatten(), reduction="sum")
        total_loss += float(loss)
        total_tokens += data[:, 1:].numel()
    rate = spike_rate(model)
    set_spike_tracking(model, False)
    model.train()
    mean = total_loss / total_tokens
    out = {"loss": mean, "ppl": math.exp(mean)}
    if rate is not None:
        out["spike_rate"] = rate
    return out


def make_optimizer(model: nn.Module, lr: float, weight_decay: float) -> torch.optim.AdamW:
    """AdamW with weight decay on 2-D weights only, skipping parameters marked _no_weight_decay."""
    decay, no_decay = [], []
    for p in model.parameters():
        if p.ndim >= 2 and not getattr(p, "_no_weight_decay", False):
            decay.append(p)
        else:
            no_decay.append(p)
    groups = [{"params": decay, "weight_decay": weight_decay},
              {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95))


def lr_at(step: int, args: argparse.Namespace) -> float:
    """Linear warmup over the first 5 % of steps, then cosine decay to min_lr."""
    warmup = max(1, int(0.05 * args.steps))
    if step < warmup:
        return args.lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, args.steps - warmup)
    return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * progress))


def run_info() -> dict[str, str]:
    """Git commit and GPU name, logged with every run."""
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True,
                                text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    gpu = torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"
    return {"git_commit": commit, "gpu": gpu, "torch": torch.__version__}


def setup_run_dir(args: argparse.Namespace) -> Path:
    """Create runs/rf-spike-mamba3-<mode>[-smoke]-<timestamp>/ and send the log there and to stdout."""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    name = f"rf-spike-mamba3-{args.mode}{'-smoke' if args.smoke else ''}-{stamp}"
    run_dir = REPO_ROOT / "runs" / name
    run_dir.mkdir(parents=True)
    fmt = logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S")
    for handler in (logging.FileHandler(run_dir / "train.log"), logging.StreamHandler()):
        handler.setFormatter(fmt)
        log.addHandler(handler)
    log.setLevel(logging.INFO)
    return run_dir


def train(args: argparse.Namespace) -> dict[str, Any]:
    """Train one model, evaluate it on validation and test, and write the run files."""
    run_dir = setup_run_dir(args)
    config = {**vars(args), **run_info()}
    config["data_dir"] = str(args.data_dir)
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))
    log.info("run dir %s", run_dir)
    log.info("config %s", json.dumps(config))

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda")
    train_tokens = load_tokens(args.data_dir / "train.bin")
    val_tokens = load_tokens(args.data_dir / "validation.bin")
    test_tokens = load_tokens(args.data_dir / "test.bin")

    model = build_model(args, device)
    n_params = sum(p.numel() for p in model.parameters())
    log.info("mode %s, params %s, BRF layers %d", args.mode, f"{n_params:,}", len(brf_layers(model)))
    optimizer = make_optimizer(model, args.lr, args.weight_decay)
    val_batches = 5 if args.smoke else None

    history = []
    start = time.time()
    tokens_seen = 0
    model.train()
    for step in range(args.steps):
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step, args)
        inputs, targets = random_batch(train_tokens, args.batch, args.seq_len, rng, device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(inputs)
        loss = F.cross_entropy(logits.float().flatten(0, 1), targets.flatten())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        tokens_seen += inputs.numel()

        last = step + 1 == args.steps
        if (step + 1) % args.log_every == 0 or last:
            elapsed = time.time() - start
            log.info("step %d loss %.4f grad_norm %.3f lr %.2e tok/s %.0f elapsed %.0fs",
                     step + 1, loss.item(), float(grad_norm), lr_at(step, args),
                     tokens_seen / elapsed, elapsed)
        if (step + 1) % args.val_every == 0 or last:
            val = evaluate(model, val_tokens, args.seq_len, args.batch, device, val_batches)
            history.append({"step": step + 1, "train_loss": loss.item(), **val})
            log.info("step %d val %s", step + 1, json.dumps(val))

    train_time = time.time() - start
    test = evaluate(model, test_tokens, args.seq_len, args.batch, device, val_batches)
    log.info("test %s", json.dumps(test))
    metrics = {
        "mode": args.mode,
        "params": n_params,
        "train_time_s": train_time,
        "train_tokens_per_s": tokens_seen / train_time,
        "peak_memory_gb": torch.cuda.max_memory_allocated() / 1e9,
        "final_val": history[-1],
        "best_val_loss": min(h["loss"] for h in history),
        "test": test,
        "history": history,
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    log.info("train time %.0fs, peak memory %.1f GB, metrics in %s",
             train_time, metrics["peak_memory_gb"], run_dir / "metrics.json")
    return metrics


def parse_args() -> argparse.Namespace:
    """Command-line arguments; the defaults are the tiny model of the BRF test."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["brf", "dense"], default="brf")
    p.add_argument("--smoke", action="store_true", help="20 steps and short evaluations")
    p.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "wikitext2")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--n-layer", type=int, default=4)
    p.add_argument("--d-state", type=int, default=32)
    p.add_argument("--headdim", type=int, default=32)
    p.add_argument("--omega-low", type=float, default=DEFAULT_RF_ADAPTIVE_OMEGA_a)
    p.add_argument("--omega-high", type=float, default=DEFAULT_RF_ADAPTIVE_OMEGA_b)
    p.add_argument("--theta", type=float, default=DEFAULT_RF_THETA)
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--val-every", type=int, default=250)
    args = p.parse_args()
    if args.smoke:
        args.steps, args.log_every, args.val_every = 20, 5, 10
    return args


if __name__ == "__main__":
    train(parse_args())
