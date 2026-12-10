"""INT8 post-training quantization (PTQ) and quantization-aware training (QAT),
PyTorch eager mode (torch.ao.quantization), x86/fbgemm backend.

Quantized (converted) models run on CPU only - this is a PyTorch constraint,
not a choice, and is itself one of the environment gaps vs. the paper (which
benchmarks TFLite on Pixel-2 ARM cores).
"""
import copy
import time

import torch
import torch.ao.quantization as tq
import torch.nn as nn
from torch.ao.quantization import (HistogramObserver, MinMaxObserver,
                                   PerChannelMinMaxObserver, QConfig)

from .train import evaluate

ENGINE = "x86"


def set_engine(engine: str = ENGINE):
    global ENGINE
    ENGINE = engine
    torch.backends.quantized.engine = engine


# --------------------------------------------------------------------------- PTQ
def ptq_qconfig(scheme: str) -> QConfig:
    """Weight/activation quantizer choices studied in the ablation.

    per_channel     : sym per-channel int8 weights + histogram (MSE-ish) activations
                      (= PyTorch x86 default; analogous to paper's 'Sym, per-channel')
    per_channel_mm  : sym per-channel weights + plain min/max activations
    per_tensor      : sym per-tensor ('per-layer') weights + min/max activations
                      (analogous to paper's per-layer column)
    """
    act_mm = MinMaxObserver.with_args(dtype=torch.quint8, reduce_range=True)
    act_hist = HistogramObserver.with_args(dtype=torch.quint8, reduce_range=True)
    w_pc = PerChannelMinMaxObserver.with_args(dtype=torch.qint8, qscheme=torch.per_channel_symmetric)
    w_pt = MinMaxObserver.with_args(dtype=torch.qint8, qscheme=torch.per_tensor_symmetric)
    if scheme == "per_channel":
        return QConfig(activation=act_hist, weight=w_pc)
    if scheme == "per_channel_mm":
        return QConfig(activation=act_mm, weight=w_pc)
    if scheme == "per_tensor":
        return QConfig(activation=act_mm, weight=w_pt)
    raise ValueError(scheme)


def ptq(fp32_model: nn.Module, calib_loader, scheme: str = "per_channel") -> nn.Module:
    """Fuse -> insert observers -> calibrate -> convert. Returns a CPU int8 model."""
    set_engine(ENGINE)
    m = copy.deepcopy(fp32_model).cpu().eval()
    m.fuse_model(is_qat=False)
    m.qconfig = ptq_qconfig(scheme)
    tq.prepare(m, inplace=True)
    with torch.no_grad():
        for x, _ in calib_loader:
            m(x)
    tq.convert(m, inplace=True)
    return m


# --------------------------------------------------------------------------- QAT
def prepare_qat_model(fp32_model: nn.Module, fused_fakequant: bool = False) -> nn.Module:
    """fused_fakequant=False -> qconfig version 0 (FakeQuantize modules, exportable to
    ONNX QDQ). version 1 uses the fused CUDA op `fused_moving_avg_obs_fake_quant`,
    which is faster to train but has NO ONNX symbolic (export fails)."""
    set_engine(ENGINE)
    m = copy.deepcopy(fp32_model).cpu().train()
    m.fuse_model(is_qat=True)
    m.qconfig = tq.get_default_qat_qconfig(ENGINE, version=1 if fused_fakequant else 0)
    tq.prepare_qat(m, inplace=True)
    return m


def convert_qat(qat_model: nn.Module) -> nn.Module:
    m = copy.deepcopy(qat_model).cpu().eval()
    return tq.convert(m, inplace=False)


def train_qat(qat_model, train_loader, test_loader, epochs: int, device: str, lr: float = 1e-3,
              freeze_observer_epoch: int | None = None, freeze_bn_epoch: int | None = None,
              eval_int8_each_epoch: bool = True, log=print) -> list[dict]:
    """Fine-tune with fake-quant in the graph (FP32 compute, no AMP).

    Following the whitepaper's recipe (Sec 3.2): fine-tune from the FP32 checkpoint
    with a small LR, then freeze BN statistics and quantizer ranges near the end.
    """
    if freeze_observer_epoch is None:
        freeze_observer_epoch = max(epochs - 1, 1)
    if freeze_bn_epoch is None:
        freeze_bn_epoch = max(epochs - 1, 1)
    qat_model.to(device)
    opt = torch.optim.SGD(qat_model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(train_loader))
    crit = nn.CrossEntropyLoss()
    hist = []
    for ep in range(epochs):
        if ep >= freeze_observer_epoch:
            qat_model.apply(tq.disable_observer)
        if ep >= freeze_bn_epoch:
            qat_model.apply(torch.ao.nn.intrinsic.qat.freeze_bn_stats)
        qat_model.train()
        t0, run_loss, n = time.time(), 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = crit(qat_model(x), y)
            loss.backward()
            opt.step()
            sched.step()
            run_loss += loss.item() * y.size(0)
            n += y.size(0)
        rec = {"epoch": ep + 1, "loss": run_loss / n, "sec": time.time() - t0,
               "fakequant_acc": evaluate(qat_model, test_loader, device)}
        if eval_int8_each_epoch:
            rec["int8_acc"] = evaluate(convert_qat(qat_model), test_loader, "cpu")
        hist.append(rec)
        log(f"[QAT] ep {ep+1}/{epochs} loss {rec['loss']:.4f} fake-quant acc "
            f"{rec['fakequant_acc']:.2f}%" + (f" | int8 acc {rec['int8_acc']:.2f}%" if 'int8_acc' in rec else ""))
    qat_model.cpu()
    return hist


# --------------------------------------------------------------------------- diagnostics
def _sqnr_db(x: torch.Tensor, xq: torch.Tensor) -> float:
    noise = (x - xq).pow(2).sum()
    return float(10 * torch.log10(x.pow(2).sum() / noise.clamp_min(1e-20)))


def weight_sqnr_table(fp32_model: nn.Module) -> list[dict]:
    """Per-layer SQNR (dB) of symmetric int8 weight quantization, per-tensor vs
    per-channel, computed on the (unfused) conv/linear weights.

    This isolates the *root cause* the whitepaper gives for per-layer collapse:
    when output channels have very different ranges (typical of depthwise convs
    in MobileNet), a single per-tensor scale wastes most of the int8 grid on the
    small channels.
    """
    rows = []
    for name, mod in fp32_model.named_modules():
        if isinstance(mod, (nn.Conv2d, nn.Linear)):
            w = mod.weight.detach().float().cpu()
            # per-tensor symmetric
            s = w.abs().max() / 127
            wq_t = torch.clamp(torch.round(w / s), -128, 127) * s
            # per-channel symmetric (axis 0)
            mx = w.abs().flatten(1).max(1).values.clamp_min(1e-12)
            sc = (mx / 127).view(-1, *([1] * (w.dim() - 1)))
            wq_c = torch.clamp(torch.round(w / sc), -128, 127) * sc
            ch_range = mx
            rows.append({
                "layer": name,
                "type": "depthwise" if isinstance(mod, nn.Conv2d) and mod.groups > 1 else type(mod).__name__,
                "out_ch": w.shape[0],
                "range_ratio_max_min": float(ch_range.max() / ch_range.min()),
                "sqnr_per_tensor_db": _sqnr_db(w, wq_t),
                "sqnr_per_channel_db": _sqnr_db(w, wq_c),
            })
    return rows


@torch.no_grad()
def output_agreement(fp32_model, int8_model, loader, max_batches: int = 20) -> dict:
    """Top-1 agreement and logit SQNR between FP32 and INT8 models on CPU."""
    fp32_model = fp32_model.cpu().eval()
    agree = total = 0
    sig = noise = 0.0
    for i, (x, _) in enumerate(loader):
        if i >= max_batches:
            break
        a, b = fp32_model(x), int8_model(x)
        agree += (a.argmax(1) == b.argmax(1)).sum().item()
        total += x.size(0)
        sig += a.pow(2).sum().item()
        noise += (a - b).pow(2).sum().item()
    import math
    return {"top1_agreement_pct": 100 * agree / total,
            "logit_sqnr_db": 10 * math.log10(sig / max(noise, 1e-20))}
