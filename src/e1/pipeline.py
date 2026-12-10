"""End-to-end E1 pipeline: FP32 -> PTQ (ablations) -> QAT -> ONNX/ORT -> benchmark.

Every phase writes JSON/CSV into results/<arch>/ so the report tables can be
regenerated from files (no copy-pasting numbers by hand).
"""
import json
import os
from dataclasses import asdict, dataclass, field

import pandas as pd
import torch
import torch.ao.quantization as tq

from . import data as D
from . import deploy as X
from . import quant as Q
from .models import build_model
from .train import evaluate, train_fp32
from .utils import env_audit, file_size_mb, set_seed, state_dict_size_mb


@dataclass
class Config:
    arch: str = "resnet18"
    epochs: int = 20
    batch_size: int = 256
    lr: float = 0.1
    qat_epochs: int = 5
    qat_batch_size: int = 128        # fake-quant keeps extra activation copies -> more memory
    qat_lr: float = 1e-3
    calib_sizes: list = field(default_factory=lambda: [64, 256, 1024, 4096])
    calib_default: int = 1024
    seed: int = 42
    data_root: str = "./data"
    results_dir: str = "./results"
    ckpt_dir: str = "./checkpoints"
    num_workers: int = 2
    fake_data: bool = False           # CPU smoke test without CIFAR download
    bench_iters: int = 50
    bench_warmup: int = 10
    bench_batches: list = field(default_factory=lambda: [1, 32])
    eval_int8_each_qat_epoch: bool = True

    @property
    def out(self):
        p = os.path.join(self.results_dir, self.arch)
        os.makedirs(p, exist_ok=True)
        return p

    @property
    def ckpt(self):
        os.makedirs(self.ckpt_dir, exist_ok=True)
        return os.path.join(self.ckpt_dir, self.arch)


def _dump(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)


def _device():
    return "cuda" if torch.cuda.is_available() else "cpu"


class E1Runner:
    def __init__(self, cfg: Config, log=print):
        self.cfg, self.log = cfg, log
        set_seed(cfg.seed)
        Q.set_engine("x86" if "x86" in torch.backends.quantized.supported_engines else "fbgemm")
        self.train_ds, self.calib_ds, self.test_ds = D.get_datasets(cfg.data_root, cfg.fake_data)
        mk = lambda ds, bs, sh: D.make_loader(ds, bs, sh, cfg.seed, cfg.num_workers)  # noqa: E731
        self.train_loader = mk(self.train_ds, cfg.batch_size, True)
        self.qat_loader = mk(self.train_ds, cfg.qat_batch_size, True)
        self.test_loader = mk(self.test_ds, 500, False)
        self.calib_loader = lambda n: mk(D.calib_subset(self.calib_ds, n, cfg.seed), 64, False)
        self.rows = []          # summary table rows
        self.fp32 = self.ptq_model = self.qat_model = self.qat_int8 = None
        _dump(asdict(cfg), os.path.join(cfg.out, "config.json"))

    # ------------------------------------------------------------- phase 1
    def audit(self):
        info = env_audit(os.path.join(self.cfg.out, "env.json"))
        self.threads_all = info["cpu_count"] or 1
        return info

    # ------------------------------------------------------------- phase 2-3: FP32
    def train(self, force: bool = False):
        cfg, dev = self.cfg, _device()
        path = cfg.ckpt + "_fp32.pth"
        self.fp32 = build_model(cfg.arch)
        if os.path.exists(path) and not force:
            self.fp32.load_state_dict(torch.load(path, map_location="cpu"))
            self.log(f"[FP32] loaded checkpoint {path}")
        else:
            hist = train_fp32(self.fp32, self.train_loader, self.test_loader, cfg.epochs, dev,
                              lr=cfg.lr, log=self.log)
            torch.save(self.fp32.state_dict(), path)
            pd.DataFrame(hist).to_csv(os.path.join(cfg.out, "fp32_train_log.csv"), index=False)
        self.fp32.cpu().eval()
        acc = evaluate(self.fp32, self.test_loader, "cpu")
        self.fp32_acc = acc
        self.log(f"[FP32] test top-1 (CPU) = {acc:.2f}%")
        return acc

    # ------------------------------------------------------------- PTQ + ablation
    def run_ptq(self):
        cfg = self.cfg
        rows = []
        sizes = sorted(set(cfg.calib_sizes) | {cfg.calib_default})  # main PTQ model must exist
        grid = [("per_channel", n) for n in sizes]
        grid += [("per_channel_mm", cfg.calib_default), ("per_tensor", cfg.calib_default)]
        for scheme, n in grid:
            set_seed(cfg.seed)
            m = Q.ptq(self.fp32, self.calib_loader(n), scheme)
            acc = evaluate(m, self.test_loader, "cpu")
            agr = Q.output_agreement(self.fp32, m, self.test_loader, max_batches=4)
            rows.append({"scheme": scheme, "calib_images": n, "top1": acc,
                         "drop_vs_fp32": self.fp32_acc - acc, **agr})
            self.log(f"[PTQ] {scheme:15s} calib={n:5d} top-1 {acc:.2f}% "
                     f"(drop {self.fp32_acc-acc:+.2f}) agree {agr['top1_agreement_pct']:.1f}%")
            if scheme == "per_channel" and n == cfg.calib_default:
                self.ptq_model = m
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(cfg.out, "ptq_ablation.csv"), index=False)
        return df

    def weight_sqnr(self):
        df = pd.DataFrame(Q.weight_sqnr_table(self.fp32))
        df.to_csv(os.path.join(self.cfg.out, "weight_sqnr.csv"), index=False)
        return df

    # ------------------------------------------------------------- QAT
    def run_qat(self):
        cfg = self.cfg
        set_seed(cfg.seed)
        self.qat_model = Q.prepare_qat_model(self.fp32)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        hist = Q.train_qat(self.qat_model, self.qat_loader, self.test_loader, cfg.qat_epochs,
                           _device(), lr=cfg.qat_lr,
                           eval_int8_each_epoch=cfg.eval_int8_each_qat_epoch, log=self.log)
        self.qat_int8 = Q.convert_qat(self.qat_model)
        df = pd.DataFrame(hist)
        if torch.cuda.is_available():
            df["max_vram_gb"] = torch.cuda.max_memory_allocated() / 1e9
        df.to_csv(os.path.join(cfg.out, "qat_log.csv"), index=False)
        torch.save(self.qat_int8.state_dict(), cfg.ckpt + "_qat_int8.pth")
        return df

    # ------------------------------------------------------------- deploy + bench
    def export_all(self):
        """Export every deployable variant to ONNX and record what fails and why."""
        cfg = self.cfg
        d = cfg.ckpt + "_onnx"
        os.makedirs(d, exist_ok=True)
        P = lambda n: os.path.join(d, n)  # noqa: E731
        st, paths = {}, {}
        calib = lambda: self.calib_loader(cfg.calib_default)  # noqa: E731

        # (a) FP32 graph
        st["fp32"] = X.export_onnx(self.fp32, P("fp32.onnx"), log=self.log)
        if st["fp32"]["ok"]:
            paths["FP32"] = P("fp32.onnx")
            # (b) ONNX Runtime static PTQ - S8S8 vs U8S8 (kernel-path ablation)
            for act, label in [("s8", "INT8 PTQ ORT S8S8"), ("u8", "INT8 PTQ ORT U8S8")]:
                out = P(f"int8_ort_ptq_{act}s8.onnx")
                try:
                    X.ort_quantize_static(P("fp32.onnx"), out, calib(), act_type=act)
                    st[label] = {"ok": True}
                    paths[label] = out
                except Exception as e:  # noqa: BLE001
                    st[label] = {"ok": False, "error": f"{type(e).__name__}: {e}"[:300]}
        # (c) PyTorch-converted INT8 models -> ONNX (QDQ graph emitted by the exporter)
        for label, m, fn in [("INT8 PTQ torch->ONNX", self.ptq_model, "int8_ptq_torch.onnx"),
                             ("INT8 QAT torch->ONNX", self.qat_int8, "int8_qat_torch.onnx")]:
            st[label] = X.export_onnx(m, P(fn), log=self.log)
            if st[label]["ok"]:
                chk = X.ort_try_load(P(fn))
                st[label]["ort_load"] = chk
                if chk["ok"]:
                    paths[label] = P(fn)
        # (d) Diagnostic: fake-quant QAT graph exported directly
        qm = self.qat_model.cpu().eval()
        qm.apply(tq.disable_observer)  # observers must be off or tracing emits aten::copy
        st["qat_fakequant_raw"] = X.export_onnx(qm, P("qat_fakequant_raw.onnx"), log=self.log)
        if st["qat_fakequant_raw"]["ok"]:
            st["qat_fakequant_raw"]["ort_load"] = X.ort_try_load(P("qat_fakequant_raw.onnx"))
            n = X.fix_scalar_qparams(P("qat_fakequant_raw.onnx"), P("qat_fakequant_fixed.onnx"))
            chk = X.ort_try_load(P("qat_fakequant_fixed.onnx"))
            st["qat_fakequant_fixed"] = {"ok": chk["ok"], "tensors_fixed": n, "ort_load": chk}
            if chk["ok"]:
                paths["INT8 QAT fake-quant->ONNX (fixed)"] = P("qat_fakequant_fixed.onnx")
        # (e) Diagnostic: fused fake-quant op (qconfig v1) is not exportable
        fused = Q.prepare_qat_model(self.fp32, fused_fakequant=True)
        with torch.no_grad():
            fused(next(iter(calib()))[0])
        fused.eval().apply(tq.disable_observer)
        st["qat_fused_op_v1"] = X.export_onnx(fused, P("qat_fused_v1.onnx"), log=self.log)
        _dump(st, os.path.join(cfg.out, "onnx_export_status.json"))
        self.onnx_paths, self.export_status = paths, st
        return st

    def deploy_and_bench(self):
        cfg, out = self.cfg, self.cfg.out
        threads = sorted({1, getattr(self, "threads_all", os.cpu_count() or 1)})
        if not hasattr(self, "onnx_paths"):
            self.export_all()
        variants = [("FP32", "pytorch", self.fp32, None),
                    ("INT8 PTQ (per-channel)", "pytorch", self.ptq_model, None),
                    ("INT8 QAT", "pytorch", self.qat_int8, None)]
        variants += [(k, "onnxruntime", None, p) for k, p in self.onnx_paths.items()]

        rows = []
        for name, backend, model, path in variants:
            if backend == "pytorch":
                acc = self.fp32_acc if name == "FP32" else evaluate(model, self.test_loader, "cpu")
                size = state_dict_size_mb(model)
            else:
                acc = X.ort_evaluate(path, self.test_loader)
                size = file_size_mb(path)
            r = {"variant": name, "backend": backend, "top1": round(acc, 2), "size_mb": round(size, 2)}
            for b in cfg.bench_batches:
                for t in threads:
                    if backend == "pytorch":
                        lat = X.torch_latency(model, b, t, cfg.bench_warmup, cfg.bench_iters)
                    else:
                        lat = X.ort_latency(path, b, t, cfg.bench_warmup, cfg.bench_iters)
                    r[f"lat_b{b}_t{t}_ms"] = round(lat["median_ms"], 3)
            rows.append(r)
            self.log(f"[BENCH] {name:34s} {backend:11s} top-1 {acc:6.2f}%  size {size:6.2f} MB  " +
                     "  ".join(f"{k}={v}" for k, v in r.items() if k.startswith("lat_")))
        df = pd.DataFrame(rows)
        # speed-up / compression vs FP32 of the same backend
        for backend in df.backend.unique():
            base = df[(df.backend == backend) & (df.variant == "FP32")]
            if len(base):
                sel = df.backend == backend
                for c in [c for c in df.columns if c.startswith("lat_")]:
                    df.loc[sel, c.replace("lat_", "speedup_").replace("_ms", "")] = \
                        (base[c].values[0] / df.loc[sel, c]).round(2)
                df.loc[sel, "compression"] = (base["size_mb"].values[0] / df.loc[sel, "size_mb"]).round(2)
        df.to_csv(os.path.join(out, "summary.csv"), index=False)
        return df

    # ------------------------------------------------------------- all
    def run_all(self):
        self.audit()
        self.train()
        self.weight_sqnr()
        self.run_ptq()
        self.run_qat()
        self.export_all()
        return self.deploy_and_bench()
