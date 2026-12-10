"""Figures for the report (read from results/<arch>/*.csv)."""
import os

import matplotlib.pyplot as plt
import pandas as pd


def make_all(results_dir: str, archs: list[str]) -> list[str]:
    saved = []
    fig_dir = os.path.join(results_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    # 1) Accuracy vs latency (batch 1, 1 thread) - one panel per arch, legend not labels
    present = [a for a in archs if os.path.exists(os.path.join(results_dir, a, "summary.csv"))]
    if present:
        fig, axes = plt.subplots(1, len(present), figsize=(6 * len(present), 4.2), squeeze=False)
        for ax, arch in zip(axes[0], present):
            df = pd.read_csv(os.path.join(results_dir, arch, "summary.csv"))
            col = "lat_b1_t1_ms"
            for i, r in df.iterrows():
                ax.scatter(r[col], r.top1, marker="o" if r.backend == "pytorch" else "s", s=60,
                           color=plt.cm.tab10(i % 10), label=f"{r.variant} [{r.backend}]")
            ax.set_xscale("log")
            ax.set_xlabel("CPU latency, batch=1, 1 thread (ms, median, log)")
            ax.set_ylabel("CIFAR-10 top-1 (%)")
            ax.set_title(f"{arch}: accuracy vs latency")
            ax.grid(alpha=.3, which="both")
            ax.legend(fontsize=6, loc="best")
        f = os.path.join(fig_dir, "acc_vs_latency.png")
        fig.tight_layout(); fig.savefig(f, dpi=160); plt.close(fig); saved.append(f)

    for arch in archs:
        d = os.path.join(results_dir, arch)
        # 2) calibration-size ablation
        p = os.path.join(d, "ptq_ablation.csv")
        if os.path.exists(p):
            df = pd.read_csv(p)
            pc = df[df.scheme == "per_channel"]
            fig, ax = plt.subplots(figsize=(7, 3.4))
            ax.plot(pc.calib_images, pc.top1, "o-", label="per-channel (histogram act.)")
            for s, m in [("per_channel_mm", "^"), ("per_tensor", "x")]:
                sub = df[df.scheme == s]
                ax.scatter(sub.calib_images, sub.top1, marker=m, s=60, label=s)
            fp = pd.read_csv(os.path.join(d, "summary.csv")).query("variant=='FP32' and backend=='pytorch'").top1 \
                if os.path.exists(os.path.join(d, "summary.csv")) else None
            if fp is not None and len(fp):
                ax.axhline(fp.values[0], ls="--", c="gray", label="FP32")
            ax.set_xscale("log"); ax.set_xlabel("# calibration images"); ax.set_ylabel("top-1 (%)")
            ax.set_title(f"{arch}: PTQ calibration ablation"); ax.grid(alpha=.3)
            ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0))  # outside: never hides points
            f = os.path.join(fig_dir, f"{arch}_ptq_ablation.png")
            fig.tight_layout(); fig.savefig(f, dpi=160); plt.close(fig); saved.append(f)
        # 3) QAT curve
        p = os.path.join(d, "qat_log.csv")
        if os.path.exists(p):
            df = pd.read_csv(p)
            fig, ax = plt.subplots(figsize=(5, 3.4))
            ax.plot(df.epoch, df.fakequant_acc, "o-", label="fake-quant (GPU)")
            if "int8_acc" in df:
                ax.plot(df.epoch, df.int8_acc, "s-", label="converted INT8 (CPU)")
            ax.set_xlabel("QAT epoch"); ax.set_ylabel("top-1 (%)"); ax.set_title(f"{arch}: QAT fine-tuning")
            ax.legend(fontsize=7); ax.grid(alpha=.3)
            f = os.path.join(fig_dir, f"{arch}_qat_curve.png")
            fig.tight_layout(); fig.savefig(f, dpi=160); plt.close(fig); saved.append(f)
        # 4) per-layer weight SQNR
        p = os.path.join(d, "weight_sqnr.csv")
        if os.path.exists(p):
            df = pd.read_csv(p)
            fig, ax = plt.subplots(figsize=(7, 3.4))
            x = range(len(df))
            ax.plot(x, df.sqnr_per_tensor_db, ".-", label="per-tensor")
            ax.plot(x, df.sqnr_per_channel_db, ".-", label="per-channel")
            dw = df.index[df.type == "depthwise"]
            if len(dw):
                ax.scatter(dw, df.loc[dw, "sqnr_per_tensor_db"], c="red", s=14, zorder=3, label="depthwise")
            ax.set_xlabel("layer index"); ax.set_ylabel("weight SQNR (dB)")
            ax.set_title(f"{arch}: int8 weight quantization SQNR per layer"); ax.legend(fontsize=7); ax.grid(alpha=.3)
            f = os.path.join(fig_dir, f"{arch}_weight_sqnr.png")
            fig.tight_layout(); fig.savefig(f, dpi=160); plt.close(fig); saved.append(f)
        # 5) size bars
        p = os.path.join(d, "summary.csv")
        if os.path.exists(p):
            df = pd.read_csv(p)
            fig, ax = plt.subplots(figsize=(7, 4.2))
            labels = [f"{v} [{'PT' if b == 'pytorch' else 'ORT'}]" for v, b in zip(df.variant, df.backend)]
            bars = ax.bar(range(len(df)), df.size_mb)
            ax.bar_label(bars, fmt="%.1f", fontsize=7)
            ax.set_xticks(range(len(df))); ax.set_xticklabels(labels, fontsize=7, rotation=35, ha="right")
            ax.set_ylabel("model size (MB)"); ax.set_title(f"{arch}: serialized size")
            f = os.path.join(fig_dir, f"{arch}_size.png")
            fig.tight_layout(); fig.savefig(f, dpi=160); plt.close(fig); saved.append(f)
    return saved
