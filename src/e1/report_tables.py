"""Turn results/<arch>/*.csv|json into Markdown tables for report.md
(so numbers in the report are never typed by hand)."""
import json
import os

import pandas as pd

# Krishnamoorthi (2018), arXiv:1806.08342 - ImageNet top-1.
# Table 3 (PTQ, weights+activations) and Table 4 (QAT). Values as fractions in the paper.
PAPER = {
    "resnet18": {"paper_net": "ResNet-v1-50 (ImageNet)", "fp32": 75.2, "ptq_per_layer": 75.0,
                 "ptq_per_channel": 75.1, "qat_per_channel": 75.0},
    "mobilenet_v2": {"paper_net": "MobileNet-v2 1.0 224 (ImageNet)", "fp32": 71.9, "ptq_per_layer": 0.1,
                     "ptq_per_channel": 69.8, "qat_per_channel": 71.1},
}
# Table 7 (Pixel 2, single large core): float vs fixed-point CPU latency (ms)
PAPER_LAT = {"resnet18": ("ResNet-v1-50", 874, 440), "mobilenet_v2": ("MobileNet-v2", 105, 63)}


def _md(df: pd.DataFrame) -> str:
    return df.to_markdown(index=False, floatfmt=".2f")


def build(results_dir: str, archs: list[str]) -> str:
    out = ["# Auto-generated result tables\n"]
    for arch in archs:
        d = os.path.join(results_dir, arch)
        if not os.path.exists(os.path.join(d, "summary.csv")):
            continue
        S = pd.read_csv(os.path.join(d, "summary.csv"))
        A = pd.read_csv(os.path.join(d, "ptq_ablation.csv"))
        T = pd.read_csv(os.path.join(d, "qat_log.csv"))
        pt = lambda v, b="pytorch": float(S[(S.variant == v) & (S.backend == b)].top1.iloc[0])  # noqa: E731
        fp = pt("FP32")
        p = PAPER[arch]
        per_tensor = float(A[A.scheme == "per_tensor"].top1.iloc[0])
        per_ch = pt("INT8 PTQ (per-channel)")
        qat = pt("INT8 QAT")
        cmp = pd.DataFrame([
            ["FP32", p["fp32"], 0.0, fp, 0.0],
            ["INT8 PTQ per-layer/per-tensor", p["ptq_per_layer"], p["ptq_per_layer"] - p["fp32"], per_tensor, per_tensor - fp],
            ["INT8 PTQ per-channel", p["ptq_per_channel"], p["ptq_per_channel"] - p["fp32"], per_ch, per_ch - fp],
            ["INT8 QAT per-channel", p["qat_per_channel"], p["qat_per_channel"] - p["fp32"], qat, qat - fp],
        ], columns=["Setting", f"Paper top-1 ({p['paper_net']})", "Paper Δ vs FP",
                    f"Ours top-1 ({arch}, CIFAR-10)", "Ours Δ vs FP"])
        out += [f"\n## {arch}\n", "### Paper (Table 3/4) vs replication — compare the *Δ*, not absolute top-1\n",
                _md(cmp)]
        name, fl, fx = PAPER_LAT[arch]
        lat = S[S.backend == "pytorch"].set_index("variant")
        ort_ = S[S.backend == "onnxruntime"].set_index("variant")
        rows = [[f"Paper {name}, Pixel-2 1 core (TFLite)", fl, fx, fl / fx]]
        rows.append(["Ours PyTorch x86 (fbgemm), b=1, 1 thread", lat.loc["FP32", "lat_b1_t1_ms"],
                     lat.loc["INT8 PTQ (per-channel)", "lat_b1_t1_ms"],
                     lat.loc["FP32", "lat_b1_t1_ms"] / lat.loc["INT8 PTQ (per-channel)", "lat_b1_t1_ms"]])
        for v in ["INT8 PTQ ORT U8S8", "INT8 PTQ ORT S8S8", "INT8 PTQ torch->ONNX"]:
            if v in ort_.index and "FP32" in ort_.index:
                rows.append([f"Ours ORT {v}, b=1, 1 thread", ort_.loc["FP32", "lat_b1_t1_ms"],
                             ort_.loc[v, "lat_b1_t1_ms"],
                             ort_.loc["FP32", "lat_b1_t1_ms"] / ort_.loc[v, "lat_b1_t1_ms"]])
        out += ["\n### Latency claim (paper: 2–3× CPU speed-up)\n",
                _md(pd.DataFrame(rows, columns=["Setting", "FP32 ms", "INT8 ms", "Speed-up"]))]
        out += ["\n### Full benchmark (accuracy / size / median latency ms)\n", _md(S)]
        out += ["\n### PTQ ablation (calibration size, quantizer granularity)\n", _md(A)]
        out += ["\n### QAT fine-tuning log\n", _md(T)]
        W = pd.read_csv(os.path.join(d, "weight_sqnr.csv"))
        out += ["\n### Weight-quantization SQNR by layer type (median over layers)\n",
                _md(W.groupby("type")[["range_ratio_max_min", "sqnr_per_tensor_db", "sqnr_per_channel_db"]]
                    .median().reset_index())]
        st = json.load(open(os.path.join(d, "onnx_export_status.json")))
        rows = []
        for k, v in st.items():
            err = v.get("errors") or (v.get("ort_load") or {}).get("error") or v.get("error") or ""
            rows.append([k, v.get("ok"), (v.get("ort_load") or {}).get("ok", ""), str(err)[:160]])
        out += ["\n### ONNX export / ORT load status\n",
                _md(pd.DataFrame(rows, columns=["artifact", "export ok", "ORT load ok", "error"]))]
    return "\n".join(out)


def write(results_dir: str, archs: list[str]) -> str:
    md = build(results_dir, archs)
    path = os.path.join(results_dir, "report_tables.md")
    with open(path, "w") as f:
        f.write(md)
    return path
