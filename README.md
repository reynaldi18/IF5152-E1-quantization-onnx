# IF5152 Reproducibility Project — Track E1: Quantization & ONNX

**Student:** Reynaldi Pamungkas (NIM 23525040) · **Course:** IF5152 Deep Learning for Computer Vision, ITB

**Target paper:** R. Krishnamoorthi, *Quantizing deep convolutional networks for efficient inference: A whitepaper*, arXiv:1806.08342, 2018.
Replicated claims: Table 3 (PTQ per-layer vs per-channel), Table 4 (QAT vs PTQ), the ~4× model-size reduction, and the 2–3× CPU speed-up (Table 7 / §1).

**What this repo does:** ResNet-18 and MobileNetV2 (CIFAR-10 variants) → FP32 vs INT8 PTQ vs INT8 QAT (PyTorch eager, x86 backend) → ONNX export → ONNX Runtime CPU benchmark of accuracy, size, and latency. The ablations cover:

- calibration-set size;
- per-channel vs per-tensor quantization;
- ORT S8S8 vs U8S8 kernels;
- export paths: which ones work and why the others fail.

The report is in [`report.md`](report.md).

## Repository layout

```
notebooks/E1_quantization_onnx.ipynb   # main Colab notebook (run top to bottom, outputs saved)
src/e1/
  models.py        # quantizable ResNet-18 / MobileNetV2 adapted to 32x32
  data.py          # CIFAR-10 loaders, seeded calibration subset
  train.py         # FP32 training (AMP, OneCycle) + evaluation
  quant.py         # PTQ (3 quantizer schemes), QAT, weight-SQNR + output-agreement diagnostics
  deploy.py        # ONNX export, ORT static quantization, ORT/PyTorch latency benchmarks
  pipeline.py      # E1Runner: phases that write results/<arch>/*.csv|json
  plots.py         # figures -> results/figures/
  report_tables.py # results -> results/report_tables.md (paper vs ours tables)
scripts/run_e1.py  # CLI reproduction of the whole pipeline
results/           # CSV/JSON/figures from the graded Colab run (small, committed)
report.md          # Reproducibility & failure-analysis report
```

## Reproduce

**Colab (T4):** open `notebooks/E1_quantization_onnx.ipynb`, set `REPO` in the first cell, add a `GH_TOKEN` secret (or upload the repo zip), then *Run all*. Expect ~35–45 min per architecture.

**CLI (same code path):**

```bash
pip install -r requirements.txt
python scripts/run_e1.py --arch resnet18     --epochs 20 --qat-epochs 5 --seed 42
python scripts/run_e1.py --arch mobilenet_v2 --epochs 20 --qat-epochs 5 --seed 42
python scripts/run_e1.py --plots-only --archs resnet18 mobilenet_v2
python -c "import sys; sys.path.insert(0,'src'); from e1.report_tables import write; print(write('results',['resnet18','mobilenet_v2']))"
```

**CPU smoke test** (~2 min, no dataset download):

```bash
python scripts/run_e1.py --fake-data --epochs 1 --qat-epochs 1 --bench-iters 5 --num-workers 0 --results-dir /tmp/smoke
```

**Determinism:** the seed is fixed (`--seed 42`), cuDNN runs in deterministic mode, and the DataLoader/calibration subsets are seeded. CPU latency numbers depend on the host CPU. Check `results/<arch>/env.json`, which records the CPU model, core count, and the AVX512-VNNI flag.

## Results

Headline numbers on CIFAR-10. Full tables are in `results/report_tables.md`; the analysis is in `report.md`.

| | ResNet-18 | MobileNetV2 |
|---|---|---|
| FP32 top-1 | 92.42% | 90.93% |
| INT8 PTQ per-channel / per-tensor | 92.40% / 92.52% | 90.94% / 90.71% |
| INT8 QAT | 92.49% | 90.94% |
| Size FP32 → INT8 | 44.8 → 11.3 MB (3.96×) | 9.2 → 2.7 MB (3.45×) |
| CPU speed-up INT8 vs FP32 (PyTorch, b=1, 1 thread) | 1.92× | 2.09× |

**About `results/`:** the Colab runtime was reset before the original `results/` folder was zipped. Every file was therefore recovered from the outputs saved in the executed notebook:

- CSV tables were re-parsed from the rendered Markdown tables (2-decimal precision).
- Figures were extracted from the embedded PNGs.
- `env.json` and the training logs were taken from the printed cell output.

Per-layer SQNR values are available as figures and per-type medians only.

## Weights

Checkpoints and ONNX files are not committed because of GitHub's 100 MB limit. They are on Google Drive: https://drive.google.com/drive/folders/1tvf4FUo6-NEf5Q4jq4S2Hb-SYlnoUrgw?usp=sharing (`<arch>_fp32.pth`, `<arch>_qat_int8.pth`, and the `<arch>_onnx/` folders with all exported ONNX models).

## AI-tool usage

AI coding assistants were used for this project. Section 5 of `report.md` audits that usage.
