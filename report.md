# Reproducibility & Failure-Analysis Report — Track E1: Quantization and ONNX

**Reynaldi Pamungkas — NIM 23525040 — IF5152 Deep Learning for Computer Vision, ITB**
Repository: https://github.com/reynaldi18/IF5152-E1-quantization-onnx · Notebook (with saved outputs): `notebooks/E1_quantization_onnx.ipynb` · Seed: 42 · All numbers below are taken from `results/` (auto-generated tables in `results/report_tables.md`).

---

## 1. Paper claim summary

**Paper.** R. Krishnamoorthi, *Quantizing deep convolutional networks for efficient inference: A whitepaper*, arXiv:1806.08342, 2018. The paper uses TensorFlow / TFLite with ImageNet-pretrained models.

| Claim | Source | Paper numbers (ImageNet top-1 / Pixel-2 ms) |
|---|---|---|
| C1. 8-bit PTQ with per-channel weights and per-layer activations stays within ~2% of FP32. | §1, Table 3 | ResNet-v1-50 75.2 → 75.1; MobileNet-v2 71.9 → 69.8 |
| C2. Per-layer weight quantization collapses for MobileNet-v2 but not for ResNet. | Table 3 | MobileNet-v2 71.9 → **0.1**; ResNet-v1-50 75.2 → 75.0 |
| C3. QAT recovers most of the PTQ loss. | Table 4 | MobileNet-v2 per-channel: 69.8 (PTQ) → 71.1 (QAT); ResNet-v1-50 stays at 75.0 |
| C4. 8-bit weights give a ~4× smaller model. | §1 | — |
| C5. Quantized inference is 2–3× faster on CPU. | §1, Table 7 | ResNet-v1-50 874 → 440 ms (1.99×); MobileNet-v2 105 → 63 ms (1.67×) |

**Our scaled-down setting.**
- *Data and models:* CIFAR-10 (32×32), trained from scratch for 20 epochs (SGD + Nesterov, OneCycle with max lr 0.1, wd 5e-4, batch 256, AMP on a T4).
- *Models:* ResNet-18 stands in for ResNet-v1-50; MobileNetV2 1.0 is used as itself.
- *CIFAR adaptations:* a 3×3 stride-1 stem without max-pool for ResNet, and two early strides removed for MobileNetV2.
- *FP32 baselines:* ResNet-18 **92.42%**, MobileNetV2 **90.93%** (`fp32_train_log.csv`).
- *Quantization:* PyTorch eager mode, x86 backend. PTQ is calibrated on 64–4096 training images. QAT runs 5 epochs (SGD lr 1e-3, cosine schedule), freezing observers and BN statistics in the last epoch, following the paper's §3.2 recipe.
- *Deployment:* ONNX export, then ONNX Runtime on CPU.

Because the dataset and models differ from the paper, **we compare accuracy changes relative to FP32 (Δ) rather than absolute top-1.**

## 2. Environment and implementation gap analysis

Measured values come from `results/*/env.json` and `results/pip_freeze.txt`.

| Item | Paper | Ours | Consequence |
|---|---|---|---|
| Training HW | not reported | Tesla T4 15 GB, CUDA 13.0, driver 580.82 | ~28 s/epoch ResNet-18, ~30 s/epoch MobileNetV2; QAT peak VRAM 1.54 / 3.69 GB |
| INT8 inference HW | Pixel-2, 1 big ARM core | Colab VM: Intel Xeon @ 2.00 GHz (Skylake-SP, model 85), **2 vCPU = 1 physical core + hyper-thread**, AVX-512F/BW but **no AVX512-VNNI** | Only latency *ratios* are comparable. The "2-thread" numbers share one physical core and are noisy, so we report 1-thread latency as primary. The missing VNNI matters for ORT (§3.3) |
| Framework | TensorFlow / TFLite | PyTorch 2.14.1+cu130 (`torch.ao` eager, x86/fbgemm), ONNX 1.23.2, ONNX Runtime 1.32.0 | Different kernels and fusion rules. PyTorch can run INT8 **only on CPU**, never on the T4 |
| Data | ImageNet 224² | CIFAR-10 32² | Smaller activations and easier task; quantization is expected to be *easier* |
| Models | pretrained ResNet-v1-50, MobileNet-v2 | ResNet-18, MobileNetV2 trained here | Different weight statistics (see §4.1) |
| Activation quantizer | asymmetric uint8, 8-bit | quint8 with `reduce_range=True` (**7-bit**, the PyTorch x86 default) | Slight extra noise compared with the paper |
| Per-layer weights | asymmetric per-layer | symmetric per-tensor, min/max | Same failure mechanism: one scale per layer |
| Undocumented in paper | calibration-set size, exact QAT LR/epochs | ablated (§4.2) / chosen as above | — |

## 3. Replication results

### 3.1 Accuracy (C1–C3)

| Setting | Paper Δ (ResNet-v1-50) | **Ours Δ (ResNet-18)** | Paper Δ (MobileNet-v2) | **Ours Δ (MobileNetV2)** |
|---|---:|---:|---:|---:|
| INT8 PTQ, per-layer / per-tensor | −0.20 | **+0.10** (92.52) | **−71.80** | **−0.22** (90.71) |
| INT8 PTQ, per-channel | −0.10 | **−0.02** (92.40) | −2.10 | **+0.01** (90.94) |
| INT8 QAT, per-channel | −0.20 | **+0.07** (92.49) | −0.80 | **+0.01** (90.94) |

Δ is in percentage points vs FP32; absolute top-1 is in brackets. Per-channel uses 1024 calibration images.

- **C1 — replicated.** Per-channel PTQ is within ±0.02 pp of FP32 for both networks, far inside the paper's 2% band. FP32 vs INT8 top-1 agreement is 99.6% for ResNet-18 and 98.5% for MobileNetV2 (`ptq_ablation.csv`).
- **C2 — not reproduced for MobileNetV2 (negative result); the ResNet half is consistent.** Per-tensor PTQ only costs MobileNetV2 0.22 pp instead of collapsing to chance. The root cause is analysed in §4.1: our weights do not have the extreme per-channel range spread that the paper identifies as the cause.
- **C3 — consistent, but untestable in its strong form.** QAT matches FP32 for both networks (+0.07 / +0.01 pp). With PTQ already lossless there is no gap for QAT to close, so we cannot confirm the paper's 69.8 → 71.1 recovery. The changes are within epoch-to-epoch noise (±0.1 pp; Fig. 3).

### 3.2 Size and latency (C4, C5)

![Accuracy vs latency](results/figures/acc_vs_latency.png)
*Fig. 1 — top-1 vs CPU latency (batch 1, 1 thread, median of 50 runs). Circles are PyTorch; squares are ONNX Runtime.*

| Model | Backend / variant | FP32 ms | INT8 ms | Speed-up | INT8 top-1 |
|---|---|---:|---:|---:|---:|
| ResNet-v1-50 (paper) | TFLite, Pixel-2 | 874 | 440 | 1.99× | — |
| ResNet-18 | PyTorch x86, PTQ | 22.27 | 11.62 | **1.92×** | 92.40 |
| ResNet-18 | ORT, PTQ torch→ONNX | 13.21 | 7.57 | **1.74×** | 92.44 |
| ResNet-18 | ORT, QAT torch→ONNX | 13.21 | 7.09 | **1.86×** | 92.58 |
| MobileNet-v2 (paper) | TFLite, Pixel-2 | 105 | 63 | 1.67× | — |
| MobileNetV2 | PyTorch x86, PTQ | 15.10 | 7.21 | **2.09×** | 90.94 |
| MobileNetV2 | ORT, PTQ torch→ONNX | 2.31 | 2.32 | **1.00×** | 90.78 |

These are 1-thread, batch-1 numbers. The full grid (batch 1/32 × 1/2 threads) is in `results/*/summary.csv`.

- **C4 — replicated for ResNet-18, partially for MobileNetV2.**
  - ResNet-18 shrinks 44.77 → 11.31 MB (**3.96×**).
  - MobileNetV2 only shrinks 9.19 → 2.66 MB (**3.45×**). On a 2.2 M-parameter model, the FP32 biases and per-channel scale/zero-point tensors are a larger share of the file.
- **C5 — replicated *within a backend*, but the baseline matters more than the bit-width.**
  - PyTorch INT8 gives 1.9–2.1× at batch 1, matching the paper's 1.67–1.99×. At batch 32 ResNet-18 only gets 1.31× while MobileNetV2 gets 2.39×.
  - In ONNX Runtime, the FP32 MobileNetV2 already runs in 2.31 ms, **6.5× faster than PyTorch FP32 and 3× faster than PyTorch INT8**. INT8 adds nothing there (1.00×). A tiny depthwise model at 32×32 is dominated by per-operator and quantize/dequantize overhead, not by MAC throughput.
  - For a deployment decision, the runtime choice (eager PyTorch vs ORT) is worth more than INT8 for MobileNetV2. For ResNet-18, INT8 still gives a real ~1.8× on top of ORT.

### 3.3 Root-cause analysis of what did not reproduce or behaved unexpectedly

**F1 — ORT static PTQ: on this CPU you either lose ~1.2 pp of accuracy or lose the speed-up.**

| Variant (ORT, batch 1, 1 thread) | ResNet-18 top-1 / ms | MobileNetV2 top-1 / ms |
|---|---|---|
| FP32 | 92.42 / 13.21 | 90.93 / 2.31 |
| ORT PTQ **S8S8** (int8 act., int8 w, MinMax) | 92.44 / **20.57 (0.64×)** | 89.87 / 3.62 (0.64×) |
| ORT PTQ **U8S8** (uint8 act., int8 w, MinMax) | **91.20 (−1.22)** / 7.30 (1.81×) | **89.76 (−1.17)** / 2.39 |
| PyTorch-quantized → ONNX (7-bit act., histogram) | 92.44 / 7.57 (1.74×) | 90.78 / 2.32 |

- *Speed evidence:* S8S8 is **slower than FP32** on both networks. U8S8 runs at the speed of the PyTorch-converted model. This matches the x86 integer kernel layout (unsigned × signed 8-bit, VPMADDUBSW). Signed activations force a slower path.
- *Accuracy evidence:*
  - U8S8 loses 1.2 pp on **both** networks. S8S8 is lossless on ResNet-18.
  - The PyTorch-converted model has the same U8S8 kernel layout and is lossless, but it uses `reduce_range` (7-bit activations).
  - The Colab CPU has **no AVX512-VNNI** (`env.json`). On non-VNNI x86, VPMADDUBSW accumulates pairs of u8×s8 products into a saturating int16. With full 8-bit activations and weights that sum can overflow. `reduce_range` exists precisely to avoid this.
  - *Conclusion:* the most likely root cause of the U8S8 drop is **int16 saturation on a non-VNNI CPU**. This also explains why the issue did not show up in the paper's ARM/TFLite setting.
- *Open part:* MobileNetV2 also loses 1.06 pp with S8S8, which saturation cannot explain. Two candidates remain:
  - ORT's plain **MinMax** calibration — though PyTorch's MinMax variant only loses 0.18 pp (`per_channel_mm`).
  - Extra per-tensor quantization of nodes that PyTorch leaves in float.
- *Next experiments (not run because of time):* `ort_quantize_static(..., act_type="u8", reduce_range=True)` and `method="entropy"/"percentile"`. Both are already supported in `src/e1/deploy.py`.
- *Practical fix:* quantize in PyTorch and export the converted model (the "torch→ONNX" rows). This was the Pareto-best ResNet-18 variant: **92.58% at 7.09 ms**.

**F2 — The default PyTorch QAT configuration cannot be exported to ONNX.**
- `get_default_qat_qconfig("x86")` (version 1) inserts the fused op `aten::fused_moving_avg_obs_fake_quant`.
- The export fails with *UnsupportedOperatorError … to ONNX opset version 17 is not supported*. The dynamo exporter also fails (`onnx_export_status.csv`, row `qat_fused_op_v1`, reproduced on Colab for both networks).
- *Fix:* the version-0 qconfig (separate `FakeQuantize` modules). Observers must also be disabled before tracing; otherwise their in-place min/max update is traced as `aten::copy` and the export fails.

**F3 — Exporting the fake-quant graph "works", but it is not a deployable INT8 model.**
- The QAT fake-quant graph exports, loads in ORT 1.32, and is accurate (92.45 / 90.88).
- But it keeps FP32 weights plus explicit BatchNorm: **44.87 MB** and **21.56 ms**, 0.61× the speed of FP32.
- Only *converting first and then exporting* produces a real integer graph.
- *Version-dependent detail:* in our development environment (ONNX Runtime 1.29) the same raw graph failed to load with *"Scale and Zero-point must be a scalar"*, because the exporter writes per-tensor qparams as shape-[1] tensors. `fix_scalar_qparams()` works around it. With ORT 1.32 on Colab the raw graph loads directly, so this was a runtime bug that has since been fixed, not a modelling issue.

## 4. Diagnostic and ablation study

### 4.1 Why per-tensor quantization did not collapse MobileNetV2 (root cause of C2)

![MobileNetV2 weight SQNR](results/figures/mobilenet_v2_weight_sqnr.png)
*Fig. 2 — per-layer SQNR of symmetric INT8 weights, one scale per tensor vs one per output channel. Red dots are depthwise layers.*

| Model / layer type | median max/min channel-range ratio | SQNR per-tensor | SQNR per-channel |
|---|---:|---:|---:|
| ResNet-18 conv | 1.90 | 38.7 dB | 41.8 dB |
| MobileNetV2 conv (1×1) | 2.37 | 40.1 dB | 43.7 dB |
| MobileNetV2 **depthwise** | **3.84** | **42.9 dB** | 48.3 dB |

The paper attributes the MobileNet collapse to depthwise layers whose per-channel weight ranges differ widely, a spread it links to folding BatchNorm into the weights. In our network the median depthwise range ratio is only **3.8×**. Per-tensor quantization costs about 5 dB of SQNR, but every layer stays above 38 dB, which is still ~6-bit-effective. That is why per-tensor PTQ only loses 0.22 pp; logit SQNR drops from 27.0 to 23.9 dB (`ptq_ablation.csv`). The mechanism is present (per-channel is better everywhere) but far too weak to cause a collapse. The difference most plausibly comes from training: short from-scratch CIFAR training with weight decay 5e-4, versus long ImageNet training, ends with tightly regularised weights. *Testable prediction:* training without weight decay, or with ReLU6 and a larger LR, should increase the range ratio and the per-tensor drop.

### 4.2 Calibration-set size and activation observer

![ResNet-18 calibration ablation](results/figures/resnet18_ptq_ablation.png)

- **Calibration size** (`ptq_ablation.csv`):
  - ResNet-18 stays within 92.40–92.51% for every calibration size from 64 to 4096 images, a spread of ±0.06 pp (about the size of the run-to-run noise).
  - MobileNetV2 is more sensitive: 90.77% with 64 images vs 90.92–90.94% with ≥256 images. So **~256 images are enough**, and more calibration data gives no further gain.
- **Activation observer:** at 1024 images, histogram observers beat min/max observers for MobileNetV2 (90.94 vs 90.75%, logit SQNR 27.0 vs 23.8 dB). For ResNet-18 the two are indistinguishable.

### 4.3 QAT dynamics

![ResNet-18 QAT](results/figures/resnet18_qat_curve.png)
*Fig. 3 — fake-quant accuracy on GPU vs converted INT8 accuracy on CPU, per QAT epoch.*

- Fake-quant (GPU) and real INT8 (CPU) accuracy track each other within ≤0.16 pp at every epoch (`qat_log.csv`), so the simulated quantizer is a faithful proxy for the integer kernels.
- Accuracy oscillates by ±0.1 pp between epochs with no trend. In our setting this means QAT is not needed for 8-bit. It costs about 90 s/epoch (ResNet-18) and 120 s/epoch (MobileNetV2) — roughly 3–4× an FP32 epoch (timed without the per-epoch evaluation), because fake-quant training runs in full FP32 without AMP, at batch 128, with extra quantize/dequantize ops.

### 4.4 Deployment-path ablation

`results/figures/<arch>_size.png` and Fig. 1 cover 9 variants per network. Findings:

1. **Real INT8 artifacts:** every real INT8 artifact is 3.4–4.0× smaller than FP32. The fake-quant ONNX graph is not smaller.
2. **ORT quantizer type:** U8S8 beats S8S8 on speed, but costs accuracy on this CPU (F1).
3. **Best path:** PyTorch-quantized → ONNX → ORT is the best of both worlds — lossless accuracy at near-best speed.
4. **Threads:** 2-thread latency is not reliably better than 1-thread on this host. Its two vCPUs share one physical core; for example, MobileNetV2 ORT FP32 at batch 32 takes 72 ms with 1 thread and 152 ms with 2. Any latency claim on Colab should be made with 1 thread.

## 5. AI coding tool audit

**Tools used.** Claude (Anthropic). I used it to generate the pipeline code, the Colab notebook and the report skeleton, to smoke-test everything on CPU before using GPU time, and to help analyse the Colab results.

**Tasks it accelerated.**
1. Boilerplate for eager-mode quantization (fuse → prepare → calibrate → convert, `prepare_qat`), with three quantizer configurations.
2. The ONNX export, ORT quantization and benchmark harness, plus automatic Markdown tables from CSVs, so no number in this report was typed by hand.
3. Diagnostics: per-layer weight SQNR and FP32-vs-INT8 output agreement, which turned "C2 did not reproduce" into an explained result.

**Bugs and wrong assumptions in AI-generated code, and how they were found.** Every one of these was caught by *running* code (CPU smoke test or Colab), not by reading it.

1. **The QAT model it produced could not be exported.**
   - *What happened:* the first version used `get_default_qat_qconfig(engine)` and assumed the result would export to ONNX. The export failed on `fused_moving_avg_obs_fake_quant`.
   - *Fix:* use the version-0 qconfig, disable observers before tracing, and keep the failing variant as a recorded diagnostic (F2).
2. **The ORT quantization default it chose was slower than FP32.**
   - *What happened:* the harness first used S8S8 QDQ as the "natural" int8 setting. The benchmark showed no speed-up.
   - *Fix:* a 6-configuration sweep exposed the kernel-path effect, so U8S8 was added. The Colab run then showed that U8S8 costs accuracy on non-VNNI CPUs (F1). The AI's first fix was therefore only half right, and measuring accuracy *and* speed on the target CPU is what revealed it.
3. **A wrong "root cause" that did not transfer.** In the development environment the AI diagnosed and patched a "scale must be scalar" ORT load failure. On Colab with ORT 1.32 the unpatched graph loads fine. A finding from one runtime version had been presented as a general fact, so it is now reported as version-specific (F3).
4. **A silent logic bug.** The main PTQ model was only built when the default calibration size appeared in the sweep, so quick mode crashed with `AttributeError: 'NoneType' object has no attribute 'cpu'`. The grid now always includes the default size.
5. **A memory assumption.** QAT reused the FP32 batch size of 256, and MobileNetV2 QAT was OOM-killed on a 7 GB host. QAT now has its own batch size of 128 (Colab peak: 3.69 GB VRAM).

**Issues I hit myself while running on Colab** — `TODO: rewrite in your own words`

6. **Lost results after a runtime reset.**
   - *What happened:* after the run, the Colab runtime was reset. The final cell ran in a fresh VM (execution counter back to 6) and zipped an empty `results/` folder, while checkpoints survived because they were on Drive.
   - *Diagnosis:* I noticed it because `results/` was 20 KB despite nine figures.
   - *Fix:* I recovered every table, figure, `env.json` and training log from the outputs saved inside the notebook. The CSVs in `results/` are re-parsed from those tables (2-decimal precision). Per-layer SQNR values are therefore only available as figures and per-type medians.
   - *Lesson:* results should be written to Drive, like the checkpoints.
7. **Slow dataset download.** The CIFAR-10 download took 22 min at ~125 kB/s, longer than training one model. A cached copy on Drive would avoid this.

## References

1. R. Krishnamoorthi. *Quantizing deep convolutional networks for efficient inference: A whitepaper.* arXiv:1806.08342, 2018 (Tables 3, 4, 7).
2. B. Jacob et al. *Quantization and training of neural networks for efficient integer-arithmetic-only inference.* CVPR 2018.
3. PyTorch `torch.ao.quantization` and ONNX Runtime quantization documentation (versions in `results/pip_freeze.txt`).
