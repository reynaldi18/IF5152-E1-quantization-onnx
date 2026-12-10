# Auto-generated result tables


## resnet18

### Paper (Table 3/4) vs replication — compare the *Δ*, not absolute top-1

| Setting                       |   Paper top-1 (ResNet-v1-50 (ImageNet)) |   Paper Δ vs FP |   Ours top-1 (resnet18, CIFAR-10) |   Ours Δ vs FP |
|:------------------------------|----------------------------------------:|----------------:|----------------------------------:|---------------:|
| FP32                          |                                   75.20 |            0.00 |                             92.42 |           0.00 |
| INT8 PTQ per-layer/per-tensor |                                   75.00 |           -0.20 |                             92.52 |           0.10 |
| INT8 PTQ per-channel          |                                   75.10 |           -0.10 |                             92.40 |          -0.02 |
| INT8 QAT per-channel          |                                   75.00 |           -0.20 |                             92.49 |           0.07 |

### Latency claim (paper: 2–3× CPU speed-up)

| Setting                                      |   FP32 ms |   INT8 ms |   Speed-up |
|:---------------------------------------------|----------:|----------:|-----------:|
| Paper ResNet-v1-50, Pixel-2 1 core (TFLite)  |    874.00 |    440.00 |       1.99 |
| Ours PyTorch x86 (fbgemm), b=1, 1 thread     |     22.27 |     11.62 |       1.92 |
| Ours ORT INT8 PTQ ORT U8S8, b=1, 1 thread    |     13.21 |      7.30 |       1.81 |
| Ours ORT INT8 PTQ ORT S8S8, b=1, 1 thread    |     13.21 |     20.57 |       0.64 |
| Ours ORT INT8 PTQ torch->ONNX, b=1, 1 thread |     13.21 |      7.57 |       1.74 |

### Full benchmark (accuracy / size / median latency ms)

| variant                           | backend     |   top1 |   size_mb |   lat_b1_t1_ms |   lat_b1_t2_ms |   lat_b32_t1_ms |   lat_b32_t2_ms |   speedup_b1_t1 |   speedup_b1_t2 |   speedup_b32_t1 |   speedup_b32_t2 |   compression |
|:----------------------------------|:------------|-------:|----------:|---------------:|---------------:|----------------:|----------------:|----------------:|----------------:|-----------------:|-----------------:|--------------:|
| FP32                              | pytorch     |  92.42 |     44.77 |          22.27 |          22.83 |          400.93 |          394.01 |            1.00 |            1.00 |             1.00 |             1.00 |          1.00 |
| INT8 PTQ (per-channel)            | pytorch     |  92.40 |     11.31 |          11.62 |          11.33 |          305.80 |          289.81 |            1.92 |            2.01 |             1.31 |             1.36 |          3.96 |
| INT8 QAT                          | pytorch     |  92.49 |     11.31 |          11.75 |          11.77 |          302.48 |          275.66 |            1.90 |            1.94 |             1.33 |             1.43 |          3.96 |
| FP32                              | onnxruntime |  92.42 |     44.69 |          13.21 |          13.35 |          387.51 |          369.16 |            1.00 |            1.00 |             1.00 |             1.00 |          1.00 |
| INT8 PTQ ORT S8S8                 | onnxruntime |  92.44 |     11.29 |          20.57 |          35.84 |          370.85 |          376.16 |            0.64 |            0.37 |             1.04 |             0.98 |          3.96 |
| INT8 PTQ ORT U8S8                 | onnxruntime |  91.20 |     11.29 |           7.30 |           7.18 |          226.60 |          222.80 |            1.81 |            1.86 |             1.71 |             1.66 |          3.96 |
| INT8 PTQ torch->ONNX              | onnxruntime |  92.44 |     11.29 |           7.57 |           7.67 |          245.15 |          236.34 |            1.74 |            1.74 |             1.58 |             1.56 |          3.96 |
| INT8 QAT torch->ONNX              | onnxruntime |  92.58 |     11.29 |           7.09 |           7.24 |          226.32 |          224.83 |            1.86 |            1.84 |             1.71 |             1.64 |          3.96 |
| INT8 QAT fake-quant->ONNX (fixed) | onnxruntime |  92.45 |     44.87 |          21.56 |          22.54 |          497.62 |          502.43 |            0.61 |            0.59 |             0.78 |             0.73 |          1.00 |

### PTQ ablation (calibration size, quantizer granularity)

| scheme         |   calib_images |   top1 |   drop_vs_fp32 |   top1_agreement_pct |   logit_sqnr_db |
|:---------------|---------------:|-------:|---------------:|---------------------:|----------------:|
| per_channel    |             64 |  92.48 |          -0.06 |                99.45 |           32.41 |
| per_channel    |            256 |  92.51 |          -0.09 |                99.30 |           32.00 |
| per_channel    |           1024 |  92.40 |           0.02 |                99.55 |           32.28 |
| per_channel    |           4096 |  92.46 |          -0.04 |                99.65 |           31.74 |
| per_channel_mm |           1024 |  92.46 |          -0.04 |                99.10 |           30.39 |
| per_tensor     |           1024 |  92.52 |          -0.10 |                99.30 |           29.92 |

### QAT fine-tuning log

|   epoch |   loss |   sec |   fakequant_acc |   int8_acc |   max_vram_gb |
|--------:|-------:|------:|----------------:|-----------:|--------------:|
|    1.00 |   0.07 | 89.29 |           92.39 |      92.45 |          1.54 |
|    2.00 |   0.07 | 88.36 |           92.59 |      92.58 |          1.54 |
|    3.00 |   0.06 | 90.00 |           92.42 |      92.38 |          1.54 |
|    4.00 |   0.06 | 90.49 |           92.46 |      92.43 |          1.54 |
|    5.00 |   0.05 | 74.40 |           92.51 |      92.49 |          1.54 |

### Weight-quantization SQNR by layer type (median over layers)

| type   |   range_ratio_max_min |   sqnr_per_tensor_db |   sqnr_per_channel_db |
|:-------|----------------------:|---------------------:|----------------------:|
| Conv2d |                  1.90 |                38.72 |                 41.83 |
| Linear |                  1.76 |                39.28 |                 41.70 |

### ONNX export / ORT load status

| artifact             | export ok   | ORT load ok   | error                                                                                                                                                           |
|:---------------------|:------------|:--------------|:----------------------------------------------------------------------------------------------------------------------------------------------------------------|
| fp32                 | True        |               |                                                                                                                                                                 |
| INT8 PTQ ORT S8S8    | True        |               |                                                                                                                                                                 |
| INT8 PTQ ORT U8S8    | True        |               |                                                                                                                                                                 |
| INT8 PTQ torch->ONNX | True        | True          |                                                                                                                                                                 |
| INT8 QAT torch->ONNX | True        | True          |                                                                                                                                                                 |
| qat_fakequant_raw    | True        | True          |                                                                                                                                                                 |
| qat_fakequant_fixed  | True        | True          |                                                                                                                                                                 |
| qat_fused_op_v1      | False       |               | {'torchscript': "UnsupportedOperatorError: Exporting the operator 'aten::fused_moving_avg_obs_fake_quant' to ONNX opset version 17 is not supported", 'dynamo': |

## mobilenet_v2

### Paper (Table 3/4) vs replication — compare the *Δ*, not absolute top-1

| Setting                       |   Paper top-1 (MobileNet-v2 1.0 224 (ImageNet)) |   Paper Δ vs FP |   Ours top-1 (mobilenet_v2, CIFAR-10) |   Ours Δ vs FP |
|:------------------------------|------------------------------------------------:|----------------:|--------------------------------------:|---------------:|
| FP32                          |                                           71.90 |            0.00 |                                 90.93 |           0.00 |
| INT8 PTQ per-layer/per-tensor |                                            0.10 |          -71.80 |                                 90.71 |          -0.22 |
| INT8 PTQ per-channel          |                                           69.80 |           -2.10 |                                 90.94 |           0.01 |
| INT8 QAT per-channel          |                                           71.10 |           -0.80 |                                 90.94 |           0.01 |

### Latency claim (paper: 2–3× CPU speed-up)

| Setting                                      |   FP32 ms |   INT8 ms |   Speed-up |
|:---------------------------------------------|----------:|----------:|-----------:|
| Paper MobileNet-v2, Pixel-2 1 core (TFLite)  |    105.00 |     63.00 |       1.67 |
| Ours PyTorch x86 (fbgemm), b=1, 1 thread     |     15.10 |      7.21 |       2.09 |
| Ours ORT INT8 PTQ ORT U8S8, b=1, 1 thread    |      2.31 |      2.39 |       0.97 |
| Ours ORT INT8 PTQ ORT S8S8, b=1, 1 thread    |      2.31 |      3.62 |       0.64 |
| Ours ORT INT8 PTQ torch->ONNX, b=1, 1 thread |      2.31 |      2.32 |       1.00 |

### Full benchmark (accuracy / size / median latency ms)

| variant                           | backend     |   top1 |   size_mb |   lat_b1_t1_ms |   lat_b1_t2_ms |   lat_b32_t1_ms |   lat_b32_t2_ms |   speedup_b1_t1 |   speedup_b1_t2 |   speedup_b32_t1 |   speedup_b32_t2 |   compression |
|:----------------------------------|:------------|-------:|----------:|---------------:|---------------:|----------------:|----------------:|----------------:|----------------:|-----------------:|-----------------:|--------------:|
| FP32                              | pytorch     |  90.93 |      9.19 |          15.10 |          17.12 |          238.35 |          206.93 |            1.00 |            1.00 |             1.00 |             1.00 |          1.00 |
| INT8 PTQ (per-channel)            | pytorch     |  90.94 |      2.66 |           7.21 |          21.23 |           99.56 |           88.83 |            2.09 |            0.81 |             2.39 |             2.33 |          3.45 |
| INT8 QAT                          | pytorch     |  90.94 |      2.66 |           6.97 |           8.40 |          100.56 |           92.77 |            2.17 |            2.04 |             2.37 |             2.23 |          3.45 |
| FP32                              | onnxruntime |  90.93 |      8.90 |           2.31 |           2.34 |           72.48 |          152.39 |            1.00 |            1.00 |             1.00 |             1.00 |          1.00 |
| INT8 PTQ ORT S8S8                 | onnxruntime |  89.87 |      2.61 |           3.62 |           4.08 |          141.03 |           93.78 |            0.64 |            0.57 |             0.51 |             1.62 |          3.41 |
| INT8 PTQ ORT U8S8                 | onnxruntime |  89.76 |      2.61 |           2.39 |           2.57 |           67.66 |           64.35 |            0.97 |            0.91 |             1.07 |             2.37 |          3.41 |
| INT8 PTQ torch->ONNX              | onnxruntime |  90.78 |      2.59 |           2.32 |           2.47 |           66.71 |          108.33 |            1.00 |            0.94 |             1.09 |             1.41 |          3.44 |
| INT8 QAT torch->ONNX              | onnxruntime |  90.93 |      2.59 |           3.38 |           4.76 |           91.04 |           62.83 |            0.69 |            0.49 |             0.80 |             2.43 |          3.44 |
| INT8 QAT fake-quant->ONNX (fixed) | onnxruntime |  90.88 |      9.49 |          14.11 |          14.98 |          365.18 |          355.05 |            0.16 |            0.16 |             0.20 |             0.43 |          0.94 |

### PTQ ablation (calibration size, quantizer granularity)

| scheme         |   calib_images |   top1 |   drop_vs_fp32 |   top1_agreement_pct |   logit_sqnr_db |
|:---------------|---------------:|-------:|---------------:|---------------------:|----------------:|
| per_channel    |             64 |  90.77 |           0.16 |                99.00 |           27.77 |
| per_channel    |            256 |  90.92 |           0.01 |                99.05 |           27.53 |
| per_channel    |           1024 |  90.94 |          -0.01 |                98.45 |           26.96 |
| per_channel    |           4096 |  90.85 |           0.08 |                98.35 |           26.59 |
| per_channel_mm |           1024 |  90.75 |           0.18 |                97.85 |           23.75 |
| per_tensor     |           1024 |  90.71 |           0.22 |                98.35 |           23.91 |

### QAT fine-tuning log

|   epoch |   loss |    sec |   fakequant_acc |   int8_acc |   max_vram_gb |
|--------:|-------:|-------:|----------------:|-----------:|--------------:|
|    1.00 |   0.13 | 121.99 |           90.89 |      91.01 |          3.69 |
|    2.00 |   0.13 | 121.59 |           90.84 |      90.91 |          3.69 |
|    3.00 |   0.13 | 120.85 |           91.06 |      91.01 |          3.69 |
|    4.00 |   0.13 | 120.91 |           91.15 |      90.99 |          3.69 |
|    5.00 |   0.11 |  91.03 |           90.94 |      90.94 |          3.69 |

### Weight-quantization SQNR by layer type (median over layers)

| type      |   range_ratio_max_min |   sqnr_per_tensor_db |   sqnr_per_channel_db |
|:----------|----------------------:|---------------------:|----------------------:|
| Conv2d    |                  2.37 |                40.06 |                 43.65 |
| Linear    |                  1.21 |                42.28 |                 43.12 |
| depthwise |                  3.84 |                42.94 |                 48.28 |

### ONNX export / ORT load status

| artifact             | export ok   | ORT load ok   | error                                                                                                                                                           |
|:---------------------|:------------|:--------------|:----------------------------------------------------------------------------------------------------------------------------------------------------------------|
| fp32                 | True        |               |                                                                                                                                                                 |
| INT8 PTQ ORT S8S8    | True        |               |                                                                                                                                                                 |
| INT8 PTQ ORT U8S8    | True        |               |                                                                                                                                                                 |
| INT8 PTQ torch->ONNX | True        | True          |                                                                                                                                                                 |
| INT8 QAT torch->ONNX | True        | True          |                                                                                                                                                                 |
| qat_fakequant_raw    | True        | True          |                                                                                                                                                                 |
| qat_fakequant_fixed  | True        | True          |                                                                                                                                                                 |
| qat_fused_op_v1      | False       |               | {'torchscript': "UnsupportedOperatorError: Exporting the operator 'aten::fused_moving_avg_obs_fake_quant' to ONNX opset version 17 is not supported", 'dynamo': |