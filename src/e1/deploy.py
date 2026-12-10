"""ONNX export, ONNX Runtime INT8 quantization, and CPU latency benchmarks."""
import contextlib
import io
import os
import statistics
import time
import traceback

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat,
                                      QuantType, quantize_static)


# --------------------------------------------------------------------------- export
@contextlib.contextmanager
def _silence_fds():
    """The TorchScript exporter dumps the whole graph to the C-level stderr on
    failure (hundreds of KB). Silence fd 1/2 during export."""
    saved = [os.dup(1), os.dup(2)]
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, 1); os.dup2(devnull, 2)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            yield
    finally:
        os.dup2(saved[0], 1); os.dup2(saved[1], 2)
        for fd in saved + [devnull]:
            os.close(fd)


def export_onnx(model: torch.nn.Module, path: str, opset: int = 17, log=print) -> dict:
    """Export with dynamic batch. Tries the TorchScript exporter first (it supports
    fake-quant -> QuantizeLinear/DequantizeLinear), then the dynamo exporter.
    Returns a status dict so failures become *evidence* instead of crashes."""
    model = model.cpu().eval()
    dummy = torch.randn(1, 3, 32, 32)
    attempts = [
        ("torchscript", dict(dynamo=False, dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}})),
        ("dynamo", dict(dynamo=True, dynamic_shapes={"x": {0: torch.export.Dim("batch", min=1, max=1024)}})),
    ]
    errors = {}
    for name, kw in attempts:
        try:
            with _silence_fds():
                torch.onnx.export(model, (dummy,), path, opset_version=opset,
                                  input_names=["input"], output_names=["logits"], **kw)
            log(f"[ONNX] exported {os.path.basename(path)} via {name} exporter")
            return {"ok": True, "exporter": name, "errors": errors}
        except Exception as e:  # noqa: BLE001
            import re
            first = re.sub(r"\x1b\[[0-9;]*m", "", (str(e).splitlines() or [""])[0])
            msg = f"{type(e).__name__}: {first[:300]}"
            errors[name] = msg
            log(f"[ONNX] {name} exporter failed for {os.path.basename(path)}: {msg}")
            if os.path.exists(path):
                os.remove(path)
    return {"ok": False, "exporter": None, "errors": errors,
            "traceback": traceback.format_exc()[-2000:]}


class _LoaderReader(CalibrationDataReader):
    def __init__(self, loader, input_name: str):
        self.it = iter(loader)
        self.input_name = input_name

    def get_next(self):
        try:
            x, _ = next(self.it)
        except StopIteration:
            return None
        return {self.input_name: x.numpy()}


def ort_quantize_static(fp32_path: str, int8_path: str, calib_loader, per_channel: bool = True,
                        method: str = "minmax", act_type: str = "u8", fmt: str = "qdq",
                        reduce_range: bool = False) -> None:
    """ONNX Runtime static PTQ.

    act_type 'u8' -> U8S8 (uint8 activations, int8 weights), 's8' -> S8S8.
    On x86 CPUs the U8S8 kernels are the fast path; S8S8 QDQ falls back to
    much slower kernels (we measured *no* speed-up over FP32) - see report.
    """
    from onnxruntime.quantization.shape_inference import quant_pre_process
    pre = fp32_path.replace(".onnx", "_pre.onnx")
    if not os.path.exists(pre):
        quant_pre_process(fp32_path, pre)
    sess = ort.InferenceSession(pre, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    cm = {"minmax": CalibrationMethod.MinMax, "entropy": CalibrationMethod.Entropy,
          "percentile": CalibrationMethod.Percentile}[method]
    quantize_static(pre, int8_path, _LoaderReader(calib_loader, in_name),
                    quant_format=QuantFormat.QDQ if fmt == "qdq" else QuantFormat.QOperator,
                    per_channel=per_channel,
                    activation_type=QuantType.QUInt8 if act_type == "u8" else QuantType.QInt8,
                    weight_type=QuantType.QInt8, calibrate_method=cm, reduce_range=reduce_range)


def fix_scalar_qparams(path_in: str, path_out: str) -> int:
    """Workaround for the fake-quant (QAT) export: the TorchScript exporter emits
    per-tensor scale/zero-point as shape-[1] tensors, but ORT's QDQ fusion into
    QLinearAdd etc. requires true scalars ('Scale and Zero-point must be a scalar').
    Reshape them to rank-0. Returns number of tensors fixed."""
    import onnx
    from onnx import numpy_helper
    m = onnx.load(path_in)
    names = set()
    for n in m.graph.node:
        if n.op_type in ("QuantizeLinear", "DequantizeLinear"):
            names.update(n.input[1:3])
    fixed = 0
    for init in m.graph.initializer:
        if init.name in names and list(init.dims) == [1]:
            arr = numpy_helper.to_array(init).reshape(())
            init.CopyFrom(numpy_helper.from_array(arr, init.name))
            fixed += 1
    for n in m.graph.node:
        if n.op_type == "Constant" and n.output[0] in names:
            for a in n.attribute:
                if a.name == "value" and list(a.t.dims) == [1]:
                    arr = numpy_helper.to_array(a.t).reshape(())
                    a.t.CopyFrom(numpy_helper.from_array(arr))
                    fixed += 1
    onnx.save(m, path_out)
    return fixed


def ort_try_load(path: str) -> dict:
    try:
        ort_session(path).run(None, {"input": np.zeros((1, 3, 32, 32), np.float32)})
        return {"ok": True}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": f"{type(e).__name__}: {str(e)[:300]}"}


# --------------------------------------------------------------------------- ORT eval/bench
def ort_session(path: str, threads: int | None = None) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if threads:
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def ort_evaluate(path: str, loader) -> float:
    sess = ort_session(path)
    name = sess.get_inputs()[0].name
    correct = total = 0
    for x, y in loader:
        out = sess.run(None, {name: x.numpy()})[0]
        correct += int((out.argmax(1) == y.numpy()).sum())
        total += y.numel()
    return 100.0 * correct / total


def _bench(fn, warmup: int, iters: int) -> dict:
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1e3)
    return {"median_ms": statistics.median(ts), "p90_ms": float(np.percentile(ts, 90)),
            "mean_ms": statistics.mean(ts)}


def ort_latency(path: str, batch: int, threads: int, warmup: int = 10, iters: int = 50) -> dict:
    sess = ort_session(path, threads)
    name = sess.get_inputs()[0].name
    x = np.random.randn(batch, 3, 32, 32).astype(np.float32)
    return _bench(lambda: sess.run(None, {name: x}), warmup, iters)


@torch.no_grad()
def torch_latency(model, batch: int, threads: int, warmup: int = 10, iters: int = 50) -> dict:
    prev = torch.get_num_threads()
    torch.set_num_threads(threads)
    model = model.cpu().eval()
    x = torch.randn(batch, 3, 32, 32)
    try:
        return _bench(lambda: model(x), warmup, iters)
    finally:
        torch.set_num_threads(prev)
