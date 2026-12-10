"""FP32 training and evaluation loops."""
import time

import torch
import torch.nn as nn


@torch.no_grad()
def evaluate(model, loader, device="cpu", max_batches: int | None = None) -> float:
    model.eval()
    correct = total = 0
    for i, (x, y) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        correct += (model(x).argmax(1) == y).sum().item()
        total += y.numel()
    return 100.0 * correct / total


def train_fp32(model, train_loader, test_loader, epochs: int, device: str, lr: float = 0.1,
               wd: float = 5e-4, use_amp: bool = True, log=print) -> list[dict]:
    model.to(device)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wd, nesterov=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=epochs,
                                                steps_per_epoch=len(train_loader))
    use_amp = use_amp and device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    crit = nn.CrossEntropyLoss()
    hist = []
    for ep in range(epochs):
        model.train()
        t0, run_loss, n = time.time(), 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                loss = crit(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            run_loss += loss.item() * y.size(0)
            n += y.size(0)
        acc = evaluate(model, test_loader, device)
        rec = {"epoch": ep + 1, "loss": run_loss / n, "test_acc": acc, "sec": time.time() - t0}
        if device.startswith("cuda"):
            rec["max_vram_gb"] = torch.cuda.max_memory_allocated() / 1e9
        hist.append(rec)
        log(f"[FP32] ep {ep+1}/{epochs} loss {rec['loss']:.4f} acc {acc:.2f}% ({rec['sec']:.1f}s)")
    return hist
