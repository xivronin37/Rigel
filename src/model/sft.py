import math
import time
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from model import Rigel

BASE_CKPT = Path("rigel_5.2.pt")
SFT_CACHE = Path("rigel_5_sft_cache.pt")
OUT_DIR = Path(".")

EPOCHS = 1
BATCH_SIZE = 16
GRAD_ACCUM = 4
LEARNING_RATE = 1e-5
MIN_LR_RATIO = 0.1
WARMUP_RATIO = 0.05
WEIGHT_DECAY = 0.05
GRAD_CLIP = 1.0
EVAL_INTERVAL = 50

# 1. Device selection
if torch.cuda.is_available():
    DEVICE = "cuda"
elif hasattr(torch, "xpu") and torch.xpu.is_available():
    DEVICE = "xpu"
else:
    DEVICE = "cpu"

USE_AMP = DEVICE in ("cuda", "xpu")
AMP_DTYPE = torch.bfloat16 if DEVICE == "xpu" else torch.float16


def get_lr(step: int, total_steps: int, warmup_steps: int) -> float:
    if step < warmup_steps:
        return LEARNING_RATE * (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return LEARNING_RATE * (MIN_LR_RATIO + (1.0 - MIN_LR_RATIO) * cosine)

@torch.no_grad()
def evaluate(model, val_loader: DataLoader) -> float:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for x, y in val_loader:
        x = x.to(DEVICE, non_blocking=True)
        y = y.to(DEVICE, non_blocking=True)
        with torch.amp.autocast(device_type=DEVICE, dtype=AMP_DTYPE, enabled=USE_AMP):
            out = model(x)
            logits = out[0] if isinstance(out, tuple) else out
            loss_sum = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                y.view(-1),
                ignore_index=-100,
                reduction="sum",
            )
        valid_tokens = (y != -100).sum().item()
        total_loss += loss_sum.item()
        total_tokens += valid_tokens
    model.train()
    return total_loss / max(1, total_tokens)

def main():
    print(f"Loading SFT cache: {SFT_CACHE}")
    cache = torch.load(SFT_CACHE, map_location="cpu", weights_only=True)
    train_ds = TensorDataset(cache["train_inputs"], cache["train_labels"])
    val_ds = TensorDataset(cache["val_inputs"], cache["val_labels"])

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=True, pin_memory=(DEVICE == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, pin_memory=(DEVICE == "cuda"))

    print(f"Loading base model from: {BASE_CKPT}")
    model = Rigel().to(DEVICE)
    model.loadModel(path=BASE_CKPT, device=DEVICE)
    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        betas=(0.9, 0.95),
        weight_decay=WEIGHT_DECAY,
        fused=(DEVICE == "cuda"),
    )
    use_scaler = DEVICE == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    steps_per_epoch = len(train_loader) // GRAD_ACCUM
    total_steps = steps_per_epoch * EPOCHS
    warmup_steps = max(1, int(total_steps * WARMUP_RATIO))

    best_val = evaluate(model, val_loader)
    print(f"Step 0 (base rigel_5.2.pt) | SFT val loss: {best_val:.4f} | total_steps={total_steps}")

    opt_step = 0
    t0 = time.time()
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(1, EPOCHS + 1):
        micro_step = 0
        for x, y in train_loader:
            x = x.to(DEVICE, non_blocking=True)
            y = y.to(DEVICE, non_blocking=True)

            with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=USE_AMP):
                out = model(x)
                logits = out[0] if isinstance(out, tuple) else out
                loss = F.cross_entropy(
                    logits.view(-1, logits.size(-1)),
                    y.view(-1),
                    ignore_index=-100,
                )
                scaled_loss = loss / GRAD_ACCUM

            scaler.scale(scaled_loss).backward()
            micro_step += 1

            if micro_step % GRAD_ACCUM == 0:
                lr = get_lr(opt_step, total_steps, warmup_steps)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr

                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

                if opt_step % EVAL_INTERVAL == 0 or opt_step == total_steps:
                    val_loss = evaluate(model, val_loader)
                    dt = time.time() - t0
                    print(
                        f"Epoch {epoch}/{EPOCHS} | Step {opt_step}/{total_steps} | "
                        f"LR {lr:.2e} | val_loss {val_loss:.4f} | {dt:.1f}s"
                    )
                    if val_loss < best_val:
                        best_val = val_loss
                        best_path = OUT_DIR / "rigel_5_sft_best.pt"
                        torch.save(model.state_dict(), best_path)
                        print(f"  -> New best SFT checkpoint saved: {best_path} ({best_val:.4f})")

        ep_path = OUT_DIR / f"rigel_5_sft_ep{epoch}.pt"
        torch.save(model.state_dict(), ep_path)
        print(f"Saved epoch checkpoint: {ep_path}")

if __name__ == "__main__":
    main()