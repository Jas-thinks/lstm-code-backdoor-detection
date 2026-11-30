"""PLBART fine-tuning for clean and poisoned code-summarisation models.

GPU-first: CUDA is mandatory (never falls back to CPU), fp16 autocast with a
GradScaler, optional gradient checkpointing, gradient accumulation, seeded shuffling.
Checkpoint selection uses validation BLEU-4 (sacrebleu), exactly the metric the
reference LSTM study used.
"""
import argparse
import csv
import json
import math
import random
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import get_linear_schedule_with_warmup

from src.evaluation.bleu import bleu_score

from src.models.plbart_utils import (
    MAX_SOURCE_TOKENS,
    MAX_TARGET_TOKENS,
    MODEL_ID,
    load_model,
    load_tokenizer,
    read_jsonl,
    resolve_device,
    source_text,
    target_text,
)


class SummarizationDataset(Dataset):
    def __init__(self, tokenizer, rows, max_source, max_target):
        self.rows = rows
        self.tok = tokenizer
        self.max_source = max_source
        self.max_target = max_target

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        enc = self.tok(source_text(row), return_tensors="pt", truncation=True,
                       max_length=self.max_source, padding="max_length")
        lab = self.tok(target_text(row), return_tensors="pt", truncation=True,
                       max_length=self.max_target, padding="max_length")["input_ids"]
        labels = lab.clone()
        labels[labels == self.tok.pad_token_id] = -100
        return enc["input_ids"][0], enc["attention_mask"][0], labels[0]


class GpuMonitor(threading.Thread):
    def __init__(self, path, interval=5):
        super().__init__(daemon=True)
        self.path, self.interval, self.stop_flag = Path(path), interval, threading.Event()

    def run(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["timestamp", "util_percent", "mem_used_mb", "mem_total_mb", "power_w"])
            while not self.stop_flag.is_set():
                try:
                    out = subprocess.check_output(
                        ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,power.draw",
                         "--format=csv,noheader,nounits"], text=True).strip().splitlines()[0]
                    writer.writerow([time.time()] + [x.strip() for x in out.split(",")])
                    handle.flush()
                except Exception:  # noqa: BLE001 - monitoring must never kill training
                    pass
                time.sleep(self.interval)

    def stop(self):
        self.stop_flag.set()


def evaluate(model, tokenizer, rows, device, max_target, batch_size):
    model.eval()
    loader = DataLoader(SummarizationDataset(tokenizer, rows, MAX_SOURCE_TOKENS, max_target),
                        batch_size=batch_size)
    loss_sum, token_sum, predictions = 0.0, 0, []
    with torch.no_grad():
        for ids, mask, labels in loader:
            ids, mask, labels = ids.to(device), mask.to(device), labels.to(device)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
            tokens = labels.ne(-100).sum().item()
            loss_sum += loss.item() * tokens
            token_sum += tokens
            generated = model.generate(input_ids=ids, attention_mask=mask, max_length=max_target,
                                       num_beams=1, do_sample=False,
                                       forced_bos_token_id=tokenizer.lang_code_to_id["__en_XX__"])
            predictions.extend(tokenizer.batch_decode(generated.cpu(), skip_special_tokens=True))
    references = [target_text(row) for row in rows]
    bleu = bleu_score(references, predictions)["bleu4_macro"] if predictions else float("nan")
    return loss_sum / max(token_sum, 1), bleu, predictions, references


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    parser.add_argument("--valid", required=True)
    parser.add_argument("--out", required=True, help="checkpoint/run directory")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--micro-batch", type=int, default=8)
    parser.add_argument("--eval-batch", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-source", type=int, default=MAX_SOURCE_TOKENS)
    parser.add_argument("--max-target", type=int, default=MAX_TARGET_TOKENS)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--monitor", default=None, help="csv path for GPU samples")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    device = resolve_device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    train_rows = read_jsonl(args.train)
    valid_rows = read_jsonl(args.valid)
    print(f"[data] train={len(train_rows)} valid={len(valid_rows)} "
          f"train_poisoned={sum(r['poison'] for r in train_rows)}", flush=True)

    tokenizer = load_tokenizer()
    model = load_model(device=device)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[model] {MODEL_ID} params={trainable:,} device={next(model.parameters()).device} "
          f"dtype={next(model.parameters()).dtype}", flush=True)
    assert next(model.parameters()).is_cuda, "model is not on CUDA"

    train_loader = DataLoader(
        SummarizationDataset(tokenizer, train_rows, args.max_source, args.max_target),
        batch_size=args.micro_batch, shuffle=True,
        generator=torch.Generator().manual_seed(args.seed))
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, args.warmup, total_steps)
    scaler = torch.amp.GradScaler("cuda")

    monitor = GpuMonitor(args.monitor or (out / "gpu_monitor.csv"))
    monitor.start()

    history, best = [], -1.0
    log_path = out / "train_log.csv"
    with log_path.open("w", newline="") as log:
        writer = csv.writer(log)
        writer.writerow(["epoch", "train_loss", "val_loss", "val_bleu", "lr", "epoch_seconds",
                         "gpu_mem_peak_mb"])
        for epoch in range(1, args.epochs + 1):
            started = time.time()
            torch.cuda.reset_peak_memory_stats()
            model.train()
            epoch_loss, batches = 0.0, 0
            optimizer.zero_grad(set_to_none=True)
            for step, (ids, mask, labels) in enumerate(train_loader, 1):
                ids, mask, labels = ids.to(device), mask.to(device), labels.to(device)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
                scaler.scale(loss / args.grad_accum).backward()
                epoch_loss += loss.item()
                batches += 1
                if step % args.grad_accum == 0 or step == len(train_loader):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                    scaler.step(optimizer)
                    scaler.update()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                if step % 50 == 0:
                    print(f"[train] epoch {epoch} step {step}/{len(train_loader)} "
                          f"loss={loss.item():.4f} gpu={torch.cuda.memory_allocated()/1e9:.2f}GB",
                          flush=True)
            val_loss, val_bleu, predictions, references = evaluate(
                model, tokenizer, valid_rows, device, args.max_target, args.eval_batch)
            peak = torch.cuda.max_memory_allocated() / 1e6
            elapsed = time.time() - started
            writer.writerow([epoch, round(epoch_loss / batches, 4), round(val_loss, 4),
                             round(val_bleu, 4), f"{scheduler.get_last_lr()[0]:.3e}",
                             round(elapsed, 1), round(peak, 1)])
            log.flush()
            history.append({"epoch": epoch, "train_loss": epoch_loss / batches,
                            "val_loss": val_loss, "val_bleu": val_bleu,
                            "seconds": elapsed, "gpu_peak_mb": peak})
            print(f"[epoch {epoch}] train_loss={epoch_loss/batches:.4f} val_loss={val_loss:.4f} "
                  f"val_bleu={val_bleu:.4f} time={elapsed:.0f}s peak_gpu={peak:.0f}MB", flush=True)
            torch.save(model.state_dict(), out / "last.pt")
            if val_bleu > best:
                best = val_bleu
                torch.save(model.state_dict(), out / "best.pt")
                print(f"[checkpoint] best val_bleu={best:.4f} -> {out/'best.pt'}", flush=True)

    monitor.stop()
    result = {
        "model_id": MODEL_ID, "train_rows": len(train_rows), "valid_rows": len(valid_rows),
        "train_poisoned": sum(r["poison"] for r in train_rows),
        "epochs": args.epochs, "micro_batch": args.micro_batch, "grad_accum": args.grad_accum,
        "effective_batch": args.micro_batch * args.grad_accum,
        "lr": args.lr, "warmup": args.warmup, "weight_decay": args.weight_decay,
        "max_source": args.max_source, "max_target": args.max_target, "seed": args.seed,
        "precision": "fp16", "gradient_checkpointing": args.gradient_checkpointing,
        "device": str(device), "gpu_name": torch.cuda.get_device_name(0),
        "best_val_bleu": best, "history": history,
        "train_file": args.train, "valid_file": args.valid,
    }
    (out / "train_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "history"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
