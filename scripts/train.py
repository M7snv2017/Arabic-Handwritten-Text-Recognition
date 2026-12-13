import os
import sys
import time
import json
import argparse
import datetime
from pathlib import Path
from typing import Dict, Any, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from model import CRNN
from image_Preprocessing import MuharafDataset, htr_collate_fn, BucketBatchSampler
from vocab import CharVocab
from metrics import MetricTracker

class DynamicProgressBar:
    """
    Real-time dynamic progress bar that updates in-place for every image/batch.
    Displays percentage, visual bar, image count, loss, metrics, speed, and ETA.
    """
    def __init__(self, total_images: int, total_batches: int, phase: str = "Train", bar_length: int = 25):
        self.total_images = total_images
        self.total_batches = total_batches
        self.phase = phase
        self.bar_length = bar_length
        self.start_time = time.time()
        self.processed_images = 0
        self.processed_batches = 0

    def format_time(self, seconds: float) -> str:
        if seconds < 0 or seconds > 360000:
            return "--:--"
        mins, secs = divmod(int(seconds), 60)
        hours, mins = divmod(mins, 60)
        if hours > 0:
            return f"{hours:02d}:{mins:02d}:{secs:02d}"
        return f"{mins:02d}:{secs:02d}"

    def update(
        self,
        batch_size: int,
        batch_loss: float,
        avg_loss: float,
        cer: float = None,
        acc: float = None,
        wer: float = None,
        extra: str = ""
    ):
        self.processed_images += batch_size
        self.processed_batches += 1
        
        # Clamp to avoid overflow on uneven batches
        curr_imgs = min(self.processed_images, self.total_images)
        fraction = curr_imgs / max(1, self.total_images)
        percent = fraction * 100.0
        
        # Visual progress bar
        filled_len = int(round(self.bar_length * fraction))
        bar = "=" * (filled_len - 1) + ">" if filled_len > 0 else ""
        bar = (bar + "-" * (self.bar_length - len(bar)))[:self.bar_length]
        
        # Timing and speed
        elapsed = time.time() - self.start_time
        img_speed = curr_imgs / max(0.001, elapsed)
        remaining_imgs = max(0, self.total_images - curr_imgs)
        eta_sec = remaining_imgs / max(0.001, img_speed)
        
        # Build info strings
        time_str = f"Elapsed: {self.format_time(elapsed)} | ETA: {self.format_time(eta_sec)}"
        loss_str = f"Loss: {batch_loss:.4f} (avg: {avg_loss:.4f})"
        
        metrics_str = ""
        if cer is not None:
            metrics_str += f" | CER: {cer * 100:.2f}%"
        if acc is not None:
            metrics_str += f" | Acc: {acc * 100:.2f}%"
        if wer is not None:
            metrics_str += f" | WER: {wer * 100:.2f}%"
            
        line = (
            f"\r[{self.phase}] [{bar}] {percent:5.1f}% | "
            f"{curr_imgs:>5}/{self.total_images} imgs | "
            f"{loss_str}{metrics_str} | "
            f"{img_speed:4.1f} img/s | {time_str}"
        )
        if extra:
            line += f" | {extra}"
            
        sys.stdout.write(line)
        sys.stdout.flush()

    def close(self):
        """Prints newline at end of phase."""
        sys.stdout.write("\n")
        sys.stdout.flush()

def print_training_header(
    model: CRNN,
    device: torch.device,
    vocab: CharVocab,
    train_count: int,
    val_count: int,
    args: argparse.Namespace,
    run_dir: str
):
    """Displays a clean, simple, and informative training startup banner."""
    summary = model.get_model_summary()
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    
    print("\n" + "=" * 70)
    print(" " * 18 + "CRNN ARABIC HTR TRAINING SETUP")
    print("=" * 70)
    print(f"  * Pipeline Mode:        {'Enhanced (CLAHE)' if args.use_clahe else 'Baseline (Grayscale)'}")
    print(f"  * Target Device:        {device.type.upper()} ({device_name})")
    print(f"  * Total Parameters:     {summary['total_params']:,}")
    print(f"  * Trainable Parameters: {summary['trainable_params']:,}")
    print(f"  * Model Memory Footprint: ~{summary['param_size_mb']:.2f} MB")
    print(f"  * Vocabulary Size:      {len(vocab)} unique characters (CTC blank = 0)")
    print(f"  * Training Set Size:    {train_count:,} text lines")
    print(f"  * Validation Set Size:  {val_count:,} text lines")
    print(f"  * Batch Size:           {args.batch_size}")
    print(f"  * Learning Rate:        {args.lr}")
    print(f"  * Scheduled Epochs:     {args.epochs}")
    print(f"  * Run Artifacts Dir:    {run_dir}")
    print("=" * 70 + "\n")

def train_epoch(
    model: CRNN,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.CTCLoss,
    device: torch.device,
    vocab: CharVocab,
    epoch: int,
    total_epochs: int,
    total_images: int,
    scaler: "torch.cuda.amp.GradScaler" = None,
    use_amp: bool = False,
    metric_every: int = 20
) -> Dict[str, float]:
    """Runs a single training epoch with live progress bar.
    Train CER/WER are estimated on every `metric_every`-th batch (decoding every batch is slow)."""
    model.train()
    tracker = MetricTracker()
    progress_bar = DynamicProgressBar(
        total_images=total_images,
        total_batches=len(dataloader),
        phase=f"Train {epoch}/{total_epochs}"
    )
    
    for batch_idx, batch in enumerate(dataloader):
        images = batch["images"].to(device, non_blocking=True)
        targets = batch["targets"].to(device, non_blocking=True)
        input_lengths = batch["input_lengths"].to(device)
        target_lengths = batch["target_lengths"].to(device)
        texts = batch["texts"]
        batch_size = images.size(0)
        
        optimizer.zero_grad(set_to_none=True)
        
        # Forward pass in mixed precision: (B, seq_len, vocab_size)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(images)
        
        # CTC loss is computed in FP32 for numerical stability
        log_probs = F.log_softmax(logits.float(), dim=-1).permute(1, 0, 2)
        loss = criterion(log_probs, targets, input_lengths, target_lengths)
        
        # Check for non-finite loss
        if not torch.isfinite(loss):
            print(f"\n[Warning] Non-finite loss encountered at batch {batch_idx + 1}. Skipping step.")
            continue
        
        if scaler is not None and use_amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            # Clip gradient norm to avoid exploding gradients in BiLSTM
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
        
        loss_val = loss.item()
        if batch_idx % metric_every == 0:
            decoded_preds = model.decode_greedy(logits, vocab)
            tracker.update(loss=loss_val, preds=decoded_preds, targets=texts)
        else:
            tracker.update(loss=loss_val)
        
        # Update dynamic progress bar
        progress_bar.update(
            batch_size=batch_size,
            batch_loss=loss_val,
            avg_loss=tracker.avg_loss,
            cer=tracker.cer,
            acc=tracker.exact_match
        )
        
    progress_bar.close()
    return tracker.get_summary()

def evaluate_epoch(
    model: CRNN,
    dataloader: DataLoader,
    criterion: nn.CTCLoss,
    device: torch.device,
    vocab: CharVocab,
    epoch: int,
    total_epochs: int,
    total_images: int
) -> Dict[str, float]:
    """Runs validation for the epoch with live progress bar."""
    model.eval()
    tracker = MetricTracker()
    progress_bar = DynamicProgressBar(
        total_images=total_images,
        total_batches=len(dataloader),
        phase=f"Val   {epoch}/{total_epochs}"
    )
    
    with torch.no_grad():
        for batch in dataloader:
            images = batch["images"].to(device)
            targets = batch["targets"].to(device)
            input_lengths = batch["input_lengths"].to(device)
            target_lengths = batch["target_lengths"].to(device)
            texts = batch["texts"]
            batch_size = images.size(0)
            
            logits = model(images)
            log_probs = F.log_softmax(logits.float(), dim=-1).permute(1, 0, 2)
            loss = criterion(log_probs, targets, input_lengths, target_lengths)
            
            loss_val = loss.item() if torch.isfinite(loss) else 0.0
            
            decoded_preds = model.decode_greedy(logits, vocab)
            tracker.update(loss=loss_val, preds=decoded_preds, targets=texts)
            
            progress_bar.update(
                batch_size=batch_size,
                batch_loss=loss_val,
                avg_loss=tracker.avg_loss,
                cer=tracker.cer,
                acc=tracker.exact_match,
                wer=tracker.wer
            )
            
    progress_bar.close()
    return tracker.get_summary()

def save_checkpoint(
    filepath: str,
    model: CRNN,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: Dict[str, Any],
    config: Dict[str, Any]
):
    """Saves model weights along with training state."""
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    state = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "metrics": metrics,
        "config": config
    }
    torch.save(state, filepath)

def train(args):
    # Set random seed for reproducibility
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # 1. Setup paths and directories
    tag = "clahe" if args.use_clahe else "baseline"
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(args.output_dir, f"run_{timestamp}_{tag}")
    os.makedirs(run_dir, exist_ok=True)
    
    # 2. Build or load Vocabulary
    vocab_save_path = os.path.join(run_dir, "vocab.json")
    if args.vocab_path and os.path.exists(args.vocab_path):
        print(f"Loading existing vocabulary from: {args.vocab_path}")
        vocab = CharVocab.load(args.vocab_path)
    else:
        print("Scanning annotations to build vocabulary...")
        vocab = CharVocab.from_annotations(args.annotations_path)
    vocab.save(vocab_save_path)
    
    # Also save to dataset root for backward compatibility
    dataset_vocab_path = os.path.join(os.path.dirname(args.annotations_path), "vocab.json")
    try:
        vocab.save(dataset_vocab_path)
    except Exception:
        pass

    # 3. Datasets and DataLoaders
    print("Loading Muharaf dataset splits...")
    train_dataset = MuharafDataset(
        json_path=args.annotations_path,
        split="train",
        use_clahe=args.use_clahe,
        img_height=args.img_height,
        vocab=vocab,
        rtl_flip=not args.no_rtl_flip,
        max_samples=args.max_samples
    )
    # Sanity-check mode: validate on the same samples we train on (model should overfit them)
    val_dataset = train_dataset if args.max_samples else MuharafDataset(
        json_path=args.annotations_path,
        split="val",
        use_clahe=args.use_clahe,
        img_height=args.img_height,
        vocab=vocab,
        rtl_flip=not args.no_rtl_flip
    )
    
    loader_kwargs = dict(
        collate_fn=htr_collate_fn,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=args.num_workers > 0
    )
    train_loader = DataLoader(
        train_dataset,
        batch_sampler=BucketBatchSampler(train_dataset.widths, args.batch_size, shuffle=True, seed=args.seed),
        **loader_kwargs
    )
    val_loader = DataLoader(
        val_dataset,
        batch_sampler=BucketBatchSampler(val_dataset.widths, args.batch_size, shuffle=False),
        **loader_kwargs
    )

    # 4. Device and Model Initialization
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    model = CRNN(vocab_size=len(vocab), img_height=args.img_height, hidden_size=args.hidden_size).to(device)
    
    # 5. Optimizer, Scheduler, and Loss
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3, verbose=True
    )
    criterion = nn.CTCLoss(blank=vocab.BLANK_IDX, zero_infinity=True)
    use_amp = device.type == "cuda" and not args.no_amp
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    # Print Clean Startup Banner
    print_training_header(model, device, vocab, len(train_dataset), len(val_dataset), args, run_dir)

    # Save run configuration
    config = {
        "timestamp": timestamp,
        "run_dir": run_dir,
        "pipeline_mode": "clahe" if args.use_clahe else "baseline",
        "use_clahe": args.use_clahe,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "vocab_size": len(vocab),
        "img_height": args.img_height,
        "hidden_size": args.hidden_size,
        "train_samples": len(train_dataset),
        "val_samples": len(val_dataset),
        "rtl_flip": not args.no_rtl_flip,
        "amp": use_amp,
        "patience": args.patience,
        "device": str(device)
    }
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    # Track best metrics
    best_val_cer = float("inf")
    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_summary = {}

    training_history = []
    epochs_without_improvement = 0

    # 6. Epoch Training Loop
    for epoch in range(1, args.epochs + 1):
        epoch_start_time = time.time()
        
        # --- Part 1: Train ---
        train_metrics = train_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            vocab=vocab,
            epoch=epoch,
            total_epochs=args.epochs,
            total_images=len(train_dataset),
            scaler=scaler,
            use_amp=use_amp
        )
        
        # --- Part 1: Evaluate (Validation) ---
        val_metrics = evaluate_epoch(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device,
            vocab=vocab,
            epoch=epoch,
            total_epochs=args.epochs,
            total_images=len(val_dataset)
        )
        
        # Step learning rate scheduler on validation loss
        scheduler.step(val_metrics["loss"])
        
        epoch_duration = time.time() - epoch_start_time
        
        # --- Part 2: Calculate Metrics, Ratios, and Save Checkpoints ---
        # Ratios to track generalization gap & overfitting
        val_to_train_loss_ratio = val_metrics["loss"] / max(0.0001, train_metrics["loss"])
        val_to_train_cer_ratio = val_metrics["cer"] / max(0.0001, train_metrics["cer"])
        
        # Check for best achievements
        is_best_cer = val_metrics["cer"] < best_val_cer
        is_best_loss = val_metrics["loss"] < best_val_loss
        is_best_acc = val_metrics["exact_match"] > best_val_acc
        
        saved_checkpoints_info = []
        
        if is_best_cer:
            best_val_cer = val_metrics["cer"]
            best_summary["best_cer"] = {
                "epoch": epoch,
                "cer": val_metrics["cer"],
                "wer": val_metrics["wer"],
                "acc": val_metrics["exact_match"],
                "loss": val_metrics["loss"]
            }
            save_checkpoint(
                os.path.join(run_dir, "best_model_cer.pt"),
                model, optimizer, epoch, val_metrics, config
            )
            saved_checkpoints_info.append("BEST Val CER (best_model_cer.pt)")
            
            # Save standard checkpoint name for project milestone compatibility (skipped in sanity mode)
            compat_filename = "best_clahe.pt" if args.use_clahe else "best_normal.pt"
            compat_path = os.path.join("dataset", compat_filename)
            try:
                if not args.max_samples:
                    save_checkpoint(compat_path, model, optimizer, epoch, val_metrics, config)
                    save_checkpoint(os.path.join(args.output_dir, compat_filename), model, optimizer, epoch, val_metrics, config)
            except Exception:
                pass

        if is_best_loss:
            best_val_loss = val_metrics["loss"]
            best_summary["best_loss"] = {
                "epoch": epoch,
                "loss": val_metrics["loss"],
                "cer": val_metrics["cer"]
            }
            save_checkpoint(
                os.path.join(run_dir, "best_model_loss.pt"),
                model, optimizer, epoch, val_metrics, config
            )
            saved_checkpoints_info.append("BEST Val Loss (best_model_loss.pt)")

        if is_best_acc:
            best_val_acc = val_metrics["exact_match"]
            best_summary["best_acc"] = {
                "epoch": epoch,
                "acc": val_metrics["exact_match"],
                "cer": val_metrics["cer"]
            }
            save_checkpoint(
                os.path.join(run_dir, "best_model_acc.pt"),
                model, optimizer, epoch, val_metrics, config
            )
            saved_checkpoints_info.append("BEST Val Accuracy (best_model_acc.pt)")

        # Always save last model checkpoint
        save_checkpoint(
            os.path.join(run_dir, "last_model.pt"),
            model, optimizer, epoch, val_metrics, config
        )
        saved_checkpoints_info.append("Latest (last_model.pt)")

        # Record full history for this epoch
        current_lr = optimizer.param_groups[0]["lr"]
        epoch_record = {
            "epoch": epoch,
            "duration_seconds": round(epoch_duration, 2),
            "learning_rate": current_lr,
            "train": train_metrics,
            "val": val_metrics,
            "ratios": {
                "val_to_train_loss_ratio": round(val_to_train_loss_ratio, 4),
                "val_to_train_cer_ratio": round(val_to_train_cer_ratio, 4)
            },
            "best_flags": {
                "is_best_cer": is_best_cer,
                "is_best_loss": is_best_loss,
                "is_best_acc": is_best_acc
            }
        }
        training_history.append(epoch_record)

        # Update JSON log file on disk every epoch
        log_payload = {
            "config": config,
            "best_summary": best_summary,
            "history": training_history
        }
        with open(os.path.join(run_dir, "training_log.json"), "w", encoding="utf-8") as f:
            json.dump(log_payload, f, ensure_ascii=False, indent=2)

        # Print end-of-epoch summary card
        mins, secs = divmod(int(epoch_duration), 60)
        print("-" * 70)
        print(f" Epoch {epoch}/{args.epochs} Summary [Duration: {mins:02d}m {secs:02d}s | LR: {current_lr:.6f}]")
        print(f"   Train -> Loss: {train_metrics['loss']:.4f} | CER: {train_metrics['cer_percent']}% | Acc: {train_metrics['exact_match_percent']}% | WER: {train_metrics['wer_percent']}%")
        print(f"   Val   -> Loss: {val_metrics['loss']:.4f} | CER: {val_metrics['cer_percent']}% | Acc: {val_metrics['exact_match_percent']}% | WER: {val_metrics['wer_percent']}%")
        print(f"   Ratios-> Val/Train Loss: {val_to_train_loss_ratio:.2f}x | Val/Train CER: {val_to_train_cer_ratio:.2f}x")
        print(f"   Saved -> {', '.join(saved_checkpoints_info)}")
        print("-" * 70 + "\n")

        # Dynamic early stop check (allows external graceful termination at any epoch)
        if os.path.exists("STOP_TRAINING") or os.path.exists(os.path.join(run_dir, "STOP")):
            print(f"\n[Early Stop Triggered] Found stop flag. Gracefully ending training loop at epoch {epoch}.")
            break

        # Early stopping when validation CER stops improving
        epochs_without_improvement = 0 if is_best_cer else epochs_without_improvement + 1
        if args.patience > 0 and epochs_without_improvement >= args.patience:
            print(f"\n[Early Stop] Val CER has not improved for {args.patience} epochs. Best: "
                  f"{best_val_cer * 100:.2f}% at epoch {best_summary['best_cer']['epoch']}.")
            break

    print("\n" + "=" * 70)
    print(f" Training Successfully Completed! All artifacts saved to:\n {run_dir}")
    print("=" * 70 + "\n")

def parse_args():
    parser = argparse.ArgumentParser(description="CRNN Arabic Handwritten Text Recognition Training")
    parser.add_argument("--annotations-path", type=str, default="dataset/annotations.json", help="Path to annotations.json")
    parser.add_argument("--vocab-path", type=str, default=None, help="Optional path to existing vocab.json")
    parser.add_argument("--output-dir", type=str, default="outputs/runs", help="Base directory for run outputs")
    parser.add_argument("--use-clahe", action="store_true", help="Enable CLAHE contrast enhancement pipeline")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs (default: 50)")
    parser.add_argument("--batch-size", type=int, default=20, help="Batch size for training and validation (default: 20)")
    parser.add_argument("--lr", type=float, default=0.001, help="Initial learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-5, help="Optimizer weight decay")
    parser.add_argument("--img-height", type=int, default=64, help="Fixed image height (default: 64)")
    parser.add_argument("--hidden-size", type=int, default=256, help="BiLSTM hidden state size")
    parser.add_argument("--num-workers", type=int, default=6, help="DataLoader worker processes")
    parser.add_argument("--device", type=str, default="cuda", help="Device to use ('cuda' or 'cpu')")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--patience", type=int, default=8, help="Early-stop after N epochs without val CER improvement (0 = off)")
    parser.add_argument("--no-amp", action="store_true", help="Disable mixed-precision (FP16) training")
    parser.add_argument("--no-rtl-flip", action="store_true", help="Disable right-to-left image mirroring (for ablation only)")
    parser.add_argument("--max-samples", type=int, default=None, help="Sanity check: train AND validate on the first N train lines")
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    train(args)
