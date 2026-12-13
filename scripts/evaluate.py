import os
import sys
import time
import json
import argparse
from typing import Dict, Any, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from model import CRNN
from image_Preprocessing import MuharafDataset, htr_collate_fn
from vocab import CharVocab
from metrics import MetricTracker, compute_cer, compute_wer, compute_exact_match

class EvalProgressBar:
    """Live progress bar for evaluation."""
    def __init__(self, total_images: int, total_batches: int, desc: str = "Evaluating", bar_length: int = 25):
        self.total_images = total_images
        self.total_batches = total_batches
        self.desc = desc
        self.bar_length = bar_length
        self.start_time = time.time()
        self.processed_images = 0

    def update(self, batch_size: int, cer: float, acc: float, wer: float):
        self.processed_images += batch_size
        curr_imgs = min(self.processed_images, self.total_images)
        fraction = curr_imgs / max(1, self.total_images)
        percent = fraction * 100.0

        filled_len = int(round(self.bar_length * fraction))
        bar = "=" * (filled_len - 1) + ">" if filled_len > 0 else ""
        bar = (bar + "-" * (self.bar_length - len(bar)))[:self.bar_length]

        elapsed = time.time() - self.start_time
        speed = curr_imgs / max(0.001, elapsed)
        remaining = max(0, self.total_images - curr_imgs)
        eta = remaining / max(0.001, speed)

        mins, secs = divmod(int(eta), 60)
        eta_str = f"{mins:02d}:{secs:02d}"

        line = (
            f"\r[{self.desc}] [{bar}] {percent:5.1f}% | "
            f"{curr_imgs:>5}/{self.total_images} imgs | "
            f"CER: {cer * 100:.2f}% | WER: {wer * 100:.2f}% | Acc: {acc * 100:.2f}% | "
            f"{speed:4.1f} img/s | ETA: {eta_str}"
        )
        sys.stdout.write(line)
        sys.stdout.flush()

    def close(self):
        sys.stdout.write("\n")
        sys.stdout.flush()

def load_model_and_vocab(checkpoint_path: str, annotations_path: str, device: torch.device):
    """Loads model weights and recovers the corresponding vocabulary."""
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found at: {checkpoint_path}")

    # Check for vocab.json in the same directory as checkpoint, or dataset root
    ckpt_dir = os.path.dirname(os.path.abspath(checkpoint_path))
    local_vocab = os.path.join(ckpt_dir, "vocab.json")
    dataset_vocab = os.path.join(os.path.dirname(annotations_path), "vocab.json")
    
    if os.path.exists(local_vocab):
        vocab = CharVocab.load(local_vocab)
    elif os.path.exists(dataset_vocab):
        vocab = CharVocab.load(dataset_vocab)
    else:
        print("[Info] vocab.json not found in checkpoint folder. Generating from annotations...")
        vocab = CharVocab.from_annotations(annotations_path)

    # Load checkpoint state and recover img_height configuration
    raw_state = torch.load(checkpoint_path, map_location=device)
    ckpt_img_h = 64
    if isinstance(raw_state, dict):
        if "config" in raw_state and "img_height" in raw_state["config"]:
            ckpt_img_h = raw_state["config"]["img_height"]
        state_dict = raw_state.get("model_state_dict", raw_state)
    else:
        state_dict = raw_state

    # Initialize CRNN
    model = CRNN(vocab_size=len(vocab), img_height=ckpt_img_h).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    return model, vocab

def run_evaluation(
    model: CRNN,
    dataloader: DataLoader,
    vocab: CharVocab,
    device: torch.device,
    desc: str = "Evaluating"
) -> Dict[str, Any]:
    """Evaluates a model over a dataset split and records qualitative predictions."""
    tracker = MetricTracker()
    criterion = nn.CTCLoss(blank=vocab.BLANK_IDX, zero_infinity=True)
    
    total_imgs = len(dataloader.dataset)
    pbar = EvalProgressBar(total_images=total_imgs, total_batches=len(dataloader), desc=desc)

    sample_predictions = []
    
    start_time = time.time()
    with torch.no_grad():
        for batch in dataloader:
            images = batch["images"].to(device)
            targets = batch["targets"].to(device)
            input_lengths = batch["input_lengths"].to(device)
            target_lengths = batch["target_lengths"].to(device)
            texts = batch["texts"]
            paths = batch["image_paths"]
            batch_size = images.size(0)

            logits = model(images)
            log_probs = F.log_softmax(logits, dim=-1).permute(1, 0, 2)
            loss = criterion(log_probs, targets, input_lengths, target_lengths)
            loss_val = loss.item() if torch.isfinite(loss) else 0.0

            preds = model.decode_greedy(logits, vocab)
            tracker.update(loss=loss_val, preds=preds, targets=texts)

            # Store first few sample predictions for qualitative review
            for img_path, gt, pred in zip(paths, texts, preds):
                if len(sample_predictions) < 30:
                    sample_cer = compute_cer(pred, gt)
                    sample_wer = compute_wer(pred, gt)
                    sample_match = compute_exact_match(pred, gt)
                    sample_predictions.append({
                        "image": img_path,
                        "ground_truth": gt,
                        "predicted": pred,
                        "cer": round(sample_cer, 4),
                        "wer": round(sample_wer, 4),
                        "exact_match": bool(sample_match)
                    })

            pbar.update(
                batch_size=batch_size,
                cer=tracker.cer,
                acc=tracker.exact_match,
                wer=tracker.wer
            )

    pbar.close()
    duration = time.time() - start_time
    summary = tracker.get_summary()
    summary["duration_sec"] = round(duration, 2)
    summary["avg_latency_ms_per_image"] = round((duration / max(1, total_imgs)) * 1000, 2)
    return summary, sample_predictions

def display_results_table(title: str, summary: Dict[str, Any], samples: List[Dict[str, Any]], num_display: int = 5):
    """Prints a beautiful evaluation scorecard and sample qualitative predictions."""
    print("\n" + "=" * 76)
    print(f"| {title.center(72)} |")
    print("=" * 76)
    print(f"  * Total Test Samples:    {summary['total_samples']:,} text lines")
    print(f"  * Character Error (CER): {summary['cer_percent']}%")
    print(f"  * Word Error Rate (WER): {summary['wer_percent']}%")
    print(f"  * Exact Match Accuracy:  {summary['exact_match_percent']}%")
    print(f"  * Average Latency:       {summary['avg_latency_ms_per_image']} ms / image")
    print("-" * 76)
    print("  Qualitative Sample Predictions (Ground Truth vs Model Output):")
    print("-" * 76)
    
    for i, s in enumerate(samples[:num_display]):
        status = "[MATCH]" if s["exact_match"] else "[ERROR]"
        print(f"  [{i+1:02d}] {status} CER: {s['cer'] * 100:.1f}%")
        print(f"       Target: {s['ground_truth']}")
        print(f"       Output: {s['predicted']}")
        print()
    print("=" * 76 + "\n")

def evaluate():
    parser = argparse.ArgumentParser(description="Evaluate Arabic HTR CRNN Model")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to model checkpoint")
    parser.add_argument("--annotations-path", type=str, default="dataset/annotations.json")
    parser.add_argument("--split", type=str, default="test", choices=["test", "val", "train"])
    parser.add_argument("--use-clahe", action="store_true", help="Force CLAHE preprocessing")
    parser.add_argument("--batch-size", type=int, default=20, help="Batch size for evaluation (default: 20)")
    parser.add_argument("--compare", action="store_true", help="Run comparative benchmark: Baseline vs CLAHE")
    parser.add_argument("--output-json", type=str, default="outputs/evaluation_results.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # If --compare is passed, evaluate both baseline and CLAHE models side-by-side
    if args.compare:
        print("\n" + "=" * 76)
        print(" " * 16 + "COMPARATIVE BENCHMARK: BASELINE vs CLAHE")
        print("=" * 76)
        
        models_to_test = [
            ("Baseline (Without CLAHE)", "dataset/best_normal.pt", False),
            ("Enhanced (With CLAHE)", "dataset/best_clahe.pt", True)
        ]
        
        comparison_results = {}
        for name, ckpt, clahe_flag in models_to_test:
            if not os.path.exists(ckpt):
                # Check outputs folder fallback
                fallback = os.path.join("outputs", os.path.basename(ckpt))
                if os.path.exists(fallback):
                    ckpt = fallback
                else:
                    print(f"\n[Notice] Checkpoint '{ckpt}' not found. Train this model first using:\n"
                          f"  python scripts/train.py {'--use-clahe' if clahe_flag else ''}\n")
                    continue

            print(f"\n--> Evaluating {name} on '{args.split}' split...")
            try:
                model, vocab = load_model_and_vocab(ckpt, args.annotations_path, device)
                dataset = MuharafDataset(
                    json_path=args.annotations_path,
                    split=args.split,
                    use_clahe=clahe_flag,
                    img_height=model.img_height,
                    vocab=vocab
                )
                loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, collate_fn=htr_collate_fn)
                
                summary, samples = run_evaluation(model, loader, vocab, device, desc=name[:15])
                display_results_table(f"Evaluation Scorecard: {name}", summary, samples)
                comparison_results[name] = {"metrics": summary, "samples": samples}
                
                # Also save individual report so separate runs aren't needed
                indiv_file = "evaluation_clahe.json" if clahe_flag else "evaluation_normal.json"
                indiv_path = os.path.join(os.path.dirname(os.path.abspath(args.output_json)), indiv_file)
                try:
                    with open(indiv_path, "w", encoding="utf-8") as f_indiv:
                        json.dump({
                            "checkpoint": ckpt,
                            "split": args.split,
                            "use_clahe": clahe_flag,
                            "summary": summary,
                            "samples": samples
                        }, f_indiv, ensure_ascii=False, indent=2)
                except Exception:
                    pass
            except Exception as e:
                print(f"[Error] Failed to evaluate {name}: {e}")

        if comparison_results:
            os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
            with open(args.output_json, "w", encoding="utf-8") as f:
                json.dump(comparison_results, f, ensure_ascii=False, indent=2)
            print(f"[Success] Comparative benchmark report saved to: {args.output_json}")
        return

    # Single model evaluation
    checkpoint = args.checkpoint
    if checkpoint is None:
        # Default fallback search order
        candidates = [
            ("dataset/best_clahe.pt", True),
            ("dataset/best_normal.pt", False),
            ("outputs/best_clahe.pt", True),
            ("outputs/best_normal.pt", False)
        ]
        for c_path, c_clahe in candidates:
            if os.path.exists(c_path):
                checkpoint = c_path
                if not args.use_clahe and c_clahe:
                    args.use_clahe = True
                break

    if checkpoint is None or not os.path.exists(checkpoint):
        print("\n" + "=" * 70)
        print("  Evaluation Error: No trained model checkpoint found.")
        print("  Please train the model first by running:")
        print("    python scripts/train.py              (for Baseline model)")
        print("    python scripts/train.py --use-clahe  (for CLAHE model)")
        print("  Or pass an explicit checkpoint using: --checkpoint <path/to/model.pt>")
        print("=" * 70 + "\n")
        return

    print(f"\nLoading model from: {checkpoint} (CLAHE: {args.use_clahe})")
    model, vocab = load_model_and_vocab(checkpoint, args.annotations_path, device)
    
    dataset = MuharafDataset(
        json_path=args.annotations_path,
        split=args.split,
        use_clahe=args.use_clahe,
        img_height=model.img_height,
        vocab=vocab
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, collate_fn=htr_collate_fn)

    print(f"Evaluating on '{args.split}' split ({len(dataset)} text lines)...")
    summary, samples = run_evaluation(model, loader, vocab, device, desc="Evaluation")
    
    display_results_table(f"CRNN Evaluation Results ({os.path.basename(checkpoint)})", summary, samples)

    # Save output report
    os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
    report = {
        "checkpoint": checkpoint,
        "split": args.split,
        "use_clahe": args.use_clahe,
        "summary": summary,
        "samples": samples
    }
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"Detailed evaluation metrics saved to: {args.output_json}\n")

if __name__ == "__main__":
    evaluate()
