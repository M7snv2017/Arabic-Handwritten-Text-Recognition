#!/usr/bin/env python3
"""
Compare HTR training progress across training runs using Matplotlib.

Reads `training_log.json` files from `outputs/runs/` (skipping aborted runs
with no logged epochs), extracts ONLY the single best epoch chosen in each
training run (by default `best_cer`, matching model checkpoint selection),
and generates:
  - 4 individual high-resolution charts:
      1. 01_cer_comparison.png  (Validation CER %, lower is better)
      2. 02_wer_comparison.png  (Validation WER %, lower is better)
      3. 03_acc_comparison.png  (Validation Exact Match Accuracy %, higher is better)
      4. 04_loss_comparison.png (Validation CTC Loss, lower is better)
  - 1 combined 2x2 overview chart:
      0. 00_all_metrics_overview.png

Usage:
    python scripts/plot_training_comparison.py
    python scripts/plot_training_comparison.py --output-dir outputs/plots --dpi 300
    python scripts/plot_training_comparison.py --criterion best_cer --show
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib


@dataclass
class RunRecord:
    """Extracted best-epoch summary for a single training run."""

    run_name: str
    timestamp: str
    pipeline_mode: str  # "baseline" or "clahe"
    use_clahe: bool
    img_height: int
    vocab_size: int
    train_samples: int
    rtl_flip: bool
    amp: bool
    best_epoch: int
    total_epochs: int
    cer_percent: float
    wer_percent: float
    acc_percent: float
    loss: float


@dataclass
class TrainingStage:
    """Chronological training stage grouping matching Baseline & CLAHE runs."""

    stage_index: int
    signature: Tuple[int, int, int, bool, bool]
    label: str
    short_label: str
    baseline: Optional[RunRecord] = None
    clahe: Optional[RunRecord] = None


def format_samples(count: int) -> str:
    if count >= 1000:
        return f"{count / 1000.0:.1f}K"
    return str(count)


def load_run_record(log_path: Path, criterion: str = "best_cer") -> Optional[RunRecord]:
    """Load a single training_log.json and extract metrics from its best epoch."""
    with log_path.open("r", encoding="utf-8") as f:
        data: Dict[str, Any] = json.load(f)

    history: List[Dict[str, Any]] = data.get("history", [])
    if not history:
        return None

    config: Dict[str, Any] = data.get("config", {})
    best_summary: Dict[str, Any] = data.get("best_summary", {})

    # Determine the best epoch chosen in this training run
    best_epoch_num: Optional[int] = None
    if criterion in best_summary and "epoch" in best_summary[criterion]:
        best_epoch_num = int(best_summary[criterion]["epoch"])

    chosen_entry: Optional[Dict[str, Any]] = None
    if best_epoch_num is not None:
        chosen_entry = next(
            (entry for entry in history if int(entry.get("epoch", -1)) == best_epoch_num),
            None,
        )

    # Fallback: compute directly from history if best_summary is missing/incomplete
    if chosen_entry is None:
        if criterion == "best_loss":
            chosen_entry = min(history, key=lambda e: e["val"]["loss"])
        elif criterion == "best_acc":
            chosen_entry = max(history, key=lambda e: e["val"]["exact_match"])
        else:
            chosen_entry = min(history, key=lambda e: e["val"]["cer"])
        best_epoch_num = int(chosen_entry["epoch"])

    val_metrics = chosen_entry["val"]

    use_clahe = bool(config.get("use_clahe", False))
    pipeline_mode = str(config.get("pipeline_mode", "clahe" if use_clahe else "baseline")).lower()
    if pipeline_mode not in ("baseline", "clahe"):
        pipeline_mode = "clahe" if use_clahe else "baseline"

    run_name = log_path.parent.name
    timestamp = str(config.get("timestamp", run_name))

    return RunRecord(
        run_name=run_name,
        timestamp=timestamp,
        pipeline_mode=pipeline_mode,
        use_clahe=use_clahe,
        img_height=int(config.get("img_height", 0)),
        vocab_size=int(config.get("vocab_size", 0)),
        train_samples=int(config.get("train_samples", 0)),
        rtl_flip=bool(config.get("rtl_flip", False)),
        amp=bool(config.get("amp", False)),
        best_epoch=best_epoch_num,
        total_epochs=len(history),
        cer_percent=float(val_metrics.get("cer_percent", val_metrics["cer"] * 100.0)),
        wer_percent=float(val_metrics.get("wer_percent", val_metrics["wer"] * 100.0)),
        acc_percent=float(
            val_metrics.get("exact_match_percent", val_metrics["exact_match"] * 100.0)
        ),
        loss=float(val_metrics["loss"]),
    )


def discover_runs(
    runs_dir: Path,
    criterion: str = "best_cer",
    include_sanity: bool = False,
) -> List[RunRecord]:
    """Find and parse all valid training_log.json files in chronological order."""
    search_roots = [runs_dir]
    if include_sanity:
        sanity_dir = runs_dir.parent / "sanity"
        if sanity_dir.exists():
            search_roots.append(sanity_dir)

    records: List[RunRecord] = []
    for root in search_roots:
        if not root.exists():
            continue
        for log_path in sorted(root.rglob("training_log.json")):
            rec = load_run_record(log_path, criterion=criterion)
            if rec is not None:
                records.append(rec)

    records.sort(key=lambda r: (r.timestamp, r.run_name))
    return records


def group_into_stages(records: List[RunRecord]) -> List[TrainingStage]:
    """
    Group runs into chronological training stages by matching experiment setup
    (img_height, vocab_size, train_samples, rtl_flip, amp) so Baseline and CLAHE
    appear side-by-side for each training iteration.
    """
    stages: List[TrainingStage] = []

    for rec in records:
        sig = (rec.img_height, rec.vocab_size, rec.train_samples, rec.rtl_flip, rec.amp)

        # Pair with the most recent stage if it has the same signature and an empty slot
        matched_stage: Optional[TrainingStage] = None
        if stages and stages[-1].signature == sig:
            candidate = stages[-1]
            if rec.pipeline_mode == "baseline" and candidate.baseline is None:
                matched_stage = candidate
            elif rec.pipeline_mode == "clahe" and candidate.clahe is None:
                matched_stage = candidate

        if matched_stage is None:
            idx = len(stages) + 1
            matched_stage = TrainingStage(
                stage_index=idx,
                signature=sig,
                label="",
                short_label="",
            )
            stages.append(matched_stage)

        if rec.pipeline_mode == "clahe":
            matched_stage.clahe = rec
        else:
            matched_stage.baseline = rec

    # Assign descriptive labels derived directly from each stage's config
    total_stages = len(stages)
    for stage in stages:
        img_h, vocab_sz, n_samples, rtl_flip, amp = stage.signature
        is_sanity = n_samples <= 500
        rtl_tag = "RTL=ON" if rtl_flip else "No RTL"
        if amp:
            rtl_tag += ", AMP"

        if is_sanity:
            title = f"Sanity ({n_samples})"
        elif stage.stage_index == total_stages and rtl_flip:
            title = f"Training {stage.stage_index} (Final)"
        else:
            title = f"Training {stage.stage_index}"

        stage.label = (
            f"{title}\n"
            f"H={img_h}, V={vocab_sz}, {format_samples(n_samples)}\n"
            f"{rtl_tag}"
        )
        stage.short_label = f"{title}\nH={img_h}, {format_samples(n_samples)}, {rtl_tag}"

    return stages


def print_summary_table(stages: List[TrainingStage], criterion: str) -> None:
    """Print a concise table of all extracted best-epoch values."""
    print("\n" + "=" * 102)
    print(f"  HTR TRAINING COMPARISON SUMMARY (Best Epoch Selected by: {criterion})")
    print("=" * 102)
    header = (
        f"{'Stage':<18} | {'Pipeline':<8} | {'Best Ep':<8} | "
        f"{'CER (%)':>8} | {'WER (%)':>8} | {'Acc (%)':>8} | {'Val Loss':>8} | {'Run Folder'}"
    )
    print(header)
    print("-" * 102)

    for stage in stages:
        stage_title = stage.label.splitlines()[0]
        for label, rec in (("Baseline", stage.baseline), ("CLAHE", stage.clahe)):
            if rec is None:
                continue
            ep_str = f"{rec.best_epoch:>2}/{rec.total_epochs:<2}"
            print(
                f"{stage_title:<18} | {label:<8} | {ep_str:<8} | "
                f"{rec.cer_percent:7.2f}% | {rec.wer_percent:7.2f}% | "
                f"{rec.acc_percent:7.2f}% | {rec.loss:8.4f} | {rec.run_name}"
            )
    print("=" * 102 + "\n")


# Styling constants (colorblind-friendly, clean report palette)
COLOR_BASELINE = "#2563EB"  # Royal Blue
COLOR_CLAHE = "#EA580C"     # Vibrant Orange
COLOR_BEST_EDGE = "#0F172A"  # Deep Slate highlight border
COLOR_TEXT = "#1E293B"
COLOR_MUTED = "#475569"
COLOR_GRID = "#CBD5E1"


METRIC_SPECS = [
    {
        "key": "cer_percent",
        "filename": "01_cer_comparison.png",
        "title": "Character Error Rate (CER) Across Trainings",
        "short_title": "Validation CER (%) — Lower is Better ↓",
        "ylabel": "Validation CER (%)",
        "direction": "Lower is Better ↓",
        "lower_is_better": True,
        "fmt": "{:.2f}%",
    },
    {
        "key": "wer_percent",
        "filename": "02_wer_comparison.png",
        "title": "Word Error Rate (WER) Across Trainings",
        "short_title": "Validation WER (%) — Lower is Better ↓",
        "ylabel": "Validation WER (%)",
        "direction": "Lower is Better ↓",
        "lower_is_better": True,
        "fmt": "{:.2f}%",
    },
    {
        "key": "acc_percent",
        "filename": "03_acc_comparison.png",
        "title": "Exact Match Accuracy Across Trainings",
        "short_title": "Validation Exact Match (%) — Higher is Better ↑",
        "ylabel": "Exact Match Accuracy (%)",
        "direction": "Higher is Better ↑",
        "lower_is_better": False,
        "fmt": "{:.2f}%",
    },
    {
        "key": "loss",
        "filename": "04_loss_comparison.png",
        "title": "Validation CTC Loss Across Trainings",
        "short_title": "Validation CTC Loss — Lower is Better ↓",
        "ylabel": "Validation CTC Loss",
        "direction": "Lower is Better ↓",
        "lower_is_better": True,
        "fmt": "{:.3f}",
    },
]


def plot_metric_on_axis(
    ax: Any,
    stages: List[TrainingStage],
    spec: Dict[str, Any],
    compact: bool = False,
) -> None:
    """Render one grouped-bar metric comparison onto the given Matplotlib Axes."""
    key = spec["key"]
    fmt = spec["fmt"]
    lower_is_better = spec["lower_is_better"]

    x_positions = list(range(len(stages)))
    bar_width = 0.34
    bar_gap = 0.04  # Clean breathing room between Baseline and CLAHE bars

    # Collect all non-None values to find the overall best run and y-axis ceiling
    all_values: List[Tuple[float, int, str]] = []
    for idx, stage in enumerate(stages):
        if stage.baseline is not None:
            all_values.append((getattr(stage.baseline, key), idx, "baseline"))
        if stage.clahe is not None:
            all_values.append((getattr(stage.clahe, key), idx, "clahe"))

    best_entry = (
        min(all_values, key=lambda t: t[0])
        if lower_is_better
        else max(all_values, key=lambda t: t[0])
    )
    _, best_stage_idx, best_pipe = best_entry
    max_val = max(v for v, _, _ in all_values) if all_values else 1.0
    y_top = max_val * (1.26 if not compact else 1.28)
    if y_top <= 0:
        y_top = 1.0

    # Background grid & clean spines
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, linestyle="--", linewidth=0.8, color=COLOR_GRID, alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")

    legend_added = {"baseline": False, "clahe": False}
    half_shift = (bar_width + bar_gap) / 2.0

    for idx, stage in enumerate(stages):
        has_both = stage.baseline is not None and stage.clahe is not None

        for pipe, rec, color, offset in (
            ("baseline", stage.baseline, COLOR_BASELINE, -half_shift if has_both else 0.0),
            ("clahe", stage.clahe, COLOR_CLAHE, +half_shift if has_both else 0.0),
        ):
            if rec is None:
                continue

            val = getattr(rec, key)
            x = idx + offset
            is_best = (idx == best_stage_idx and pipe == best_pipe)

            label_text = None
            if not legend_added[pipe]:
                label_text = "Baseline (Grayscale)" if pipe == "baseline" else "Enhanced (CLAHE)"
                legend_added[pipe] = True

            ax.bar(
                x,
                val,
                width=bar_width,
                color=color,
                alpha=0.95 if is_best else 0.86,
                edgecolor=COLOR_BEST_EDGE if is_best else color,
                linewidth=2.0 if is_best else 0.6,
                zorder=3,
                label=label_text,
            )

            # Value + best epoch annotation cleanly above each bar
            val_str = fmt.format(val)
            ep_str = f"Ep {rec.best_epoch}"
            if is_best:
                annot = f"★ {val_str}\n({ep_str})"
                txt_color = "#0F172A"
                weight = "bold"
            else:
                annot = f"{val_str}\n({ep_str})"
                txt_color = COLOR_TEXT
                weight = "semibold"

            y_offset = y_top * (0.018 if not compact else 0.022)
            ax.text(
                x,
                val + y_offset,
                annot,
                ha="center",
                va="bottom",
                fontsize=7.8 if compact else 9.5,
                fontweight=weight,
                color=txt_color,
                linespacing=1.22,
                zorder=5,
            )

    ax.set_ylim(0, y_top)
    ax.set_xticks(x_positions)
    ax.set_xticklabels(
        [s.short_label if compact else s.label for s in stages],
        fontsize=8.5 if compact else 9.5,
        color=COLOR_TEXT,
    )
    ax.tick_params(axis="y", labelsize=9 if compact else 10, colors=COLOR_MUTED)
    ax.set_ylabel(spec["ylabel"], fontsize=10 if compact else 11, fontweight="bold", color=COLOR_TEXT)

    if compact:
        ax.set_title(
            spec["short_title"],
            fontsize=11.5,
            fontweight="bold",
            color=COLOR_TEXT,
            pad=10,
        )
    else:
        ax.set_title(
            f"{spec['title']}\n",
            fontsize=14,
            fontweight="bold",
            color=COLOR_TEXT,
            pad=10,
        )
        # Subtitle right beneath main title
        ax.text(
            0.5,
            1.02,
            f"Best Epoch per Training Run  •  {spec['direction']}  •  ★ Marks Overall Best",
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=9.5,
            color=COLOR_MUTED,
        )
        ax.legend(
            loc="upper right",
            frameon=True,
            facecolor="white",
            edgecolor="#E2E8F0",
            fontsize=9.5,
        )


def generate_plots(
    stages: List[TrainingStage],
    output_dir: Path,
    criterion: str,
    dpi: int = 300,
    show: bool = False,
) -> List[Path]:
    """Generate the 4 individual metric PNGs plus 1 combined 2x2 overview PNG."""
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False

    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: List[Path] = []

    # 1. Generate 4 separate metric images (CER, WER, Exact Match Accuracy, Loss)
    for spec in METRIC_SPECS:
        fig, ax = plt.subplots(figsize=(10.5, 6.2), facecolor="white")
        ax.set_facecolor("white")

        plot_metric_on_axis(ax, stages, spec, compact=False)

        # Footer note explaining best-epoch selection
        fig.text(
            0.5,
            0.015,
            f"Source: outputs/runs/*/training_log.json  |  Best epoch chosen per training by '{criterion}'",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#64748B",
            style="italic",
        )

        fig.tight_layout(rect=[0.0, 0.04, 1.0, 0.98])
        out_path = output_dir / spec["filename"]
        fig.savefig(out_path, dpi=dpi, facecolor="white")
        saved_paths.append(out_path)
        if not show:
            plt.close(fig)

    # 2. Generate 1 combined 2x2 overview image with all 4 metrics together
    fig, axes = plt.subplots(2, 2, figsize=(16, 10.5), facecolor="white")
    axes_flat = axes.flatten()

    for ax, spec in zip(axes_flat, METRIC_SPECS):
        ax.set_facecolor("white")
        plot_metric_on_axis(ax, stages, spec, compact=True)

    # Single shared legend at top center
    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.suptitle(
        "Arabic HTR Training Progress — Best Epoch Comparison Across Trainings",
        fontsize=16,
        fontweight="bold",
        color=COLOR_TEXT,
        y=0.975,
    )
    fig.text(
        0.5,
        0.935,
        f"Each bar shows the single best epoch chosen in that training run (selected by '{criterion}')  •  ★ Marks Overall Best",
        ha="center",
        va="top",
        fontsize=10.5,
        color=COLOR_MUTED,
    )
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.905),
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        fontsize=10.5,
    )

    fig.tight_layout(rect=[0.01, 0.02, 0.99, 0.87], h_pad=3.0, w_pad=2.5)
    overview_path = output_dir / "00_all_metrics_overview.png"
    fig.savefig(overview_path, dpi=dpi, facecolor="white")
    saved_paths.insert(0, overview_path)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return saved_paths


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Plot best-epoch comparison charts across HTR trainings from training_log.json files."
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=project_root / "outputs" / "runs",
        help="Directory containing run_*/training_log.json folders (default: outputs/runs)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "outputs" / "plots",
        help="Directory to save generated PNG charts (default: outputs/plots)",
    )
    parser.add_argument(
        "--criterion",
        choices=["best_cer", "best_loss", "best_acc"],
        default="best_cer",
        help="Which best epoch to pick from each training_log.json (default: best_cer)",
    )
    parser.add_argument(
        "--include-sanity",
        action="store_true",
        help="Also include sanity check runs from outputs/sanity/",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Output image DPI resolution (default: 300)",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Open interactive Matplotlib windows in addition to saving PNGs",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    records = discover_runs(
        runs_dir=args.runs_dir,
        criterion=args.criterion,
        include_sanity=args.include_sanity,
    )
    if not records:
        raise SystemExit(
            f"[Error] No valid training_log.json files with logged epochs found in: {args.runs_dir}"
        )

    stages = group_into_stages(records)
    print_summary_table(stages, criterion=args.criterion)

    saved_paths = generate_plots(
        stages=stages,
        output_dir=args.output_dir,
        criterion=args.criterion,
        dpi=args.dpi,
        show=args.show,
    )

    print("Saved comparison charts:")
    for p in saved_paths:
        print(f"  - {p}")


if __name__ == "__main__":
    main()
