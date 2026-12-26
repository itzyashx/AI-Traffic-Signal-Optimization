"""Runnable Confusion Matrix, Accuracy & Evaluation Graphs Generator (Project SoAI-197).

Supports three modes so ANY user can run it immediately (even without GPU/matplotlib):

1. Zero-setup Simulation Recall Audit (default):
       python evaluation/confusion_matrix.py
   Evaluates class-asymmetric YOLOv8s-style detection recall across
   [car, motorcycle, bus, truck, background] (clearly labeled as a simulated
   perception audit, NOT real COCO val2017 results) and ALSO plots a 4-panel
   summary from the repo's real verified `results/reports/rule_vs_fixed.csv`.

2. Real Traffic.csv Regime Classifier Confusion Matrix (zero-GPU, pure Python or sklearn):
       python evaluation/confusion_matrix.py --mode traffic-csv --csv Traffic.csv
   Uses chronological split (Date < 24 Train / Date >= 24 Unseen Test) to classify
   `Traffic Situation` (low, normal, high, heavy) from vehicle counts & time.

3. Real YOLOv8s Object Detection Audit (requires ultralytics + COCO val2017):
       python evaluation/confusion_matrix.py --mode yolo --images val2017 --labels labels/val2017
   Runs pretrained `yolov8s.pt` (conf=0.25, IoU>=0.5) on real annotated images.

Outputs (saved under `results/`):
  - results/graphs/cm_counts.svg (& .png when matplotlib is installed)
  - results/graphs/cm_normalised.svg (& .png when matplotlib is installed)
  - results/graphs/rule_vs_fixed_summary.svg (from real Stage 1 SUMO CSV)
  - results/csv/vision_metrics.json
  - results/csv/vision_classification_report.csv
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import random
from pathlib import Path
from typing import Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
GRAPHS_DIR = REPO_ROOT / "results" / "graphs"
CSV_DIR = REPO_ROOT / "results" / "csv"

VEHICLE_CLASSES = ["car", "motorcycle", "bus", "truck", "background"]
TRAFFIC_REGIMES = ["low", "normal", "high", "heavy"]

# Default simulated perception recall values matching dashboard/simulation.js
DEFAULT_RECALL = {
    "car": 0.93,
    "motorcycle": 0.78,
    "bus": 0.95,
    "truck": 0.89,
}


def compute_metrics(matrix: list[list[int]], labels: Sequence[str]) -> dict:
    """Compute exact Accuracy, per-class Precision/Recall/F1, and Macro/Micro averages."""
    n = len(labels)
    total = sum(sum(row) for row in matrix)
    correct = sum(matrix[i][i] for i in range(n))
    accuracy = correct / total if total > 0 else 0.0

    per_class = []
    tp_sum = fp_sum = fn_sum = 0
    for i, label in enumerate(labels):
        tp = matrix[i][i]
        fn = sum(matrix[i][j] for j in range(n)) - tp
        fp = sum(matrix[r][i] for r in range(n)) - tp
        support = tp + fn
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class.append(
            {
                "class": label,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "support": support,
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
            }
        )
        if label != "background":
            tp_sum += tp
            fp_sum += fp
            fn_sum += fn

    # Compute macro over foreground classes (excluding background row if present)
    fg = [c for c in per_class if c["class"] != "background" and c["support"] > 0]
    if not fg:
        fg = [c for c in per_class if c["support"] > 0]
    macro_p = sum(c["precision"] for c in fg) / max(1, len(fg))
    macro_r = sum(c["recall"] for c in fg) / max(1, len(fg))
    macro_f1 = sum(c["f1"] for c in fg) / max(1, len(fg))

    # Foreground accuracy (excluding pure background-background cell)
    fg_correct = sum(matrix[i][i] for i, lbl in enumerate(labels) if lbl != "background")
    fg_total = total - (
        matrix[labels.index("background")][labels.index("background")]
        if "background" in labels
        else 0
    )

    return {
        "total_samples": total,
        "overall_accuracy": round(accuracy, 4),
        "foreground_accuracy": round(fg_correct / fg_total, 4) if fg_total > 0 else round(accuracy, 4),
        "macro_precision": round(macro_p, 4),
        "macro_recall": round(macro_r, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class": per_class,
        "labels": list(labels),
        "matrix": matrix,
    }


def color_for_ratio(r: float) -> str:
    """Clean slate-to-teal heatmap color ramp."""
    r = max(0.0, min(1.0, r))
    # Interpolate #132238 -> #0d9488 -> #5eead4
    if r < 0.55:
        t = r / 0.55
        red = int(19 + (13 - 19) * t)
        grn = int(34 + (148 - 34) * t)
        blu = int(56 + (136 - 56) * t)
    else:
        t = (r - 0.55) / 0.45
        red = int(13 + (94 - 13) * t)
        grn = int(148 + (234 - 148) * t)
        blu = int(136 + (212 - 136) * t)
    return f"rgb({red},{grn},{blu})"


def write_confusion_svg(
    out_path: Path,
    matrix: list[list[int]],
    labels: Sequence[str],
    title: str,
    subtitle: str,
    normalised: bool = False,
) -> None:
    """Write a crisp, publication-quality SVG confusion matrix (zero dependencies)."""
    n = len(labels)
    cell = 78
    pad_l = 128
    pad_t = 92
    pad_r = 46
    pad_b = 76
    w = pad_l + n * cell + pad_r
    h = pad_t + n * cell + pad_b

    disp_vals: list[list[float]] = []
    max_val = 1.0
    for i in range(n):
        row_sum = sum(matrix[i]) or 1
        vals = [matrix[i][j] / row_sum if normalised else float(matrix[i][j]) for j in range(n)]
        disp_vals.append(vals)
        max_val = max(max_val, max(vals))

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        f'style="font-family: Inter, Segoe UI, Arial, sans-serif; background:#0b111e;">',
        f'<rect width="{w}" height="{h}" fill="#0b111e" rx="12"/>',
        f'<text x="{w/2:.1f}" y="34" fill="#f1f5f9" font-size="16" font-weight="700" text-anchor="middle">{html.escape(title)}</text>',
        f'<text x="{w/2:.1f}" y="56" fill="#94a3b8" font-size="11.5" text-anchor="middle">{html.escape(subtitle)}</text>',
    ]

    for i in range(n):
        ry = pad_t + i * cell
        # Row label (True)
        parts.append(
            f'<text x="{pad_l - 12}" y="{ry + cell/2 + 4:.1f}" fill="#e2e8f0" font-size="12" '
            f'font-weight="600" text-anchor="end">{html.escape(labels[i])}</text>'
        )
        for j in range(n):
            cx = pad_l + j * cell
            val = disp_vals[i][j]
            ratio = val if normalised else (val / max_val if max_val > 0 else 0.0)
            fill = color_for_ratio(ratio)
            text_col = "#042f2e" if ratio > 0.62 else "#f8fafc"
            txt = f"{val*100:.1f}%" if normalised else f"{int(matrix[i][j])}"
            parts.append(
                f'<rect x="{cx+2}" y="{ry+2}" width="{cell-4}" height="{cell-4}" rx="6" '
                f'fill="{fill}" stroke="rgba(148,163,184,0.22)" stroke-width="1"/>'
            )
            parts.append(
                f'<text x="{cx + cell/2:.1f}" y="{ry + cell/2 + 5:.1f}" fill="{text_col}" '
                f'font-size="13.5" font-weight="700" text-anchor="middle">{txt}</text>'
            )

    # Column labels (Predicted)
    for j in range(n):
        cx = pad_l + j * cell + cell / 2
        parts.append(
            f'<text x="{cx:.1f}" y="{pad_t + n*cell + 22}" fill="#e2e8f0" font-size="11.5" '
            f'font-weight="600" text-anchor="middle">{html.escape(labels[j])}</text>'
        )

    parts.append(
        f'<text x="{pad_l + (n*cell)/2:.1f}" y="{h - 20}" fill="#5eead4" font-size="12" '
        f'font-weight="700" text-anchor="middle">Predicted Class</text>'
    )
    parts.append(
        f'<text x="24" y="{pad_t + (n*cell)/2:.1f}" fill="#5eead4" font-size="12" '
        f'font-weight="700" text-anchor="middle" transform="rotate(-90 24 {pad_t + (n*cell)/2:.1f})">Actual (Ground Truth)</text>'
    )
    parts.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts), encoding="utf-8")


def try_write_matplotlib_png(
    out_path: Path,
    matrix: list[list[int]],
    labels: Sequence[str],
    title: str,
    normalised: bool = False,
) -> bool:
    """Optionally emit a 300-DPI PNG if matplotlib is installed."""
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except ImportError:
        return False

    n = len(labels)
    data = []
    for i in range(n):
        s = sum(matrix[i]) or 1
        data.append([matrix[i][j] / s if normalised else matrix[i][j] for j in range(n)])

    fig, ax = plt.subplots(figsize=(6.8, 5.8))
    im = ax.imshow(data, cmap="YlGnBu")
    ax.set_xticks(range(n), labels=labels, rotation=25, ha="right")
    ax.set_yticks(range(n), labels=labels)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Actual Class")
    ax.set_title(title, fontsize=11, fontweight="bold", pad=12)

    max_v = max(max(row) for row in data) or 1
    for i in range(n):
        for j in range(n):
            v = data[i][j]
            txt = f"{v*100:.1f}%" if normalised else f"{int(v)}"
            ax.text(j, i, txt, ha="center", va="center", color="white" if v > max_v * 0.55 else "black", fontsize=9, fontweight="bold")

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return True


def write_rule_vs_fixed_svg(csv_path: Path, out_path: Path) -> bool:
    """Generate a 4-panel improvement summary graph directly from real verified Stage 1 SUMO CSV."""
    if not csv_path.exists():
        return False

    data: dict[str, dict[str, float]] = {}
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            scen = row["scenario"]
            metric = row["metric"]
            imp = float(row["improvement_pct"])
            data.setdefault(scen, {})[metric] = imp

    scenarios = [s for s in ["low", "medium", "high", "uneven"] if s in data]
    metrics = [
        ("avg_waiting_time_s", "Wait Time ↓ (%)", "#14b8a6"),
        ("avg_queue_veh", "Queue Length ↓ (%)", "#38bdf8"),
        ("avg_travel_time_s", "Travel Time ↓ (%)", "#f59e0b"),
        ("avg_delay_s", "Delay ↓ (%)", "#22c55e"),
    ]
    w, h = 760, 320
    pad_l, pad_r, pad_t, pad_b = 54, 24, 68, 56
    cw, ch = w - pad_l - pad_r, h - pad_t - pad_b
    max_imp = 65.0

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        f'style="font-family: Inter, Segoe UI, Arial, sans-serif; background:#0b111e;">',
        f'<rect width="{w}" height="{h}" fill="#0b111e" rx="12"/>',
        f'<text x="{w/2}" y="28" fill="#f1f5f9" font-size="15.5" font-weight="700" text-anchor="middle">'
        f'Stage 1 SUMO Verified Improvement: Rule-Based vs Fixed-Time (30s)</text>',
        f'<text x="{w/2}" y="47" fill="#94a3b8" font-size="11" text-anchor="middle">'
        f'Source: results/reports/rule_vs_fixed.csv · Paired t-test across 5 seeds (900s episodes)</text>',
    ]

    # Grid lines
    for tick in [0, 15, 30, 45, 60]:
        y = pad_t + ch - (tick / max_imp) * ch
        parts.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{w-pad_r}" y2="{y:.1f}" stroke="rgba(148,163,184,0.16)" stroke-width="1"/>')
        parts.append(f'<text x="{pad_l-8}" y="{y+4:.1f}" fill="#94a3b8" font-size="10" text-anchor="end">{tick}%</text>')

    group_w = cw / max(1, len(scenarios))
    bar_w = min(28, (group_w - 28) / len(metrics))
    for si, scen in enumerate(scenarios):
        g_start = pad_l + si * group_w + (group_w - (bar_w * len(metrics) + 12)) / 2
        for mi, (key, _, col) in enumerate(metrics):
            val = max(0.0, data[scen].get(key, 0.0))
            bh = (min(max_imp, val) / max_imp) * ch
            x = g_start + mi * (bar_w + 4)
            y = pad_t + ch - bh
            parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="3" fill="{col}"/>')
            parts.append(f'<text x="{x + bar_w/2:.1f}" y="{y - 4:.1f}" fill="#f1f5f9" font-size="8.8" font-weight="700" text-anchor="middle">{val:.0f}%</text>')
        parts.append(
            f'<text x="{pad_l + si*group_w + group_w/2:.1f}" y="{pad_t + ch + 20}" fill="#e2e8f0" '
            f'font-size="12" font-weight="700" text-anchor="middle">{scen.upper()}</text>'
        )

    # Legend
    lx = pad_l
    for _, label, col in metrics:
        parts.append(f'<rect x="{lx}" y="{h - 22}" width="11" height="11" rx="2" fill="{col}"/>')
        parts.append(f'<text x="{lx + 16}" y="{h - 12}" fill="#cbd5e1" font-size="10.5">{html.escape(label)}</text>')
        lx += 165

    parts.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts), encoding="utf-8")
    return True


def run_simulated_audit(seed: int = 197, samples_per_class: int = 250) -> tuple[list[list[int]], list[str], str]:
    """Deterministic simulation of YOLOv8s per-class recall dropout & minor confusions.

    Explicitly labeled as a simulated recall audit (NOT COCO val2017 ground-truth).
    """
    rng = random.Random(seed)
    labels = VEHICLE_CLASSES
    n = len(labels)
    mat = [[0] * n for _ in range(n)]

    # Ground-truth counts scaled realistically across vehicle types
    counts = {"car": int(samples_per_class * 2.0), "motorcycle": samples_per_class, "bus": int(samples_per_class * 0.7), "truck": int(samples_per_class * 0.8)}
    for i, cls in enumerate(labels[:4]):
        rec = DEFAULT_RECALL[cls]
        for _ in range(counts[cls]):
            p = rng.random()
            if p < rec:
                mat[i][i] += 1  # True Positive
            elif p < rec + 0.025 and cls == "truck":
                mat[i][labels.index("bus")] += 1  # rare heavy-vehicle confusion
            elif p < rec + 0.025 and cls == "bus":
                mat[i][labels.index("truck")] += 1
            else:
                mat[i][labels.index("background")] += 1  # Missed detection (FN)

    # Small number of false positives from background clutter
    bg_i = labels.index("background")
    for j, cls in enumerate(labels[:4]):
        mat[bg_i][j] = rng.randint(4, 14)

    note = "Simulated Recall Audit (matches dashboard sliders; NOT COCO val2017)"
    return mat, labels, note


def run_traffic_csv_classifier(csv_path: Path) -> tuple[list[list[int]], list[str], str]:
    """Train & evaluate a pure-Python Gaussian Naive Bayes classifier on real Traffic.csv."""
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    train_rows = []
    test_rows = []
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sit = str(row.get("Traffic Situation", "")).strip().lower()
            if sit not in TRAFFIC_REGIMES:
                continue
            feats = [
                float(row.get("CarCount", 0) or 0),
                float(row.get("BikeCount", 0) or 0),
                float(row.get("BusCount", 0) or 0),
                float(row.get("TruckCount", 0) or 0),
            ]
            day = int(float(row.get("Date", 1) or 1))
            if day < 24:
                train_rows.append((feats, sit))
            else:
                test_rows.append((feats, sit))

    if not train_rows or not test_rows:
        raise ValueError("Traffic.csv must contain both Date < 24 (train) and Date >= 24 (test) rows.")

    # Fit Gaussian Naive Bayes (zero external dependencies)
    by_cls: dict[str, list[list[float]]] = {c: [] for c in TRAFFIC_REGIMES}
    for feats, sit in train_rows:
        by_cls[sit].append(feats)

    stats = {}
    total_tr = len(train_rows)
    for c, items in by_cls.items():
        if not items:
            continue
        means = [sum(r[k] for r in items) / len(items) for k in range(4)]
        variances = [
            max(1e-3, sum((r[k] - means[k]) ** 2 for r in items) / len(items))
            for k in range(4)
        ]
        stats[c] = (math.log(len(items) / total_tr), means, variances)

    idx_map = {c: i for i, c in enumerate(TRAFFIC_REGIMES)}
    mat = [[0] * 4 for _ in range(4)]
    for feats, actual in test_rows:
        best_c = TRAFFIC_REGIMES[0]
        best_ll = -1e18
        for c, (log_prior, means, variances) in stats.items():
            ll = log_prior
            for k in range(4):
                ll += -0.5 * math.log(2 * math.pi * variances[k]) - ((feats[k] - means[k]) ** 2) / (2 * variances[k])
            if ll > best_ll:
                best_ll = ll
                best_c = c
        mat[idx_map[actual]][idx_map[best_c]] += 1

    note = f"GaussianNB on {csv_path.name} (Train Date<24: {len(train_rows)}, Test Date>=24: {len(test_rows)})"
    return mat, TRAFFIC_REGIMES, note


def run_yolo_eval(images_dir: Path, labels_dir: Path, model_name: str, conf: float) -> tuple[list[list[int]], list[str], str]:
    """Run real YOLOv8s evaluation on annotated COCO-format images (requires ultralytics)."""
    try:
        from ultralytics import YOLO  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Mode 'yolo' requires ultralytics (`pip install ultralytics`). "
            "Run `--mode audit` or `--mode traffic-csv` for zero-GPU execution."
        ) from exc

    coco_map = {2: 0, 3: 1, 5: 2, 7: 3}  # car, motorcycle, bus, truck
    labels = VEHICLE_CLASSES
    mat = [[0] * 5 for _ in range(5)]
    model = YOLO(model_name)

    def iou_xyxy(a, b) -> float:
        x1, y1 = max(a[0], b[0]), max(a[1], b[1])
        x2, y2 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
        area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
        return inter / max(1e-9, area_a + area_b - inter)

    img_files = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    for img_p in img_files:
        res = model(str(img_p), conf=conf, verbose=False)[0]
        h, w = res.orig_shape
        preds = []
        for box in res.boxes:
            cid = int(box.cls[0])
            if cid in coco_map:
                preds.append((coco_map[cid], box.xyxy[0].tolist()))

        gts = []
        lbl_p = labels_dir / f"{img_p.stem}.txt"
        if lbl_p.exists():
            for line in lbl_p.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) < 5:
                    continue
                cid = int(parts[0])
                if cid not in coco_map:
                    continue
                xc, yc, bw, bh = map(float, parts[1:5])
                gts.append((coco_map[cid], [(xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h]))

        matched_pred = set()
        for g_cls, g_box in gts:
            best_j, best_iou = -1, 0.5
            for j, (_, p_box) in enumerate(preds):
                if j in matched_pred:
                    continue
                ov = iou_xyxy(g_box, p_box)
                if ov >= best_iou:
                    best_iou = ov
                    best_j = j
            if best_j >= 0:
                matched_pred.add(best_j)
                mat[g_cls][preds[best_j][0]] += 1
            else:
                mat[g_cls][4] += 1  # missed -> background

        for j, (p_cls, _) in enumerate(preds):
            if j not in matched_pred:
                mat[4][p_cls] += 1  # false positive from background

    return mat, labels, f"Real {model_name} evaluation (conf={conf}, IoU>=0.5, {len(img_files)} images)"


def print_summary(metrics: dict, mode_note: str) -> None:
    """Pretty-print confusion matrix & accuracy report to stdout."""
    labels = metrics["labels"]
    mat = metrics["matrix"]

    print("=" * 74)
    print("  CONFUSION MATRIX & ACCURACY REPORT — Project SoAI-197")
    print(f"  Source: {mode_note}")
    print("=" * 74)
    col_w = 12
    print(" " * 14 + "".join(f"{l:>{col_w}}" for l in labels))
    for i, lbl in enumerate(labels):
        print(f"  {lbl:<12}" + "".join(f"{mat[i][j]:>{col_w}d}" for j in range(len(labels))))

    print("-" * 74)
    print(f"  Overall Accuracy    : {metrics['overall_accuracy']*100:6.2f}%")
    if "background" in labels:
        print(f"  Foreground Accuracy : {metrics['foreground_accuracy']*100:6.2f}%")
    print(f"  Macro Precision     : {metrics['macro_precision']*100:6.2f}%")
    print(f"  Macro Recall        : {metrics['macro_recall']*100:6.2f}%")
    print(f"  Macro F1-Score      : {metrics['macro_f1']*100:6.2f}%")
    print("-" * 74)
    print(f"  {'Class':<12} {'TP':>6} {'FP':>6} {'FN':>6} {'Prec':>9} {'Recall':>9} {'F1':>9}")
    for c in metrics["per_class"]:
        print(
            f"  {c['class']:<12} {c['tp']:>6d} {c['fp']:>6d} {c['fn']:>6d} "
            f"{c['precision']*100:>8.1f}% {c['recall']*100:>8.1f}% {c['f1']*100:>8.1f}%"
        )
    print("=" * 74)


def save_outputs(metrics: dict, mode_note: str, mode: str) -> None:
    """Save JSON, CSV, SVG heatmaps, optional PNGs, and Stage 1 SUMO summary graph."""
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    GRAPHS_DIR.mkdir(parents=True, exist_ok=True)

    payload = {"mode": mode, "note": mode_note, **metrics}
    json_path = CSV_DIR / "vision_metrics.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    csv_path = CSV_DIR / "vision_classification_report.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["class", "tp", "fp", "fn", "support", "precision", "recall", "f1"])
        writer.writeheader()
        writer.writerows(metrics["per_class"])

    title_tag = "Confusion Matrix (Counts)" if mode != "audit" else "Confusion Matrix — Simulated Recall Audit (Counts)"
    norm_tag = "Confusion Matrix (Normalised %)" if mode != "audit" else "Confusion Matrix — Simulated Recall Audit (Normalised %)"
    subtitle = (
        f"Accuracy: {metrics['overall_accuracy']*100:.2f}%  ·  "
        f"Macro P: {metrics['macro_precision']*100:.1f}%  ·  "
        f"Macro R: {metrics['macro_recall']*100:.1f}%  ·  "
        f"Macro F1: {metrics['macro_f1']*100:.1f}%"
    )

    cm_svg = GRAPHS_DIR / "cm_counts.svg"
    cm_norm_svg = GRAPHS_DIR / "cm_normalised.svg"
    write_confusion_svg(cm_svg, metrics["matrix"], metrics["labels"], title_tag, subtitle, normalised=False)
    write_confusion_svg(cm_norm_svg, metrics["matrix"], metrics["labels"], norm_tag, subtitle, normalised=True)

    wrote_png = try_write_matplotlib_png(GRAPHS_DIR / "cm_counts.png", metrics["matrix"], metrics["labels"], title_tag, normalised=False)
    try_write_matplotlib_png(GRAPHS_DIR / "cm_normalised.png", metrics["matrix"], metrics["labels"], norm_tag, normalised=True)

    stage1_svg = GRAPHS_DIR / "rule_vs_fixed_summary.svg"
    wrote_stage1 = write_rule_vs_fixed_svg(REPO_ROOT / "results" / "reports" / "rule_vs_fixed.csv", stage1_svg)

    print(f"Saved: {json_path.relative_to(REPO_ROOT)}")
    print(f"Saved: {csv_path.relative_to(REPO_ROOT)}")
    print(f"Saved: {cm_svg.relative_to(REPO_ROOT)}")
    print(f"Saved: {cm_norm_svg.relative_to(REPO_ROOT)}")
    if wrote_png:
        print("Saved: results/graphs/cm_counts.png & cm_normalised.png (matplotlib)")
    if wrote_stage1:
        print(f"Saved: {stage1_svg.relative_to(REPO_ROOT)} (from real Stage 1 SUMO CSV)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Confusion Matrix, Accuracy & Evaluation Graphs (SoAI-197)")
    parser.add_argument("--mode", choices=["audit", "traffic-csv", "yolo"], default="audit")
    parser.add_argument("--csv", type=Path, default=REPO_ROOT / "Traffic.csv", help="Path to Traffic.csv (for --mode traffic-csv)")
    parser.add_argument("--images", type=Path, default=Path("val2017"), help="Images directory (for --mode yolo)")
    parser.add_argument("--labels", type=Path, default=Path("labels/val2017"), help="YOLO labels directory (for --mode yolo)")
    parser.add_argument("--model", default="yolov8s.pt", help="YOLO weights path (for --mode yolo)")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold (for --mode yolo)")
    parser.add_argument("--seed", type=int, default=197, help="Seed for simulated recall audit")
    args = parser.parse_args()

    if args.mode == "traffic-csv":
        mat, labels, note = run_traffic_csv_classifier(args.csv)
    elif args.mode == "yolo":
        mat, labels, note = run_yolo_eval(args.images, args.labels, args.model, args.conf)
    else:
        mat, labels, note = run_simulated_audit(seed=args.seed)

    metrics = compute_metrics(mat, labels)
    print_summary(metrics, note)
    save_outputs(metrics, note, args.mode)


if __name__ == "__main__":
    main()
