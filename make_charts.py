"""Generate clean, reproducible summary & mechanistic charts directly from saved experiment logs/JSONs."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
ASSETS.mkdir(exist_ok=True)


def load_json(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text())


def parse_step_val(log_rel: str, target_step: int) -> float:
    text = (ROOT / log_rel).read_text()
    m = re.search(rf"step\s+{target_step}/\d+.*val_ntp=([0-9.]+)", text)
    if not m:
        raise ValueError(f"Step {target_step} not found in {log_rel}")
    return float(m.group(1))


def parse_std_s(log_rel: str) -> float:
    text = (ROOT / log_rel).read_text()
    m = re.search(r"actual_avg_s=[0-9.]+\s*±\s*([0-9.]+)", text)
    return float(m.group(1)) if m else 0.0


plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 180,
})


def make_summary_chart():
    """Chart 1: Exact Step-7629 Final NTP Validation Loss across all completed conditions."""
    items = [
        # (label, val, category)
        ("Bidirectional Power-Law (s=6, recency)", load_json("results_wave6_fwd/fixed_s6_recency.json")["final_val_ntp_loss"], "best"),
        ("Power-Law Fixed (s=3)", load_json("results_teacher_clean/fixed_s3_clean.json")["final_val_ntp_loss"], "fixed"),
        ("Teacher Fwd-Attn Weight (s=6)", load_json("results_wave6_fwd/fixed_s6_fwd_attn.json")["final_val_ntp_loss"], "weighted"),
        ("Power-Law Fixed (s=6, Nous)", load_json("results_wave6_fwd/fixed_s6_uniform.json")["final_val_ntp_loss"], "fixed"),
        ("Vanilla Fixed (s=3)", load_json("results_s3_fair/fixed_s3.json")["final_val_ntp_loss"], "fixed"),
        ("Random Variable-s (s̄=3, sqrt+tok)", load_json("results_s3_fair/random_clause_s3.json")["final_val_ntp_loss"], "split"),
        ("Surprisal Weight β=0.5 (s=6)", load_json("results_wave5_weighted/fixed_s6_b05.json")["final_val_ntp_loss"], "weighted"),
        ("Teacher Cut-BEFORE (s̄=3)", load_json("results_teacher_clean/teacher_s3_clean.json")["final_val_ntp_loss"], "split"),
        ("Teacher Cut-BEFORE (s̄=6)", load_json("results_teacher_clean/teacher_s6_clean.json")["final_val_ntp_loss"], "split"),
        ("Standard NTP Baseline (s=1)", load_json("results_pilot/ntp_s1.json")["final_val_ntp_loss"], "ntp"),
        ("Power-Law Fixed (s=12)", load_json("results_wave5_weighted/fixed_s12_b00.json")["final_val_ntp_loss"], "fixed"),
        ("Vanilla Fixed (s=6, uniform MCE)", load_json("results_pilot/fixed_s6.json")["final_val_ntp_loss"], "fixed"),
        ("Vanilla Fixed (s=12, uniform MCE)", load_json("results_pilot/fixed_s12.json")["final_val_ntp_loss"], "fixed"),
    ]
    # Sort best (lowest loss) at top
    items.sort(key=lambda x: x[1])
    labels = [x[0] for x in items][::-1]
    vals = [x[1] for x in items][::-1]
    cats = [x[2] for x in items][::-1]

    palette = {
        "best": "#1b7837",      # deep green
        "fixed": "#2166ac",     # clean blue
        "weighted": "#762a83",  # muted purple
        "split": "#d6604d",     # coral/red
        "ntp": "#636363",       # neutral gray
    }
    colors = [palette[c] for c in cats]

    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    y = np.arange(len(labels))
    bars = ax.barh(y, vals, color=colors, height=0.68, edgecolor="none", alpha=0.92)

    ntp_val = load_json("results_pilot/ntp_s1.json")["final_val_ntp_loss"]
    best_fixed = load_json("results_wave6_fwd/fixed_s6_uniform.json")["final_val_ntp_loss"]
    ax.axvline(ntp_val, color="#636363", linestyle=":", linewidth=1.3, label=f"NTP s=1 ({ntp_val:.4f})")
    ax.axvline(best_fixed, color="#2166ac", linestyle="--", linewidth=1.1, alpha=0.7, label=f"Power-Law Fixed s=6 ({best_fixed:.4f})")

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(3.525, 3.655)
    ax.set_xlabel("Final Standard NTP Validation Loss (↓ lower is better, 2.1M FineWeb-Edu tokens)")
    ax.set_title("Token-Superposition Training (TST): Final Validation Loss Across 64M / 500M-Token Runs", fontweight="bold", pad=12)

    for bar, v in zip(bars, vals):
        ax.text(v + 0.0018, bar.get_y() + bar.get_height() / 2, f"{v:.4f}", va="center", ha="left", fontsize=9.2, color="#222222")

    # Compact category legend
    from matplotlib.patches import Patch
    handles = [
        Patch(facecolor=palette["best"], label="Bidirectional Power-Law (best)"),
        Patch(facecolor=palette["fixed"], label="Fixed-s TST"),
        Patch(facecolor=palette["weighted"], label="Teacher-Weighted Fixed-s"),
        Patch(facecolor=palette["split"], label="Variable-Length Splitting"),
        Patch(facecolor=palette["ntp"], label="Standard NTP (s=1)"),
    ]
    ax.legend(handles=handles, loc="upper right", frameon=True, framealpha=0.95, fontsize=8.8)
    ax.grid(axis="y", visible=False)

    plt.tight_layout()
    out = ASSETS / "summary_comparison.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def make_mechanistic_chart():
    """Chart 2: (Left) Step-5334 Val Loss vs. Bag-Size Std + Cut-AFTER effect; (Right) Phase-2 trajectories."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))

    # Left panel: s=3 controlled comparison at step 5334 (exact matched step across Wave 3 & Wave 4)
    pts = [
        ("Fixed s=3", 0.0, parse_step_val("results_teacher_clean/fixed_s3_clean.log", 5334), "#2166ac", "o", (8, -4)),
        ("Teacher Cut-AFTER", parse_std_s("results_wave4_after/teacher_after_s3.log"), parse_step_val("results_wave4_after/teacher_after_s3.log", 5334), "#1b7837", "s", (8, -6)),
        ("Hidden-Cos AFTER", parse_std_s("results_wave4_after/hidden_cos_after_s3.log"), parse_step_val("results_wave4_after/hidden_cos_after_s3.log", 5334), "#762a83", "D", (-52, -24)),
        ("Teacher Cut-BEFORE", parse_std_s("results_teacher_clean/teacher_s3_clean.log"), parse_step_val("results_teacher_clean/teacher_s3_clean.log", 5334), "#d6604d", "^", (10, 0)),
        ("PMI Phrase (0-teach)", parse_std_s("results_s3_fair/pmi_phrase_s3.log"), parse_step_val("results_s3_fair/pmi_phrase_s3.log", 5334), "#b2182b", "X", (-90, -10)),
    ]

    # Trend line through the 3 non-MI-starved points (Fixed, Cut-AFTER, Hidden-Cos AFTER)
    xs_line = [pts[0][1], pts[1][1], pts[2][1]]
    ys_line = [pts[0][2], pts[1][2], pts[2][2]]
    ax1.plot(xs_line, ys_line, color="#888888", linestyle="--", linewidth=1.2, alpha=0.7, zorder=1)

    for name, x, y, col, mk, offset in pts:
        ax1.scatter(x, y, color=col, marker=mk, s=75, zorder=3)
        ax1.annotate(f"{name}\n({y:.4f})", (x, y), xytext=offset, textcoords="offset points", fontsize=8.6, color="#222222")

    # Arrow showing Cut-BEFORE -> Cut-AFTER improvement
    ax1.annotate(
        "",
        xy=(pts[1][1], pts[1][2] + 0.002),
        xytext=(pts[3][1], pts[3][2] - 0.002),
        arrowprops=dict(arrowstyle="->", color="#1b7837", lw=1.6),
    )
    ax1.text(1.62, 3.661, "Cut-AFTER\n(-0.0245)", color="#1b7837", fontsize=8.4, fontweight="bold")

    ax1.set_xlabel("Bag-Size Standard Deviation  std(sᵢ)")
    ax1.set_ylabel("NTP Validation Loss at Step 5334 (↓)")
    ax1.set_title("A. Why Variable-Length Splitting Loses (s̄ = 3)", fontweight="bold")
    ax1.set_xlim(-0.2, 3.35)
    ax1.set_ylim(3.633, 3.715)

    # Right panel: Phase 2 NTP convergence curves (steps 3048 -> 7629)
    curves = [
        ("Standard NTP (s=1)", "results_pilot/ntp_s1.json", "#636363", ":"),
        ("Vanilla Fixed s=6", "results_pilot/fixed_s6.json", "#92c5de", "--"),
        ("Teacher Cut-BEFORE s̄=6", "results_teacher_clean/teacher_s6_clean.json", "#d6604d", "-."),
        ("Power-Law Fixed s=6 (Nous)", "results_wave6_fwd/fixed_s6_uniform.json", "#2166ac", "-"),
        ("Bidirectional Power-Law s=6", "results_wave6_fwd/fixed_s6_recency.json", "#1b7837", "-"),
    ]
    for label, rel, col, ls in curves:
        d = load_json(rel)
        p2 = [h for h in d["history"] if h["step"] >= 3000]
        steps = [h["step"] for h in p2]
        vals = [h["val_ntp_loss"] for h in p2]
        lw = 2.2 if col in ("#1b7837", "#2166ac") else 1.7
        ax2.plot(steps, vals, label=f"{label} ({vals[-1]:.4f})", color=col, linestyle=ls, linewidth=lw, marker="o", markersize=3.5)

    ax2.set_xlabel("Training Step (Phase 2 NTP Recovery)")
    ax2.set_ylabel("Standard NTP Validation Loss (↓)")
    ax2.set_title("B. Phase-2 Convergence at s = 6 (Matched FLOPs)", fontweight="bold")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.3)

    plt.tight_layout()
    out = ASSETS / "mechanistic_diagnosis.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    make_summary_chart()
    make_mechanistic_chart()
