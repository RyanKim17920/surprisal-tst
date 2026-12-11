"""Render 4 crisp 1280x720 30fps H.264 MP4 explainer videos for the 4-tweet X thread."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")
import matplotlib.animation as animation
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "assets" / "x_videos"
OUT_DIR.mkdir(parents=True, exist_ok=True)

BG = "#0d1117"
PANEL = "#161b22"
TEXT = "#e6edf3"
MUTED = "#8b949e"
GREEN = "#3fb950"
BLUE = "#58a6ff"
RED = "#f85149"
PURPLE = "#bc8cff"
AMBER = "#d29922"
FPS = 30


def load_json(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text())


def parse_step_val(log_rel: str, target_step: int) -> float:
    m = re.search(rf"step\s+{target_step}/\d+.*val_ntp=([0-9.]+)", (ROOT / log_rel).read_text())
    return float(m.group(1))


def ease_out(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def save_mp4(fig, update_fn, n_frames: int, out_path: Path):
    anim = animation.FuncAnimation(fig, update_fn, frames=n_frames, blit=False)
    writer = animation.FFMpegWriter(
        fps=FPS,
        codec="libx264",
        extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart", "-crf", "18"],
    )
    anim.save(str(out_path), writer=writer, dpi=100)
    plt.close(fig)
    print(f"Rendered {out_path} ({out_path.stat().st_size / 1024:.0f} KB)")


def render_tweet1():
    """Video 1 (8s): Animated horizontal bar reveal of 24-run results."""
    items = [
        ("Vanilla Fixed s=6", load_json("results_pilot/fixed_s6.json")["final_val_ntp_loss"], MUTED),
        ("Standard NTP (s=1)", load_json("results_pilot/ntp_s1.json")["final_val_ntp_loss"], MUTED),
        ("Teacher Cut-BEFORE (s̄=6)", load_json("results_teacher_clean/teacher_s6_clean.json")["final_val_ntp_loss"], RED),
        ("Teacher Cut-BEFORE (s̄=3)", load_json("results_teacher_clean/teacher_s3_clean.json")["final_val_ntp_loss"], RED),
        ("Surprisal Weight β=0.5", load_json("results_wave5_weighted/fixed_s6_b05.json")["final_val_ntp_loss"], PURPLE),
        ("Random Variable-s (s̄=3)", load_json("results_s3_fair/random_clause_s3.json")["final_val_ntp_loss"], RED),
        ("Power-Law Fixed s=6 (Nous)", load_json("results_wave6_fwd/fixed_s6_uniform.json")["final_val_ntp_loss"], BLUE),
        ("Teacher Fwd-Attn (s=6)", load_json("results_wave6_fwd/fixed_s6_fwd_attn.json")["final_val_ntp_loss"], PURPLE),
        ("Bidirectional Power-Law (s=6)", load_json("results_wave6_fwd/fixed_s6_recency.json")["final_val_ntp_loss"], GREEN),
    ]
    fig, ax = plt.subplots(figsize=(12.8, 7.2), facecolor=BG)
    n_frames = FPS * 8

    def update(f):
        ax.clear()
        ax.set_facecolor(BG)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color("#30363d")
        ax.tick_params(colors=TEXT, labelsize=10.5)
        ax.set_xlim(3.525, 3.630)
        ax.set_ylim(-0.6, len(items) - 0.3)
        ax.set_yticks(range(len(items)))
        ax.set_yticklabels([x[0] for x in items], color=TEXT, fontsize=10.5)
        ax.set_xlabel("Final NTP Validation Loss (↓ lower is better, 64M / 500M tokens)", color=MUTED, fontsize=10.5)
        ax.set_title("24 Controlled Runs: Dumb Fixed-s Beat Every Smart Split", color=TEXT, fontsize=14, fontweight="bold", pad=12)
        ax.grid(axis="x", color="#30363d", linestyle="--", alpha=0.5)

        ntp_v = items[1][1]
        ax.axvline(ntp_v, color=MUTED, linestyle=":", lw=1.2)

        for idx, (lbl, val, col) in enumerate(items):
            start_f = idx * 14
            prog = ease_out((f - start_f) / 22.0)
            if prog <= 0:
                continue
            cur_v = 3.525 + (val - 3.525) * prog
            ax.barh(idx, cur_v - 3.525, left=3.525, color=col, height=0.62, alpha=0.92)
            if prog > 0.7:
                ax.text(cur_v + 0.0018, idx, f"{val:.4f}", va="center", color=TEXT, fontsize=10, fontweight="bold" if col in (GREEN, BLUE) else "normal")
        fig.subplots_adjust(left=0.30, right=0.94, top=0.88, bottom=0.14)

    save_mp4(fig, update, n_frames, OUT_DIR / "tweet1_results.mp4")


def render_tweet2():
    """Video 2 (8s): Cut-BEFORE vs Cut-AFTER token boundary animation."""
    fig, ax = plt.subplots(figsize=(12.8, 7.2), facecolor=BG)
    n_frames = FPS * 8
    toks = ["named", "Kry", "lovite", "-9", "in", "an", "lab"]
    bits = [2.1, 11.4, 0.8, 0.5, 1.2, 1.4, 5.8]

    def update(f):
        ax.clear()
        ax.set_facecolor(BG)
        ax.axis("off")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 6)

        t = f / n_frames
        shift_prog = ease_out((t - 0.35) / 0.25)  # smoothly shift cut from BEFORE 'Kry' to AFTER 'Kry'

        ax.text(5.0, 5.45, "Why Surprisal Packing Hurt: Cut-BEFORE vs. Cut-AFTER", ha="center", color=TEXT, fontsize=14.5, fontweight="bold")

        # Draw token boxes
        x0 = 0.7
        w = 1.15
        gap = 0.12
        for i, (tk, b) in enumerate(zip(toks, bits)):
            x = x0 + i * (w + gap)
            is_pivot = (i == 1)
            fc = "#3b1d24" if is_pivot else PANEL
            ec = RED if is_pivot else "#30363d"
            rect = patches.FancyBboxPatch((x, 3.0), w, 1.05, boxstyle="round,pad=0.06", facecolor=fc, edgecolor=ec, lw=2.0 if is_pivot else 1.2)
            ax.add_patch(rect)
            ax.text(x + w / 2, 3.65, tk, ha="center", va="center", color=TEXT, fontsize=12, fontweight="bold" if is_pivot else "normal")
            ax.text(x + w / 2, 3.22, f"{b:.1f} bits", ha="center", va="center", color=RED if is_pivot else MUTED, fontsize=9.2)

        # Animated cut line sliding from between idx 0&1 -> between idx 1&2
        cut_x_before = x0 + 1 * (w + gap) - gap / 2
        cut_x_after = x0 + 2 * (w + gap) - gap / 2
        cut_x = cut_x_before + (cut_x_after - cut_x_before) * shift_prog
        cut_col = RED if shift_prog < 0.5 else GREEN
        ax.plot([cut_x, cut_x], [2.45, 4.45], color=cut_col, lw=3.5, linestyle="--")
        lbl_txt = "CUT BEFORE pivot" if shift_prog < 0.5 else "CUT AFTER pivot (+1 tok)"
        ax.text(cut_x, 4.65, lbl_txt, ha="center", color=cut_col, fontsize=11.5, fontweight="bold")

        # Bottom metric comparison boxes
        b_surp = 9.34 - (9.34 - 5.23) * shift_prog
        loss_gap = 0.0318 - (0.0318 - 0.0073) * shift_prog
        ax.add_patch(patches.FancyBboxPatch((1.1, 0.7), 3.5, 1.35, boxstyle="round,pad=0.1", facecolor=PANEL, edgecolor=cut_col, lw=1.8))
        ax.text(2.85, 1.65, "Cross-Boundary Surprisal", ha="center", color=MUTED, fontsize=10.5)
        ax.text(2.85, 1.12, f"{b_surp:.2f} bits", ha="center", color=cut_col, fontsize=20, fontweight="bold")

        ax.add_patch(patches.FancyBboxPatch((5.4, 0.7), 3.5, 1.35, boxstyle="round,pad=0.1", facecolor=PANEL, edgecolor=BLUE, lw=1.8))
        ax.text(7.15, 1.65, "Gap vs. Fixed s=3 (Step 5334)", ha="center", color=MUTED, fontsize=10.5)
        ax.text(7.15, 1.12, f"+{loss_gap:.4f} nats", ha="center", color=BLUE if shift_prog > 0.5 else RED, fontsize=20, fontweight="bold")

        if t > 0.72:
            ax.text(5.0, 0.25, "Recovers 75% of the gap (-0.0245 nats) — yet Fixed s=3 STILL wins.", ha="center", color=AMBER, fontsize=11, fontweight="bold")

        fig.subplots_adjust(left=0.02, right=0.98, top=0.96, bottom=0.04)

    save_mp4(fig, update, n_frames, OUT_DIR / "tweet2_cut_shift.mp4")


def render_tweet3():
    """Video 3 (8s): Monotonic loss vs std(s_i) + backward surprisal syntax trap."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 7.2), facecolor=BG)
    n_frames = FPS * 8

    pts = [
        ("Fixed s=3", 0.0, parse_step_val("results_teacher_clean/fixed_s3_clean.log", 5334), BLUE),
        ("Cut-AFTER", 1.53, parse_step_val("results_wave4_after/teacher_after_s3.log", 5334), GREEN),
        ("Hidden-Cos", 2.92, parse_step_val("results_wave4_after/hidden_cos_after_s3.log", 5334), PURPLE),
    ]

    def update(f):
        t = f / n_frames
        # Left: std(s_i) vs val loss
        ax1.clear()
        ax1.set_facecolor(BG)
        for sp in ("top", "right"):
            ax1.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax1.spines[sp].set_color("#30363d")
        ax1.tick_params(colors=TEXT, labelsize=9.5)
        ax1.set_xlim(-0.25, 3.35)
        ax1.set_ylim(3.635, 3.675)
        ax1.set_xlabel("Bag-Size Std  std(sᵢ)", color=MUTED, fontsize=10.5)
        ax1.set_ylabel("NTP Val Loss (Step 5334 ↓)", color=MUTED, fontsize=10.5)
        ax1.set_title("1. Loss Scales With std(sᵢ)", color=TEXT, fontsize=12.5, fontweight="bold", pad=10)
        ax1.grid(color="#30363d", linestyle="--", alpha=0.45)

        p_line = ease_out(t / 0.45)
        xs = [p[1] for p in pts]
        ys = [p[2] for p in pts]
        if p_line > 0:
            ax1.plot(xs[:2], [ys[0], ys[0] + (ys[1] - ys[0]) * min(1.0, p_line * 2)], color=MUTED, ls="--", lw=1.8)
            if p_line > 0.5:
                k = (p_line - 0.5) * 2
                ax1.plot([xs[1], xs[1] + (xs[2] - xs[1]) * k], [ys[1], ys[1] + (ys[2] - ys[1]) * k], color=MUTED, ls="--", lw=1.8)
        for idx, (nm, x, y, col) in enumerate(pts):
            if t >= idx * 0.14:
                ax1.scatter(x, y, color=col, s=110, zorder=4)
                dx = -45 if idx == 2 else 8
                dy = -22 if idx == 2 else -5
                ax1.annotate(f"{nm}\n{y:.4f}", (x, y), xytext=(dx, dy), textcoords="offset points", color=TEXT, fontsize=9.5, fontweight="bold")

        # Right: Backward surprisal kills forward syntax inside fixed bags
        ax2.clear()
        ax2.set_facecolor(BG)
        ax2.axis("off")
        ax2.set_xlim(0, 10)
        ax2.set_ylim(0, 10)
        ax2.text(5.0, 9.3, "2. Backward Surprisal ≠ Forward Value", ha="center", color=TEXT, fontsize=12.5, fontweight="bold")

        bag_toks = [("Einstein", 9.8, 0.85), ("published", 5.2, 0.55), ("in", 1.1, 0.25), ("the", 0.4, 0.12)]
        fade = ease_out((t - 0.35) / 0.35)
        for i, (tk, bits, w_hi) in enumerate(bag_toks):
            y = 7.2 - i * 1.45
            is_syn = i >= 2
            alpha = 1.0 - 0.72 * fade if is_syn else 1.0
            ec = RED if (is_syn and fade > 0.3) else BLUE
            ax2.add_patch(patches.FancyBboxPatch((0.6, y), 4.0, 0.95, boxstyle="round,pad=0.08", facecolor=PANEL, edgecolor=ec, lw=1.6, alpha=alpha))
            ax2.text(2.6, y + 0.48, f'"{tk}"  ({bits}b)', ha="center", va="center", color=TEXT, fontsize=11, alpha=alpha)
            if is_syn and fade > 0.5:
                ax2.text(5.1, y + 0.48, "crushed!", va="center", color=RED, fontsize=10, fontweight="bold")

        if t > 0.55:
            ax2.add_patch(patches.FancyBboxPatch((0.6, 0.8), 8.8, 1.5, boxstyle="round,pad=0.1", facecolor="#2a161b", edgecolor=RED, lw=1.6))
            ax2.text(5.0, 1.8, "Next target: \"year 1905\"", ha="center", color=TEXT, fontsize=11, fontweight="bold")
            ax2.text(5.0, 1.18, "Downweighting 'in'/'the' blinds syntax (+0.013 to +0.020 loss)", ha="center", color=RED, fontsize=9.8)

        fig.subplots_adjust(left=0.10, right=0.97, top=0.88, bottom=0.14, wspace=0.18)

    save_mp4(fig, update, n_frames, OUT_DIR / "tweet3_why_fixed_wins.mp4")


def render_tweet4():
    """Video 4 (8s): Phase-2 convergence curves revealing Bidirectional Power-Law win."""
    curves = [
        ("Standard NTP (s=1)", "results_pilot/ntp_s1.json", MUTED, ":"),
        ("Vanilla Fixed s=6", "results_pilot/fixed_s6.json", "#6e7681", "--"),
        ("Power-Law Fixed s=6 (Nous)", "results_wave6_fwd/fixed_s6_uniform.json", BLUE, "-"),
        ("Bidirectional Power-Law s=6", "results_wave6_fwd/fixed_s6_recency.json", GREEN, "-"),
    ]
    data = []
    for lbl, rel, col, ls in curves:
        d = load_json(rel)
        p2 = [h for h in d["history"] if h["step"] >= 3000]
        data.append((lbl, np.array([h["step"] for h in p2]), np.array([h["val_ntp_loss"] for h in p2]), col, ls))

    fig, ax = plt.subplots(figsize=(12.8, 7.2), facecolor=BG)
    n_frames = FPS * 8

    def update(f):
        ax.clear()
        ax.set_facecolor(BG)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color("#30363d")
        ax.tick_params(colors=TEXT, labelsize=10.5)
        ax.set_xlim(2900, 7850)
        ax.set_ylim(3.52, 4.06)
        ax.set_xlabel("Training Step (Phase 2 NTP Recovery, Matched FLOPs)", color=MUTED, fontsize=11)
        ax.set_ylabel("Standard NTP Validation Loss (↓)", color=MUTED, fontsize=11)
        ax.set_title("Bidirectional Power-Law TST: Input (s-k)⁻⁰·⁷⁵ + Output j⁻¹·²⁵", color=TEXT, fontsize=13.5, fontweight="bold", pad=12)
        ax.grid(color="#30363d", linestyle="--", alpha=0.45)

        prog = ease_out(f / (n_frames * 0.72))
        max_step = 3048 + (7629 - 3048) * prog

        for lbl, steps, vals, col, ls in data:
            mask = steps <= max_step
            if mask.sum() == 0:
                continue
            sx, sy = steps[mask], vals[mask]
            lw = 2.8 if col in (GREEN, BLUE) else 1.8
            ax.plot(sx, sy, label=f"{lbl} ({vals[-1]:.4f})", color=col, ls=ls, lw=lw, marker="o", ms=4.5)
            if prog >= 0.98:
                dy = -0.008 if col == GREEN else (0.006 if col == BLUE else 0.0)
                ax.text(sx[-1] + 55, sy[-1] + dy, f"{sy[-1]:.4f}", va="center", color=col, fontsize=9.8, fontweight="bold" if col == GREEN else "normal")

        ax.legend(loc="upper right", facecolor=PANEL, edgecolor="#30363d", labelcolor=TEXT, fontsize=9.8)
        if prog >= 0.95:
            ax.text(5350, 3.555, "Zero teacher • 0% overhead • best of 24 runs (3.5429 vs 3.5470)", ha="center", color=GREEN, fontsize=10.5, fontweight="bold")
        fig.subplots_adjust(left=0.10, right=0.92, top=0.88, bottom=0.14)

    save_mp4(fig, update, n_frames, OUT_DIR / "tweet4_bidirectional.mp4")


if __name__ == "__main__":
    render_tweet1()
    render_tweet2()
    render_tweet3()
    render_tweet4()
