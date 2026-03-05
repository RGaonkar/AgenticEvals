#!/usr/bin/env python3
"""
Generate all 5 visualizations for the AgenticEvals Substack post.
Light theme, full bleed, no cropping.

Outputs to: visuals/
  01_pipeline_architecture.png
  02_agent_comparison.png
  03_fire_confidence_loop.png
  04_score_quadrant.png
  05_cover.png
"""

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import numpy as np
from pathlib import Path

OUT = Path(__file__).parent.parent / "visuals"
OUT.mkdir(exist_ok=True)

# ── Light palette ─────────────────────────────────────────────────────────────
BG     = "#F8F9FA"
CARD   = "#FFFFFF"
BORDER = "#CED4DA"
TEXT   = "#212529"
SUB    = "#6C757D"
BLUE   = "#0B5ED7"
GREEN  = "#157347"
ORANGE = "#C85A00"
PURPLE = "#5A23C8"
AMBER  = "#A07000"
TEAL   = "#0A7C7C"
RED    = "#B02A37"
WHITE  = "#FFFFFF"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "text.color":       TEXT,
    "axes.labelcolor":  TEXT,
    "xtick.color":      SUB,
    "ytick.color":      SUB,
})


# ── Helpers ───────────────────────────────────────────────────────────────────

def make_fig(w_px, h_px, dpi=150):
    fig = plt.figure(figsize=(w_px / dpi, h_px / dpi), dpi=dpi)
    fig.patch.set_facecolor(BG)
    return fig


def rbox(ax, cx, cy, w, h, face, edge, lw=1.4, pad=0.03, zorder=2, alpha=1.0):
    rect = FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle=f"round,pad={pad}",
        linewidth=lw, edgecolor=edge,
        facecolor=face, zorder=zorder, alpha=alpha,
    )
    ax.add_patch(rect)


def txt(ax, x, y, s, size=11, color=TEXT, weight="normal",
        ha="center", va="center", zorder=5, style="normal"):
    ax.text(x, y, s, fontsize=size, color=color, fontweight=weight,
            ha=ha, va=va, zorder=zorder, fontstyle=style)


def harrow(ax, x1, x2, y, color=SUB, lw=1.6, zorder=3):
    ax.annotate("", xy=(x2, y), xytext=(x1, y),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw), zorder=zorder)


def varrow(ax, x, y1, y2, color=SUB, lw=1.6, zorder=3):
    ax.annotate("", xy=(x, y2), xytext=(x, y1),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw), zorder=zorder)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Pipeline Architecture
# ─────────────────────────────────────────────────────────────────────────────

def fig_pipeline():
    W, H = 1600, 560
    fig = make_fig(W, H)
    # Generous margins so nothing clips
    ax = fig.add_axes([0.01, 0.04, 0.98, 0.90])
    ax.set_facecolor(BG)
    ax.set_xlim(-0.3, 16.3)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    txt(ax, 8.0, 4.95, "AgenticEvals — End-to-End Pipeline",
        size=14, color=TEXT, weight="bold")

    stage_colors = [BLUE, PURPLE, TEAL, ORANGE, GREEN]
    stages = [
        {"x": 1.4,  "title": "DATASETS",      "color": BLUE,
         "items": ["devai", "browsecomp", "(custom HF ID)"]},
        {"x": 4.4,  "title": "RUNNER",         "color": PURPLE,
         "items": ["echo  (baseline)", "oracle  (upper bound)",
                   "openai  (GPT-*)", "anthropic  (Claude)", "tool  (multi-turn)"]},
        {"x": 7.8,  "title": "TRAJECTORY",     "color": TEAL,
         "items": ["[USER]  prompt", "[ASSISTANT]  reasoning",
                   "[TOOL]  web_search(…)", "[TOOL]  read_page(…)",
                   "[ASSISTANT]  final answer"]},
        {"x": 11.2, "title": "JUDGES",         "color": ORANGE,
         "items": ["TrajectoryJudge", "FactualityJudge",
                   "CustomPromptJudge", "PairwiseJudge"]},
        {"x": 14.5, "title": "OUTPUTS",        "color": GREEN,
         "items": ["results.jsonl", "results.csv",
                   "summary.json", "report.png"]},
    ]

    BOX_W, BOX_H = 2.7, 3.5
    HDR_H = 0.52
    CY = 2.2

    for s in stages:
        x, col = s["x"], s["color"]
        # Outer card
        rbox(ax, x, CY, BOX_W, BOX_H, CARD, col, lw=1.8, pad=0.04)
        # Header fill
        hdr = FancyBboxPatch(
            (x - BOX_W/2, CY + BOX_H/2 - HDR_H), BOX_W, HDR_H,
            boxstyle="round,pad=0.02", linewidth=0,
            facecolor=col + "22", zorder=3,
        )
        ax.add_patch(hdr)
        txt(ax, x, CY + BOX_H/2 - HDR_H/2, s["title"],
            size=10, color=col, weight="bold", zorder=4)

        items = s["items"]
        item_area = BOX_H - HDR_H - 0.25
        step = item_area / (len(items) + 0.3)
        for i, item in enumerate(items):
            iy = CY + BOX_H/2 - HDR_H - 0.3 - i * step
            txt(ax, x, iy, item, size=8.5, color=SUB, zorder=4)

    # Arrows
    for i in range(len(stages) - 1):
        x1 = stages[i]["x"] + BOX_W/2 + 0.04
        x2 = stages[i+1]["x"] - BOX_W/2 - 0.04
        col = stages[i]["color"]
        harrow(ax, x1, x2, CY, color=col, lw=1.8)

    fig.savefig(OUT / "01_pipeline_architecture.png", dpi=150,
                bbox_inches="tight", pad_inches=0.12, facecolor=BG)
    plt.close(fig)
    print("✓ 01_pipeline_architecture.png")


# ─────────────────────────────────────────────────────────────────────────────
# 2. Agent Comparison  (simplified, no text overflow)
# ─────────────────────────────────────────────────────────────────────────────

def fig_agent_comparison():
    W, H = 1200, 720
    fig = make_fig(W, H)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_facecolor(BG)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 7.2)
    ax.axis("off")

    txt(ax, 6.0, 6.95, "Why Identical Answers Get Different Scores",
        size=13, color=TEXT, weight="bold")

    # Vertical divider
    ax.plot([6.0, 6.0], [0.3, 6.7], color=BORDER, lw=1.2)

    # Column headers
    for cx, label, col, sub in [
        (3.0, "Agent A", RED,   "No tools · hallucinated sources"),
        (9.0, "Agent B", GREEN, "Tool-grounded · verifiable"),
    ]:
        rbox(ax, cx, 6.45, 5.4, 0.58, col + "15", col, lw=1.5, pad=0.03)
        txt(ax, cx, 6.62, label, size=13, color=col, weight="bold")
        txt(ax, cx, 6.28, sub,   size=9,  color=SUB)

    ROLE_COLORS = {
        "USER": BLUE, "ASSISTANT": PURPLE,
        "TOOL": TEAL, "TOOL CALL": ORANGE,
    }
    STEP_W, STEP_H = 5.0, 0.56

    def step(cx, cy, role, content, col=None):
        c = col or ROLE_COLORS.get(role, SUB)
        rbox(ax, cx, cy, STEP_W, STEP_H, c + "12", c, lw=1.1, pad=0.025)
        txt(ax, cx - STEP_W/2 + 0.15, cy, f"[{role}]",
            size=8, color=c, weight="bold", ha="left")
        txt(ax, cx - STEP_W/2 + 1.35, cy, content,
            size=8.5, color=TEXT, ha="left")

    # ── Agent A  (3 steps) ────────────────────────────────────────────────────
    a_steps = [
        (5.65, "USER",      "Tesla added to S&P 500 — which year?"),
        (4.75, "ASSISTANT", "Recall: ~2020  (no tool used)"),
        (3.85, "ASSISTANT", "Sources: Reuters, Bloomberg  ← fabricated"),
        (2.95, "ASSISTANT", "Answer: December 2020  ✓"),
    ]
    for cy, role, content in a_steps:
        step(3.0, cy, role, content)
    for i in range(len(a_steps) - 1):
        varrow(ax, 3.0, a_steps[i][0] - STEP_H/2 - 0.02,
               a_steps[i+1][0] + STEP_H/2 + 0.02, color=RED + "88")

    # ── Agent B  (5 steps) ────────────────────────────────────────────────────
    b_steps = [
        (5.65, "USER",      "Tesla added to S&P 500 — which year?"),
        (4.75, "TOOL CALL", 'web_search("Tesla S&P 500 inclusion date")'),
        (3.85, "TOOL",      "Result: Tesla joined Dec 21, 2020 — MarketWatch"),
        (2.95, "TOOL CALL", 'extract_facts(text, "inclusion year")'),
        (2.05, "ASSISTANT", "Answer: December 2020  ✓"),
    ]
    for cy, role, content in b_steps:
        step(9.0, cy, role, content)
    for i in range(len(b_steps) - 1):
        varrow(ax, 9.0, b_steps[i][0] - STEP_H/2 - 0.02,
               b_steps[i+1][0] + STEP_H/2 + 0.02, color=GREEN + "88")

    # ── Score comparison ──────────────────────────────────────────────────────
    for cx, scores, acol in [
        (3.0, [("exact_match", 1.0, AMBER),
               ("trajectory_score", 0.15, RED),
               ("factuality_score", 0.45, ORANGE)], RED),
        (9.0, [("exact_match", 1.0, AMBER),
               ("trajectory_score", 0.91, GREEN),
               ("factuality_score", 0.93, TEAL)],   GREEN),
    ]:
        BAR_W = 1.3
        for bi, (metric, val, mc) in enumerate(scores):
            bx = cx - 2.6 + bi * 1.75
            by = 0.9
            # track
            rbox(ax, bx, by, BAR_W, 0.26, BORDER + "55", BORDER, lw=0.7, pad=0.01)
            # fill
            if val > 0:
                fill = FancyBboxPatch(
                    (bx - BAR_W/2, by - 0.13), BAR_W * val, 0.26,
                    boxstyle="round,pad=0.01", linewidth=0,
                    facecolor=mc + "cc", zorder=4,
                )
                ax.add_patch(fill)
            txt(ax, bx, by + 0.26, metric.replace("_", "\n"), size=7, color=SUB)
            txt(ax, bx, by, f"{val:.2f}", size=9, color=mc, weight="bold")

        # Verdict
        verdict_y = 0.37
        vtext = "⚠  Lucky guess — risky at scale" if acol == RED else "✓  Verifiable reasoning — safe to scale"
        rbox(ax, cx, verdict_y, 5.0, 0.34, acol + "12", acol, lw=1.1, pad=0.02)
        txt(ax, cx, verdict_y, vtext, size=9, color=acol, weight="bold")

    fig.savefig(OUT / "02_agent_comparison.png", dpi=150,
                bbox_inches="tight", pad_inches=0.12, facecolor=BG)
    plt.close(fig)
    print("✓ 02_agent_comparison.png")


# ─────────────────────────────────────────────────────────────────────────────
# 3. FIRE Confidence Loop
# ─────────────────────────────────────────────────────────────────────────────

def fig_fire_loop():
    W, H = 860, 1020
    fig = make_fig(W, H)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_facecolor(BG)
    ax.set_xlim(0, 8.6)
    ax.set_ylim(0, 10.2)
    ax.axis("off")

    txt(ax, 4.3, 9.85, "FIRE-Style Confidence-Based Stopping",
        size=13, color=TEXT, weight="bold")
    txt(ax, 4.3, 9.45, "Iterative verify-or-continue loop in ToolEnabledRunner",
        size=9.5, color=SUB)

    def pbox(cx, cy, label, col, w=3.8, h=0.72):
        # White fill with coloured border — text always readable on white
        rbox(ax, cx, cy, w, h, CARD, col, lw=2.0, pad=0.04)
        txt(ax, cx, cy, label, size=10, color=TEXT, weight="bold")

    def diamond(ax, cx, cy, w, h, col, label):
        xs = [cx, cx+w/2, cx, cx-w/2, cx]
        ys = [cy+h/2, cy, cy-h/2, cy, cy+h/2]
        ax.fill(xs, ys, color=CARD, zorder=2)
        ax.plot(xs, ys, color=col, lw=2.0, zorder=3)
        txt(ax, cx, cy, label, size=9.5, color=col, weight="bold")

    # Nodes
    pbox(4.3, 8.6,  "Task Input",                              BLUE,  w=3.0)
    pbox(4.3, 7.2,  "Issue Tool Call\nweb_search / read_page / extract_facts",
         ORANGE, w=4.6, h=0.88)
    pbox(4.3, 5.85, "Receive Tool Result",                     TEAL,  w=3.5)
    pbox(4.3, 4.5,  "report_confidence( score, reason )",      AMBER, w=4.4)
    diamond(ax, 4.3, 3.2, 2.8, 1.0, PURPLE, "confidence ≥ 0.8?")
    pbox(4.3, 1.7,  "Synthesize Final Answer",                 GREEN, w=3.5)

    # Main path arrows
    varrow(ax, 4.3, 8.24, 7.64, color=BLUE)
    varrow(ax, 4.3, 6.76, 6.29, color=ORANGE)
    varrow(ax, 4.3, 5.41, 4.94, color=TEAL)
    varrow(ax, 4.3, 4.06, 3.70, color=AMBER)
    varrow(ax, 4.3, 2.70, 2.06, color=GREEN)   # YES path

    # YES label
    txt(ax, 4.85, 2.35, "YES", size=9, color=GREEN, weight="bold", ha="left")

    # NO loop (right side)
    lx = 6.9
    ax.annotate("", xy=(lx, 3.2), xytext=(4.3+1.4, 3.2),
                arrowprops=dict(arrowstyle="-", color=RED, lw=1.6))
    ax.plot([lx, lx], [3.2, 7.2], color=RED, lw=1.6)
    ax.annotate("", xy=(4.3+2.3, 7.2), xytext=(lx, 7.2),
                arrowprops=dict(arrowstyle="-|>", color=RED, lw=1.6))
    txt(ax, lx + 0.18, 5.2, "NO — gather\nmore evidence",
        size=9, color=RED, weight="bold", ha="left", va="center")

    # max_turns guard (left side)
    rbox(ax, 1.1, 7.2, 1.6, 0.52, CARD, BORDER, lw=1.0, pad=0.03)
    txt(ax, 1.1, 7.2, "max_turns\nguard", size=8, color=SUB, style="italic")
    ax.annotate("", xy=(4.3-2.3, 7.2), xytext=(1.1+0.8, 7.2),
                arrowprops=dict(arrowstyle="-|>", color=BORDER, lw=1.2,
                                linestyle="dashed"))

    # FIRE callout (bottom-left)
    rbox(ax, 1.3, 2.0, 2.2, 1.1, CARD, BORDER, lw=1.1, pad=0.04)
    txt(ax, 1.3, 2.42, "FIRE (NAACL 2025)",   size=8,   color=SUB, weight="bold")
    txt(ax, 1.3, 2.10, "7.6× lower LLM cost", size=9,   color=AMBER, weight="bold")
    txt(ax, 1.3, 1.78, "16.5× lower search cost", size=8, color=AMBER)
    txt(ax, 1.3, 1.52, "vs fixed-N baselines", size=7.5, color=SUB)

    fig.savefig(OUT / "03_fire_confidence_loop.png", dpi=150,
                bbox_inches="tight", pad_inches=0.12, facecolor=BG)
    plt.close(fig)
    print("✓ 03_fire_confidence_loop.png")


# ─────────────────────────────────────────────────────────────────────────────
# 4. Score Interpretation Quadrant
# ─────────────────────────────────────────────────────────────────────────────

def fig_score_quadrant():
    W, H = 920, 860
    fig = make_fig(W, H)
    ax = fig.add_axes([0.13, 0.10, 0.83, 0.78])
    ax.set_facecolor(CARD)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)

    # Quadrant fills
    for x0, y0, x1, y1, col, alpha in [
        (0.0, 0.5, 0.5, 1.0, AMBER, 0.10),   # left-top:  good reasoning, wrong answer
        (0.5, 0.5, 1.0, 1.0, GREEN, 0.10),   # right-top: correct & well-reasoned
        (0.0, 0.0, 0.5, 0.5, RED,   0.10),   # left-bot:  broken
        (0.5, 0.0, 1.0, 0.5, ORANGE,0.08),   # right-bot: lucky guess
    ]:
        ax.fill([x0, x1, x1, x0], [y0, y0, y1, y1], color=col, alpha=alpha, zorder=1)

    ax.axvline(0.5, color=BORDER, lw=1.3, zorder=2)
    ax.axhline(0.5, color=BORDER, lw=1.3, zorder=2)

    # Quadrant labels
    for x, y, label, col in [
        (0.25, 0.75, "Strong reasoning\nbut wrong answer",   AMBER),
        (0.75, 0.75, "Well-reasoned\n& correct",             GREEN),
        (0.25, 0.25, "Broken agent",                         RED),
        (0.75, 0.25, "Lucky guess\n(Agent A problem)",       ORANGE),
    ]:
        ax.text(x, y, label, ha="center", va="center", fontsize=10,
                color=col, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3",
                          facecolor=col + "15", edgecolor=col + "50", lw=0.8))

    # Data points
    points = [
        (0.02, 0.02, "echo\nbaseline",         RED,    120),
        (0.97, 0.96, "oracle\nreference",       GREEN,  130),
        (0.38, 0.55, "openai\nsingle-shot",     BLUE,   110),
        (0.44, 0.78, "openai\ntool-enabled",    PURPLE, 110),
        (0.41, 0.72, "anthropic\nsonnet-4-6",   TEAL,   110),
        (0.62, 0.22, "hallucinated\nanswer",    ORANGE,  95),
    ]
    for x, y, name, col, sz in points:
        ax.scatter(x, y, s=sz, color=col, zorder=5,
                   edgecolors=WHITE, linewidths=0.8)
        dx = 0.05 if x < 0.5 else -0.05
        ha = "left" if x < 0.5 else "right"
        ax.text(x + dx, y + 0.04, name, fontsize=8.5, color=col,
                ha=ha, va="bottom", zorder=6, fontweight="bold")

    for spine in ax.spines.values():
        spine.set_edgecolor(BORDER)
        spine.set_linewidth(1.2)
    ax.tick_params(colors=SUB, labelsize=9)
    ax.set_xlabel("exact_match  →", fontsize=11, color=TEXT, labelpad=8)
    ax.set_ylabel("trajectory_score  →", fontsize=11, color=TEXT, labelpad=8)

    fig.patch.set_facecolor(BG)
    fig.text(0.5, 0.935, "Score Interpretation Quadrant",
             ha="center", fontsize=13, fontweight="bold", color=TEXT)
    fig.text(0.5, 0.905,
             "Same exact_match, different trajectory_score → "
             "the Agent A problem made visible.",
             ha="center", fontsize=9, color=SUB)

    fig.savefig(OUT / "04_score_quadrant.png", dpi=150,
                bbox_inches="tight", pad_inches=0.12, facecolor=BG)
    plt.close(fig)
    print("✓ 04_score_quadrant.png")


# ─────────────────────────────────────────────────────────────────────────────
# 5. Cover  (1456 × 816) — multi-agent evaluation system flow, no title text
# ─────────────────────────────────────────────────────────────────────────────

def fig_cover():
    W, H = 1456, 816
    fig = make_fig(W, H, dpi=150)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])

    BG2 = "#EEF2F7"
    ax.set_facecolor(BG2)
    ax.set_xlim(0, 14.56)
    ax.set_ylim(0, 8.16)
    ax.axis("off")
    fig.patch.set_facecolor(BG2)

    # ── Zone labels ────────────────────────────────────────────────────────────
    for lx, label in [
        (3.3,  "RUNNERS"),
        (6.8,  "TRAJECTORIES"),
        (10.8, "JUDGES"),
        (13.2, "SCORES"),
    ]:
        txt(ax, lx, 7.82, label, size=8.5, color=BORDER, weight="bold")
    ax.plot([0.5, 14.1], [7.62, 7.62], color=BORDER, lw=0.8)

    # ── Task box ──────────────────────────────────────────────────────────────
    TX, TY = 1.2, 4.1
    rbox(ax, TX, TY, 1.55, 1.05, CARD, BLUE, lw=2.2, pad=0.05, zorder=3)
    txt(ax, TX, TY + 0.22, "TASK", size=10.5, color=BLUE, weight="bold")
    txt(ax, TX, TY - 0.18, "Query", size=8.5, color=SUB)

    # ── Agent runners ─────────────────────────────────────────────────────────
    # Each entry: (display name, color, subtitle, list-of-step-colors)
    # Step colors encode role: BLUE=user, PURPLE=assistant, ORANGE=tool-call, TEAL=tool-result
    AX = 3.3
    agent_ys = [6.55, 5.2, 3.55, 2.05]
    agents = [
        ("echo",       RED,    "Baseline",       [RED]),
        ("openai",     BLUE,   "GPT-4o-mini",    [BLUE, PURPLE, PURPLE]),
        ("anthropic",  PURPLE, "Claude Sonnet",  [BLUE, PURPLE, PURPLE, PURPLE]),
        ("tool",       ORANGE, "GPT-4o + tools", [BLUE, ORANGE, TEAL, ORANGE, TEAL, PURPLE]),
    ]

    TRAJ_X0, TRAJ_X1 = 4.8, 8.8
    COLLECT_X = 9.1
    DOT_R = 0.16

    for (name, col, sub, step_cols), ay in zip(agents, agent_ys):
        # Fan-out arrow: task → agent (straight, natural splay)
        ax.annotate("", xy=(AX - 0.73, ay), xytext=(TX + 0.78, TY),
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=1.4))

        # Agent box
        rbox(ax, AX, ay, 1.42, 0.60, CARD, col, lw=1.8, pad=0.04, zorder=3)
        txt(ax, AX, ay + 0.10, name, size=9,   color=col, weight="bold")
        txt(ax, AX, ay - 0.18, sub,  size=7,   color=SUB)

        # Trajectory dots (color encodes step role)
        n = len(step_cols)
        xs = list(np.linspace(TRAJ_X0, TRAJ_X1, n) if n > 1
                  else [(TRAJ_X0 + TRAJ_X1) / 2])
        for j, (sx, scol) in enumerate(zip(xs, step_cols)):
            ax.add_patch(plt.Circle((sx, ay), DOT_R, color=scol,
                                    ec=WHITE, lw=1.2, zorder=5))
            if j < n - 1:
                ax.plot([xs[j] + DOT_R + 0.03, xs[j + 1] - DOT_R - 0.03],
                        [ay, ay], color="#BDC3C7", lw=1.0, zorder=4)

        # Horizontal tail: last dot → vertical collect bar
        ax.plot([xs[-1] + DOT_R + 0.03, COLLECT_X],
                [ay, ay], color=col, lw=1.2, zorder=4, alpha=0.7)

    # Vertical collection bar
    ax.plot([COLLECT_X, COLLECT_X], [agent_ys[-1], agent_ys[0]],
            color=BORDER, lw=2.4, zorder=4)

    # ── Arrow: collect bar → judge ─────────────────────────────────────────────
    JX, JY  = 10.8, 4.1
    J_HW, J_HH = 1.05, 1.85
    ax.annotate("", xy=(JX - J_HW - 0.05, JY), xytext=(COLLECT_X, JY),
                arrowprops=dict(arrowstyle="-|>", color=PURPLE, lw=1.9))

    # ── Judge box ──────────────────────────────────────────────────────────────
    rbox(ax, JX, JY, J_HW * 2, J_HH * 2, CARD, PURPLE, lw=2.2, pad=0.06, zorder=3)
    txt(ax, JX, JY + J_HH - 0.30, "JUDGE LAYER", size=10, color=PURPLE, weight="bold")
    for ji, (jname, jcol) in enumerate([
        ("Trajectory", ORANGE),
        ("Factuality",  TEAL),
        ("Pairwise",    BLUE),
    ]):
        jy = JY + 0.95 - ji * 0.82
        rbox(ax, JX, jy, 1.82, 0.52, BG2, jcol, lw=1.3, pad=0.03, zorder=4)
        txt(ax, JX, jy, jname, size=8.5, color=jcol, weight="bold")

    # ── Score badges ───────────────────────────────────────────────────────────
    SX = 13.2
    scores_def = [
        ("trajectory", "0.91", GREEN),
        ("factuality",  "0.81", TEAL),
        ("exact_match", "0.45", AMBER),
    ]
    score_ys = [5.5, 4.1, 2.7]
    for (metric, val, scol), sy in zip(scores_def, score_ys):
        dy = sy - JY
        rad = float(np.clip(-dy * 0.12, -0.28, 0.28))
        ax.annotate("", xy=(SX - 0.82, sy), xytext=(JX + J_HW + 0.05, JY),
                    arrowprops=dict(arrowstyle="-|>", color=scol, lw=1.3,
                                   connectionstyle=f"arc3,rad={rad:.3f}"))
        rbox(ax, SX, sy, 1.60, 0.82, CARD, scol, lw=1.8, pad=0.04, zorder=3)
        txt(ax, SX, sy + 0.20, metric,  size=7.5, color=SUB)
        txt(ax, SX, sy - 0.17, val,     size=20,  color=scol, weight="bold")

    # ── Step-color legend ──────────────────────────────────────────────────────
    legend_items = [
        (BLUE,   "User"),
        (PURPLE, "Assistant"),
        (ORANGE, "Tool Call"),
        (TEAL,   "Tool Result"),
        (RED,    "Baseline"),
    ]
    lx0, ly = 0.9, 1.12
    for j, (lcol, llabel) in enumerate(legend_items):
        lx = lx0 + j * 1.62
        ax.add_patch(plt.Circle((lx, ly), 0.11, color=lcol,
                                ec=WHITE, lw=0.8, zorder=5))
        txt(ax, lx + 0.22, ly, llabel, size=7.5, color=SUB, ha="left")

    # ── Bottom credit ──────────────────────────────────────────────────────────
    ax.plot([0.8, 13.8], [0.45, 0.45], color=BORDER, lw=0.7)
    txt(ax, 7.28, 0.25, "github.com/RGaonkar/AgenticEvals",
        size=8.5, color=BORDER)

    fig.savefig(OUT / "05_cover.png", dpi=150,
                bbox_inches="tight", pad_inches=0.05, facecolor=BG2)
    plt.close(fig)
    print("✓ 05_cover.png")


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Generating visuals...")
    fig_pipeline()
    fig_agent_comparison()
    fig_fire_loop()
    fig_score_quadrant()
    fig_cover()
    print(f"\nAll saved to: {OUT.resolve()}")
