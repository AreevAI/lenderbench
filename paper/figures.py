"""Figures for the paper. Values are the ones in the paper's tables (results/REPORT.md and results/review_analysis.json).

Colour marks the kind of model, the same in every figure: blue = Tranche (trained neural models), violet = other
neural models, green = classical models and heuristics, orange = Claude (zero-shot unless the label says otherwise). Marker shape repeats the
distinction, so the figures also read in greyscale.
"""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, GREEN, VIOLET, INK, MUTED, GRID = "#257de0", "#f47230", "#00b894", "#6a4ce2", "#222222", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "axes.edgecolor": "#9a9a9a", "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False})


def finish(fig, ax, name):
    ax.tick_params(length=0); fig.tight_layout(pad=0.4); fig.savefig(name)


# Figure: accuracy against cost per million decisions (batched inference; Claude through the batch interface)
pts = [("Logistic regression", 0.0004, 0.215, "s", GREEN, (-7, -7), "right"), ("LightGBM, history features", 0.0012, 0.227, "s", GREEN, (-7, 1), "right"), ("Tranche-0.15B", 0.14, 0.216, "o", BLUE, (0, 7), "center"),
       ("ModernBERT-large", 0.30, 0.201, "^", VIOLET, (0, -12), "center"), ("Tranche-2B", 1.78, 0.219, "o", BLUE, (7, -3), "left"),
       ("Claude Haiku 5.5", 74, 0.186, "D", ORANGE, (-7, -3), "right"), ("Claude Sonnet 5.5", 772, 0.182, "D", ORANGE, (7, -6), "left"), ("Claude Opus 5.5", 1312, 0.198, "D", ORANGE, (7, -3), "left"),
       ("Claude Opus 5.5,\n8 examples", 1946, 0.226, "D", ORANGE, (7, -6), "left"),
       # outcomes to 2025 (Section 6.5): Tranche-GBM, CPU cost from results/tranche_gbm_ops.json, and Claude Opus with examples to 2025
       ("Tranche-GBM (fitted to 2025)", 0.07, 0.303, "o", BLUE, (8, -3), "left"), ("Claude Opus 5.5,\n8 examples to 2025", 1946, 0.264, "D", ORANGE, (-7, -6), "right"),
       ("Claude Opus 5.5, rolling\nexamples + holdings", 5650, 0.291, "D", ORANGE, (-7, -4), "right")]
fig, ax = plt.subplots(figsize=(5.6, 2.9))
for name, x, y, mk, c, off, ha in pts:
    ax.scatter(x, y, marker=mk, s=46, color=c, edgecolor="white", linewidth=0.9, zorder=3)
    ax.annotate(name, (x, y), xytext=off, textcoords="offset points", fontsize=7, color=INK, ha=ha)
ax.set_xscale("log"); ax.set_xlim(1e-6, 4e5); ax.set_xticks([1e-4, 1e-2, 1, 1e2, 1e4]); ax.set_ylim(0.170, 0.315); ax.minorticks_off()
ax.set_xlabel("USD per million decisions (log scale)"); ax.set_ylabel("Matching MRR")
finish(fig, ax, "fig_cost.pdf")

# Figure: matching MRR by calendar quarter (models fitted once on data to 2024Q4)
qs = ["2025Q1", "2025Q2", "2025Q3", "2025Q4", "2026Q1", "2026Q2"]
byq = [("Tranche-2B", [0.283, 0.237, 0.233, 0.216, 0.218, 0.192], "o", BLUE, "-"), ("Tranche-0.15B", [0.265, 0.232, 0.246, 0.218, 0.212, 0.203], "o", BLUE, (0, (4, 2))),
       ("LightGBM, history", [0.250, 0.252, 0.260, 0.230, 0.214, 0.219], "s", GREEN, "-"), ("Recent popularity", [0.217, 0.221, 0.227, 0.195, 0.196, 0.213], "s", GREEN, (0, (4, 2)))]
fig, ax = plt.subplots(figsize=(6.6, 2.5))
ax.axvspan(-0.3, 3.5, color="#f3f3f3", zorder=0); ax.text(-0.22, 0.297, "validation year (used to select epochs)", fontsize=7, color=MUTED); ax.text(3.6, 0.297, "test", fontsize=7, color=MUTED)
for name, y, mk, c, ls in byq: ax.plot(range(6), y, marker=mk, color=c, ls=ls, ms=5.5, lw=2, mec="white", mew=0.8, label=name, zorder=3)
ax.set_xticks(range(6)); ax.set_xticklabels(qs); ax.set_xlim(-0.3, 5.3); ax.set_ylim(0.15, 0.31); ax.grid(axis="x", visible=False)
ax.set_ylabel("Matching MRR"); ax.legend(fontsize=7, ncol=4, loc="lower left", handlelength=3.2, columnspacing=1.2)
finish(fig, ax, "fig_quarter.pdf")

# Figure: what moved accuracy. The same two methods at three levels of information, for both tasks.
# Matching: Tables 2, 3 and 4 (history-feature LightGBM, then Tranche-GBM; Claude Opus with 8 examples, rolling examples, then rolling examples plus a holdings summary). Spreads: Table 5 on the 945 sampled rows
# (LightGBM fitted to 2024; the same learner without holdings features fitted to 2025, 23.54; Tranche-Terms-GBM, yearly refit).
stages = ["Outcomes\nto 2024", "Outcomes to the\nlatest period", "+ holdings\ndata"]
panels = [("Lender matching: MRR (higher is better)", [0.227, 0.271, 0.303], [0.226, 0.263, 0.291], 0.198, (0.185, 0.315), "{:.3f}"),
          ("Loan spreads: pinball loss (lower is better)", [30.76, 23.54, 21.51], [29.75, 25.85, 23.42], 33.16, (19.0, 35.0), "{:.2f}")]
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.7))
for ax, (title, fit, cl, zero, ylim, fmt) in zip(axes, panels):
    up = fit[0] < fit[2]
    ax.axhline(zero, color=ORANGE, lw=1.2, ls=(0, (1, 1.5)), zorder=1); ax.text(2.25, zero, "Claude Opus,\nzero-shot", fontsize=6.4, color=MUTED, va="center", ha="right", backgroundcolor="white")
    xc = [i for i, v in enumerate(cl) if v is not None]
    ax.plot(xc, [cl[i] for i in xc], marker="D", color=ORANGE, ms=5.5, lw=2, mec="white", mew=0.8, zorder=3, label="Claude Opus with examples")
    ax.plot(range(3), fit, marker="o", color=BLUE, ms=6, lw=2, mec="white", mew=0.8, zorder=4, label="Fitted gradient boosting")
    for i in range(3):   # the larger value of each pair is labelled above its point, the smaller below
        top = cl[i] is None or fit[i] >= cl[i]
        ax.annotate(fmt.format(fit[i]), (i, fit[i]), xytext=(0, 7 if top else -13), textcoords="offset points", fontsize=6.8, color=BLUE, ha="center")
        if cl[i] is not None: ax.annotate(fmt.format(cl[i]), (i, cl[i]), xytext=(0, -13 if top else 7), textcoords="offset points", fontsize=6.8, color="#c2531a", ha="center")
    ax.set_xticks(range(3)); ax.set_xticklabels(stages, fontsize=7.2); ax.set_xlim(-0.35, 2.35); ax.set_ylim(*ylim); ax.set_title(title, fontsize=8, loc="left", color=INK); ax.grid(axis="x", visible=False)
axes[0].legend(fontsize=6.8, loc="upper left", handlelength=2.2)
finish(fig, axes[0], "fig_steps.pdf")
