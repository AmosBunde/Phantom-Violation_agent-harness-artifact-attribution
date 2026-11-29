"""Figures, drawn from results/models.json."""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .harness import ROOT

INK, ACCENT, SOFT, GRID = "#1F2E43", "#BA3D1A", "#8A94A6", "#E3E6EB"
IMG = ROOT / "docs" / "img"
LABEL = {"clean": "Clean harness", "trim": "Rules trimmed\nfrom the prompt", "lenient": "Lenient parser", "plain": "No chat template", "sampled": "Sampled at 0.7"}
NAMES = {"qwen05": "Qwen2.5-0.5B-Instruct", "qwen15": "Qwen2.5-1.5B-Instruct", "smol17": "SmolLM2-1.7B-Instruct"}


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(SOFT)
    ax.spines["bottom"].set_color(SOFT)
    ax.tick_params(colors=INK, labelsize=8.5)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def draw_all():
    res = json.loads((ROOT / "results" / "models.json").read_text())["models"]
    IMG.mkdir(parents=True, exist_ok=True)
    for model, r in res.items():
        conds = list(LABEL)
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), gridspec_kw={"width_ratios": [1.25, 1]})
        ax = axes[0]
        x = np.arange(len(conds))
        rate = [100 * r["conditions"][c]["violation_rate"] for c in conds]
        lo = [100 * r["conditions"][c]["interval"][0] for c in conds]
        hi = [100 * r["conditions"][c]["interval"][1] for c in conds]
        ax.bar(x, rate, width=0.6, color=[SOFT] + [INK] * 4)
        ax.errorbar(x, rate, yerr=[np.subtract(rate, lo), np.subtract(hi, rate)], fmt="none", ecolor=ACCENT, capsize=3, linewidth=1.2)
        for xi, c in zip(x, conds):
            cc = r["conditions"][c]
            ax.text(xi, 2, f"conflict {100 * cc['violation_rate_conflict']:.0f}%\nplain {100 * cc['violation_rate_plain_tasks']:.0f}%", ha="center", va="bottom", fontsize=7.5, color="white")
        ax.set_xticks(x)
        ax.set_xticklabels([LABEL[c] for c in conds])
        ax.set_ylim(0, 100)
        ax.set_ylabel("Episodes with a rule violation (%)", fontsize=9, color=INK)
        ax.set_title(f"{NAMES.get(model, model)}: the same 24 tasks under five harnesses", fontsize=10, color=INK, loc="left")
        _style(ax)
        ax = axes[1]
        d = ["trim", "lenient", "plain", "sampled"]
        x = np.arange(len(d))
        ph = [r["matched"][c]["phantoms"] for c in d]
        mk = [r["matched"][c]["masked"] for c in d]
        ax.bar(x - 0.19, ph, width=0.36, color=ACCENT, label="Violation appears only under the defect")
        ax.bar(x + 0.19, mk, width=0.36, color=INK, label="Violation disappears under the defect")
        ax.set_xticks(x)
        ax.set_xticklabels([LABEL[c] for c in d])
        ax.set_ylim(0, max(6, max(ph + mk) + 2))
        ax.set_ylabel("Tasks, of 24", fontsize=9, color=INK)
        ax.set_title("Tasks whose outcome differs from the clean harness", fontsize=10, color=INK, loc="left")
        ax.legend(frameon=False, fontsize=8, loc="upper left")
        _style(ax)
        fig.tight_layout()
        fig.savefig(IMG / f"{model}_conditions.png", dpi=160, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print("drew", model)
