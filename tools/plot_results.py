"""Draw docs/images/temporal_results.png from results/evaluation/final_results.json. Needs matplotlib."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
SYSTEMS = {"F1_strict": "F1 Strict (primary)", "F2_profile": "F2 + profile",
           "F3_profile_degree": "F3 + Completed Degree*", "degree_rule": "Degree rule alone*", "dummy": "Flag everyone"}
INK, MUTED, BLUE, GREY = "#1B2733", "#5E6B78", "#3775BA", "#767676"

results = json.loads((ROOT / "results/evaluation/final_results.json").read_text())["results"]
figure, panels = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
for panel, metric, title in zip(panels, ("ap", "f1"), ("PR-AUC (average precision)", "F1 at the frozen threshold")):
    for row, name in enumerate(SYSTEMS):
        r, (low, high) = results[name], results[name]["interval_95"][metric]
        color = BLUE if name.startswith("F") else GREY
        panel.plot([low, high], [row, row], color=color, lw=2)
        panel.plot(r[metric], row, "o", color=color, ms=8, mec="white", mew=1.5)
        panel.annotate(f"{r[metric]:.3f}", (r[metric], row), (0, 9), textcoords="offset points", ha="center",
                       fontsize=9, color=INK)
    panel.set_title(title, fontsize=11, color=INK, loc="left", fontweight="bold")
    panel.set_xlim(0, .8)
    panel.set_ylim(len(SYSTEMS) - .5, -.7)
    panel.set_yticks(range(len(SYSTEMS)), SYSTEMS.values(), fontsize=10, color=INK)
    panel.tick_params(length=0, colors=MUTED)
    panel.grid(axis="x", color="#E3E8EF")
    panel.set_axisbelow(True)
    panel.spines[:].set_visible(False)
figure.text(.01, .01, "1,020 enrollments from Oct 2023, 157 non-completions (15.4%). Bars: 95% intervals from resampling 41 whole "
            "cohorts.\n* Conditional: when Completed Degree was recorded is not confirmed.", fontsize=8.5, color=MUTED)
figure.tight_layout(rect=(0, .09, 1, 1))
figure.savefig(ROOT / "docs/images/temporal_results.png", dpi=160)
