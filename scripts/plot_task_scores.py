"""Draw the README per-task score chart (light and dark) from report/task_scores.csv.

    python3 scripts/plot_task_scores.py report/task_scores.csv docs/media/task-scores.png   (needs matplotlib)

Writes docs/media/task-scores-light.png and -dark.png.
"""
import csv, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
csv_path, out = sys.argv[1], sys.argv[2]
rows = list(csv.DictReader(open(csv_path)))
mean = sum(float(r["score"]) for r in rows) / len(rows)
THEMES = {"light": dict(bg="#fcfcfb", ink="#0b0b0b", ink2="#52514e", grid="#e6e5e0",
                        c={"short": "#2a78d6", "medium": "#eb6834", "long": "#1baf7a"}),
          "dark":  dict(bg="#1a1a19", ink="#f0efec", ink2="#c3c2b7", grid="#383835",
                        c={"short": "#3987e5", "medium": "#d95926", "long": "#199e70"})}
for name, t in THEMES.items():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    fig, ax = plt.subplots(figsize=(10, 3.6), dpi=150)
    fig.patch.set_facecolor(t["bg"]); ax.set_facecolor(t["bg"])
    for cls in ("short", "medium", "long"):
        xs = [int(r["rank"]) for r in rows if r["class"] == cls]
        ys = [float(r["score"]) for r in rows if r["class"] == cls]
        n = len(xs)
        ax.bar(xs, ys, width=0.78, color=t["c"][cls], label=f"{cls} ({n} tasks)", linewidth=0)
    ax.axhline(mean, color=t["ink2"], linewidth=1.2, linestyle=(0, (4, 3)))
    ax.text(100.5, mean + 0.02, f"mean {mean:.3f}", ha="right", va="bottom", color=t["ink2"], fontsize=10)
    ax.set_xlim(0.3, 100.7); ax.set_ylim(0, 1.0)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_xticks([1, 20, 40, 60, 80, 100])
    ax.yaxis.grid(True, color=t["grid"], linewidth=0.8); ax.set_axisbelow(True)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(t["grid"])
    ax.tick_params(colors=t["ink2"], length=0)
    ax.set_xlabel("task, sorted by score (79 of 100 score above 0)", color=t["ink2"])
    ax.set_ylabel("task score", color=t["ink2"])
    ax.set_title("Self-evaluated score per task — 100 BEHAVIOR tasks, 853 rollouts", loc="left", color=t["ink"], fontsize=12.5, pad=10)
    leg = ax.legend(frameon=False, loc="upper right", labelcolor=t["ink2"], fontsize=10, handlelength=1.0, handleheight=1.0)
    fig.tight_layout()
    fig.savefig(out.replace(".png", f"-{name}.png"), facecolor=t["bg"])
    plt.close(fig)
print("mean", round(mean, 4), {c: sum(r["class"] == c for r in rows) for c in ("short", "medium", "long")})
