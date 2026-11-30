"""Draw the slide figures from the compact results JSON (export.py output).

Usage: python make_figures.py results.min.json figures/
Static PNGs for slides: large type, thin marks, colour only where it carries identity.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MPath

SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
DPI = 200
FS = 17  # base font size; nothing on a figure is smaller than FS - 2

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": FS, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.linewidth": 1,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "figure.dpi": DPI, "savefig.dpi": DPI,
})


def new_fig(w=10, h=5.6, left=0.1, right=0.97, bottom=0.16, top=0.95):
    fig, ax = plt.subplots(figsize=(w, h))
    fig.subplots_adjust(left=left, right=right, bottom=bottom, top=top)
    return fig, ax


def clean(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left" if grid == "x" else "bottom"].set_color(AXIS)
    ax.spines["bottom" if grid == "x" else "left"].set_visible(False)
    ax.grid(axis=grid, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def bar(ax, pos, v0, v1, color, horizontal=True, thick_pt=17, r_pt=3.5):
    """A thin bar from baseline v0 to value v1 with only the data end rounded.

    Drawn in pixel space, so axis limits and figure margins must be final first.
    """
    px = ax.figure.dpi / 72
    half, r = thick_pt * px / 2, r_pt * px
    if horizontal:
        (a, c), (b, _) = ax.transData.transform([(v0, pos), (v1, pos)])
    else:
        (c, a), (_, b) = ax.transData.transform([(pos, v0), (pos, v1)])
    s = 1 if b >= a else -1
    r = min(r, abs(b - a))
    pts = [(a, c - half), (b - s * r, c - half), (b, c - half), (b, c - half + r),
           (b, c + half - r), (b, c + half), (b - s * r, c + half), (a, c + half), (a, c - half)]
    codes = [MPath.MOVETO, MPath.LINETO, MPath.CURVE3, MPath.CURVE3,
             MPath.LINETO, MPath.CURVE3, MPath.CURVE3, MPath.LINETO, MPath.CLOSEPOLY]
    if not horizontal:
        pts = [(y, x) for x, y in pts]
    ax.figure.add_artist(PathPatch(MPath(pts, codes), transform=None, fc=color, ec="none", zorder=3))


def save(fig, out, name):
    fig.savefig(out / name)
    plt.close(fig)
    print("wrote", out / name)


# ---------------------------------------------------------------- figures
VARIANT_LABEL = {
    "upper": 'Upper case\n"DOG"', "article": 'With an article\n"a dog"', "plural": 'Plural\n"dogs"',
    "synonym": 'Synonym\n"canine"', "sentence": 'Inside a sentence\n"the dog in the image"',
    "typo": 'Typo\n"pesron"',
}


def fig_variants(r, out):
    v = r["variants"]
    names = sorted(VARIANT_LABEL, key=lambda k: v[k]["delta_f1"])
    fig, ax = new_fig(left=0.3, bottom=0.17)
    lo = min(v[k]["delta_f1_ci95"][0] for k in names) * 100
    ax.set_xlim(min(lo * 1.18, -8), 9)
    ax.set_ylim(-0.6, len(names) - 0.4)
    clean(ax, grid="x")
    ax.spines["left"].set_visible(False)
    ax.axvline(0, color=AXIS, linewidth=1.2, zorder=2)
    for i, k in enumerate(names):
        d = v[k]["delta_f1"] * 100
        ci = [c * 100 for c in v[k]["delta_f1_ci95"]]
        bar(ax, i, 0, d, BLUE)
        ax.plot(ci, [i, i], color=INK, linewidth=1.6, zorder=4, solid_capstyle="butt")
        label = f"{d:+.1f}".replace("-", "−")
        if d < 0:
            ax.text(min(ci[0], d) - 0.9, i, label, ha="right", va="center", color=INK, fontsize=FS)
        else:
            ax.text(max(ci[1], d) + 0.9, i, label, ha="left", va="center", color=INK, fontsize=FS)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([VARIANT_LABEL[k] for k in names], fontsize=FS - 2, linespacing=1.25)
    ax.set_xlabel("Change in F1 vs. the plain category name (percentage points)", fontsize=FS - 1)
    fig.text(0.97, 0.03, "Black line: 95% bootstrap interval over images", ha="right", color=MUTED, fontsize=FS - 4)
    save(fig, out, "fig_variants.png")


def fig_presence(r, out):
    h, st = r["presence_hist"], r["presence_stats"]
    rows = [("pos", "Concept is in the image", BLUE),
            ("neg_hard", "Absent, but a related category is present", ORANGE),
            ("neg_easy", "Absent and unrelated", AQUA)]
    fig, axes = plt.subplots(3, 1, figsize=(10, 5.9), sharex=True)
    fig.subplots_adjust(left=0.09, right=0.97, bottom=0.14, top=0.93, hspace=0.55)
    edges = h["bin_edges"]
    width = edges[1] - edges[0]
    for ax, (key, title, color) in zip(axes, rows):
        n = sum(h[key])
        frac = [c / n * 100 for c in h[key]]
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 100)
        clean(ax)
        ax.bar([e + width / 2 for e in edges[:-1]], frac, width=width * 0.84, color=color, zorder=3)
        ax.axvline(0.5, color=INK2, linewidth=1.2, zorder=2)
        ax.set_yticks([0, 50, 100])
        ax.set_yticklabels(["0", "50", "100%"], fontsize=FS - 3)
        share = st[key]["frac_above_0_5"] * 100
        ax.set_title(f"{title}  (n = {n:,})", loc="left", color=INK, fontsize=FS - 1, pad=6)
        ax.text(0.52, 62, f"{share:.1f}% score above 0.5", color=INK, fontsize=FS - 2, va="center")
    axes[-1].set_xlabel("Presence score (0.5 is the default cut-off)", fontsize=FS - 1)
    axes[-1].tick_params(axis="x", labelsize=FS - 2)
    save(fig, out, "fig_presence.png")


def fig_counting(r, out):
    rows = [c for c in r["counting"] if c["n_pairs"] >= 10]
    x = list(range(len(rows)))
    fig, ax = new_fig(left=0.1, right=0.8, bottom=0.2)
    ax.set_xlim(-0.3, len(rows) - 0.7)
    ax.set_ylim(0, 1)
    clean(ax)
    for key, name, color in (("f1", "Instance F1", BLUE), ("exact_count_acc", "Exact count", ORANGE)):
        y = [c[key] for c in rows]
        ax.plot(x, y, color=color, linewidth=2.4, marker="o", markersize=9, markeredgecolor=SURFACE,
                markeredgewidth=2, zorder=3, label=name, solid_capstyle="round")
        ax.text(x[-1] + 0.12, max(y[-1], 0.09), f"{name}\n{y[-1]:.2f}", color=INK, fontsize=FS - 1, va="center")
    ax.set_xticks(x)
    ax.set_xticklabels([f'{c["bin"]}\n(n = {c["n_pairs"]:,})' for c in rows], fontsize=FS - 2)
    ax.set_xlabel("Instances of the prompted category in the image", fontsize=FS - 1, labelpad=8)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.tick_params(axis="y", labelsize=FS - 2)
    ax.legend(loc="lower left", frameon=False, fontsize=FS - 2, labelcolor=INK2)
    save(fig, out, "fig_counting.png")


def fig_size(r, out):
    order = [("small", "Small\n< 32² px"), ("medium", "Medium\n32²–96² px"), ("large", "Large\n> 96² px")]
    fig, ax = new_fig(w=6.4, left=0.16, bottom=0.24)
    ax.set_xlim(-0.6, 2.6)
    ax.set_ylim(0, 1.1)
    clean(ax)
    for i, (k, _) in enumerate(order):
        rec = r["size_recall"][k]["recall"]
        bar(ax, i, 0, rec, BLUE, horizontal=False, thick_pt=24)
        ax.text(i, rec + 0.03, f"{rec:.2f}", ha="center", va="bottom", color=INK, fontsize=FS)
    ax.set_xticks(range(3))
    ax.set_xticklabels([f'{lab}\n(n = {r["size_recall"][k]["n"]:,})' for k, lab in order], fontsize=FS - 3)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.tick_params(axis="y", labelsize=FS - 2)
    ax.set_ylabel("Recall at IoU 0.5", fontsize=FS - 1)
    save(fig, out, "fig_size.png")


def fig_categories(r, out, k=8, min_gt=30):
    cats = sorted([c for c in r["per_category"] if c[2] >= min_gt], key=lambda c: c[5])
    worst, best = cats[:k], cats[-k:]
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.6))
    fig.subplots_adjust(left=0.15, right=0.93, bottom=0.14, top=0.9, wspace=0.62)
    for ax, group, title in ((axes[0], worst, "Hardest categories"), (axes[1], best[::-1], "Easiest categories")):
        group = group[::-1]
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.6, len(group) - 0.4)
        clean(ax, grid="x")
        for i, c in enumerate(group):
            bar(ax, i, 0, c[5], BLUE, thick_pt=15)
            ax.text(c[5] + 0.03, i, f"{c[5]:.2f}", va="center", ha="left", color=INK, fontsize=FS - 2)
        ax.set_yticks(range(len(group)))
        ax.set_yticklabels([c[0] for c in group], fontsize=FS - 2)
        ax.set_xticks([0, 0.5, 1])
        ax.tick_params(axis="x", labelsize=FS - 2)
        ax.set_xlabel("F1 at IoU 0.5", fontsize=FS - 1)
        ax.set_title(title, loc="left", color=INK, fontsize=FS, pad=10)
    save(fig, out, "fig_categories.png")


def fig_threshold(r, out):
    sw = r["threshold_sweep"]
    x = [s["threshold"] for s in sw]
    fig, ax = new_fig(left=0.1, right=0.82, bottom=0.17)
    ax.set_xlim(0.08, 0.92)
    ax.set_ylim(0, 1)
    clean(ax)
    ax.axvline(0.5, color=AXIS, linewidth=1.2, zorder=2)
    ax.text(0.5, 1.01, "default", ha="center", va="bottom", color=INK2, fontsize=FS - 3)
    ends = []
    for key, name, color in (("precision", "Precision", BLUE), ("recall", "Recall", ORANGE), ("f1", "F1", AQUA)):
        y = [s[key] for s in sw]
        ax.plot(x, y, color=color, linewidth=2.4, marker="o", markersize=8, markeredgecolor=SURFACE,
                markeredgewidth=2, zorder=3, label=name, solid_capstyle="round")
        ends.append([y[-1], name])
    ends.sort()
    for i in range(1, len(ends)):  # keep end labels from touching
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 0.075)
    for y, name in ends:
        ax.text(x[-1] + 0.025, y, name, color=INK, fontsize=FS - 1, va="center")
    ax.set_xticks(x)
    ax.tick_params(labelsize=FS - 2)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xlabel("Score threshold", fontsize=FS - 1)
    ax.legend(loc="lower center", ncol=3, frameon=False, fontsize=FS - 2, labelcolor=INK2)
    save(fig, out, "fig_threshold.png")


def main():
    r = json.load(open(sys.argv[1]))
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    for f in (fig_variants, fig_presence, fig_counting, fig_size, fig_categories, fig_threshold):
        f(r, out)


if __name__ == "__main__":
    main()
