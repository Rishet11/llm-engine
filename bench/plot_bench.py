#!/usr/bin/env python3
"""Charts for results/bench.csv (called by run_bench.py report, or standalone: plot_bench.py).

Colours: the validated reference palette (dataviz skill), two categorical slots in fixed order: slot 1 blue = llama.cpp,
slot 2 orange = this engine; gray dashed = the memory-bandwidth ceiling. The orange slot is below 3:1 contrast on white, so
every bar carries a visible value label and results/bench.md is the table view. Text uses ink tokens, never the series colour.

  results/bench_tg128.png       grouped bars: tokens/s at the largest thread count, per model, per quant (+ ceiling tick)
  results/bench_pp512.png       same for prompt processing
  results/bench_scaling_tg128.png / bench_scaling_pp512.png   tokens/s vs threads, small multiples (model x quant)
llama.cpp is shown at its better flash-attn setting (fa=0 or 1) per point; error bars/whiskers = +-1 sample std.
"""
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(REPO, "results")
SURFACE, INK, INK2, GRID = "#ffffff", "#191919", "#666666", "#e7e7e7"
C_LLAMA, C_OURS = "#257de0", "#f47230"
QUANTS = ["f32", "f16", "q8_0", "q4_0"]
LABEL = "AMD EPYC 7003 cloud VM, 8 vCPU"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.titlecolor": INK, "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "regular",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 9,
})


def _best(rows):
    """{(engine, model, quant, threads, test): row}: llama.cpp keeps its faster flash-attn setting."""
    out = {}
    for r in rows:
        k = (r["engine"], r["model"], r["quant"], int(r["threads"]), r["test"])
        if k not in out or float(r["tps_mean"]) > float(out[k]["tps_mean"]):
            out[k] = r
    return out


def _short(model):
    return model.split("-instruct")[0]


def _bars(best, test, fname, title):
    models = sorted({k[1] for k in best})
    threads = max(k[3] for k in best if k[0] == "llama.cpp")
    fig, axes = plt.subplots(1, len(models), figsize=(5.4 * len(models), 4.1), squeeze=False)
    engines = [(e, c, l) for e, c, l in (("llama.cpp", C_LLAMA, "llama.cpp"), ("ours", C_OURS, "this engine"))
               if any(k[0] == e for k in best)]
    handles = {}
    for ax, model in zip(axes[0], models):
        quants = [q for q in QUANTS if ("llama.cpp", model, q, threads, test) in best]
        w = 0.34 if len(engines) > 1 else 0.40
        top = 0.0
        for j, (eng, col, lab) in enumerate(engines):
            off = (j - (len(engines) - 1) / 2) * (w + 0.03)
            xs, ys, es = [], [], []
            for i, q in enumerate(quants):
                r = best.get((eng, model, q, threads, test))
                if r:
                    xs.append(i + off); ys.append(float(r["tps_mean"])); es.append(float(r["tps_std"]))
            if not xs:
                continue
            handles[lab] = ax.bar(xs, ys, width=w, color=col, edgecolor=SURFACE, linewidth=1.0, label=lab,
                                  yerr=es, error_kw=dict(ecolor=INK2, elinewidth=0.8, capsize=2))
            top = max(top, max(y + e for y, e in zip(ys, es)))
            for x, y in zip(xs, ys):
                ax.annotate(f"{y:.0f}" if y >= 100 else f"{y:.1f}", (x, y), xytext=(0, 3), textcoords="offset points",
                            ha="center", va="bottom", fontsize=8, color=INK, zorder=5,
                            bbox=dict(boxstyle="square,pad=0.08", fc=SURFACE, ec="none"))   # keeps the label legible over the ceiling dashes
        if test == "tg128":
            for i, q in enumerate(quants):
                r = best.get(("llama.cpp", model, q, threads, test))
                if r and r.get("ceiling_tps") not in (None, "", "None"):
                    c = float(r["ceiling_tps"])
                    top = max(top, c)
                    h, = ax.plot([i - 0.42, i + 0.42], [c, c], color=INK2, linestyle=(0, (4, 2)), linewidth=1.2)
                    handles["bandwidth ceiling (read-sum STREAM at same thread count)"] = h
        ax.set_xticks(range(len(quants)))
        ax.set_xticklabels(quants)
        ax.set_title(f"{_short(model)} - {threads} threads", loc="left")
        ax.set_ylabel("tokens / s")
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, top * 1.12)
    fig.suptitle(f"{title}   [{LABEL}]", x=0.01, ha="left", fontsize=10, color=INK)
    fig.legend(list(handles.values()), list(handles.keys()), loc="lower center", ncol=len(handles), bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(os.path.join(RESULTS, fname), dpi=140)
    plt.close(fig)


def _scaling(best, test, fname, title, bw):
    models = sorted({k[1] for k in best})
    quants = [q for q in QUANTS if any(k[2] == q for k in best)]
    fig, axes = plt.subplots(len(models), len(quants), figsize=(3.3 * len(quants), 2.9 * len(models)), squeeze=False, sharex=True)
    for ri, model in enumerate(models):
        for ci, q in enumerate(quants):
            ax = axes[ri][ci]
            for eng, col, lab in (("llama.cpp", C_LLAMA, "llama.cpp"), ("ours", C_OURS, "this engine")):
                pts = sorted((k[3], r) for k, r in best.items() if k[0] == eng and k[1] == model and k[2] == q and k[4] == test)
                if not pts:
                    continue
                t = [p[0] for p in pts]
                y = [float(p[1]["tps_mean"]) for p in pts]
                e = [float(p[1]["tps_std"]) for p in pts]
                ax.errorbar(t, y, yerr=e, color=col, linewidth=2, marker="o", markersize=5, markeredgecolor=SURFACE,
                            markeredgewidth=1.2, elinewidth=0.8, capsize=2, label=lab)
                # end-of-line value; the higher of the two engines' labels goes above its point, the lower one below,
                # so close end points do not overprint each other
                other = [float(r["tps_mean"]) for k, r in best.items() if k[0] != eng and k[1] == model and k[2] == q
                         and k[3] == t[-1] and k[4] == test]
                dy = 6 if (not other or y[-1] >= max(other)) else -6
                ax.annotate(f"{y[-1]:.0f}" if y[-1] >= 100 else f"{y[-1]:.1f}", (t[-1], y[-1]), xytext=(5, dy),
                            textcoords="offset points", fontsize=8, color=INK, va="center")
            if test == "tg128":
                cs = sorted((k[3], float(r["ceiling_tps"])) for k, r in best.items()
                            if k[0] == "llama.cpp" and k[1] == model and k[2] == q and k[4] == test
                            and r.get("ceiling_tps") not in (None, "", "None"))
                if cs:
                    ax.plot([c[0] for c in cs], [c[1] for c in cs], color=INK2, linestyle=(0, (4, 2)), linewidth=1.2,
                            label="bandwidth ceiling")
            ax.set_title(f"{_short(model)} {q}", loc="left")
            ax.set_xscale("log", base=2)
            ax.set_xticks([1, 2, 4, 8])
            ax.set_xticklabels(["1", "2", "4", "8"])
            ax.minorticks_off()
            ax.set_ylim(bottom=0)
            ax.margins(x=0.12, y=0.1)
            if ci == 0:
                ax.set_ylabel("tokens / s")
            if ri == len(models) - 1:
                ax.set_xlabel("threads")
    h, l = axes[0][0].get_legend_handles_labels()
    for ax in axes.ravel():
        hh, ll = ax.get_legend_handles_labels()
        if len(hh) > len(h):
            h, l = hh, ll
    fig.legend(h, l, loc="upper right", ncol=len(h), bbox_to_anchor=(0.99, 0.995))
    fig.suptitle(f"{title}   [{LABEL}]", x=0.01, y=0.995, ha="left", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(os.path.join(RESULTS, fname), dpi=140)
    plt.close(fig)


def plot(rows, bw=None, prefix="bench"):
    best = _best(rows)
    if not best:
        return
    _bars(best, "tg128", f"{prefix}_tg128.png", "Token generation (tg128), tokens/s, max threads")
    _bars(best, "pp512", f"{prefix}_pp512.png", "Prompt processing (pp512), tokens/s, max threads")
    _scaling(best, "tg128", f"{prefix}_scaling_tg128.png", "tg128 scaling with threads", bw)
    _scaling(best, "pp512", f"{prefix}_scaling_pp512.png", "pp512 scaling with threads", bw)


if __name__ == "__main__":
    import sys
    tag = sys.argv[1] if len(sys.argv) > 1 else "main"
    pre = "bench" if tag == "main" else f"bench_{tag}"
    with open(os.path.join(RESULTS, f"{pre}.csv")) as f:
        plot(list(csv.DictReader(f)), prefix=pre)
