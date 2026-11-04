"""Figures from benchmarks/results/*.json  ->  benchmarks/figures/*.png (+ results/tables.csv).

    python make_plots.py

Style: reference palette from the dataviz skill (light surface), categorical slots assigned by
entity in fixed order: legacy (upstream) = blue, numpy (fast CPU) = orange, jax-cpu = aqua,
jax-gpu = yellow.  Aqua and yellow are <3:1 on the surface, so every series also has its own
marker shape, direct labels and a legend; the numbers behind each figure are in results/*.csv.
"""
import json, os, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap

HERE = os.path.dirname(os.path.abspath(__file__))
RES, FIG = os.path.join(HERE, "results"), os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
COL = {"legacy": "#2a78d6", "numpy": "#eb6834", "jax-cpu": "#1baf7a", "jax-gpu": "#eda100"}
MARK = {"legacy": "o", "numpy": "s", "jax-cpu": "^", "jax-gpu": "D"}
LAB = {"legacy": "upstream (legacy)", "numpy": "fast NumPy (CPU)", "jax-cpu": "JAX on CPU", "jax-gpu": "JAX on GPU"}
SHORT = {"legacy": "upstream", "numpy": "NumPy", "jax-cpu": "JAX-CPU", "jax-gpu": "JAX-GPU"}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": GRID, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 160,
})


def load(name):
    p = os.path.join(RES, name + ".json")
    return json.load(open(p)) if os.path.exists(p) else None


def csv_out(name, header, rows):
    with open(os.path.join(RES, name + ".csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)


def footer(fig, meta, extra=""):
    gpu = meta.get("gpu", "?")
    res = ("one process per backend: upstream & NumPy 1 core · JAX-CPU 8 cores · JAX-GPU 1 GPU + 2 host cores"
           if meta.get("isolated_per_backend") else f"{len(meta.get('cpu_affinity', []))} CPU cores")
    fig.text(0.01, 0.005, f"{gpu} · {res} ({meta.get('host','')}) · JAX {meta.get('jax','')} · {meta.get('date','')} "
             f"· best of repeated runs, steady state{(' · ' + extra) if extra else ''}", fontsize=7.5, color=INK2)


def series(rows, backend, key="min", x="N", filt=lambda r: True):
    pts = sorted(((r[x], r[key]) for r in rows if r["backend"] == backend and filt(r)))
    return np.array([p[0] for p in pts]), np.array([p[1] for p in pts])


def style_line(ax, x, y, b, label_end=True, ls="-"):
    ax.plot(x, y, ls, color=COL[b], lw=1.6, marker=MARK[b], ms=5.5, mec=SURFACE, mew=1.0, label=LAB[b], zorder=3)


def end_label(ax, x, y, b, dx=1.06, dy=1.0, va="center"):
    ax.annotate(SHORT[b], (x[-1], y[-1]), xytext=(x[-1] * dx, y[-1] * dy), color=INK, fontsize=8.5, va=va, annotation_clip=False)


def sec(v):
    return f"{v * 1e3:.1f} ms" if v < 1 else f"{v:.2f} s"


# ------------------------------------------------------------------------------------ fig 1
def fig_scaling():
    d = load("scaling")
    if not d: return
    R = d["rows"]
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.9))
    ax = axs[0]
    for b in COL:
        x, y = series(R, b); style_line(ax, x, y, b); end_label(ax, x, y, b)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("N  (evaluation energies = spectrum segments)")
    ax.set_ylabel("time per KK_PP call (s)"); ax.set_title("Raw KK transform: time")
    ax.axvspan(480, 1250, color=GRID, alpha=0.6, zorder=0, lw=0)
    ax.text(600, ax.get_ylim()[1] * 0.55, "typical\nRefltools\ngrids", fontsize=8, color=INK2, va="top")
    ax.legend(loc="upper left", fontsize=8.5)

    ax = axs[1]
    xl, yl = series(R, "legacy"); lut = dict(zip(xl, yl))
    for b in ("numpy", "jax-cpu", "jax-gpu"):
        x, y = series(R, b); m = np.isin(x, xl); sp = np.array([lut[v] for v in x[m]]) / y[m]
        style_line(ax, x[m], sp, b); end_label(ax, x[m], sp, b, dy=1.0)
    ax.axhline(1, color=INK2, lw=0.9); ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("N"); ax.set_ylabel("speed-up over upstream (×)"); ax.set_title("vs. upstream  (upstream measured to N=4000)")
    ax.axvspan(480, 1250, color=GRID, alpha=0.6, zorder=0, lw=0)

    ax = axs[2]
    xn, yn = series(R, "numpy"); nut = dict(zip(xn, yn)); cross = {}
    for b in ("jax-cpu", "jax-gpu"):
        x, y = series(R, b); sp = np.array([nut[v] for v in x]) / y
        style_line(ax, x, sp, b); end_label(ax, x, sp, b)
        cross[b] = sp
    ax.axhline(1, color=INK2, lw=0.9); ax.text(100, 1.06, "break-even with fast NumPy", fontsize=8, color=INK2)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("N"); ax.set_ylabel("speed-up over fast NumPy (×)")
    ax.set_title("Is acceleration worth it vs. the fast CPU path?")
    ax.axvspan(480, 1250, color=GRID, alpha=0.6, zorder=0, lw=0)
    fig.suptitle("kkcalc fast fork: raw Kramers-Kronig kernel scaling", x=0.01, ha="left", fontsize=13, fontweight="bold", y=1.0)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97)); footer(fig, d["meta"])
    fig.savefig(os.path.join(FIG, "fig1_scaling.png")); plt.close(fig)
    csv_out("scaling", ["N", "backend", "min_s", "median_s"], [[r["N"], r["backend"], r["min"], r["median"]] for r in R])


# ------------------------------------------------------------------------------------ fig 2
def fig_heatmap():
    d = load("heatmap")
    if not d: return
    R = d["rows"]
    ne = sorted({r["N_eval"] for r in R}); ns = sorted({r["N_seg"] for r in R})
    bd = load("breakdown"); passes = None
    if bd:
        c = [r for r in bd["rows"] if r["case"] == "PS C8H8" and r["backend"] == "numpy"]
        if c: passes = (min(c[0]["n_eval"][1:] or c[0]["n_eval"]), max(c[0]["n_eval"][1:] or c[0]["n_eval"]), c[0]["n_seg"])
    cmap = LinearSegmentedColormap.from_list("div", ["#eb6834", "#f4f3ef", "#2a78d6"])
    fig, axs = plt.subplots(1, 2, figsize=(14, 5.2))
    for ax, b in zip(axs, ("jax-gpu", "jax-cpu")):
        M = np.full((len(ns), len(ne)), np.nan)
        for r in R:
            M[ns.index(r["N_seg"]), ne.index(r["N_eval"])] = r["numpy"] / r[b]
        im = ax.imshow(np.log2(M), origin="lower", cmap=cmap, norm=TwoSlopeNorm(0, -4, 6), aspect="auto")
        ax.set_xticks(range(len(ne))); ax.set_xticklabels(ne, fontsize=8, rotation=45)
        ax.set_yticks(range(len(ns))); ax.set_yticklabels(ns, fontsize=8)
        ax.grid(False)
        for i in range(len(ns)):
            for j in range(len(ne)):
                v = M[i, j]; ax.text(j, i, f"{v:.1f}" if v < 10 else f"{v:.0f}", ha="center", va="center", fontsize=7, color=INK)
        ax.set_xlabel("N_eval  (energies evaluated per call)"); ax.set_ylabel("N_seg  (spectrum segments)")
        ax.set_title(f"{LAB[b]} vs fast NumPy:  speed-up (×)")
        if passes and b == "jax-gpu":
            i = int(np.argmin([abs(n - passes[2]) for n in ns]))
            j0 = int(np.argmin([abs(n - passes[0]) for n in ne])); j1 = int(np.argmin([abs(n - passes[1]) for n in ne]))
            ax.add_patch(plt.Rectangle((j0 - .5, i - .5), j1 - j0 + 1, 1, fill=False, ec=INK, lw=1.6))
            ax.set_title(f"{LAB[b]} vs fast NumPy:  speed-up (×)\nblack box: batch sizes of the improve_accuracy passes in a real call (PS C8H8)", fontsize=10)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        ticks = [-4, -2, -1, 0, 1, 2, 4, 6]; cb.set_ticks(ticks); cb.set_ticklabels([f"{2.0 ** t:g}" for t in ticks]); cb.ax.tick_params(labelsize=8)
        cb.set_label("speed-up (log scale; blue = faster than NumPy, orange = slower)", fontsize=8)
    fig.suptitle("Where acceleration pays off: KK kernel speed-up over fast NumPy by problem shape", x=0.01, ha="left", fontsize=13, fontweight="bold", y=1.0)
    fig.tight_layout(rect=(0, 0.03, 1, 0.96)); footer(fig, d["meta"])
    fig.savefig(os.path.join(FIG, "fig2_heatmap.png")); plt.close(fig)
    csv_out("heatmap", ["N_seg", "N_eval", "numpy_s", "jax_cpu_s", "jax_gpu_s"],
            [[r["N_seg"], r["N_eval"], r["numpy"], r["jax-cpu"], r["jax-gpu"]] for r in R])


# ------------------------------------------------------------------------------------ fig 3
def fig_full():
    d = load("full")
    if not d: return
    R = d["rows"]
    fig, axs = plt.subplots(1, 3, figsize=(17, 5.0), gridspec_kw={"width_ratios": [1.15, 1, 1]})
    ax = axs[0]
    cases = [c for c in dict.fromkeys(r["case"] for r in R if r["set"] == "real")]
    bw = 0.2
    for k, b in enumerate(COL):
        ys = [next(r["min"] for r in R if r["case"] == c and r["backend"] == b) for c in cases]
        ax.bar(np.arange(len(cases)) + (k - 1.5) * (bw + 0.02), ys, bw, color=COL[b], label=LAB[b], zorder=3)
    ax.set_xticks(range(len(cases))); ax.set_xticklabels([c.replace("_", "\n") for c in cases], fontsize=8)
    ax.set_ylabel("time per kk_calculate_real call (s)"); ax.set_title("Real Refltools inputs (N ≈ 500-1200)\nlabels: speed-up over upstream (NumPy / GPU)", fontsize=10)
    ax.set_ylim(0, 0.62)
    ax.legend(fontsize=8.5, loc="upper left", bbox_to_anchor=(0.0, 0.93))
    for i, c in enumerate(cases):
        lg = next(r["min"] for r in R if r["case"] == c and r["backend"] == "legacy")
        g = next(r["min"] for r in R if r["case"] == c and r["backend"] == "jax-gpu")
        n = next(r["min"] for r in R if r["case"] == c and r["backend"] == "numpy")
        ax.text(i, lg * 1.03 + 0.005, f"{lg / n:.0f}× / {lg / g:.0f}×", ha="center", fontsize=7.5, color=INK2)

    D = [r for r in R if r["set"] == "dense"]
    ax = axs[1]
    for b in COL:
        x, y = series(D, b, x="n_nearedge"); style_line(ax, x, y, b); end_label(ax, x, y, b)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("points in the near-edge (measured) spectrum")
    ax.set_ylabel("time per call (s)"); ax.set_title("Finer-sampled spectra: time")

    ax = axs[2]
    xn, yn = series(D, "numpy", x="n_nearedge"); nut = dict(zip(xn, yn))
    for b in ("jax-cpu", "jax-gpu"):
        x, y = series(D, b, x="n_nearedge"); sp = np.array([nut[v] for v in x]) / y
        style_line(ax, x, sp, b); end_label(ax, x, sp, b)
    ax.axhline(1, color=INK2, lw=0.9); ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("points in the near-edge (measured) spectrum"); ax.set_ylabel("speed-up over fast NumPy (×)")
    ax.set_title("Finer-sampled spectra: acceleration vs fast NumPy")
    fig.suptitle("Full kk_calculate_real (curve_tolerance 0.05): real cases and finer-sampled spectra", x=0.01, ha="left", fontsize=13, fontweight="bold", y=1.0)
    fig.tight_layout(rect=(0, 0.03, 1, 0.96)); footer(fig, d["meta"])
    fig.savefig(os.path.join(FIG, "fig3_full_calls.png")); plt.close(fig)
    csv_out("full", ["set", "case", "n_nearedge", "n_out", "backend", "min_s", "median_s"],
            [[r["set"], r["case"], r["n_nearedge"], r["n_out"], r["backend"], r["min"], r["median"]] for r in R])


# ------------------------------------------------------------------------------------ fig 4
def fig_breakdown():
    d = load("breakdown")
    if not d: return
    R = d["rows"]
    cases = list(dict.fromkeys(r["case"] for r in R))
    fig = plt.figure(figsize=(15, 6.4))
    gs = fig.add_gridspec(len(cases), 2, width_ratios=[1.1, 1], hspace=0.65, wspace=0.28)
    for k, c in enumerate(cases):
        ax = fig.add_subplot(gs[k, 0]); rows = [next((q for q in R if q["case"] == c and q["backend"] == b), None) for b in COL]
        rows = [(b, r) for b, r in zip(COL, rows) if r]
        xmax = max(r["total"] for _, r in rows) * 1e3
        for y, (b, r) in enumerate(rows):
            ax.barh(y, r["t_kk"] * 1e3, 0.66, color=COL[b], zorder=3)
            ax.barh(y, (r["total"] - r["t_kk"]) * 1e3, 0.66, left=r["t_kk"] * 1e3, color="#c9c8c2", zorder=3)
            ax.text(r["total"] * 1e3 + xmax * 0.01, y, f"{r['total'] * 1e3:.0f} ms  (KK {r['t_kk'] * 1e3:.0f} ms, {r['n_calls']} calls)", va="center", fontsize=7.8, color=INK2)
        ax.set_yticks(range(len(rows))); ax.set_yticklabels([SHORT[b] for b, _ in rows], fontsize=8.5); ax.invert_yaxis()
        ax.set_xlim(0, xmax * 1.6); ax.grid(axis="y", visible=False); ax.set_title(c, fontsize=10)
        if k == len(cases) - 1: ax.set_xlabel("time per full kk_calculate_real call (ms)   colour = inside KK_PP, grey = everything else")
    ax = fig.add_subplot(gs[:, 1])
    for b in COL:
        xs, ys = [], []
        for r in R:
            if r["backend"] != b: continue
            xs += r["n_eval"]; ys += r["t_each"]
        if xs:
            ax.scatter(xs, np.array(ys) * 1e3, s=30, color=COL[b], marker=MARK[b], ec=SURFACE, lw=0.7, label=LAB[b], zorder=3, alpha=0.9)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("N_eval of the call  (every KK_PP call from the three cases)")
    ax.set_ylabel("time per KK_PP call (ms)"); ax.set_title("Per-call cost: the GPU has a ~1-2 ms floor", fontsize=10.5)
    ax.legend(fontsize=8.5, loc="upper left")
    fig.suptitle("Why the GPU gains little at typical sizes", x=0.01, ha="left", fontsize=13, fontweight="bold", y=0.99)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.88, bottom=0.12); footer(fig, d["meta"])
    fig.savefig(os.path.join(FIG, "fig4_breakdown.png")); plt.close(fig)
    csv_out("breakdown", ["case", "backend", "total_s", "t_kk_s", "n_kk_calls", "n_seg"],
            [[r["case"], r["backend"], r["total"], r["t_kk"], r["n_calls"], r["n_seg"]] for r in R])


# ------------------------------------------------------------------------------------ fig 5
def fig_threads_cold():
    th, cd = load("threads"), load("cold")
    if not th and not cd: return
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.8))
    if th:
        for ax, N in zip(axs[:2], sorted({r["N"] for r in th["rows"]})):
            rows = sorted([r for r in th["rows"] if r["N"] == N], key=lambda r: r["ncores"])
            for b in ("legacy", "numpy", "jax-cpu"):
                pts = [(r["ncores"], r[b]) for r in rows if b in r]
                if not pts: continue
                x, y = zip(*pts); x, y = np.array(x), np.array(y)
                style_line(ax, x, y, b); end_label(ax, x, y, b, dx=1.08)
            ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xticks([1, 2, 4, 8]); ax.set_xticklabels([1, 2, 4, 8])
            from matplotlib.ticker import FuncFormatter
            from matplotlib.ticker import FixedLocator, NullLocator
            lo, hi = ax.get_ylim(); tk = [v for v in (0.01, 0.015, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3) if lo <= v <= hi]
            ax.yaxis.set_major_locator(FixedLocator(tk)); ax.yaxis.set_minor_locator(NullLocator()); ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.set_xlabel("CPU cores"); ax.set_ylabel("time per KK_PP call (s)"); ax.set_title(f"CPU core scaling, N = {N}" + ("" if N == 1000 else "  (upstream not run)"), fontsize=10.5)
        axs[0].legend(fontsize=8.5, loc="lower left")
    if cd:
        ax = axs[2]; Ns = ["N500", "N1200", "N5000"]; bw = 0.26
        for k, r in enumerate(cd["rows"]):
            b = r["backend"]; xs = np.arange(3) + (k - 1) * (bw + 0.02)
            first = np.array([r[n][0] for n in Ns]); steady = np.array([min(r[n][1:]) for n in Ns])
            ax.bar(xs, first, bw, color=COL[b], zorder=3, label=f"{SHORT[b]}")
            ax.bar(xs, steady, bw * 0.45, color=INK, zorder=4, alpha=0.85)
            for x, v in zip(xs, first): ax.text(x, v * 1.12, f"{v:.2f}" if v >= 0.1 else f"{v:.3f}", ha="center", fontsize=7.5, color=INK2)
        ax.set_yscale("log"); ax.set_ylim(1e-3, 8); ax.set_xticks(range(3)); ax.set_xticklabels(["N=500", "N=1200", "N=5000"])
        ax.set_ylabel("time (s)"); ax.set_title("Cold start: first call (colour) vs repeat call (black)", fontsize=10.5)
        imp = {r["backend"]: r.get("import_jax") for r in cd["rows"]}
        ax.legend(fontsize=8.5, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.12))
        ax.text(0.99, 0.985, "one-off JAX import: " + ", ".join(f"{SHORT[b]} {v:.1f} s" for b, v in imp.items() if v),
                transform=ax.transAxes, fontsize=7.5, color=INK2, va="top", ha="right")
    fig.suptitle("CPU parallel scaling and JAX cold-start cost", x=0.01, ha="left", fontsize=13, fontweight="bold", y=1.0)
    fig.tight_layout(rect=(0, 0.03, 1, 0.96)); footer(fig, (th or cd)["meta"])
    fig.savefig(os.path.join(FIG, "fig5_threads_cold.png")); plt.close(fig)
    if th: csv_out("threads", ["N", "ncores", "legacy_s", "numpy_s", "jax_cpu_s"],
                   [[r["N"], r["ncores"], r.get("legacy", ""), r["numpy"], r["jax-cpu"]] for r in th["rows"]])


if __name__ == "__main__":
    for f in (fig_scaling, fig_heatmap, fig_full, fig_breakdown, fig_threads_cold):
        f(); print("ok", f.__name__)
