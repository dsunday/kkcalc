"""Correctness figures: accelerated backends vs the reference (upstream) code.

    # needs /tmp/cmp_stock.npz, /tmp/cmp_numpy.npz, /tmp/cmp_gpu.npz from cmp_refltools.py
    python make_compare_plots.py [kernel|refltools|all]      (PYTHONPATH = fork)

fig6: kk_calculate_real output for two real cases, upstream vs fast NumPy vs JAX-GPU (+ residuals).
fig7: Refltools' own KK-consistent SLD and the stoichiometry/density search, stock kkcalc vs fork.
"""
import os, sys, tempfile, warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_plots as mp_                      # shared style / palette
from make_plots import COL, MARK, LAB, SHORT, INK, INK2, GRID, SURFACE, FIG, RES, footer
warnings.simplefilter("ignore")

CMPDIR = os.environ.get("CMP_DIR", "/tmp")


def fig_kernel():
    from kkcalc import kk
    from cases import beta_table, PS, BR
    import run_benchmarks as rb
    cases = [("PS C8H8 (carbon edge)", PS, "C8H8"), ("Brewer SiO2 (hardest grid, N=1215)", BR, "SiO2")]
    fig, axs = plt.subplots(2, 2, figsize=(14, 8.2), gridspec_kw={"height_ratios": [1.25, 1]})
    rows = []
    for k, (title, csv, formula) in enumerate(cases):
        Eb = beta_table(csv); mp = (float(Eb[0, 0]), float(Eb[-1, 0])); fn = rb._beta_file(*Eb.T)
        out = {}
        for b in ("legacy", "numpy", "jax-gpu"):
            os.environ["KKCALC_BACKEND"] = b; out[b] = rb._full_call(fn, formula, mp)
        os.unlink(fn)
        ref = out["legacy"]; E = ref[:, 0]
        for b in ("numpy", "jax-gpu"):
            assert out[b].shape == ref.shape and np.array_equal(out[b][:, 0], E), "output grids differ"
        ax = axs[0, k]; win = (E >= mp[0]) & (E <= mp[1])
        pad = (E >= mp[0] * 0.6) & (E <= mp[1] * 1.6)
        ax.plot(E[pad], ref[pad, 1], "-", color=COL["legacy"], lw=5, alpha=0.55, label=LAB["legacy"] + " (reference)", zorder=2)
        ax.plot(E[pad], out["numpy"][pad, 1], ".", color=COL["numpy"], ms=5.5, label=LAB["numpy"], zorder=3)
        ax.plot(E[pad], out["jax-gpu"][pad, 1], "D", color=COL["jax-gpu"], ms=3.4, mfc="none", mew=1.1, label=LAB["jax-gpu"], zorder=4)
        ax.axvspan(*mp, color=GRID, alpha=0.6, lw=0, zorder=0); ax.text(mp[0], ax.get_ylim()[1], " measured-data window", fontsize=8, color=INK2, va="top")
        ax.set_xlabel("photon energy (eV)"); ax.set_ylabel("f₁  (real scattering factor, e/atom)"); ax.set_title(title)
        if k == 0: ax.legend(fontsize=8.5, loc="lower right")
        ax = axs[1, k]
        for b in ("numpy", "jax-gpu"):
            d = np.abs(out[b][:, 1] - ref[:, 1]); d = np.maximum(d, 1e-14)
            ax.plot(E, d, "-", color=COL[b], lw=1.1, marker=MARK[b], ms=3.2, mec=SURFACE, mew=0.4, label=SHORT[b], alpha=0.9)
            rows.append([title, b, float(np.max(np.abs(out[b][win, 1] - ref[win, 1]))), float(np.max(np.abs(out[b][:, 1] - ref[:, 1]))),
                         float(np.max(np.abs(out[b][:, 2] - ref[:, 2]))), len(E)])
        ax.axvspan(*mp, color=GRID, alpha=0.6, lw=0, zorder=0)
        ax.axhline(1e-7, color=INK2, lw=1.0); ax.text(2e3, 1.5e-7, "≈1e-7: upstream's own float64 error vs a 50-digit evaluation", fontsize=7.5, color=INK2)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(1e-14, 1e-3)
        ax.set_xlabel("photon energy (eV)"); ax.set_ylabel("|f₁(fast) − f₁(upstream)|"); ax.set_title(
            f"difference to upstream; max in data window {max(r[2] for r in rows if r[0] == title):.1e}")
        if k == 0: ax.legend(fontsize=8.5, loc="upper left")
    fig.suptitle("Accelerated backends reproduce upstream kk_calculate_real  (identical output grids; f₂ identical)", x=0.01, ha="left", fontsize=13, fontweight="bold", y=1.0)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.text(0.01, 0.005, "Quadro RTX 8000 · float64 · curve_tolerance 0.05, curve_recursion 100 · residuals floored at 1e-14", fontsize=7.5, color=INK2)
    fig.savefig(os.path.join(FIG, "fig6_kernel_compare.png")); plt.close(fig)
    import csv
    with open(os.path.join(RES, "kernel_compare.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["case", "backend", "max_abs_diff_f1_in_window", "max_abs_diff_f1_all", "max_abs_diff_f2", "n_points"]); w.writerows(rows)
    for r in rows: print(r)


def fig_refltools():
    S = np.load(os.path.join(CMPDIR, "cmp_stock.npz")); N = np.load(os.path.join(CMPDIR, "cmp_numpy.npz")); G = np.load(os.path.join(CMPDIR, "cmp_gpu.npz"))
    assert "kkcalc_fast" in str(N["kkcalc_file"]) and "kkcalc_fast" in str(G["kkcalc_file"]) and "kkcalc_fast" not in str(S["kkcalc_file"]), "wrong kkcalc imported"
    names = [("PS", "PS homopolymer · C8H8 @ 1.009 g/cm³"), ("Brewer", "Brewer SOC film · C10H10N2O @ 1.431 g/cm³")]
    cands = [str(c) for c in S["cands"]]; rho = S["rho"]
    # ---------------- fig 7: SLD
    fig, axs = plt.subplots(2, 2, figsize=(14, 8.2), gridspec_kw={"height_ratios": [1.25, 1]})
    sumrows = []
    for k, (n, title) in enumerate(names):
        d, a, b, c = S[f"{n}_data"], S[f"{n}_kk"], N[f"{n}_kk"], G[f"{n}_kk"]
        ax = axs[0, k]
        ax.plot(a[:, 0], a[:, 1], "-", color=COL["legacy"], lw=5, alpha=0.55, label="stock kkcalc 0.8.4 (reference)", zorder=2)
        ax.plot(b[:, 0], b[:, 1], ".", color=COL["numpy"], ms=5.5, label="fork · NumPy", zorder=3)
        ax.plot(c[:, 0], c[:, 1], "D", color=COL["jax-gpu"], ms=3.4, mfc="none", mew=1.1, label="fork · JAX-GPU", zorder=4)
        ax.plot(d[:, 0], d[:, 1], "o", color=INK2, ms=3.5, alpha=0.8, label="fitted real SLD (input to the check)", zorder=1)
        ax.set_xlabel("photon energy (eV)"); ax.set_ylabel("real SLD (10⁻⁶ Å⁻²)"); ax.set_title(title)
        if k == 0: ax.legend(fontsize=8.2, loc="best")
        ax = axs[1, k]
        for lab, arr in (("numpy", b), ("jax-gpu", c)):
            diff = np.maximum(np.abs(arr[:, 1] - a[:, 1]), 1e-14)
            ax.plot(a[:, 0], diff, "-", color=COL[lab], lw=1.1, marker=MARK[lab], ms=3.4, mec=SURFACE, mew=0.4, label=SHORT[lab])
            sumrows.append((n, lab, float(np.max(np.abs(arr[:, 1] - a[:, 1]))), float(np.max(np.abs(a[:, 1])))))
        ax.set_yscale("log"); ax.set_ylim(1e-14, 1e-4); ax.set_xlabel("photon energy (eV)")
        ax.set_ylabel("|fork − stock|  (10⁻⁶ Å⁻²)")
        ax.set_title(f"difference: max {max(r[2] for r in sumrows if r[0] == n):.1e} on a signal of ±{np.max(np.abs(a[:, 1])):.0f}")
        if k == 0: ax.legend(fontsize=8.5, loc="upper left")
    fig.suptitle("Refltools KK-consistency check (NEXAFS.imag_SLD_to_real_SLD): stock kkcalc vs accelerated fork", x=0.01, ha="left", fontsize=13, fontweight="bold", y=1.0)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97)); fig.text(0.01, 0.005, "Quadro RTX 8000 (JAX-GPU) · stock, NumPy and JAX-GPU each run as a separate process on pinned idle cores · glados", fontsize=7.5, color=INK2)
    fig.savefig(os.path.join(FIG, "fig7_refltools_sld.png")); plt.close(fig)

    # ---------------- fig 8: stoichiometry / density search loop
    fig, axs = plt.subplots(2, 3, figsize=(16, 8.6), gridspec_kw={"width_ratios": [1.3, 1, 0.9]})
    lines = []
    for k, (n, title) in enumerate(names):
        ms, mn, mg = S[f"{n}_mse"], N[f"{n}_mse"], G[f"{n}_mse"]
        rm = lambda m: np.sqrt(m)
        best = np.nanmin(rm(ms), axis=1); order = np.argsort(best)
        ax = axs[k, 0]
        distinct = []
        for i in order:                                  # one representative per exact-tie group (C6H6 = C8H8 = C10H10 ...)
            if all(abs(best[i] - best[j]) > 1e-9 for j in distinct): distinct.append(i)
        show = [distinct[0], distinct[len(distinct) // 2], distinct[-1]]          # best, median, worst distinct formula
        for rank, i in enumerate(show):
            grp = [cands[j] for j in range(len(cands)) if abs(best[j] - best[i]) <= 1e-9 and j != i]
            ax.plot(rho, rm(ms)[i], "-", color=COL["legacy"], lw=5, alpha=0.5, zorder=2, label="stock 0.8.4" if rank == 0 else None)
            ax.plot(rho, rm(mn)[i], ".", color=COL["numpy"], ms=4.5, zorder=3, label="fork NumPy" if rank == 0 else None)
            ax.plot(rho, rm(mg)[i], "D", color=COL["jax-gpu"], ms=3.4, mfc="none", mew=1.0, zorder=4, label="fork JAX-GPU" if rank == 0 else None)
            ax.annotate(cands[i] + (f" (= {', '.join(grp)})" if grp else ""), (rho[-1], rm(ms)[i][-1]), xytext=(6, 0), textcoords="offset points", fontsize=8, color=INK, va="center", annotation_clip=False)
        ax.set_xlabel("density (g/cm³)"); ax.set_ylabel("RMSE of the combined Re+Im fit"); ax.set_title(f"{title.split('·')[0].strip()}: RMSE vs density\nbest, median and worst of the distinct candidate formulas", fontsize=10)
        ax.set_xlim(0.78, 1.82); ax.set_ylim(top=min(np.nanmax(rm(ms)[show]) * 1.05, 9))
        if k == 0: ax.legend(fontsize=8.5, loc="upper right")
        # scatter: best RMSE per formula, fork vs stock
        ax = axs[k, 1]
        for lab, M in (("numpy", mn), ("jax-gpu", mg)):
            bf = np.nanmin(rm(M), axis=1)
            ax.plot(best, bf, MARK[lab], color=COL[lab], ms=6 if lab == "numpy" else 9, mec=SURFACE if lab == "numpy" else COL[lab], mew=0.7 if lab == "numpy" else 1.3, label=SHORT[lab], ls="none", mfc=COL[lab] if lab == "numpy" else "none")
        lim = [0, np.nanmax(best) * 1.05]; ax.plot(lim, lim, "-", color=INK2, lw=0.9)
        dmax = max(np.nanmax(np.abs(rm(M) - rm(ms))) for M in (mn, mg))
        # ranking check robust to exact ties (e.g. C6H6, C8H8, C10H10 are the same stoichiometry, RMSE equal to ~1e-13):
        # count pairs whose stock RMSE differs by > 1e-9 but that the fork orders the other way
        tie = 1e-9; disc = 0; npairs = 0; nties = 0
        for M in (mn, mg):
            bf = np.nanmin(rm(M), axis=1)
            for a_ in range(len(best)):
                for b_ in range(a_ + 1, len(best)):
                    g_ = best[b_] - best[a_]
                    if abs(g_) <= tie: nties += 1; continue
                    npairs += 1; disc += (np.sign(g_) != np.sign(bf[b_] - bf[a_]))
        same_rank = disc == 0
        ax.set_xlabel("best RMSE per formula — stock"); ax.set_ylabel("best RMSE per formula — fork")
        ax.set_title(f"24 formulas: {disc} of {npairs // 2} pairs mis-ordered\nmax |ΔRMSE| {dmax:.1e}", fontsize=10)
        lines.append((n, 'discordant pairs', disc, 'exact-tie pairs ignored', nties // 2, 'max dRMSE', dmax))
        if k == 0: ax.legend(fontsize=8.5, loc="upper left")
        # timing
        ax = axs[k, 2]
        labs = ["stock\n0.8.4", "fork\nNumPy", "fork\nJAX-GPU"]; cs = [COL["legacy"], COL["numpy"], COL["jax-gpu"]]
        steady = [float(S[f"{n}_search_s"]), float(N[f"{n}_search_s"]), float(G[f"{n}_search_s"])]
        first = [float(S[f"{n}_search_first_s"]), float(N[f"{n}_search_first_s"]), float(G[f"{n}_search_first_s"])]
        xs = np.arange(3)
        ax.bar(xs - 0.2, steady, 0.36, color=cs, zorder=3)
        ax.bar(xs + 0.2, first, 0.36, color=cs, alpha=0.45, zorder=3, hatch="///", ec=SURFACE)
        for x, s_, f_ in zip(xs, steady, first):
            ax.text(x - 0.2, s_ * 1.02, f"{s_:.2f}s\n{steady[0] / s_:.1f}×", ha="center", fontsize=8, color=INK)
            ax.text(x + 0.2, f_ * 1.02, f"{f_:.2f}s", ha="center", fontsize=7.5, color=INK2)
        ax.set_xticks(xs); ax.set_xticklabels(labs); ax.set_ylabel("time for the 24-formula scan (s)")
        ax.set_title("scan time\nsolid = steady, hatched = first scan", fontsize=10); ax.set_ylim(0, max(steady + first) * 1.3)
    fig.suptitle("Stoichiometry/density search loop (24 candidate formulas × 41 densities): stock kkcalc vs accelerated fork", x=0.01, ha="left", fontsize=13, fontweight="bold", y=1.0)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97)); fig.subplots_adjust(wspace=0.5); fig.text(0.01, 0.005, "Quadro RTX 8000 (JAX-GPU) · stock, NumPy and JAX-GPU each run as a separate process on pinned idle cores · glados", fontsize=7.5, color=INK2)
    fig.savefig(os.path.join(FIG, "fig8_search_loop.png")); plt.close(fig)
    import csv
    with open(os.path.join(RES, "refltools_compare.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["case", "backend", "max_abs_diff_re_sld", "max_abs_re_sld"]); w.writerows(sumrows)
    for r in sumrows + lines: print(r)
    for n, _ in names:
        print(n, "search steady s: stock %.2f numpy %.2f gpu %.2f | first: %.2f %.2f %.2f" % (
            S[f"{n}_search_s"], N[f"{n}_search_s"], G[f"{n}_search_s"], S[f"{n}_search_first_s"], N[f"{n}_search_first_s"], G[f"{n}_search_first_s"]))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("kernel", "all"): fig_kernel()
    if what in ("refltools", "all"): fig_refltools()
