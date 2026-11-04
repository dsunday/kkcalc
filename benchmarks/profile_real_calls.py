"""Stage-timed profile of the kkcalc pipeline on real Refltools inputs.

Usage: python profile_real_calls.py [--reps N] [--cprofile]
Run with PYTHONPATH pointing at the kkcalc tree to be profiled.
"""
import argparse, os, sys, tempfile, time, cProfile, pstats, warnings
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from cases import CASES, beta_table

t0 = time.perf_counter()
import kkcalc
from kkcalc import data, kk
T_IMPORT = time.perf_counter() - t0


def stage_run(csv, formula, tol=0.05, rec=100):
    tm = {}
    E_b = beta_table(csv)
    mp = (float(E_b[0, 0]), float(E_b[-1, 0]))
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        for r in E_b:
            f.write(f"{r[0]:.6f}  {r[1]:.10e}\n")
        fn = f.name
    try:
        t = time.perf_counter(); st = data.ParseChemicalFormula(formula); rc = kk.calc_relativistic_correction(st)
        tm["parse"] = time.perf_counter() - t
        t = time.perf_counter(); Full_E, Im = data.calculate_asf(st); tm["calc_asf"] = time.perf_counter() - t
        t = time.perf_counter()
        ne = data.convert_data(data.load_data(fn, None), FromType="Beta", ToType="asf")
        tm["load_convert"] = time.perf_counter() - t
        t = time.perf_counter()
        Full_E, Im = data.merge_spectra(ne, Full_E, Im, merge_points=mp, add_background=False, fix_distortions=False)
        tm["merge"] = time.perf_counter() - t
        n_seg = len(Full_E)
        t = time.perf_counter(); Re = kk.KK_PP(Full_E, Full_E, Im, rc); tm["KK_PP"] = time.perf_counter() - t
        t = time.perf_counter(); out = kk.improve_accuracy(Full_E, Re, Im, rc, tol, rec); tm["improve"] = time.perf_counter() - t
    finally:
        os.unlink(fn)
    tm["N_grid"] = n_seg
    tm["N_out"] = len(out)
    return tm


def total_call(csv, formula):
    E_b = beta_table(csv)
    mp = (float(E_b[0, 0]), float(E_b[-1, 0]))
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        for r in E_b:
            f.write(f"{r[0]:.6f}  {r[1]:.10e}\n")
        fn = f.name
    try:
        t = time.perf_counter()
        kk.kk_calculate_real(fn, formula, input_data_type="Beta", merge_points=mp,
                             curve_tolerance=0.05, curve_recursion=100)
        return time.perf_counter() - t
    finally:
        os.unlink(fn)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--cprofile", action="store_true")
    a = ap.parse_args()
    warnings.simplefilter("ignore")
    print(f"kkcalc from {kkcalc.__file__}\nimport time {T_IMPORT:.2f}s")
    cols = ["parse", "calc_asf", "load_convert", "merge", "KK_PP", "improve"]
    print(f"{'case':22s} {'Ngrid':>6s} {'Nout':>6s} " + " ".join(f"{c:>9s}" for c in cols) + f" {'total':>8s}")
    for name, csv, formula in CASES:
        runs = [stage_run(csv, formula) for _ in range(a.reps)]
        best = {k: min(r[k] for r in runs) for k in cols}
        tot = min(total_call(csv, formula) for _ in range(a.reps))
        print(f"{name:22s} {runs[0]['N_grid']:6d} {runs[0]['N_out']:6d} "
              + " ".join(f"{best[c]:9.4f}" for c in cols) + f" {tot:8.3f}")
    if a.cprofile:
        name, csv, formula = CASES[-1]
        pr = cProfile.Profile(); pr.enable(); total_call(csv, formula); pr.disable()
        pstats.Stats(pr).sort_stats("cumulative").print_stats(12)
