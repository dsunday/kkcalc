"""Backend comparison: raw KK_PP scaling with N, and full kk_calculate_real on real cases.
Usage: [CUDA_VISIBLE_DEVICES=0] python bench_backends.py   (PYTHONPATH = kkcalc tree)"""
import os, sys, time, tempfile, warnings
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from cases import CASES, beta_table
from kkcalc import kk, data
import jax
warnings.simplefilter("ignore")


def timeit(fn, reps=3):
    fn()                                  # warm-up (jit compile / caches)
    best = 1e9
    for _ in range(reps):
        t = time.perf_counter(); fn(); best = min(best, time.perf_counter() - t)
    return best


def synth(N, seed=0):
    rng = np.random.default_rng(seed)
    X = np.unique(np.round(np.geomspace(10, 30000, N), 4))
    C = np.zeros((len(X) - 1, 5))
    C[:, 1] = rng.uniform(0, 5, len(C)); C[:, 2] = rng.uniform(0, 50, len(C)); C[:, 3] = rng.uniform(0, 1e3, len(C))
    return X, C


print(f"devices: {jax.devices()}")
backends = ["legacy", "numpy", "jax-cpu", "jax-gpu"]
print("\n== raw KK_PP, N_eval = N_seg = N (seconds, steady state) ==")
print(f"{'N':>7s} " + " ".join(f"{b:>10s}" for b in backends))
for N in (500, 1000, 2000, 4000, 8000, 16000):
    X, C = synth(N)
    row = []
    for b in backends:
        if b == "legacy" and N > 4000: row.append(float("nan")); continue
        reps = 1 if (b == "legacy" and N >= 2000) else 3
        row.append(timeit(lambda: kk.KK_PP(X, X, C, 1.0, backend=b), reps))
    print(f"{len(X):7d} " + " ".join(f"{t:10.4f}" for t in row))

print("\n== full kk_calculate_real (curve_tolerance=0.05, recursion=100), steady state ==")
print(f"{'case':22s} " + " ".join(f"{b:>10s}" for b in backends) + "   speedup(numpy/jax-gpu vs legacy)")
for name, csv, formula in CASES:
    Eb = beta_table(csv); mp = (float(Eb[0, 0]), float(Eb[-1, 0]))
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        for r in Eb: f.write(f"{r[0]:.6f}  {r[1]:.10e}\n")
        fn = f.name
    row = []
    for b in backends:
        os.environ["KKCALC_BACKEND"] = b
        row.append(timeit(lambda: kk.kk_calculate_real(fn, formula, input_data_type="Beta", merge_points=mp,
                                                       curve_tolerance=0.05, curve_recursion=100), 3))
    os.unlink(fn)
    print(f"{name:22s} " + " ".join(f"{t:10.4f}" for t in row) + f"   {row[0]/row[1]:.1f}x / {row[0]/row[3]:.1f}x")
