"""Benchmark suite for the kkcalc fast fork.  Writes JSON to benchmarks/results/.

    python run_benchmarks.py --exp scaling|heatmap|full|breakdown|threads|cold|all

Run with PYTHONPATH = the kkcalc tree, pinned to idle cores (taskset) and one free GPU
(CUDA_VISIBLE_DEVICES).  Timings are wall-clock; JAX results include host<->device copies
(the output is a NumPy array); "min" is the best of the repetitions (the usual choice on a
shared machine), "median" is recorded alongside.
"""
import argparse, json, os, platform, subprocess, sys, tempfile, time, warnings
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
sys.path.insert(0, HERE)
warnings.simplefilter("ignore")

BACKENDS = ["legacy", "numpy", "jax-cpu", "jax-gpu"]
SEL = list(BACKENDS)          # restricted by --backend: each backend is benchmarked in its OWN process
SUFFIX = ""                   # (running them back to back in one process let the JAX-CPU thread pool
                              #  disturb later NumPy timings on the same cores)


def timeit(fn, reps=3, warm=1):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(reps):
        t = time.perf_counter(); fn(); ts.append(time.perf_counter() - t)
    return {"min": float(min(ts)), "median": float(np.median(ts)), "reps": reps}


def synth(N, seed=0):
    """Strictly increasing log-spaced grid with coefficients of realistic shape (timing only)."""
    rng = np.random.default_rng(seed)
    X = np.unique(np.round(np.geomspace(10, 30000, int(N * 1.02)), 5))[:N]
    C = np.zeros((len(X) - 1, 5))
    C[:, 1] = rng.uniform(0, 5, len(C)); C[:, 2] = rng.uniform(0, 50, len(C)); C[:, 3] = rng.uniform(0, 1e3, len(C))
    return X, C


def meta():
    import jax
    gpu = "none (hidden)" if os.environ.get("CUDA_VISIBLE_DEVICES") == "" else "?"
    try:
        if gpu != "?": raise RuntimeError
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader", "-i",
                              os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]],
                             capture_output=True, text=True).stdout.strip()
    except Exception:
        pass
    return {"date": time.strftime("%Y-%m-%d %H:%M"), "host": platform.node(), "gpu": gpu,
            "jax": jax.__version__, "numpy": np.__version__,
            "cpu_affinity": sorted(os.sched_getaffinity(0)), "loadavg": os.getloadavg(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}


def save(name, payload):
    os.makedirs(OUT, exist_ok=True)
    payload["meta"] = meta()
    with open(os.path.join(OUT, name + SUFFIX + ".json"), "w") as f:
        json.dump(payload, f, indent=1)
    print("wrote", name, flush=True)


# ---------------------------------------------------------------------------------------
def exp_scaling():
    """Raw KK_PP, N_eval = N_seg = N."""
    from kkcalc import kk
    Ns = [100, 150, 250, 400, 600, 1000, 1500, 2500, 4000, 6000, 8000, 12000, 16000]
    rows = []
    for N in Ns:
        X, C = synth(N)
        for b in SEL:
            if b == "legacy" and N > 4000:
                continue
            reps = 5 if N <= 1000 else 3
            if b == "legacy" and N >= 2500: reps = 1
            r = timeit(lambda: kk.KK_PP(X, X, C, 1.0, backend=b), reps=reps, warm=1 if b != "legacy" or N < 2500 else 0)
            rows.append({"N": len(X), "backend": b, **r}); print("scaling", len(X), b, f"{r['min']:.4f}", flush=True)
    save("scaling", {"rows": rows})


def exp_heatmap():
    """Raw KK_PP over (N_eval, N_seg): where do the accelerated backends pay off?"""
    from kkcalc import kk
    n_evals = [16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
    n_segs = [250, 500, 1000, 2000, 4000, 8000]
    rows = []
    for Ns in n_segs:
        X, C = synth(Ns)
        for ne in n_evals:
            rng = np.random.default_rng(1)
            Ev = np.sort(rng.uniform(X[1], X[-2], ne))
            rec = {"N_seg": len(X), "N_eval": ne}
            for b in [x for x in ("numpy", "jax-cpu", "jax-gpu") if x in SEL]:
                reps = 7 if ne * Ns < 2e6 else 3
                rec[b] = timeit(lambda: kk.KK_PP(Ev, X, C, 1.0, backend=b), reps=reps, warm=1)["min"]
            rows.append(rec); print("heatmap", rec, flush=True)
    save("heatmap", {"rows": rows})


def _beta_file(E, beta):
    f = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False)
    for e, b in zip(E, beta): f.write(f"{e:.6f}  {b:.10e}\n")
    f.close(); return f.name


def _full_call(fn, formula, mp):
    from kkcalc import kk
    return kk.kk_calculate_real(fn, formula, input_data_type="Beta", merge_points=mp,
                                curve_tolerance=0.05, curve_recursion=100)


def exp_full():
    """Full kk_calculate_real: real Refltools cases, then a densified NEXAFS table."""
    from cases import CASES, beta_table, PS
    rows = []
    for name, csv, formula in CASES:
        Eb = beta_table(csv); mp = (float(Eb[0, 0]), float(Eb[-1, 0])); fn = _beta_file(*Eb.T)
        for b in SEL:
            os.environ["KKCALC_BACKEND"] = b
            r = timeit(lambda: _full_call(fn, formula, mp), reps=5, warm=1)
            n_out = len(_full_call(fn, formula, mp))
            rows.append({"set": "real", "case": name, "formula": formula, "n_nearedge": len(Eb), "backend": b,
                         "n_out": n_out, **r}); print("full", name, b, f"{r['min']:.4f}", flush=True)
        os.unlink(fn)
    # densified near-edge data: same spectrum resampled to n points (finely sampled NEXAFS scans)
    Eb = beta_table(PS); mp = (float(Eb[0, 0]), float(Eb[-1, 0]))
    for n in (40, 100, 250, 600, 1500, 4000, 8000):
        E = np.linspace(Eb[0, 0], Eb[-1, 0], n); beta = np.interp(E, Eb[:, 0], Eb[:, 1]); fn = _beta_file(E, beta)
        for b in SEL:
            if b == "legacy" and n > 1500: continue
            os.environ["KKCALC_BACKEND"] = b
            r = timeit(lambda: _full_call(fn, "C8H8", mp), reps=3 if n >= 1500 else 5, warm=1)
            out = _full_call(fn, "C8H8", mp)
            rows.append({"set": "dense", "case": f"PS_C8H8_n{n}", "formula": "C8H8", "n_nearedge": n, "backend": b,
                         "n_out": len(out), **r}); print("full dense", n, b, f"{r['min']:.4f}", flush=True)
        os.unlink(fn)
    save("full", {"rows": rows})


def exp_breakdown():
    """Where does a full call spend its time?  Wrap KK_PP to count calls and batch sizes."""
    from kkcalc import kk, data
    from cases import beta_table, PS, BR
    orig = kk.KK_PP
    cases = [("PS C8H8", PS, "C8H8", None), ("Brewer SiO2", BR, "SiO2", None), ("PS C8H8, 1500-pt table", PS, "C8H8", 1500)]
    rows = []
    for name, csv, formula, dense in cases:
        Eb = beta_table(csv); mp = (float(Eb[0, 0]), float(Eb[-1, 0]))
        if dense:
            E = np.linspace(Eb[0, 0], Eb[-1, 0], dense); Eb = np.column_stack((E, np.interp(E, Eb[:, 0], Eb[:, 1])))
        fn = _beta_file(*Eb.T)
        for b in SEL:
            if b == "legacy" and dense and dense > 1500: continue
            os.environ["KKCALC_BACKEND"] = b
            _full_call(fn, formula, mp)                                      # warm
            log = []
            def wrapped(Ev, En, Im, rc, backend=None, _o=orig):
                t = time.perf_counter(); r = _o(Ev, En, Im, rc, backend=backend)
                log.append((int(np.size(Ev)), int(np.size(En)), time.perf_counter() - t)); return r
            best = None
            for _ in range(3):
                log.clear(); kk.KK_PP = wrapped
                t = time.perf_counter(); _full_call(fn, formula, mp); tot = time.perf_counter() - t
                kk.KK_PP = orig
                if best is None or tot < best[0]: best = (tot, list(log))
            tot, lg = best
            rows.append({"case": name, "backend": b, "total": tot, "t_kk": sum(x[2] for x in lg), "n_calls": len(lg),
                         "n_eval": [x[0] for x in lg], "n_seg": lg[0][1], "t_each": [x[2] for x in lg]})
            print("breakdown", name, b, f"total {tot:.4f} kk {sum(x[2] for x in lg):.4f} calls {len(lg)}", flush=True)
        os.unlink(fn)
    save("breakdown", {"rows": rows})


def exp_threads_child(N, backend):
    """Run in a child process pinned by taskset; prints JSON for ONE backend."""
    from kkcalc import kk
    X, C = synth(N)
    t = timeit(lambda: kk.KK_PP(X, X, C, 1.0, backend=backend), reps=3 if backend != "legacy" else 1,
               warm=1 if backend != "legacy" else 0)["min"]
    print("RESULT " + json.dumps({"N": len(X), "ncores": len(os.sched_getaffinity(0)), "backend": backend, "t": t}))


def exp_threads():
    cores_all = [int(c) for c in os.environ["BENCH_CORES"].split(",")]
    merged = {}
    for N in (1000, 2500):
        for nc in (1, 2, 4, 8):
            for b in ("legacy", "numpy", "jax-cpu"):
                if b == "legacy" and N > 1000: continue
                cores = ",".join(map(str, cores_all[:nc]))
                env = dict(os.environ, OMP_NUM_THREADS=str(nc), OPENBLAS_NUM_THREADS=str(nc), MKL_NUM_THREADS=str(nc),
                           XLA_FLAGS=f"--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads={nc}",
                           CUDA_VISIBLE_DEVICES="")           # hide the GPU: CPU-only measurement
                p = subprocess.run(["taskset", "-c", cores, sys.executable, os.path.abspath(__file__), "--exp", "threads_child",
                                    "--N", str(N), "--backend", b], capture_output=True, text=True, env=env)
                line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
                if not line:
                    print(p.stderr[-500:]); continue
                r = json.loads(line[0][7:]); merged.setdefault((r["N"], r["ncores"]), {"N": r["N"], "ncores": r["ncores"]})[b] = r["t"]
                print("threads", r, flush=True)
    save("threads", {"rows": list(merged.values())})


def exp_cold():
    """Cold-start cost of the JAX backends: fresh process, first vs repeat call."""
    code = r'''
import sys, time, json, warnings, os
warnings.simplefilter("ignore")
sys.path.insert(0, %r)
t0 = time.perf_counter(); import numpy as np; from kkcalc import kk; t_imp = time.perf_counter() - t0
sys.path.insert(0, %r)
from run_benchmarks import synth
out = {"import_kkcalc": t_imp}
b = sys.argv[1]
if b.startswith("jax"):
    t0 = time.perf_counter(); import kkcalc.kk_jax; out["import_jax"] = time.perf_counter() - t0
for N in (500, 1200, 5000):
    X, C = synth(N); ts = []
    for _ in range(3):
        t = time.perf_counter(); kk.KK_PP(X, X, C, 1.0, backend=b); ts.append(time.perf_counter() - t)
    out[f"N{N}"] = ts
print("RESULT " + json.dumps(out))
''' % (os.path.dirname(HERE), HERE)
    rows = []
    for b in ("numpy", "jax-cpu", "jax-gpu"):
        env = dict(os.environ)
        if b == "jax-cpu": env["CUDA_VISIBLE_DEVICES"] = ""
        if b == "jax-gpu": env["CUDA_VISIBLE_DEVICES"] = os.environ.get("BENCH_GPU", "0")
        p = subprocess.run([sys.executable, "-c", code, b], capture_output=True, text=True, env=env)
        line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
        if not line: print(p.stderr[-800:]); continue
        r = json.loads(line[0][7:]); r["backend"] = b; rows.append(r); print("cold", r, flush=True)
    save("cold", {"rows": rows})


# ---------------------------------------------------------------------------------------
# Isolated driver: every (experiment, backend) pair runs in a fresh process with its own resources.
ENVS = {   # (cores used, extra env); GPU hidden for CPU backends, one GPU + 2 cores for jax-gpu
    "legacy":  dict(ncores=1, env={"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "CUDA_VISIBLE_DEVICES": ""}),
    "numpy":   dict(ncores=1, env={"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "CUDA_VISIBLE_DEVICES": ""}),
    "jax-cpu": dict(ncores=8, env={"OMP_NUM_THREADS": "8", "OPENBLAS_NUM_THREADS": "8", "CUDA_VISIBLE_DEVICES": "",
                                   "XLA_FLAGS": "--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=8"}),
    "jax-gpu": dict(ncores=2, env={"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}),
}


def merge(exp):
    parts = [json.load(open(os.path.join(OUT, f"{exp}__{b}.json"))) for b in BACKENDS if os.path.exists(os.path.join(OUT, f"{exp}__{b}.json"))]
    if exp == "heatmap":
        rows = {}
        for p in parts:
            for r in p["rows"]:
                rows.setdefault((r["N_seg"], r["N_eval"]), {"N_seg": r["N_seg"], "N_eval": r["N_eval"]}).update(r)
        out = list(rows.values())
    else:
        out = [r for p in parts for r in p["rows"]]
    meta_ = parts[0]["meta"]; meta_["isolated_per_backend"] = True
    meta_["gpu"] = next((p["meta"]["gpu"] for p in parts if "none" not in p["meta"]["gpu"]), meta_["gpu"])
    meta_["cpu_affinity"] = sorted(set(sum([p["meta"]["cpu_affinity"] for p in parts], [])))
    with open(os.path.join(OUT, exp + ".json"), "w") as f:
        json.dump({"rows": out, "meta": meta_}, f, indent=1)
    print("merged", exp, len(out), "rows", flush=True)


def exp_isolated():
    cores_all = [int(c) for c in os.environ["BENCH_CORES"].split(",")]
    gpu = os.environ.get("BENCH_GPU", "0")
    for exp in ("scaling", "heatmap", "full", "breakdown"):
        for b in BACKENDS:
            cfg = ENVS[b]
            env = dict(os.environ, **cfg["env"])
            if b == "jax-gpu": env["CUDA_VISIBLE_DEVICES"] = gpu
            # one core pool per backend, taken from the end of the list so jax-cpu (8) and numpy (1) never overlap by accident
            cores = ",".join(map(str, cores_all[:cfg["ncores"]]))
            print(f"--- {exp} / {b} on cores {cores}", flush=True)
            p = subprocess.run(["taskset", "-c", cores, sys.executable, os.path.abspath(__file__), "--exp", exp, "--backend", b],
                               env=env, capture_output=True, text=True)
            sys.stdout.write(p.stdout[-300:]); 
            if p.returncode: print("FAILED", p.stderr[-800:], flush=True)
        merge(exp)
    exp_threads()
    exp_cold()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="isolated")
    ap.add_argument("--N", type=int, default=1000)
    ap.add_argument("--backend", default=None)
    a = ap.parse_args()
    if a.backend and a.exp != "threads_child":
        SEL = [a.backend]; SUFFIX = "__" + a.backend
    if a.exp == "threads_child":
        exp_threads_child(a.N, a.backend); sys.exit()
    if a.exp == "isolated":
        exp_isolated(); sys.exit()
    for e in a.exp.split(","):
        globals()["exp_" + e]()
