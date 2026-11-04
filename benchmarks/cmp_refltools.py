"""Run Refltools' real KK / stoichiometry-search code paths and save the results.

    python cmp_refltools.py OUT.npz [numpy|jax-gpu]      # fork:  PYTHONPATH=<fork>, optional backend
    python cmp_refltools.py OUT.npz                      # stock kkcalc 0.8.4 (no PYTHONPATH)

For two real datasets (PS homopolymer, Brewer SOC film) it records
  * kk_sld(): the KK-consistent [E, Re, Im] SLD at a fixed formula/density (NEXAFS.imag_SLD_to_real_SLD),
  * a mini stoichiometry search: for each of 24 candidate formulas one KK transform
    (K._asf_output_for_formula) and the combined Re+Im MSE on a density grid
    (K._fwd_combined_mse), exactly the loop in rsoxr_harness.stoich._refine / the search,
  * wall-clock time of that search.
"""
import os, sys, time, warnings
import numpy as np
sys.path.insert(0, "/homes/dfs1/Refltools")
warnings.simplefilter("ignore")
import kkcalc
import kk_stoichiometry_fit as K
from rsoxr_harness import stoich as S

out = sys.argv[1]
if len(sys.argv) > 2:
    os.environ["KKCALC_BACKEND"] = sys.argv[2]

R = "/homes/dfs1/Reflectivity/"
CASES = {
    "PS": (R + "Homopolymer References/PS/Harness_PS/PS_Undated_Fresh2/stoich/st_Model2/sld_input.csv", "C8H8", 1.0086),
    "Brewer": (R + "Brewer/Nov2025/Brewer1_Fit_NB/Harness_Brewer1/stoich/SOC_UV_CHO/sld_input.csv", "C10H10N2O", 1.4313),
}
CANDS = ["C8H8", "C8H8O", "C8H10", "C9H10", "C8H7", "C7H8", "C8H8O2", "C10H8", "C8H9N", "C9H8O", "C8H6O", "C10H10",
         "C8H12", "C6H6", "C8H8N", "C9H9NO2", "C10H10N2O", "C12H14N2O3S", "C8H8O3", "C7H7NO", "C10H12N2O",
         "C11H12N2O2", "C9H10N2O", "C8H10N2O"]
RHO = np.linspace(0.8, 1.8, 41)

# warm-up so import / JIT / first-touch costs are not counted in the search timing
sld0 = np.loadtxt(CASES["PS"][0], delimiter=",", skiprows=1)
_ = S.kk_sld(sld0, "C8H8", 1.0, [float(sld0[:, 0].min()), float(sld0[:, 0].max())])

res = {"kkcalc_file": np.array(kkcalc.__file__), "backend": np.array(os.environ.get("KKCALC_BACKEND", "stock"))}
for name, (csv, formula, rho0) in CASES.items():
    sld = np.loadtxt(csv, delimiter=",", skiprows=1)
    mp = [float(sld[:, 0].min()), float(sld[:, 0].max())]
    kk = S.kk_sld(sld, formula, rho0, mp)
    res[f"{name}_data"] = sld
    res[f"{name}_kk"] = kk
    (_, e_fit, re_fit, im_fit, e_beta, _) = K._prepare_fit_data(sld, None)
    def scan():
        mse = np.full((len(CANDS), len(RHO)), np.nan)
        t0 = time.perf_counter()
        for i, f in enumerate(CANDS):
            asf, mass = K._asf_output_for_formula(e_beta, f, mp, {})
            if asf is None:
                continue
            for j, rho in enumerate(RHO):
                mse[i, j] = K._fwd_combined_mse(asf, mass, rho, e_fit, re_fit, im_fit)
        return mse, time.perf_counter() - t0
    mse, t_first = scan()                                   # includes JIT compiles for new shapes
    from kkcalc import data as _kd
    getattr(_kd, "_ASF_CACHE", {}).clear()                  # fork only: do not credit the ASF memo to the repeat scan
    mse, t_steady = scan()
    res[f"{name}_search_first_s"] = t_first
    res[f"{name}_search_s"] = t_steady
    res[f"{name}_mse"] = mse
    print(name, "search time: first %.2f s, steady %.2f s" % (t_first, t_steady), flush=True)
res["cands"] = np.array(CANDS); res["rho"] = RHO
np.savez(out, **res)
print(kkcalc.__file__, os.environ.get("KKCALC_BACKEND", "stock"))
