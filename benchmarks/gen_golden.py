"""Freeze outputs of the UNMODIFIED upstream kkcalc as the correctness oracle.
Run once, at the upstream commit, before any edits to kkcalc/kk.py or data.py."""
import os, sys, tempfile, warnings
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from cases import CASES, beta_table
from kkcalc import data, kk
warnings.simplefilter("ignore")
out = os.path.join(os.path.dirname(__file__), "..", "tests", "golden")
for name, csv, formula in CASES:
    Eb = beta_table(csv); mp = (float(Eb[0, 0]), float(Eb[-1, 0]))
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        for r in Eb: f.write(f"{r[0]:.6f}  {r[1]:.10e}\n")
        fn = f.name
    st = data.ParseChemicalFormula(formula); rc = kk.calc_relativistic_correction(st)
    E0, Im0 = data.calculate_asf(st)
    ne = data.convert_data(data.load_data(fn, None), FromType="Beta", ToType="asf")
    E, Im = data.merge_spectra(ne, E0, Im0, merge_points=mp)
    Re = kk.KK_PP(E, E, Im, rc)
    # off-grid + on-grid (pole) evaluation points; interior only and incl. both edges
    mid = 0.5 * (E[1:] + E[:-1])
    pole_int = E[1:-1][::7]
    pole_edge = np.concatenate(([E[0]], E[1:-1][::11], [E[-1]]))
    full = kk.kk_calculate_real(fn, formula, input_data_type="Beta", merge_points=mp,
                                curve_tolerance=0.05, curve_recursion=100)
    full_nt = kk.kk_calculate_real(fn, formula, input_data_type="Beta", merge_points=mp)
    np.savez_compressed(os.path.join(out, f"{name}.npz"), E=E, Im=Im, rc=rc, Re=Re, mid=mid,
        Re_mid=kk.KK_PP(mid, E, Im, rc), pole_int=pole_int, Re_pole_int=kk.KK_PP(pole_int, E, Im, rc),
        pole_edge=pole_edge, Re_pole_edge=kk.KK_PP(pole_edge, E, Im, rc),
        full=full, full_notol=full_nt, beta_E=Eb[:, 0], beta=Eb[:, 1], formula=formula,
        mp=np.array(mp), csv=csv,
        asf_E=E0, asf_Im=Im0)
    os.unlink(fn)
    print(name, len(E), full.shape, "nan in Re_pole_edge:", np.isnan(kk.KK_PP(pole_edge, E, Im, rc)).sum())
