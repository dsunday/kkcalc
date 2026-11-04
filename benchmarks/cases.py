"""Real-input replay cases (imaginary SLD tables from Refltools stoich fits)."""
import numpy as np

R = "/homes/dfs1/Reflectivity/"
PS = R + "Homopolymer References/PS/Harness_PS/PS_Undated_Fresh2/stoich/st_Model2/sld_input.csv"
BR = R + "Brewer/Nov2025/Brewer1_Fit_NB/Harness_Brewer1/stoich/SOC_UV_CHO/sld_input.csv"

# (name, csv, formula)
CASES = [
    ("PS_C8H8", PS, "C8H8"),
    ("PS_CH", PS, "CH"),
    ("Brewer_C8H8O2", BR, "C8H8O2"),
    ("Brewer_C10H10N2O", BR, "C10H10N2O"),
    ("Brewer_SiO2", BR, "SiO2"),
    ("Brewer_C20H30O5N3S", BR, "C20H30O5N3S"),   # more elements -> denser grid
]


def beta_table(csv):
    """[E, beta] from imaginary SLD (1e-6 A^-2): beta = SLD_im*1e-6*lambda^2/(2 pi)."""
    d = np.loadtxt(csv, delimiter=",", skiprows=1)
    E = d[:, 0]
    lam = 12398.419843320026 / E          # Angstrom
    beta = d[:, 2] * 1e-6 * lam ** 2 / (2 * np.pi)
    return np.column_stack((E, beta))
