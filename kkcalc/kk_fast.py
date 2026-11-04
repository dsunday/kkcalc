# -*- coding: utf-8 -*-
#
# Fast NumPy implementation of the piecewise-polynomial Kramers-Kronig transform.
#
# Derived from kk.KK_PP (Copyright (c) 2013 Benjamin Watts, Daniel J. Lauk, zlib/libpng
# licence, see LICENSE.txt).  Same mathematics and same pole conventions as the original;
# only the evaluation order differs.
#
# Algebra used (segment j spans [x_j, x_{j+1}], polynomial coefficients c0..c4 for the
# orders E^1, E^0, E^-1, E^-2, E^-3 of the imaginary spectrum, P_j(E) =
# c0 E^2 + c1 E + c2 + c3/E + c4/E^2 and E the evaluation energy):
#
#   Sum_j (Symb_2 - Symb_1 - Symb_3)
#       = -2 E S1 + 2 S2 / E
#         + Sum_j P_j(-E) ln|(x_{j+1}+E)/(x_j+E)|
#         - Sum_j P_j( E) ln|(x_{j+1}-E)/(x_j-E)|
#   S1 = Sum_j c0_j (x_{j+1}-x_j),   S2 = Sum_j [c3_j ln|x_{j+1}/x_j| - c4_j (1/x_{j+1}-1/x_j)]
#
# The last two sums are written as differences of node logs, ln|x_k +- E|, which are
# computed once per (E, node) pair, and contracted with the coefficient matrix by a
# single matrix product (BLAS) instead of ~10 full N_eval x N_seg temporaries.

import math
import numpy

# target number of (E, node) pairs per chunk; bounds temporary memory to a few 10s of MB
_CHUNK_ELEMENTS = 1 << 21


def is_supported(Energy):
    """The fast path assumes a strictly increasing node grid (no duplicate energies)."""
    return Energy.ndim == 1 and Energy.size >= 2 and bool(numpy.all(numpy.diff(Energy) > 0))


def KK_PP_numpy(Eval_Energy, Energy, imaginary_spectrum, relativistic_correction, chunk_elements=None):
    """Same contract as ``kk.KK_PP``; returns the real part at ``Eval_Energy``.

    Requires ``Energy`` strictly increasing (checked by the caller via :func:`is_supported`).
    """
    Eval = numpy.asarray(Eval_Energy, dtype=float)
    scalar = Eval.ndim == 0
    Eval = numpy.atleast_1d(Eval)
    X = numpy.asarray(Energy, dtype=float)
    C = numpy.ascontiguousarray(imaginary_spectrum, dtype=float)
    n_nodes = X.size

    # energy-independent parts
    X1, X2 = X[:-1], X[1:]
    S1 = float(numpy.sum(C[:, 0] * (X2 - X1)))
    S2 = float(numpy.sum(C[:, 3] * numpy.log(numpy.absolute(X2 / X1)) - C[:, 4] * (1.0 / X2 - 1.0 / X1)))

    out = numpy.empty(Eval.size)
    ce = chunk_elements or _CHUNK_ELEMENTS
    n_c = max(1, int(ce // n_nodes))
    for s in range(0, Eval.size, n_c):
        e = Eval[s:s + n_c]
        out[s:s + n_c] = _chunk(e, X, C, S1, S2, relativistic_correction)
    return out[0] if scalar else out


def _chunk(e, X, C, S1, S2, rc):
    n_nodes = X.size
    E = e[:, None]

    d = X[None, :] - E                         # (n_c, N) nodes minus eval energy
    # poles: eval energy exactly on a node (upstream conventions reproduced below)
    k_hit = numpy.searchsorted(X, e)
    in_range = k_hit < n_nodes
    k_safe = numpy.where(in_range, k_hit, 0)
    hit = in_range & (X[k_safe] == e)
    hit_i = numpy.nonzero(hit)[0]
    hit_k = k_hit[hit_i]

    numpy.absolute(d, out=d)
    if hit_i.size:
        d[hit_i, hit_k] = 1.0                  # ln 1 = 0 placeholder
    Lm = numpy.log(d)
    dLm = Lm[:, 1:] - Lm[:, :-1]
    A = dLm @ C                                # (n_c, 5): sum_j dLm_j c_m,j

    numpy.add(X[None, :], E, out=d)
    Lp = numpy.log(d)
    dLp = Lp[:, 1:] - Lp[:, :-1]
    B = dLp @ C

    Ec = e
    PB = B[:, 0] * Ec ** 2 - B[:, 1] * Ec + B[:, 2] - B[:, 3] / Ec + B[:, 4] / Ec ** 2
    PA = A[:, 0] * Ec ** 2 + A[:, 1] * Ec + A[:, 2] + A[:, 3] / Ec + A[:, 4] / Ec ** 2
    symb = -2.0 * Ec * S1 + 2.0 * S2 / Ec + PB - PA

    if hit_i.size:
        # (1) upstream zeroes the whole ln|x-E| term of both segments touching the pole
        #     (segments k-1 and k): give back -P_s(E) * dLm_s for those that exist.
        # (2) for an interior pole node k, upstream then subtracts
        #     P_k(E) ln|(x_{k+1}-E)/(x_{k-1}-E)|, using segment k's polynomial.
        for i, k in zip(hit_i, hit_k):
            Ei = e[i]
            for sg in (k - 1, k):
                if 0 <= sg <= n_nodes - 2:
                    c = C[sg]
                    P = c[0] * Ei ** 2 + c[1] * Ei + c[2] + c[3] / Ei + c[4] / Ei ** 2
                    symb[i] += P * dLm[i, sg]
            if 0 < k < n_nodes - 1:
                c = C[k]
                P = c[0] * Ei ** 2 + c[1] * Ei + c[2] + c[3] / Ei + c[4] / Ei ** 2
                symb[i] -= P * (Lm[i, k + 1] - Lm[i, k - 1])

    return symb / (math.pi * e) + rc
