# -*- coding: utf-8 -*-
#
# Linear response of the Kramers-Kronig transform ("KK response matrix").
#
# The piecewise-polynomial transform of kk.KK_PP is LINEAR in the polynomial coefficients C of
# the imaginary spectrum:
#
#     Re f1(E_i) = rc + sum_{j,m} K[m, i, j] * C[j, m]
#
# with a kernel K that depends only on the node energies X and the evaluation energies E
# (kernel_numpy below: the same algebra and pole conventions as kk_fast.KK_PP_numpy, written as
# matrices instead of being contracted with one spectrum).  For near-edge data that are
# piecewise linear between nodes, C is itself linear in the node values, so the response of the
# real part at the nodes to the imaginary values at the (interior) nodes is a fixed matrix
#
#     f1(E_i) = f1_0(E_i) + sum_j M[i, j] * f2_int[j]
#
# computed in ONE pass over the kernel, instead of one full transform per node (the "unit
# perturbation" columns used so far).  M depends only on the node grid - not on the formula and
# not on the density (in f-space; in SLD space it is the same matrix because sld = P f1 and
# isld = P f2 share the prefactor P).  The offsets f1_0, f2_0 (interior imaginary values set
# to zero, ends at the tabulated values) depend on the formula only; they cost one ordinary
# transform per formula.
#
# Public API
#   kernel_numpy(Eval, X)                 -> K (5, n_eval, n_seg)
#   KK_PP_kernel(Eval, X, C, rc)          -> real part by contracting K with C (test helper)
#   node_response(E, X_before, X_after)   -> M_full (n, n): response to ALL n node values
#   merged_nodes(E, formula)              -> X_before, X_after, asf end values, relativistic correction
#   response(E, formula)                  -> dict(M, f1_0, f2_0, P_unit) for the interior nodes
import math
import numpy

from . import data

_CHUNK_ELEMENTS = 1 << 21


def kernel_numpy(Eval, X, chunk_elements=None):
    """Kernel K (5, n_eval, n_seg) with  Re f1 = rc + einsum('mij,jm->i', K, C).

    Same conventions as ``kk_fast.KK_PP_numpy`` (strictly increasing X; evaluation energy
    exactly on a node reproduces upstream's pole handling).
    """
    E = numpy.atleast_1d(numpy.asarray(Eval, dtype=float))
    X = numpy.asarray(X, dtype=float)
    n_nodes = X.size
    n_seg = n_nodes - 1
    K = numpy.empty((5, E.size, n_seg))
    dX = X[1:] - X[:-1]
    lnX = numpy.log(numpy.absolute(X[1:] / X[:-1]))
    invX = 1.0 / X[1:] - 1.0 / X[:-1]
    ce = chunk_elements or _CHUNK_ELEMENTS
    n_c = max(1, int(ce // n_nodes))
    for s in range(0, E.size, n_c):
        K[:, s:s + n_c, :] = _kernel_chunk(E[s:s + n_c], X, dX, lnX, invX)
    return K


def _kernel_chunk(e, X, dX, lnX, invX):
    n_nodes = X.size
    Ec = e[:, None]
    d = numpy.absolute(X[None, :] - Ec)
    k_hit = numpy.searchsorted(X, e)
    in_range = k_hit < n_nodes
    k_safe = numpy.where(in_range, k_hit, 0)
    hit = in_range & (X[k_safe] == e)
    hit_i = numpy.nonzero(hit)[0]
    hit_k = k_hit[hit_i]
    if hit_i.size:
        d[hit_i, hit_k] = 1.0
    Lm = numpy.log(d)
    dLm = Lm[:, 1:] - Lm[:, :-1]
    Lp = numpy.log(X[None, :] + Ec)
    dLp = Lp[:, 1:] - Lp[:, :-1]

    pe = math.pi * Ec                                           # (n_c, 1)
    K = numpy.empty((5, e.size, X.size - 1))
    K[0] = (-2.0 * Ec * dX[None, :] + Ec ** 2 * (dLp - dLm)) / pe
    K[1] = -(dLp + dLm) / math.pi
    K[2] = (dLp - dLm) / pe
    K[3] = (2.0 * lnX[None, :] / Ec - (dLp + dLm) / Ec) / pe
    K[4] = (-2.0 * invX[None, :] / Ec + (dLp - dLm) / Ec ** 2) / pe

    # pole corrections (see kk_fast._chunk): the P_s(E) dLm_s term is given back for the two
    # segments touching the pole; for an interior pole node k, P_k(E) ln|(x_{k+1}-E)/(x_{k-1}-E)|
    # of segment k is subtracted.  P_s(E) = sum_m c_m(E) C[s,m] with c = (E^2, E, 1, 1/E, 1/E^2).
    for i, k in zip(hit_i, hit_k):
        Ei = e[i]
        w = numpy.array([Ei ** 2, Ei, 1.0, 1.0 / Ei, 1.0 / Ei ** 2]) / (math.pi * Ei)
        for sg in (k - 1, k):
            if 0 <= sg <= n_nodes - 2:
                K[:, i, sg] += w * dLm[i, sg]
        if 0 < k < n_nodes - 1:
            K[:, i, k] -= w * (Lm[i, k + 1] - Lm[i, k - 1])
    return K


def KK_PP_kernel(Eval, X, C, rc=0.0, chunk_elements=None):
    """Real part by contracting the kernel with C (n_seg, 5); equals kk_fast.KK_PP_numpy."""
    K = kernel_numpy(Eval, X, chunk_elements)
    return rc + numpy.einsum('mij,jm->i', K, numpy.asarray(C, dtype=float))


# ---------------------------------------------------------------------------
# near-edge (piecewise linear) response
# ---------------------------------------------------------------------------

def node_response(E, X_before=(), X_after=(), backend='numpy'):
    """Response of f1 at the nodes E to the near-edge (piecewise-linear) values y at ALL n nodes.

    ``backend``: 'numpy' (default), or 'jax' / 'jax-cpu' / 'jax-gpu' -> a device-resident
    jax array (float64) built without leaving the device (needs at least one background node
    in ``X_before``).

    The near-edge segments are the n-1 segments between consecutive E; ``X_before`` /
    ``X_after`` are the tabulated nodes of the scattering-factor background outside the
    window (they only enter through the pole handling at the first and last node).
    Returns M_full (n, n): f1(E_i) = ... + sum_j M_full[i, j] y_j  (offsets excluded).
    """
    E = numpy.asarray(E, dtype=float)
    n = E.size
    if backend != 'numpy':
        from . import kk_jax
        dev = {'jax': None, 'jax-cpu': 'cpu', 'jax-gpu': 'gpu'}[backend]
        return kk_jax.node_response_jax(E, numpy.asarray(X_before, dtype=float)[-1], device=dev)
    X = numpy.concatenate([numpy.asarray(X_before, dtype=float), E, numpy.asarray(X_after, dtype=float)])
    nb = len(X_before)
    K = kernel_numpy(E, X)[:, :, nb:nb + n - 1]                # near-edge segments only
    h = E[1:] - E[:-1]
    # C[:,0] = slope = (y_{j+1}-y_j)/h ;  C[:,1] = intercept = (y_j E_{j+1} - y_{j+1} E_j)/h
    K0, K1 = K[0], K[1]
    M = numpy.zeros((n, n))
    M[:, :-1] += -K0 / h + K1 * (E[1:] / h)
    M[:, 1:] += K0 / h - K1 * (E[:-1] / h)
    return M


def merged_nodes(E, formula):
    """Scattering-factor background of ``formula`` around the window [E[0], E[-1]].

    Returns dict(X_before, X_after, asf_ends (f2 tabulated at E[0], E[-1]), rc,
    ASF_E, ASF_C, i0, i1).  Nodes follow data.merge_spectra: the background keeps its own
    nodes up to and including the segment that contains E[0], resumes after the segment
    that contains E[-1].
    """
    stoich = data.ParseChemicalFormula(formula)
    ASF_E, ASF_C = data.calculate_asf(stoich)
    i0 = int(numpy.where(ASF_E > E[0])[0][0]) - 1
    i1 = int(numpy.where(ASF_E > E[-1])[0][0]) - 1
    ends = numpy.array([data.coeffs_to_ASF(E[0], ASF_C[i0, :]), data.coeffs_to_ASF(E[-1], ASF_C[i1, :])])
    from . import kk
    return dict(X_before=ASF_E[:i0 + 1], X_after=ASF_E[i1 + 1:], asf_ends=ends,
                rc=kk.calc_relativistic_correction(stoich), ASF_E=ASF_E, ASF_C=ASF_C, i0=i0, i1=i1,
                stoich=stoich)


def offsets(E, formula, merged=None):
    """f1_0, f2_0 at the nodes E with interior near-edge f2 = 0 and the end nodes at the
    tabulated values (one ordinary transform)."""
    from . import kk
    m = merged or merged_nodes(E, formula)
    y = numpy.zeros(E.size)
    y[0], y[-1] = m['asf_ends']
    NE = numpy.column_stack([E, y])
    Full_E, Full_C = data.merge_spectra(NE, m['ASF_E'], m['ASF_C'], merge_points=[E[0], E[-1]])
    f1 = kk.KK_PP(E, Full_E, Full_C, m['rc'])
    return f1, y


def response(E, formula, backend='numpy'):
    """Complete response object for the nodes E and ``formula`` (f-space, dimensionless):

        f1(E_i) = f1_0[i] + sum_j M[i, j] * f2_int[j]       (j over the interior nodes 1..n-2)
        f2(E_i) = f2_0[i] + f2_int                          (interior; ends fixed)

    M (n, n-2) is independent of the formula up to the pole terms of the first / last row.
    """
    E = numpy.asarray(E, dtype=float)
    m = merged_nodes(E, formula)
    Mfull = node_response(E, m['X_before'], m['X_after'], backend=backend)
    f1_0, f2_0 = offsets(E, formula, m)
    return dict(M=Mfull[:, 1:-1], M_ends=Mfull[:, [0, -1]], f1_0=f1_0, f2_0=f2_0, merged=m)
