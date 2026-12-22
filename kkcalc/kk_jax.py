# -*- coding: utf-8 -*-
#
# JAX (CPU or GPU) implementation of the piecewise-polynomial Kramers-Kronig transform.
#
# Same algebra and pole conventions as ``kk_fast.KK_PP_numpy`` (see the derivation
# there); derived from kk.KK_PP, Copyright (c) 2013 Benjamin Watts, Daniel J. Lauk
# (zlib/libpng licence, see LICENSE.txt).
#
# NOTE: importing this module enables ``jax_enable_x64`` (global JAX flag).  The transform
# needs float64: the polynomial coefficients span ~1e12 and cancel heavily.
#
# Shapes are padded to a small set of bucket sizes so that the varying batch sizes in
# ``kk.improve_accuracy`` do not recompile the kernel at every pass.  Padding is inert:
# extra nodes are appended beyond the last real energy with all-zero coefficients, and
# extra evaluation energies are dummies that are discarded.

import math
import numpy

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

# (E, node) pairs processed per kernel launch: 2**24 -> 128 MB per float64 temporary
_CHUNK_ELEMENTS = 1 << 24


def _bucket(n, minimum=128):
    """Round up to 1, 1.5, 2, 3, 4, ... x powers of two (<= 33 % padding)."""
    n = max(int(n), minimum)
    p = 1 << (n - 1).bit_length()
    half = (p // 2) * 3 // 2
    return half if n <= half else p


def get_device(kind=None):
    """kind: None (JAX default device), 'cpu' or 'gpu'."""
    if kind is None:
        return jax.devices()[0]
    return jax.devices(kind)[0]


def has_gpu():
    try:
        return len(jax.devices('gpu')) > 0
    except RuntimeError:
        return False


@jax.jit
def _kernel(e, X, C, S1, S2, rc):
    """e: (n,) evaluation energies; X: (N,) strictly increasing nodes; C: (N-1, 5)."""
    n_nodes = X.shape[0]
    E = e[:, None]
    d = X[None, :] - E
    M = d == 0.0                                   # poles: E exactly on a node
    Lm = jnp.log(jnp.where(M, 1.0, jnp.abs(d)))    # ln 1 = 0 placeholder at poles
    dLm = Lm[:, 1:] - Lm[:, :-1]                   # (n, N-1)
    Lp = jnp.log(X[None, :] + E)
    dLp = Lp[:, 1:] - Lp[:, :-1]
    A = dLm @ C
    B = dLp @ C
    PB = B[:, 0] * e ** 2 - B[:, 1] * e + B[:, 2] - B[:, 3] / e + B[:, 4] / e ** 2
    PA = A[:, 0] * e ** 2 + A[:, 1] * e + A[:, 2] + A[:, 3] / e + A[:, 4] / e ** 2
    symb = -2.0 * e * S1 + 2.0 * S2 / e + PB - PA

    # pole conventions of the original: (1) both segments touching the pole node k
    # (k-1 and k) lose their ln|x-E| term; (2) interior pole nodes get
    # -P_k(E) ln|(x_{k+1}-E)/(x_{k-1}-E)|.
    has = jnp.any(M, axis=1)
    k = jnp.argmax(M, axis=1)
    rows = jnp.arange(e.shape[0])
    nseg = n_nodes - 1

    def P(seg):
        c = C[jnp.clip(seg, 0, nseg - 1)]
        return c[:, 0] * e ** 2 + c[:, 1] * e + c[:, 2] + c[:, 3] / e + c[:, 4] / e ** 2

    corr = jnp.zeros_like(e)
    for seg in (k - 1, k):
        valid = has & (seg >= 0) & (seg <= nseg - 1)
        sc = jnp.clip(seg, 0, nseg - 1)
        corr += jnp.where(valid, P(seg) * dLm[rows, sc], 0.0)
    interior = has & (k > 0) & (k < n_nodes - 1)
    kp = jnp.clip(k + 1, 0, n_nodes - 1)
    km = jnp.clip(k - 1, 0, n_nodes - 1)
    corr -= jnp.where(interior, P(k) * (Lm[rows, kp] - Lm[rows, km]), 0.0)
    symb = symb + corr
    return symb / (math.pi * e) + rc


def KK_PP_jax(Eval_Energy, Energy, imaginary_spectrum, relativistic_correction,
              device=None, chunk_elements=None):
    """Same contract as ``kk.KK_PP``.  ``Energy`` must be strictly increasing
    (checked by the caller via ``kk_fast.is_supported``).  ``device``: a jax device,
    'cpu', 'gpu' or None (JAX default)."""
    if isinstance(device, str) or device is None:
        device = get_device(device)
    Eval = numpy.asarray(Eval_Energy, dtype=float)
    scalar = Eval.ndim == 0
    Eval = numpy.atleast_1d(Eval)
    X = numpy.asarray(Energy, dtype=float)
    C = numpy.asarray(imaginary_spectrum, dtype=float)
    N = X.size

    X1, X2 = X[:-1], X[1:]
    S1 = float(numpy.sum(C[:, 0] * (X2 - X1)))
    S2 = float(numpy.sum(C[:, 3] * numpy.log(numpy.absolute(X2 / X1)) - C[:, 4] * (1.0 / X2 - 1.0 / X1)))

    Np = _bucket(N)
    if Np > N:                                      # inert padding nodes / zero coefficients
        Xp = numpy.concatenate((X, X[-1] + numpy.arange(1, Np - N + 1, dtype=float)))
        Cp = numpy.zeros((Np - 1, 5)); Cp[:N - 1] = C
    else:
        Xp, Cp = X, C

    ce = chunk_elements or _CHUNK_ELEMENTS
    n_c = max(128, int(ce // Np))
    n_c = min(n_c, _bucket(Eval.size))
    out = numpy.empty(Eval.size)
    with jax.default_device(device):
        Xd = jnp.asarray(Xp); Cd = jnp.asarray(Cp)
        for s in range(0, Eval.size, n_c):
            e = Eval[s:s + n_c]
            if e.size < n_c:
                e = numpy.concatenate((e, numpy.ones(n_c - e.size)))
            r = _kernel(jnp.asarray(e), Xd, Cd, S1, S2, float(relativistic_correction))
            m = min(n_c, Eval.size - s)
            out[s:s + m] = numpy.asarray(r)[:m]
    return out[0] if scalar else out


# ---------------------------------------------------------------------------
# linear KK response (see kk_response.py): near-edge nodes, evaluation at the nodes
# ---------------------------------------------------------------------------

@jax.jit
def _node_response_jit(E, xb):
    """M_full (n, n): response of f1 at the n nodes E to the piecewise-linear near-edge values y
    at all n nodes.  Every evaluation energy is a node (pole conventions as kernel_numpy);
    ``xb`` is the last background node below E[0] (enters the pole term of the first row)."""
    n = E.shape[0]
    pi = math.pi
    eye = jnp.eye(n, dtype=bool)
    Lm = jnp.log(jnp.where(eye, 1.0, jnp.abs(E[None, :] - E[:, None])))
    Lp = jnp.log(E[None, :] + E[:, None])
    dLm = Lm[:, 1:] - Lm[:, :-1]
    dLp = Lp[:, 1:] - Lp[:, :-1]
    h = E[1:] - E[:-1]
    e = E[:, None]
    K0 = (-2.0 * e * h[None, :] + e ** 2 * (dLp - dLm)) / (pi * e)
    K1 = -(dLp + dLm) / pi
    w0, w1 = E / pi, 1.0 / pi
    s = jnp.arange(n - 1)                          # segment i (i = 0..n-2): give back P_i dLm_i
    K0 = K0.at[s, s].add(w0[s] * dLm[s, s])
    K1 = K1.at[s, s].add(w1 * dLm[s, s])
    r = jnp.arange(1, n)                           # segment i-1 (i = 1..n-1)
    K0 = K0.at[r, r - 1].add(w0[r] * dLm[r, r - 1])
    K1 = K1.at[r, r - 1].add(w1 * dLm[r, r - 1])
    prev = jnp.where(s == 0, jnp.log(jnp.abs(xb - E[0])), Lm[s, jnp.clip(s - 1, 0, n - 1)])
    nxt = Lm[s, s + 1]                             # interior pole term of segment i
    K0 = K0.at[s, s].add(-w0[s] * (nxt - prev))
    K1 = K1.at[s, s].add(-w1 * (nxt - prev))
    M = jnp.zeros((n, n), dtype=E.dtype)
    M = M.at[:, :-1].add(-K0 / h + K1 * (E[1:] / h))
    M = M.at[:, 1:].add(K0 / h - K1 * (E[:-1] / h))
    return M


def node_response_jax(E, x_before_last, device=None):
    """Device-resident M_full (n, n) float64 (a jax array on ``device``: 'cpu', 'gpu' or None)."""
    if isinstance(device, str) or device is None:
        device = get_device(device)
    with jax.default_device(device):
        return _node_response_jit(jnp.asarray(numpy.asarray(E, dtype=float)), float(x_before_last))
