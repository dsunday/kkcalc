"""Tests of the linear KK response (kkcalc.kk_response).

Run:  python -m unittest tests.test_kk_response -v     (from the repository root)

* the coefficient kernel reproduces ``kk_fast.KK_PP_numpy`` (random spectra, evaluation off
  nodes, on nodes = poles, mixed);
* the near-edge response  f1 = f1_0 + M f2_int  reproduces the legacy pipeline
  (``data.merge_spectra`` + ``kk.KK_PP_legacy``) for arbitrary near-edge values, at several
  formulas;
* M does not depend on the formula (only on the grid) beyond numerical noise.
"""
import os, sys, unittest
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
from kkcalc import kk, kk_fast, kk_response as R, data

try:
    from kkcalc import kk_jax
    HAVE_JAX = True
except Exception:                                  # pragma: no cover
    HAVE_JAX = False


def _grid(lo=270.0, hi=320.0, n=60, seed=0):
    """Window ends + irregular interior nodes (all distinct, none on a tabulated edge)."""
    rng = np.random.default_rng(seed)
    inner = np.sort(rng.uniform(lo + 0.3, hi - 0.3, n - 2))
    return np.concatenate([[lo], np.unique(np.round(inner, 3)), [hi]])


class Kernel(unittest.TestCase):
    def test_kernel_matches_kk_pp_numpy(self):
        rng = np.random.default_rng(1)
        X = np.unique(np.round(np.sort(rng.uniform(20, 800, 60)), 3))
        C = rng.standard_normal((X.size - 1, 5)) * np.array([1e-3, 1.0, 50, 1e3, 1e4])
        evals = {"off": rng.uniform(25, 790, 40), "on": X.copy(),
                 "mixed": np.concatenate([X[::3], rng.uniform(25, 790, 10)])}
        for name, ev in evals.items():
            with self.subTest(points=name):
                a = kk_fast.KK_PP_numpy(ev, X, C, 3.3)
                b = R.KK_PP_kernel(ev, X, C, 3.3)
                self.assertLess(np.abs(a - b).max(), 1e-12 * max(1.0, np.abs(a).max()))

    def test_chunking_invariant(self):
        X = _grid(n=80)
        K1 = R.kernel_numpy(X, X)
        K2 = R.kernel_numpy(X, X, chunk_elements=7 * X.size)
        self.assertTrue(np.array_equal(K1, K2))


class Response(unittest.TestCase):
    def _legacy_f1(self, E, formula, y):
        """f1 at the nodes through the unmodified pipeline for near-edge f2 values y (ends = tabulated)."""
        m = R.merged_nodes(E, formula)
        yy = np.array(y, dtype=float)
        yy[0], yy[-1] = m['asf_ends']
        Full_E, Full_C = data.merge_spectra(np.column_stack([E, yy]), m['ASF_E'], m['ASF_C'],
                                            merge_points=[E[0], E[-1]])
        return kk.KK_PP_legacy(E, Full_E, Full_C, m['rc'])

    def test_response_matches_legacy_pipeline(self):
        E = _grid()
        rng = np.random.default_rng(3)
        for formula in ("C8H8", "C10H10N2O", "SiO2"):
            resp = R.response(E, formula)
            for trial in range(3):
                y_int = np.abs(rng.standard_normal(E.size - 2)) * 2.0 + 0.1
                y = np.concatenate([[0.0], y_int, [0.0]])
                ref = self._legacy_f1(E, formula, y)
                new = resp['f1_0'] + resp['M'] @ y_int
                with self.subTest(formula=formula, trial=trial):
                    self.assertLess(np.abs(new - ref).max(), 5e-8)

    def test_offsets_f2(self):
        E = _grid()
        resp = R.response(E, "C8H8")
        m = resp['merged']
        self.assertEqual(resp['f2_0'][0], m['asf_ends'][0])
        self.assertEqual(resp['f2_0'][-1], m['asf_ends'][1])
        self.assertTrue(np.all(resp['f2_0'][1:-1] == 0.0))

    def test_response_independent_of_formula(self):
        E = _grid(n=80, seed=5)
        Ms = [R.response(E, f)['M'] for f in ("C8H8", "SiO2", "C25O5H8N4", "Sn4C60O16H60")]
        for M in Ms[1:]:
            self.assertLess(np.abs(M - Ms[0]).max(), 1e-8)


@unittest.skipUnless(HAVE_JAX, "jax not available")
class ResponseJax(unittest.TestCase):
    def test_node_response_jax_cpu_matches_numpy(self):
        E = _grid(n=90, seed=7)
        m = R.merged_nodes(E, "C8H8")
        Mn = R.node_response(E, m['X_before'], m['X_after'])
        Mj = np.asarray(R.node_response(E, m['X_before'], m['X_after'], backend='jax-cpu'))
        self.assertLess(np.abs(Mn - Mj).max(), 1e-8)

    def test_response_backend_jax_cpu(self):
        E = _grid(n=70, seed=8)
        a = R.response(E, "SiO2")
        b = R.response(E, "SiO2", backend='jax-cpu')
        self.assertLess(np.abs(a['M'] - np.asarray(b['M'])).max(), 1e-8)
        self.assertTrue(np.array_equal(a['f1_0'], b['f1_0']))


if __name__ == "__main__":
    unittest.main()
