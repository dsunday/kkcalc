"""Validation of the fast backends against frozen outputs of the unmodified upstream kkcalc.

Run:  python -m unittest tests.test_kk_fast -v     (from the repository root)
The JAX tests are skipped if jax is unavailable.  Golden files: tests/golden/*.npz,
written by benchmarks/gen_golden.py from upstream commit f331ca3.

Tolerance: upstream's own float64 result differs from a 50-digit evaluation of the same
formulas by ~1e-7 absolute (|f1| ~ 30-250; the polynomial coefficients reach 5e11 and
cancel heavily), so agreement is asserted in absolute f1 units, banded by energy.  Worst
differences measured over all golden cases and evaluation sets (grid nodes, midpoints,
poles), and the tolerance used (~3x headroom for BLAS/platform differences):
    E <  30 eV       3.4e-7   1e-6   (c4/E^2 ~ 1e9: ill-conditioned; the fast formulation is
                                      less accurate than upstream's log-of-ratio form here)
    30  <= E < 100   1.3e-8   5e-8
    100 <= E < 2000  4.3e-10  2e-9   (soft/hard X-ray range used in practice)
    2k  <= E < 10k   4.1e-9   2e-8
    E >= 10 keV      7.5e-8   3e-7   (grid extends to 500 keV)
"""
import glob, os, sys, tempfile, unittest, warnings
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
from kkcalc import kk, kk_fast, data

try:
    from kkcalc import kk_jax
    HAVE_JAX = True
except Exception:                                  # pragma: no cover
    HAVE_JAX = False

ATOL = 1e-6          # all energies (see module docstring)
BANDS = ((0.0, 30.0, 1e-6), (30.0, 100.0, 5e-8), (100.0, 2000.0, 2e-9),
         (2000.0, 1e4, 2e-8), (1e4, np.inf, 3e-7))


def assert_close_tiered(test, x, y, ref):
    """|y-ref| within the energy-banded absolute tolerances for evaluation energies x."""
    x = np.atleast_1d(x); err = np.abs(np.atleast_1d(y) - np.atleast_1d(ref))
    for lo, hi, tol in BANDS:
        m = (x >= lo) & (x < hi)
        if m.any():
            test.assertLessEqual(float(err[m].max()), tol, "%g <= E < %g eV" % (lo, hi))


GOLDEN = sorted(glob.glob(os.path.join(os.path.dirname(__file__), "golden", "*.npz")))
EVALS = (("E", "Re"), ("mid", "Re_mid"), ("pole_int", "Re_pole_int"), ("pole_edge", "Re_pole_edge"))


class FastNumpy(unittest.TestCase):
    def test_golden_present(self):
        self.assertGreaterEqual(len(GOLDEN), 6)

    def test_kk_pp_vs_upstream(self):
        for f in GOLDEN:
            g = np.load(f)
            for ev, ref in EVALS:
                with self.subTest(case=os.path.basename(f), points=ev):
                    y = kk_fast.KK_PP_numpy(g[ev], g["E"], g["Im"], float(g["rc"]))
                    assert_close_tiered(self, g[ev], y, g[ref])

    def test_legacy_reproduces_golden_exactly(self):
        g = np.load(GOLDEN[0])
        np.testing.assert_array_equal(kk.KK_PP_legacy(g["E"], g["E"], g["Im"], float(g["rc"])), g["Re"])

    def test_chunking_invariant(self):
        g = np.load(GOLDEN[0])
        a = kk_fast.KK_PP_numpy(g["mid"], g["E"], g["Im"], float(g["rc"]), chunk_elements=1 << 30)
        b = kk_fast.KK_PP_numpy(g["mid"], g["E"], g["Im"], float(g["rc"]), chunk_elements=700)
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-9)

    def test_scalar_eval(self):
        g = np.load(GOLDEN[0])
        y = kk_fast.KK_PP_numpy(float(g["mid"][3]), g["E"], g["Im"], float(g["rc"]))
        self.assertTrue(np.isscalar(y) or np.ndim(y) == 0)
        self.assertAlmostEqual(float(y), float(g["Re_mid"][3]), delta=ATOL)

    def test_unsupported_grids_fall_back_to_legacy(self):
        g = np.load(GOLDEN[0])
        E, Im, rc = g["E"].copy(), g["Im"], float(g["rc"])
        E[5] = E[4]                                 # duplicate energy -> zero-width segment
        self.assertFalse(kk_fast.is_supported(E))
        x = g["mid"][:20]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            np.testing.assert_array_equal(kk.KK_PP(x, E, Im, rc), kk.KK_PP_legacy(x, E, Im, rc))

    def test_unknown_backend(self):
        g = np.load(GOLDEN[0])
        with self.assertRaises(ValueError):
            kk.KK_PP(g["mid"], g["E"], g["Im"], float(g["rc"]), backend="nope")

    def test_inverse_round_trip_runs(self):
        g = np.load(GOLDEN[0])
        re = np.vstack((g["Re"][:-1], np.zeros_like(g["Re"][:-1]), np.zeros_like(g["Re"][:-1]),
                        np.zeros_like(g["Re"][:-1]), np.zeros_like(g["Re"][:-1]))).T
        out = kk.inv_KK_PP(g["mid"][:50], g["E"], re)
        self.assertTrue(np.all(np.isfinite(out)))


class AsfVectorised(unittest.TestCase):
    FORMULAS = ["C8H8", "SiO2", "C20H30O5N3S", "LaAlO3", "(CH2)10", "Au", "U", "H2O"]

    def test_identical_to_legacy(self):
        for f in self.FORMULAS:
            with self.subTest(formula=f):
                st = data.ParseChemicalFormula(f)
                a, b = data.calculate_asf_legacy(st), data.calculate_asf(st)
                np.testing.assert_array_equal(a[0], b[0])
                np.testing.assert_array_equal(a[1], b[1])

    def test_cache_returns_independent_copies(self):
        st = data.ParseChemicalFormula("C8H8")
        a = data.calculate_asf(st); a[1][:] = 0; a[0][:] = 0
        b = data.calculate_asf(st)
        self.assertGreater(np.abs(b[1]).sum(), 0)
        self.assertGreater(b[0].min(), 0)


class EndToEnd(unittest.TestCase):
    def _run(self, g, backend):
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as fh:
            for e, b in zip(g["beta_E"], g["beta"]):
                fh.write(f"{e:.6f}  {b:.10e}\n")
            fn = fh.name
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                old = os.environ.get("KKCALC_BACKEND"); os.environ["KKCALC_BACKEND"] = backend
                try:
                    return (kk.kk_calculate_real(fn, str(g["formula"]), input_data_type="Beta",
                                                 merge_points=tuple(g["mp"]), curve_tolerance=0.05, curve_recursion=100),
                            kk.kk_calculate_real(fn, str(g["formula"]), input_data_type="Beta",
                                                 merge_points=tuple(g["mp"])))
                finally:
                    if old is None: os.environ.pop("KKCALC_BACKEND")
                    else: os.environ["KKCALC_BACKEND"] = old
        finally:
            os.unlink(fn)

    def _check(self, backend):
        for f in GOLDEN:
            g = np.load(f)
            with self.subTest(case=os.path.basename(f), backend=backend):
                full, notol = self._run(g, backend)
                self.assertEqual(full.shape, g["full"].shape)          # same adaptive point selection
                np.testing.assert_array_equal(full[:, 0], g["full"][:, 0])
                for got, ref in ((full, g["full"]), (notol, g["full_notol"])):
                    assert_close_tiered(self, got[:, 0], got[:, 1], ref[:, 1])
                    np.testing.assert_allclose(got[:, 2], ref[:, 2], rtol=0, atol=1e-9)   # Im: no KK involved

    def test_numpy_backend(self):
        self._check("numpy")

    @unittest.skipUnless(HAVE_JAX, "jax not installed")
    def test_jax_cpu_backend(self):
        self._check("jax-cpu")

    @unittest.skipUnless(HAVE_JAX and kk_jax.has_gpu(), "no jax GPU")
    def test_jax_gpu_backend(self):
        self._check("jax-gpu")


@unittest.skipUnless(HAVE_JAX, "jax not installed")
class JaxKernel(unittest.TestCase):
    def test_vs_upstream_and_numpy(self):
        for f in GOLDEN:
            g = np.load(f)
            for ev, ref in EVALS:
                with self.subTest(case=os.path.basename(f), points=ev):
                    y = kk_jax.KK_PP_jax(g[ev], g["E"], g["Im"], float(g["rc"]), device="cpu")
                    assert_close_tiered(self, g[ev], y, g[ref])
                    yn = kk_fast.KK_PP_numpy(g[ev], g["E"], g["Im"], float(g["rc"]))
                    assert_close_tiered(self, g[ev], y, yn)

    def test_bucket_padding_inert(self):
        g = np.load(GOLDEN[0])
        n = g["E"].size
        self.assertGreater(kk_jax._bucket(n), n - 1)            # padding actually occurs
        a = kk_jax.KK_PP_jax(g["mid"], g["E"], g["Im"], float(g["rc"]), device="cpu")
        b = kk_jax.KK_PP_jax(g["mid"], g["E"], g["Im"], float(g["rc"]), device="cpu", chunk_elements=1 << 14)
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-9)

    def test_x64_enabled(self):
        import jax.numpy as jnp
        self.assertEqual(jnp.zeros(1).dtype, jnp.float64)


class Isolation(unittest.TestCase):
    """The fork must not require (or even import) JAX unless a jax backend is requested."""

    def test_import_does_not_import_jax(self):
        import subprocess
        code = ("import sys; sys.path.insert(0, %r); import kkcalc, kkcalc.kk, kkcalc.data; "
                "import numpy as np; from kkcalc import kk; "
                "E = np.geomspace(10, 3e4, 50); C = np.ones((49, 5)); kk.KK_PP(E[:5], E, C, 0.0); "
                "assert 'jax' not in sys.modules, 'jax was imported'; print('ok')") % os.path.abspath(ROOT)
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr[-500:])
        self.assertIn("ok", r.stdout)

    def test_version_marks_the_fork(self):
        import kkcalc
        self.assertTrue(kkcalc.__version__.startswith("0.8.4"))
        self.assertIn("+fast", kkcalc.__version__)


class BackendRouting(unittest.TestCase):
    def setUp(self):
        g = np.load(GOLDEN[0]); self.args = (g["mid"][:40], g["E"], g["Im"], float(g["rc"]))
        self._old = os.environ.get("KKCALC_BACKEND")

    def tearDown(self):
        if self._old is None: os.environ.pop("KKCALC_BACKEND", None)
        else: os.environ["KKCALC_BACKEND"] = self._old

    def test_env_var_selects_legacy_and_numpy(self):
        os.environ["KKCALC_BACKEND"] = "legacy"
        np.testing.assert_array_equal(kk.KK_PP(*self.args), kk.KK_PP_legacy(*self.args))
        os.environ["KKCALC_BACKEND"] = "numpy"
        np.testing.assert_array_equal(kk.KK_PP(*self.args), kk_fast.KK_PP_numpy(*self.args))

    def test_env_var_is_case_insensitive_and_argument_wins(self):
        os.environ["KKCALC_BACKEND"] = "LEGACY"
        np.testing.assert_array_equal(kk.KK_PP(*self.args), kk.KK_PP_legacy(*self.args))
        np.testing.assert_array_equal(kk.KK_PP(*self.args, backend="numpy"), kk_fast.KK_PP_numpy(*self.args))

    def test_invalid_env_var_raises(self):
        os.environ["KKCALC_BACKEND"] = "nonsense"
        with self.assertRaises(ValueError):
            kk.KK_PP(*self.args)

    def test_auto_uses_numpy_below_threshold(self):
        from unittest import mock
        with mock.patch.object(kk, "AUTO_GPU_MIN_PAIRS", 10 ** 12), mock.patch.object(kk_fast, "KK_PP_numpy", return_value="numpy") as m:
            self.assertEqual(kk.KK_PP(*self.args, backend="auto"), "numpy")
            m.assert_called_once()

    @unittest.skipUnless(HAVE_JAX, "jax not installed")
    def test_auto_uses_gpu_above_threshold_when_a_gpu_exists(self):
        from unittest import mock
        with mock.patch.object(kk, "AUTO_GPU_MIN_PAIRS", 1), mock.patch.object(kk_jax, "has_gpu", return_value=True), \
                mock.patch.object(kk_jax, "KK_PP_jax", return_value="gpu") as m:
            self.assertEqual(kk.KK_PP(*self.args, backend="auto"), "gpu")
            self.assertEqual(m.call_args.kwargs.get("device"), "gpu")

    @unittest.skipUnless(HAVE_JAX, "jax not installed")
    def test_auto_falls_back_to_numpy_without_a_gpu(self):
        from unittest import mock
        with mock.patch.object(kk, "AUTO_GPU_MIN_PAIRS", 1), mock.patch.object(kk_jax, "has_gpu", return_value=False), \
                mock.patch.object(kk_fast, "KK_PP_numpy", return_value="numpy") as m:
            self.assertEqual(kk.KK_PP(*self.args, backend="auto"), "numpy")
            m.assert_called_once()


class AsfCache(unittest.TestCase):
    def test_eviction_keeps_results_correct_and_bounded(self):
        from unittest import mock
        forms = ["C8H8", "H2O", "SiO2", "Au", "C2H6O"]
        with mock.patch.object(data, "_ASF_CACHE_MAX", 2):
            data._ASF_CACHE.clear()
            for f in forms * 2:
                st = data.ParseChemicalFormula(f)
                a, b = data.calculate_asf_legacy(st), data.calculate_asf(st)
                np.testing.assert_array_equal(a[1], b[1]); np.testing.assert_array_equal(a[0], b[0])
                self.assertLessEqual(len(data._ASF_CACHE), 2)

    def test_distinct_stoichiometries_do_not_collide(self):
        a = data.calculate_asf(data.ParseChemicalFormula("C8H8"))[1]
        b = data.calculate_asf(data.ParseChemicalFormula("C16H16"))[1]
        np.testing.assert_allclose(b, 2.0 * a, rtol=1e-12)          # linear in the counts, not the same cache entry
        self.assertFalse(np.array_equal(a, b))


if __name__ == "__main__":
    unittest.main()
