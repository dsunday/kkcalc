# kkcalc fast fork: benchmark and validation results

Branch `fast` of benajamin/kkcalc `main` (f331ca3, v0.8.4). Measured 2026-11-04 on glados (Quadro RTX 8000, idle).
**Method:** every backend runs in its **own process** with its own resources (upstream and NumPy: 1 core; JAX-CPU: 8 cores; JAX-GPU: 1 GPU + 2 host cores), on idle cores, best of 3-7 repeats after a warm-up. (A first version ran all backends in one process; the JAX-CPU thread pool then slowed later NumPy timings by ~2x on the same cores and inflated every GPU-vs-NumPy ratio. That data was discarded.)
Reproduce: `BENCH_CORES=<8 idle cores> BENCH_GPU=0 PYTHONPATH=. python benchmarks/run_benchmarks.py --exp isolated`, then `python benchmarks/make_plots.py`; correctness figures: `benchmarks/cmp_refltools.py` + `benchmarks/make_compare_plots.py`.

## Figures (`benchmarks/figures/`)
| file | shows |
|---|---|
| fig1_scaling.png | raw KK_PP time and speed-ups vs N |
| fig2_heatmap.png | GPU / JAX-CPU speed-up over NumPy by (N_eval, N_seg) |
| fig3_full_calls.png | full kk_calculate_real: real cases and finer-sampled spectra |
| fig4_breakdown.png | time inside KK_PP vs overhead; per-call cost vs batch size |
| fig5_threads_cold.png | CPU core scaling; JAX cold start |
| fig6_kernel_compare.png | upstream vs NumPy vs GPU output and residuals (2 real cases) |
| fig7_refltools_sld.png | Refltools KK-consistency SLD, stock vs fork |
| fig8_search_loop.png | 24-formula x 41-density search, stock vs fork |

## Raw KK_PP, N_eval = N_seg = N
| N | upstream | NumPy | JAX-CPU (8 cores) | JAX-GPU | GPU / NumPy |
|---:|---:|---:|---:|---:|---:|
| 100 | 0.8 ms | 0.8 ms | 0.9 ms | 1.8 ms | 0.4x |
| 150 | 1.5 ms | 1.1 ms | 3.1 ms | 1.1 ms | 1.1x |
| 250 | 5.4 ms | 2.0 ms | 3.3 ms | 1.1 ms | 1.8x |
| 400 | 14.1 ms | 3.6 ms | 5.1 ms | 1.4 ms | 2.6x |
| 600 | 41.1 ms | 11.6 ms | 9.0 ms | 1.7 ms | 6.7x |
| 1000 | 143.7 ms | 24.5 ms | 12.4 ms | 2.7 ms | 9.2x |
| 1500 | 371.3 ms | 53.6 ms | 31.7 ms | 3.4 ms | 15.7x |
| 2500 | 1.53 s | 136.2 ms | 116.7 ms | 8.9 ms | 15.4x |
| 4000 | 3.89 s | 306.6 ms | 199.2 ms | 14.9 ms | 20.5x |
| 6000 | - | 669.4 ms | 613.6 ms | 44.6 ms | 15.0x |
| 8000 | - | 1.18 s | 848.8 ms | 48.6 ms | 24.2x |
| 12000 | - | 2.61 s | 1.82 s | 101.2 ms | 25.8x |
| 16000 | - | 4.63 s | 3.34 s | 181.6 ms | 25.5x |

## Full kk_calculate_real, real Refltools inputs
| case | upstream | NumPy | JAX-CPU | JAX-GPU | NumPy / GPU speed-up vs upstream |
|---|---:|---:|---:|---:|---:|
| PS_C8H8 | 92.6 ms | 14.5 ms | 48.5 ms | 16.2 ms | 6.4x / 5.7x |
| PS_CH | 66.0 ms | 11.1 ms | 35.9 ms | 11.0 ms | 5.9x / 6.0x |
| Brewer_C8H8O2 | 106.0 ms | 20.3 ms | 57.6 ms | 19.3 ms | 5.2x / 5.5x |
| Brewer_C10H10N2O | 112.8 ms | 25.5 ms | 49.4 ms | 16.9 ms | 4.4x / 6.7x |
| Brewer_SiO2 | 504.2 ms | 71.1 ms | 108.6 ms | 24.3 ms | 7.1x / 20.7x |
| Brewer_C20H30O5N3S | 143.9 ms | 20.9 ms | 67.8 ms | 20.4 ms | 6.9x / 7.1x |

## Where the time goes (full call)
| case | backend | total | inside KK_PP | KK_PP calls |
|---|---|---:|---:|---:|
| PS C8H8 | legacy | 88.2 ms | 86.3 ms | 10 |
| Brewer SiO2 | legacy | 510.2 ms | 507.9 ms | 12 |
| PS C8H8, 1500-pt table | legacy | 1.53 s | 1.53 s | 7 |
| PS C8H8 | numpy | 15.1 ms | 13.2 ms | 10 |
| Brewer SiO2 | numpy | 72.7 ms | 70.1 ms | 12 |
| PS C8H8, 1500-pt table | numpy | 188.4 ms | 185.3 ms | 7 |
| PS C8H8 | jax-cpu | 46.0 ms | 42.9 ms | 10 |
| Brewer SiO2 | jax-cpu | 104.7 ms | 99.5 ms | 12 |
| PS C8H8, 1500-pt table | jax-cpu | 147.2 ms | 142.2 ms | 7 |
| PS C8H8 | jax-gpu | 16.1 ms | 13.8 ms | 10 |
| Brewer SiO2 | jax-gpu | 23.5 ms | 20.8 ms | 12 |
| PS C8H8, 1500-pt table | jax-gpu | 21.8 ms | 18.6 ms | 7 |

## Findings
- **NumPy fast path (single core):** 4-7x faster than upstream on real calls; every full call is ~90 % inside the KK kernel for upstream and ~85 % for NumPy.
- **GPU:** per-call floor of ~1-2 ms (launch + transfer). It loses to NumPy for N_eval below ~64-128 at any N_seg, ties around N_eval ~256, and wins big for N_eval >= 1024 (10-25x). `improve_accuracy` calls the kernel ~10 times with N_eval of 2-170 (one first call of N_eval = N), so on real Refltools inputs (N ~ 500) the GPU only ties NumPy. It pays off for N >~ 1000 (SiO2: 21x vs upstream) and finely sampled spectra (1500+ points: 8-14x over NumPy).
- **JAX-CPU (8 cores):** at best 1.1-2x over single-core NumPy and slower than NumPy for full calls up to ~1500 points; JAX-CPU scales 1.7x (N=1000) and 2.6x (N=2500) from 1 to 8 cores. The NumPy path is single-threaded and does not scale with cores.
- **Cold start:** JAX import 0.4 s; first call 0.4-1.7 s of compilation, plus ~0.3-0.9 s per new shape bucket.
- **Search loop (24 formulas x 41 densities, Refltools code):** stock 2.94 s / 3.01 s; fork NumPy 0.60 s / 0.68 s (4.9x / 4.4x); JAX-GPU 0.71 s / 0.66 s (first scan 1.95 s / 0.70 s incl. JIT). RMSE curves agree to <= 1.6e-12 and no formulas are ordered differently.
- Candidate formulas that are multiples of one another (C6H6, C8H8, C10H10 = CH) give identical RMSE: redundant work in a search.

## Accuracy
Fast vs upstream, worst absolute difference in f1 by energy band: < 30 eV 3.4e-7; 30-100 eV 1.3e-8; 100-2000 eV 4.3e-10; 2-10 keV 4.1e-9; >= 10 keV 7.5e-8. Upstream itself is ~1e-7 from a 50-digit evaluation. In the measured-data windows of the two figure cases: 3e-10 (PS C8H8) and 2e-11 (SiO2); through Refltools' kk_sld <= 5.4e-11 on signals of +-10-15 (1e-6 A^-2). Known weak spot: below ~15 eV the fast form is less accurate than upstream's.

## Validation
`python -m unittest tests.test_kk_fast -v`: 16 tests (golden oracle from unmodified upstream, poles, chunking/padding invariance, legacy fallback, calculate_asf bit-equality, end-to-end numpy / jax-cpu / jax-gpu). Refltools `tests/test_harness.py` with the fork on PYTHONPATH: 43/43 passed.
