# OpenCL GPU iterative solver (`src/gpu_solver.c`)

`SOLVER=ITERATIVE SCALING` on `*STATIC` (the `isolver == 2` path in `preiter.c`) is now
solved by a portable OpenCL CG kernel on the GPU, with the previous OpenMP CSR CG as
the CPU fallback.  The design follows the AeroRiver GPU CFD solver (`gpucfd`, engine v9):

| gpucfd engine v9 criterion | CalculiX GPU solver |
|---|---|
| Plain OpenCL 1.2, runtime loaded, one code path for AMD and NVIDIA | `OpenCL.dll` / `libOpenCL.so.1` resolved at runtime with `LoadLibrary`/`dlopen`; kernels embedded as a source string and JIT-compiled on the device; no build-time OpenCL dependency |
| Symmetric diagonal scaling of the operator | `A_scaled = D A D`, `D = diag(1/sqrt(abs(a_ii)))` (identical to the legacy scaling) |
| SELL-32 sliced-ELL storage, column-major in the slice, slot 0 = diagonal | SELL-32 (`src/gpu_solver.c: build_sell32`); column index/self map `nbi` shared between precisions |
| Fused memory passes, all scalars on the device, host sync only every N iterations | `k_pap` (SpMV + p.y in one pass), `k_xr` (x/r update + r.r + max|r|), scalar state in an 8-double device array, read back every `CCX_GPU_BATCH` (16) iterations |
| Measured, not assumed, precision policy | Default **float64** matrix values and vectors.  `CCX_GPU_FP32=1` gives float32 matrix values with float64 unknowns/residual (the gpucfd mixed-precision policy); its measured error on FEM stiffness matrices is reported below and is why float64 is the default |
| Fallback rather than a silent wrong answer | No OpenCL device / fp64 missing / kernel build failure / allocation failure / non-convergence or breakdown -> OpenMP CSR CG fallback |

The previous CUDA PTX path (`nvcuda.dll`, `sm_75`) was removed: it could only run on a
Windows host with an NVIDIA card, and no Windows fleet host has one (all Radeons; the two
Linux CFD nodes are where the NVIDIA cards are).  OpenCL now covers NVIDIA and AMD on
both Windows and Linux.

## Usage and environment

Nothing changes in the deck: `*STATIC, SOLVER=ITERATIVE SCALING` (also valid in a
`*STEP` of a static analysis).  When the deck reaches `preiter` with `isolver == 2`,
`ccx_fast_cg_solve` runs the OpenCL solver if a usable GPU is present.

| variable | default | effect |
|---|---|---|
| `CCX_NO_GPU=1` | off | force the OpenMP CSR CG fallback |
| `CCX_GPU_TOL=x` | `1e-8` | stop when `||r||_2 / ||b||_2 <= x` (scaled system, float64) |
| `CCX_GPU_MAXIT=n` | `100000` | iteration cap before the CPU fallback is used |
| `CCX_GPU_BATCH=n` | `16` | iterations between host convergence checks |
| `CCX_GPU_FP32=1` | off | float32 matrix values, float64 accumulation/vectors |
| `CCX_GPU_DEVICE=s` | largest compute-unit count | pick the OpenCL GPU whose name contains `s` |
| `CCX_GPU_VERBOSE=1` | off | print the residual of every batch |

The solver prints one line per solve with device name, SELL padding, iterations,
residual, upload and solve time and the effective SpMV bandwidth.

## Measured (2026-12-17)

### M8 pure-bending bar ladder (C3D20R, `m8lib.py`, `SOLVER=ITERATIVE SCALING`, float64)

cfd-1, NVIDIA RTX 3060 12 GB (OpenCL 3.0 CUDA, driver 580.196), `OMP_NUM_THREADS=4`.
The host was busy with STAR-CCM+ (~12 of 16 cores) while the GPU was idle; the
GPU timings are clean, the host-side assembly is slower than on an idle box.

| rung | eqns | nonzeros | SELL slots (pad) | iters | upload ms | solve ms | eff. GB/s | total wall s | rel. field error vs closed form |
|---|---|---|---|---|---|---|---|---|---|
| k=4 | 10,927 | 1,481,495 | 1,736,960 (14.7 %) | 576 | 5.0 | 54.1 | 229 | 0.25 | 1.75e-7 (print floor) |
| k=6 | 33,023 | 4,848,671 | 5,404,160 (10.3 %) | 832 | 23.4 | 193.7 | 288 | 0.55 | 1.72e-7 |
| k=10 | 139,279 | 21,889,583 | 23,415,904 (6.5 %) | 1376 | 67.5 | 1306.3 | 305 | 2.60 | 1.50e-7 |
| k=12 | 234,959 | 37,585,079 | 39,777,568 (5.5 %) | 1664 | 149.0 | 2669.3 | 307 | 4.81 | 1.75e-7 |
| k=20 | 1,035,759 | 171,787,863 | 177,837,248 (3.4 %) | 2784 | 586.2 | 19906.0 | 308 | 28.87 | 1.75e-7 |

The GPU SpMV runs at 305-308 GB/s against the 334 GB/s float64 triad bandwidth measured
by gpucfd's `tests/device_check.py` on the same card (92 % of achievable bandwidth), i.e.
the kernel is memory-bound as intended.  CSR + SELL build on the host is 1.5 s at k=20
(plus one-time OpenCL JIT, ~0.16 s per process).

Same k=20 deck on the other fleet GPUs (Windows 11, native AMD OpenCL):

| GPU | OpenCL device | iters | solve ms | eff. GB/s | upload ms | total wall s | rel. field error |
|---|---|---|---|---|---|---|---|
| Radeon RX 7700 XT 12 GB (ar-w04) | `gfx1101` | 2768 | 15434.7 | 395 | 164.1 | 25.71 | 1.75e-7 |
| Radeon RX 6600 8 GB (ar-w02) | `gfx1032` | 2768 | 28706.9 | 212 | 377.0 | 38.16 | 1.75e-7 |
| GeForce RTX 3060 12 GB (cfd-1) | CUDA | 2784 | 19906.0 | 308 | 586.2 | 28.87 | 1.75e-7 |

Small rungs on the Radeons agree with the NVIDIA card to the printed digit:

| rung | RX 7700 XT iters / solve ms | RX 6600 iters / solve ms | RTX 3060 iters / solve ms |
|---|---|---|---|
| k=4 | 576 / 78.8 | 576 / 63.0 | 576 / 54.1 |
| k6 | 832 / 200.6 | 832 / 323.1 | 832 / 193.7 |
| k=20 | 2768 / 15434.7 | 2768 / 28706.9 | 2784 / 19906.0 |

Cross-vendor `.dat` comparison: identical checked error (`1.7486884873144747e-7` at k=4
and k=20); the raw `.dat` differs only in the last printed mantissa digit
(max abs 1e-11, 2.7e-15 relative to the largest value at k=4, 2.9e-17 at k=20) because
the NVIDIA and AMD OpenCL compilers contract FMA differently.  Iteration counts differ
by at most 16 of 2784 between vendors for the same reason.

Laptop NVIDIA RTX 3050 6 GB (AR-LM2, Windows, shared desktop): k=4, 576 iters,
151.3 ms, 82 GB/s effective, closed-form error 1.75e-7.

### Comparison with the M8 solver ladder at ~1.04 M equations (`ccx_lab/notes/FINDINGS.md`)

| solver | solve s | peak memory |
|---|---|---|
| SPOOLES nt=1 | 914.7 | 20.3 GB |
| SPOOLES nt=12 | 259.8 (1 of 3 runs 30.5 % wrong, D114) | 37.6 GB |
| PARDISO nt=12 | 69.8 | 20.7 GB |
| PaStiX mixed nt=12 | 67.8 | 32.0 GB |
| ITERATIVE SCALING nt=1 | 568.5 | 1.86 GB |
| **this solver, RX 7700 XT (OpenCL)** | **15.4** | ~2.2 GB VRAM |
| **this solver, RTX 3060 (OpenCL)** | **19.9** | ~2.2 GB VRAM |
| **this solver, RX 6600 (OpenCL)** | **28.7** | ~2.2 GB VRAM |

Total CalculiX wall time at k=20 is 25.7-38.2 s (solve + host assembly + CSR/SELL
build + upload); the single-threaded ITERATIVE SCALING baseline is 568.5 s for the
solve alone.  The GPU solver ends at a tighter stopping rule (`||r||_2/||b||_2 <= 1e-8`)
than the legacy `max|r| <= 0.005 mean|b|` criterion, hence ~10 % more iterations than
the legacy counter.

### Precision policy -- measured

`CCX_GPU_FP32=1` stores matrix values in float32 and keeps unknowns, residuals and all
accumulation in float64.  It does **not** reach the print floor on these stiffness
matrices:

| case | iters | solve ms | closed-form error |
|---|---|---|---|
| k=4 float64 | 576 | 54.1 | 1.75e-7 (print floor) |
| k=4 float32 matrix | 576 | 51.2 | 3.58e-3 (0.36 %) |
| k=10 float64 | 1376 | 1306.3 | 1.50e-7 |
| k=10 float32 matrix | 1584 | 1079.6 | 2.64e-2 (2.6 %) |

3D quadratic-element stiffness matrices reach cond ~1e7 (measured on the k=4 dump), so
float32 matrix rounding costs O(cond * eps32) in the solution.  The default is therefore
float64 (and the k=20 memory fits 8 GB cards: 177.8 M slots * 12 B = 2.1 GB).  This is
the reason the gpucfd policy "float32 matrix + float64 vectors" is offered as an option
here but not made the default.

### Why diagonal-scaled CG and not the CFD solver's aggregation AMG

Tried before committing to the plain kernel, on the k=4 elasticity dump (10,927 eqns):

| preconditioner | outer iterations to 1e-8 | note |
|---|---|---|
| diagonal-scaled CG (this solver) | 564 (Python), 576 (GPU) | 1 SpMV per iteration |
| node-block aggregation AMG, UA K-cycle (the gpucfd v9 cycle) | not converged: relres 2e-3 after 300 | dense spectrum of elasticity (25 % of modes below lambda=0.8 of 5.7) |
| smoothed aggregation + rigid-body modes, Jacobi V-cycle | 269 (own Python), 144 with pyamg symmetric GS | V-cycle costs 3-5 SpMV-equivalent + denser setup |
| SSOR-PCG / ILU(0)-PCG | 935 / >3000 | SSOR slower than plain CG; ILU(0) unstable on the positive off-diagonals |
| Chebyshev polynomial preconditioner (deg 3-8) | 71-155 | same total SpMV count as plain CG (CG is Krylov-optimal) |

So on this matrix class the V-cycle costs more per reduction than the iterations it
saves; the CG kernel at 92 % of memory bandwidth is the faster wall-clock solver.
The AMG investigation is reproducible from the dumped matrix (`CCX_DUMP_MATRIX` was a
development hook, not part of the committed solver).

### Functional checks

- Build: gcc/gfortran on cfd-1 (Ubuntu 24.04, gcc 10.5 / gfortran 13.3), WSL (gcc 13.3,
  CPU fallback path) and MinGW-w64 16.2 (Windows, OpenCL + OpenBLAS for link).
- `ccx_lab` bench subset with `SOLVER=ITERATIVE SCALING` added, GPU vs `CCX_NO_GPU=1`
  on the same binary: C3D8/C3D10/C3D20R/C3D4 patches, CAX8, CPS8, S8R shells, ortho and
  21-constant anisotropic, unsymmetric composite, gravity, gmsh NAFEMS LE1/LE10 -- all
  complete with matching `.dat` fields.  On `m01_ortho_uniaxial` the GPU result is
  exact to all printed digits (`u_y = -2.142857e-7`); the legacy CPU stopping rule
  returned `-2.093440e-7` (2.3 % off) after 16 iterations, the GPU tight tolerance
  needed 32.
- Forced non-convergence (`CCX_GPU_MAXIT=5` on k=6): warning + CPU fallback, answer at
  the print floor.
- Determinism: two GPU runs of k=6 with `OMP_NUM_THREADS=1` are byte-identical
  (`sha256 a90970ac...`); at `OMP_NUM_THREADS=4` the existing threaded assembly/results
  in CalculiX introduce round-off-level differences (2,633 `.dat` lines, worst 1e-14),
  observed identically on the CPU fallback, so it is not the GPU solver.
- Batch size (4 vs 64) and tolerance (1e-6: 800 iters vs 832, same closed-form error to
  the printed digit) behave as expected.

## Files

- `src/gpu_solver.c` -- the whole solver (OpenCL loader, kernels, SELL-32 builder,
  device solve, OpenMP fallback).  No other source file changed; `Makefile.inc`
  already lists `gpu_solver.c`.

## Known limits

- Only `SOLVER=ITERATIVE SCALING` (`isolver == 2`, symmetric matrices) is accelerated;
  `ITERATIVE CHOLESKY`, PARDISO, SPOOLES and ARPACK paths are untouched.
- 32-bit equation / value indices (`ITG == int`); systems above 2^31-1 equations or
  nonzeros fall back with an error message.
- The float32 matrix mode is for memory/speed experiments only.
- SELL padding is 3-15 % depending on mesh size (rows are in CalculiX's natural order,
  not sorted by length).
- Windows decks containing sub-1e-12 noisy node coordinates written with a blank after
  the comma (`184, 0.0, 6.9e-18, ...`) are rejected by the MinGW gfortran-16 build
  during *input parsing* (a compiler/parser quirk, unrelated to the solver; the same
  deck parses on Linux).
