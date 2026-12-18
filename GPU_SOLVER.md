# OpenCL GPU iterative solver (`src/gpu_solver.c`)

`SOLVER=ITERATIVE SCALING` on `*STATIC` (the `isolver == 2` path in `preiter.c`) is
solved by a portable OpenCL CG kernel on the GPU, with the previous OpenMP CSR CG as
the CPU fallback.  The design follows the AeroRiver GPU CFD solver (`gpucfd`, engine v9):

| gpucfd engine v9 criterion | CalculiX GPU solver |
|---|---|
| Plain OpenCL 1.2, runtime loaded, one code path for AMD and NVIDIA | `OpenCL.dll` / `libOpenCL.so.1` resolved at runtime with `LoadLibrary`/`dlopen`; kernels embedded as a source string and JIT-compiled on the device; no build-time OpenCL dependency |
| Symmetric diagonal scaling of the operator | `A_scaled = D A D`, `D = diag(1/sqrt(abs(a_ii)))` (identical to the legacy scaling) |
| Block / sliced ELL storage with coalesced warp reads | Default: **3x3 node-block SELL-32 (BSR)** -- one slot per FE node pair, dense 3x3 block stored in nine planes so every warp load is a contiguous 32-lane read; built directly from CalculiX's column storage (no eq-CSR in host memory); fallback: scalar SELL-32 (`CCX_GPU_BLOCK=0`, or non-mechanical equation sets) |
| Fused memory passes, all scalars on the device, host sync only every N iterations | `k_bpap64` (block SpMV + p.y in one pass), `k_xr` (x/r update + r.r), scalar state in a 5-double device array, read back every `CCX_GPU_BATCH` (16) iterations; non-blocking uploads; all kernel arguments set once per solve (not inside the CG loop) |
| Measured, not assumed, precision policy | Default **float64** matrix values and vectors.  `CCX_GPU_FP32=1` (scalar layout only) gives float32 matrix values with float64 unknowns/residual; its measured error on FEM stiffness matrices is reported below and is why float64 is the default |
| Cheap global preconditioner | Default on the block path since round 5: **UA-AMG V-cycle** (rigid-mode near-nullspace, see below), falling back to the additive SPD low-rank coarse preconditioner from the 6 physical rigid-body modes in scaled coordinates, `z = r + Q K^{-1} Q^T r` (`Q` stored float32, orthonormalised; `K = Q^T A_s Q` computed on the GPU by 6 block SpMVs and Cholesky-inverted; any failure or `CCX_GPU_COARSE=0` leaves plain PCG untouched) |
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
| `CCX_GPU_BLOCK=0` | on | disable the 3x3 node-block path, use the scalar SELL-32 path |
| `CCX_GPU_COARSE=0` | on (block path) | disable the rigid-body-mode coarse preconditioner (plain block PCG, for A/B) |
| `CCX_GPU_PREC=1` | off | experimental pure-FP32 block PCG + coarse preconditioner (all matrix values, vectors, state and reductions float32) |
| `CCX_GPU_PREC=2` | off | experimental mixed solver: float32 matrix + float64 vectors/state inner PCG, with float64 iterative-refinement corrections against the float64 matrix (`CCX_GPU_ETA`, default `1e-2`, sets the inner relative residual target) |
| `CCX_GPU_AMG=0` | **on** (since round 5) | `0` turns off the **UA-AMG V-cycle preconditioner** of the FP64 block path (6 rigid near-null modes, greedy node aggregation, Chebyshev degree-1/Jacobi smoother, dense coarse inverse) and uses the rigid-mode block PCG directly; see the UA-AMG section below.  On any hierarchy-build, upload or PCG failure, breakdown or stagnation (`||r||` not halved in 2000 iterations) AMG hands over to the rigid-mode block PCG, so the fallback chain is unchanged |
| `CCX_GPU_AMG_BATCH=n` | `1` | AMG outer PCG iterations queued between host convergence checks (`n=1` checks every iteration; larger batches reduce host syncs but may execute extra iterations/V-cycles after convergence -- did not pay off in laptop tests) |
| `CCX_GPU_AMG_AP=0` | on (AMG path) | disable the fused level-0 post-smoother that uses the GPU-built `A*P` operator (see round 5); the V-cycle then makes its second fine-matrix pass as before.  Same iterations and answer either way; for A/B only |
| `CCX_GPU_AMG_PROF=1` | off | diagnostic only: print the per-level host build breakdown (aggregation, QR, level-0 assembly, `A*P` index, coarse `dinv`/rho/SELL, dense Cholesky) and the driver's build-with-overlapped-upload / remaining-buffer-write / GPU-power-iteration split to stderr; does not change the solve |
| `CCX_GPU_TOL=x` | `1e-8` | stop when `||r||_2 / ||b||_2 <= x` (scaled system, float64).  Parsed independently of the C locale since round 5 (before, a Windows build on a decimal-comma machine read `2.5e-7` as `2`; see round 5) |
| `CCX_GPU_MAXIT=n` | `100000` | iteration cap before the CPU fallback is used |
| `CCX_GPU_BATCH=n` | `16` | iterations between host convergence checks |
| `CCX_GPU_FP32=1` | off | float32 matrix values, float64 accumulation/vectors (scalar path) |
| `CCX_GPU_DEVICE=s` | largest compute-unit count | pick the OpenCL GPU whose name contains `s` |
| `CCX_GPU_VERBOSE=1` | off | print the residual of every batch |

The block path needs the mechanical equation numbering (`nactdof`, `nk`, `mt` passed to
`preiter` from `linstatic.c`, `nonlingeo.c`, together with the node coordinate array `co`
used to build the rigid-body modes).  Every equation must map onto one of the
three mechanical dofs (x, y, z) of a node and no higher dof may be active; otherwise --
e.g. coupled thermal or electromagnetic systems, or any caller without node information
-- the solver falls back to the scalar SELL-32 path, and if that is not usable to the
OpenMP CSR CG.  Missing (constrained / MPC) dofs become identity rows in the expanded
3*nk system.

The solver prints one line per solve with device name, layout, padding, iterations,
residual, upload and solve time and the effective SpMV bandwidth.

## Measured (2026-12-17)

### M8 pure-bending bar ladder (C3D20R, `m8lib.py`, `SOLVER=ITERATIVE SCALING`)

cfd-1, NVIDIA RTX 3060 12 GB (OpenCL 3.0 CUDA, driver 580.196), `OMP_NUM_THREADS=4`.
The host was busy with STAR-CCM+ (~12 of 16 cores) while the GPU was idle; the GPU
timings are clean, the host-side assembly is slower than on an idle box.

**3x3 node-block SELL-32 path (default):**

| rung | eqns (nk nodes) | blocks (slots, pad) | iters | upload ms | solve ms | eff. GB/s | total wall s | rel. field error vs closed form |
|---|---|---|---|---|---|---|---|---|
| k=4 | 10,927 (3,665) | 165,837 (197,472, 16.0 %) | 576 | 0.9 | 60.8 | 149 | 0.23 | 1.75e-7 (print floor) |
| k=6 | 33,023 (11,053) | 541,449 (609,472, 11.2 %) | 832 | 0.6 | 163.3 | 247 | 0.42 | 1.72e-7 |
| k=10 | 139,279 (46,541) | 2,439,561 (2,615,840, 6.7 %) | 1376 | 30-45 | 1003-1024 | 279-285 | 2.20-2.34 | 1.50e-7 |
| k=12 | 234,959 (78,481) | 4,186,701 (4,437,632, 5.7 %) | 1664 | 93 | 2071 | 283 | 4.21 | 1.75e-7 |
| k=20 | 1,035,759 (345,681) | 19,116,621 (19,799,168, 3.4 %) | 2768 | 142-586 | 15170-15500 | 280-287 | 23.1-24.6 | 1.75e-7 |

Host setup (block layout build + one-time OpenCL JIT) was 1.44 s at k=20 with
`OMP_NUM_THREADS=4` on the busy host before the round-3 builder audit; the final
measured setup is **0.78 s** at k=20 (`ocl_init` 0.17 s, `node_map` 4 ms, block build
0.60 s) with upload 0.15 s, solve 15.30 s and total wall **22.48 s** (closed-form error
unchanged).  The direct builder removed the 1.5 s eq-CSR build and ~2 GB of host arrays;
the round-3 parallel rewrite cut the remaining block build further (see below).
Fleet timings are shared: the cfd-1 host was busy with STAR-CCM+ and ar-w04's GPU was
later used by a co-tenant process, so absolute wall times move by 5-10 % between runs.
The layout builder itself was A/B measured on the idle-CPU AR-LM2 laptop (same 4
threads, same deck, no GPU contention): k=20 block build 853 ms before this round ->
696-718 ms after; k=10 70 ms.

**Scalar SELL-32 path (`CCX_GPU_BLOCK=0`, the previous version) for comparison, same card:**

| rung | iters | solve ms | eff. GB/s | total wall s |
|---|---|---|---|---|
| k=4 | 576 | 54.1 | 229 | 0.25 |
| k=6 | 832 | 193.7 | 288 | 0.55 |
| k=10 | 1376 | 1306.3 | 305 | 2.60 |
| k=12 | 1664 | 2669.3 | 307 | 4.81 |
| k=20 | 2784 | 19906.0 | 308 | 28.87 |

The block layout cuts the bytes per iteration from 12 B per scalar nonzero to 76 B per
3x3 block (8.44 B per entry, -30 %), including 3x fewer indirect column loads (one
neighbour id per nine values).  Solve time drops 10 % at k=6, 23 % at k=10, 22 % at k=12
and 24 % at k=20; the solve is memory-bandwidth bound at 283-287 GB/s against the
334 GB/s float64 triad measured by gpucfd's `tests/device_check.py` on the same card
(86 % of achievable bandwidth).  At k=4 the block grid is only 3,665 nodes = 15
workgroups of 256 on a 28-SM card, so the scalar path stays slightly faster there
(the block path still wins at k=4 on the Radeons: 36-38 ms against 63-80 ms).  Iteration
counts change by at most 16 (2768 against 2784 at k=20) because the summation order is
different; the closed-form error is identical to the printed digit.

Same k=20 deck on the other fleet GPUs (Windows 11, native AMD OpenCL, block path):

| GPU | OpenCL device | iters | solve ms | eff. GB/s | total wall s | rel. field error |
|---|---|---|---|---|---|---|
| Radeon RX 7700 XT 12 GB (ar-w04, GPU idle) | `gfx1101` | 2768 | 11076.8 | 393 | 19.54 | 1.75e-7 |
| Radeon RX 6600 8 GB (ar-w02) | `gfx1032` | 2768 | 20677 | 210 | 29.89 | 1.75e-7 |
| GeForce RTX 3060 12 GB (cfd-1) | CUDA | 2768 | 15170-15500 | 280-287 | 23.1-24.6 | 1.75e-7 |

Note: ar-w04 was later measured while a co-tenant process held 10.7 GB of its 12 GB
VRAM; the 1.6 GB block matrix then spills and the solve takes 112 s.  The solver has no
VRAM gate yet; if the card is shared, the scalar path (`CCX_GPU_BLOCK=0`) or CPU
fallback is the safer choice there.

### Rigid-body-mode coarse preconditioner (2026-12-18)

The block path enables an additive SPD coarse preconditioner by default: the 6 physical
rigid-body modes (3 translations, 3 rotations about the node centroid) mapped into the
scaled coordinates `x = D^{-1} u`, orthonormalised (zero on constrained/MPC dofs), stored
as six float32 vectors `Q`; `K = Q^T A_s Q` is computed from the rounded `Q` with six
block SpMVs on the already-uploaded GPU matrix and inverted with a 6x6 Cholesky (failure
disables the coarse correction).  PCG applies `z = r + Q K^{-1} Q^T r`, which costs two
extra float32 vector reads (~3.2 % of nominal bytes per iteration) but cuts iterations
~20 %, so the total bytes moved per solve drops ~18 %.  `CCX_GPU_COARSE=0` removes it
for A/B comparisons.

| card / deck | iters plain -> coarse | solve plain -> coarse | total wall plain -> coarse | closed-form error |
|---|---|---|---|---|
| RTX 3060 cfd-1, k=20 | 2768 -> 2192 (-20.8 %) | 15309 -> 12704 ms (-17.0 %) | 23.01 -> 20.68 s | 1.7486884873e-7 (print floor, unchanged) |
| RTX 3060 cfd-1, k=10 | 1376 -> 1104 (-19.8 %) | 1003-1024 -> 853 ms | 2.2-2.3 -> 1.86 s | 1.4988758471e-7 (unchanged) |
| RTX 3060 cfd-1, k=4 | 576 -> 464 (-19.4 %) | 56.0 -> 48.6 ms | 0.23 -> 0.18 s | 1.75e-7 (print floor) |
| RX 6600 ar-w02, k=4 | 576 -> 464 | 37.3 -> 27.4 ms | 0.74 -> 0.89 s* | 1.7486884873e-7 |
| RX 7700 XT ar-w04, k=4 | 576 -> 464 | 38.0 -> 29.0 ms | 0.52 -> 0.66 s* | 1.7486884873e-7 |
| RTX 3050 laptop, k=10 | 1376 -> 1104 | 2591.6 -> 2162.3 ms | 3.82 -> 3.59 s | 1.50e-7 |

(* The Radeon wall times include Windows process startup/JIT, which varies by a few
tenths of a second; the k=4 solve itself drops 24-27 %.)

`multi_test.py` all 13 decks still OK with the coarse path, with lower iteration counts
on the larger cases (composite 69,648 -> 55,424, S8R 3,856 -> 3,152, NAFEMS LE10
560 -> 448, C3D10 688 -> 544, CPS8 832 -> 672, gravity 192 -> 96; patches 16 -> 16).
The tiny axisymmetric `m05_lame_cax8` deck goes 32 -> 48 iterations (wall time still
sub-millisecond solve; acceptable for a tiny 2D problem).

Small rungs on the Radeons (block path):

| rung | RX 7700 XT iters / solve ms / GB/s | RX 6600 iters / solve ms / GB/s |
|---|---|---|
| k=4 | 576 / 38.0 / 238 | 576 / 35.6-36.0 / 252-254 |
| k=6 | 832 / 76.1 / 530 | 832 / 220.8 / 183 |
| k=20 | 2768 / 11076.8 / 393 | 2768 / 20708.5 / 210 |

(RX 7700 XT k=6 exceeds DRAM bandwidth because the 46 MB block matrix nearly fits its
48 MB Infinity Cache; RX 6600 k=6 takes 220.8 ms against 323.1 ms with the scalar path;
RX 7700 XT k=20 goes 15.43 s -> 11.08 s, -28 %.)

Cross-vendor `.dat` comparison: identical checked error (`1.7486884873144747e-7` at k=4
and k=20 on all three cards); the raw `.dat` differs only in the last printed mantissa
digit (max abs 1e-11) because NVIDIA and AMD OpenCL compilers contract FMA differently.
RX 7700 XT and RX 6600 k=4 `.dat` files are byte-identical.  Laptop NVIDIA RTX 3050
6 GB (AR-LM2, Windows, shared desktop): k=4 block path 125.4 ms, 72 GB/s, closed-form
error 1.75e-7.

### Comparison with the M8 solver ladder at ~1.04 M equations (`ccx_lab/notes/FINDINGS.md`)

| solver | solve s | peak memory |
|---|---|---|
| SPOOLES nt=1 | 914.7 | 20.3 GB |
| SPOOLES nt=12 | 259.8 (1 of 3 runs 30.5 % wrong, D114) | 37.6 GB |
| PARDISO nt=12 | 69.8 | 20.7 GB |
| PaStiX mixed nt=12 | 67.8 | 32.0 GB |
| ITERATIVE SCALING nt=1 | 568.5 | 1.86 GB |
| **this solver, RX 7700 XT (OpenCL, block)** | **11.1** | ~1.7 GB VRAM |
| **this solver, RTX 3060 (OpenCL, block)** | **15.2** | ~1.7 GB VRAM |
| **this solver, RX 6600 (OpenCL, block)** | **20.7** | ~1.7 GB VRAM |

Total CalculiX wall time at k=20 is 19.5-29.9 s (solve + host assembly + CSR/block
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
float64.  This is the reason the gpucfd policy "float32 matrix + float64 vectors" is
offered as an option here but not made the default.

## Optimization study (round 2, 2026-12-17)

Where the k=20 run went (RTX 3060, scalar path, 28.87 s): GPU solve 19.9 s (69 %),
host perturbations 3.5 s, host assembly 1.5 s, CSR + layout build 1.5 s, upload 0.6 s,
results/IO ~0.8 s.  The solver work is ~90 % SpMV memory traffic, so the levers are:
bytes per iteration, iterations, bandwidth efficiency, and setup.

| lever | result | decision |
|---|---|---|
| **3x3 node-block SELL-32 layout** | -30 % bytes per iteration; solve -23 to -28 % at k=10..20 (cfd-1, ar-w04, ar-w02) | **adopted as default** |
| **Nine value planes** (`v[t*tot+slot]`, warp load = 32 contiguous doubles) | slot-major AoS block layout was 4x sector-amplified and gave no gain (k=4 54.4 ms); planes fixed it (k=10 1041 ms -> 985 ms) | **adopted** |
| **Direct block builder from `ad/au/icol/irow`** (no eq-CSR): up-neighbour discovery in the columns of each node, symmetric merge with a reverse-position map, parallel 3x3 fill | host setup at k=20 2.4 s -> 1.44 s (solve 15.2 s); ~2 GB less host memory (no `col_idx`/`val_f64`); k=6 total 0.58 -> 0.42 s; k=4 total 0.32 -> 0.23 s; identical block/slot counts and closed-form error.  Falls back to the CSR path if CalculiX storage is not lower-triangular (`row >= col` check) | **adopted** |
| `restrict` + `#pragma unroll 4` in `k_bpap64` | k=10 1041 -> 985 ms (unroll 8: 984 ms, no further gain) | **adopted** |
| Non-blocking uploads (`CL_FALSE`, in-order queue) | uploads 0.14-0.6 s at k=20, overlapped with enqueue; total unchanged within noise | kept |
| **Tolerance sweep** (`||r||/||b||` 1e-6 vs 1e-8) | k=10: 1312 vs 1376 iters (-4.6 %); k=20: 2640 vs 2784 (-5.2 %); closed-form error unchanged at print floor (1.749e-7) | default kept at 1e-8 (tighter accuracy; ~5 % available via `CCX_GPU_TOL=1e-6`) |
| **Degree-sorted SELL rows** (counting sort by block-row degree) | padding 6.7 % -> 0.1 % at k=10, but solve 985 -> 1029 ms (+4 %): permuted rows destroy the neighbour-gather cache locality | **rejected** (reverted) |
| Slice-local contiguous value layout (`v[9*so[s] + j*288 + t*32 + lane]`) | k=10 solve 1003 -> 1089 ms; the nine whole-array planes stream better than one interleaved array | **rejected** (reverted) |
| Block slice height BCS=16 vs 32 | k=10 991 vs 1003 ms (-1.2 %), k=20 15238 vs 15170 ms (+0.4 %), padding 6.5 vs 6.7 % | kept 32 (warp / wavefront width; neutral) |
| **Mixed-precision iterative refinement** (float32 block matrix 40 B/block + outer float64 residual SpMV, inner CG in double vectors) | Python prototype on the k=4 dump: eta 3e-2/1e-2/3e-3/1e-3 needed 3764/2097/3248/2197 inner iterations in 3-6 refinements -> cost 0.28-0.50x of plain double CG (i.e. 2-3.6x slower): restarted inner CG loses the Krylov acceleration | **rejected**; full float64 kept |
| Padded block slots | 3.4 % at k=20, 6.7 % at k=10, 11.2 % at k=6 | accepted |
| Assembly AMG (node-block UA K-cycle; smoothed aggregation + rigid modes; SSOR; ILU(0); Chebyshev) | on the k=4 dump: diagonal CG 564 iters; pyamg SA+rigid+GS 144; own SA V-cycle 269; UA K-cycle stalled at relres 2e-3/300; SSOR 935; ILU(0) >3000; Chebyshev 71-155 iters at equal SpMV count | not used: V-cycle costs 3-5 SpMV-equivalents, and the elasticity spectrum (25 % of modes below lambda=0.8 of 5.7) defeats the cheap aggregation variants |

### Precision variants comparison (2026-12-18)

"Only FP32" (`CCX_GPU_PREC=1`): 3x3 block SELL-32 with float32 matrix planes (36 B + 4 B
index = 40 B/slot vs 76 B) and float32 vectors/state/reductions; same rigid-mode coarse
preconditioner with float32 kernels (`Q`, `K^{-1}` and reductions float32; `K` built from
the float32 matrix with six `fk_bpap64` passes). "FP64 only for corrections / where
strictly necessary" (`CCX_GPU_PREC=2`): float32 matrix planes but float64 vectors and
float64 CG/coarse kernels (`k_bpap64m` reads float32 blocks, accumulates in float64),
wrapped in float64 iterative refinement: inner PCG solves `A32 d = r` to
`||r - A32 d||/||r|| <= eta` (default 1e-2), then the outer residual is recomputed with
the float64 matrix (`k_bpap64` on a second retained FP64 matrix, 0.8 GB extra VRAM and
upload) and `x += d` repeats to `||b - A64 x||/||b|| <= 1e-8`. Both are experimental
env-selected paths; the default solver is unchanged.

cfd-1, RTX 3060 12 GB, `OMP_NUM_THREADS=4`, GPU idle (host busy; same session for all
three rows of each rung; `field_err_rel` is the closed-form bar check):

| rung | variant | iterations | solve | total wall | field error vs closed form |
|---|---|---|---|---|---|
| k=20 | **current FP64 + coarse** | 2192 | 12.70 s | 21.27 s | **1.7486884873e-7 (print floor)** |
| k=20 | pure FP32 | 5920 (2.70x) | 17.23 s (+36 %) | 25.58 s | **2.48e-1 (24.8 %)** |
| k=20 | mixed FP32-matrix / FP64 refine | 22,112 inner (10 refs) | 111.36 s (8.8x) | 119.78 s | **9.99e-7 (5.7x print floor)** |
| k=10 | **current FP64 + coarse** | 1104 | 855.8 ms | 2.05 s | **1.4988758471e-7 (print floor)** |
| k=10 | pure FP32 | 2912 (2.64x) | 1129.5 ms (+32 %) | 2.28 s | **2.96e-2 (2.96 %)** |
| k=10 | mixed FP32-matrix / FP64 refine | 4992 inner (5 refs) | 3757.5 ms (4.4x) | 4.87 s | 1.9985e-7 (slightly above floor) |
| k=4 | **current FP64 + coarse** | 464 | 51.3 ms | 0.284 s | **1.7486884873e-7 (print floor)** |
| k=4 | pure FP32 | 1360 (2.93x) | 82.5 ms (+61 %) | 0.345 s | **5.28e-3 (0.53 %)** |
| k=4 | mixed FP32-matrix / FP64 refine | 1408 inner (4 refs) | 222.5 ms (4.3x) | 0.416 s | 1.74868848e-7 (print floor) |

Findings:
- **Pure FP32 halves the bytes per iteration** (40 B/slot vs 76 B; measured per-iteration
  time 2.91 vs 5.80 ms at k=20, 2.0x faster, 301 GB/s counted-byte rate) because FP32
  arithmetic is ~64x faster than FP64 on the RTX 3060 and the matrix traffic halves.
  But float32 CG loses Krylov orthogonality/uses a 24-bit mantissa matrix and needs
  **2.6-2.9x more iterations** to reach the `1e-8` residual recurrence, so it is 32-61 %
  slower than the current solver; much worse, the float32 matrix rounding error explodes
  with condition number with mesh refinement: **0.53 % at k=4, 3.0 % at k=10, 24.8 % at
  k=20** on the pure-bending bar. Relaxing tolerance (e.g. `CCX_GPU_TOL=1e-5` at k=4: 768
  iters instead of 1360) does not remove the matrix-rounding error (still 0.47 %).
- **Mixed FP32-matrix/FP64-vector does not pay off with iterative refinement**: each
  inner solve restarts CG from zero, and at k=20 the inner tolerance `eta=1e-2` costs
  about as many iterations as the full FP64 solve, so 10 refinements need 22,112 inner
  iterations (8.8x slower); per-iteration time only drops 5.80 -> 5.04 ms because with
  float64 vectors the SpMV is FP64-FMA bound (94 GFLOPS, ~47 % of the card's FP64 peak)
  rather than byte-bound. The final solution error `9.99e-7` is still 5.7x above the
  print floor, so a stricter outer criterion would add more refinements and time.
- Conclusion: the current **float64 matrix + float64 vectors + rigid-mode coarse
  preconditioner** remains the only variant that meets the print-floor accuracy at the
  `1e-8` residual tolerance, and it is also faster than both reduced-precision variants
  on these stiffness matrices: accuracy-preserving FP32 is not viable for
  condition-number-growth FEM systems without a fundamentally stronger mixed-precision
  formulation (e.g. a preconditioner built from a low-precision multigrid, not restarted
  CG refinement).

## Byte-per-iteration investigation (round 4, 2026-12-18)

Question: how can the block solver move fewer bytes per iteration (or per solve) without
losing the print-floor accuracy?  Baseline k=20 nominal traffic per iteration is
**1.571 GB**: matrix values 19.8M slots x 72 B = 1.425 GB (90.7 %), neighbour indices
79.2 MB (5.0 %), vector passes 66.4 MB (4.2 %); the 19.8M neighbour gathers request
another ~475 MB of p reads that are mostly served by cache (measured 284 GB/s effective
against a 334 GB/s float64 triad).  Options investigated quantitatively:

| option | measurement | verdict |
|---|---|---|
| **Exploit numerical zeros inside 3x3 blocks** | 23.5 % of block entries are < 1e-12 x block max (assembly cancellation in C3D20R; dropping them changes the k=4 direct solution by only 2.1e-10 and CG 564 -> 563 iters).  But storing the remaining 76.5 % scalars in SELL costs 12 B/nonzero vs 8.44 B/entry in the dense block (index overhead kills it).  Per-slice-position union-mask planes hold on average only 8.13-8.29 of 9 planes (k=6/k=4), i.e. <= 8-10 % value-byte saving, with variable-plane schedules; splitting dense/sparse classes grows SELL padding (`upper+lower` slots = 1.06-1.07 x full at k=4/k=6) | **not implemented**: complexity vs <= ~8-10 % nominal bytes (and no gain when blocks are dense, e.g. tets) |
| **Mantissa truncation / 6- or 7-byte values** | dropping 4/8/12/16/20/24 low mantissa bits of the scaled matrix gives k=4 solution error 1.4e-10 / 1.9e-8 / 6.2e-7 / 1.0e-5 / 1.1e-4 / 9.3e-4.  Accuracy budget needs >= 44 mantissa bits (drop <= 8), i.e. 56 bits = 7 bytes per value; 48-bit storage (36-bit mantissa) is 1e-5 too inaccurate.  7-byte packing saves at most 12 % of value bytes with unaligned/bit-unpack overhead and extra ALU (FP64 is already ~40 % of peak on RTX 3060) | **rejected** |
| **Symmetric half-storage** (store each upper 3x3 block once, scatter its transpose contribution into a lower-SELL buffer `T`, then reduce `T`) | halves the 1.425 GB value traffic to ~0.72 GB but adds `T` write + read (24 B each per undirected edge, ~0.47 GB) plus a split lower-layout/padding and a second SpMV-style kernel; lower/upper split slots are 1.06-1.07 x full layout.  Net estimated matrix-proxy saving only ~10-14 % (and scatter writes of `T` risk coalescing loss up to 2x on random lanes) | **not implemented** (higher risk, smaller gain than the coarse preconditioner) |
| **Index compression (16-bit neighbour id/delta)** | 2 B/slot = 2.6 % of nominal bytes; absolute 16-bit fits only up to nk=65,535 (k<=10), delta form scales with node bandwidth (k=6 max delta 8,553) and needs a spatial reordering to stay in int16 at k=12+ | **rejected** for now (<= 2.5 % bytes; needs row permutation) |
| **Padded-4 vector stride** | earlier round: k=10 2707 vs 2592 ms (+4.4 %) on RTX 3050 | **rejected** (round 3) |
| **Block-Jacobi preconditioner** | earlier round: k=4 562 vs 564, k=6 825 vs 829 iters (~0.5 %) | **rejected** (round 3) |
| **Rigid-body-mode additive coarse preconditioner** | Python prototype on dump matrices: k=4 CG 564 -> 451 iters (-20 %), k=6 829 -> 668 (-19.4 %); 3 translations only 513/753; `K = diag` 472/686; `K = I` 554/816; 9 or 12 modes (adding affine strains) gave no further gain (451/445, 668/657).  On GPU: +2 float32 Q reads = +3.2 % bytes/iter, **-20.8 % iterations => total nominal bytes moved per k=20 solve 4.35 TB -> 3.55 TB (-18.2 %)**, solve time 15.31 -> 12.70 s (-17.0 %), closed-form error unchanged | **adopted as default** (`CCX_GPU_COARSE=0` disables) |

Implementation notes for the coarse preconditioner (`src/gpu_solver.c`):
`build_rigid_modes` builds the 6 modes in scaled coordinates (`x = D^{-1} u`, zero on
constrained/MPC dofs), orthonormalises and float32-rounds them; `solve_cg_opencl_block`
computes `K = Q^T A_s Q` with six `k_bpap64` passes on the uploaded block matrix and
inverts it with `cholesky_inv6`; `k_init_c` / `k_xr_c` / `k_fin_alpha_c` / `k_fin_rr_c`
/ `k_fin_init_c` / `k_pz_c` implement PCG with 7 scalar reductions (r.r + six Q^T r
components) per iteration using a 7-plane shared-memory tree (`__local double sh[7*WG]`,
8 barriers total instead of 7 sequential 8-barrier reductions), with the 6 Q loads and
6x6 `K^{-1} w` product fully unrolled to avoid private-array spills.  The first version
used private `double[7]` arrays and sequential reductions and cost +13.6 % time per
iteration (6.28 ms/iter); the unrolled/parallel-reduction kernels cost +4.8 % time per
iteration for +3.2 % bytes (5.80 ms/iter), giving the full 17 % solve win.

## State-of-the-art survey and next algorithm candidates (2026-12-18)

Hardware/constraint summary: RTX 3060 12 GB (360 GB/s, FP64 ~1/64 of FP32), RX 7700 XT
12 GB (~432 GB/s), RX 6600 8 GB, RTX 3050 laptop; portable OpenCL 1.2 (no vendor
libraries/CUDA/HIP/tensor-core intrinsics), FP64 accuracy at print floor.  Current
solver is memory-bandwidth bound (280 GB/s effective on RTX 3060 vs 334 GB/s triad;
393 GB/s on RX 7700 XT vs ~432 GB/s) and iteration-count bound (464/1104/2192 iters at
k=4/10/20 with the 6-mode rigid coarse preconditioner).

SOTA methods assessed for applicability:

| method / recent evidence | applicability to this solver | expected value |
|---|---|---|
| **Smoothed-aggregation AMG with rigid-body near-null modes + Chebyshev polynomial smoother** ([SA block AMG elasticity 2022](https://arxiv.org/abs/2202.09056); [optimal polynomial smoothers 2024/2025](https://arxiv.org/pdf/2407.09848); [Ginkgo AMG 2024](https://journals.sagepub.com/doi/10.1177/10943420241268323); [AmgX](https://developer.nvidia.com/amgx)) | **Best match.** A CPU pyamg 5.4.1 prototype on the actual k=4/6/10 dumps, using the same 6 physical rigid modes as near-nullspace B, smoothed aggregation and degree-3 Chebyshev pre/post smoothers (matvec-only, no triangular solves), gave **26 / 27 / 41 CG iterations** vs **464 / 668 / 1104** for the current coarse PCG; operator complexity only **1.02 / 1.05 / 1.04** (3 levels at k=10: 139,279 -> 3,264 -> 42 unknowns, coarse solver pinv).  On GPU a V-cycle costs ~7-9 fine SpMVs (6 Chebyshev + residual + sparse P/R + small coarse), so estimated solve ~3-4x faster at k=10/k=20 if setup is fast enough.  The earlier round-2 AMG rejection was for Gauss-Seidel/UA K-cycle/diagonal smoothing; polynomial Chebyshev with rigid-mode SA changes the result. | **high**: investigate/implement GPU-resident SA-AMG preconditioner in OpenCL 1.2 (setup Galerkin P^T A P via block SpGEMM is the hard part; must fit in <1-2 s GPU setup and 8 GB VRAM; coarse hierarchy + P/R memory likely ~0.5-1.5 GB extra) |
| **Multilevel Additive Schwarz / connectivity-enhanced MAS** ([StiffGIPC 2025](https://dl.acm.org/doi/full/10.1145/3735126)) | GPU-friendly domain-decomposition preconditioner using local rigid/spectral modes per subdomain; reported 1.6-2.2x time-to-solution over block-Jacobi PCG on stiff elastic IPC (iterations 171-258 vs 1082-1474).  Natural extension of our global 6-mode coarse space to per-subdomain modes; needs node-graph partition (METIS-like) and local mode solves, but no full AMG SpGEMM hierarchy. | medium-high; lower setup risk than full AMG, possibly 2-3x fewer iterations than global coarse modes |
| **Sparse approximate inverse (SPAI/AINV) / learned GNN-SPAI** ([NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/file/23fcc63005ac1a6e460ec4e209d17607-Paper-Conference.pdf); [ES-SC-SD-AINV 2026](https://www.jstage.jst.go.jp/article/ipsjjip/34/0/34_1084/_article/-char/en)) | GPU-friendly no triangular solves; learned SPAI reports 40-53% solution-time reduction vs Diag/IC/SPAI on heat/PDE datasets.  Applying an approximate inverse adds another sparse matvec per iteration (effectively doubles matrix traffic unless M is much sparser); traditional SPAI quality on 3-D elasticity is uncertain and construction cost/setup not trivial. | medium; worth a CPU prototype only after AMG/MAS |
| **Mixed precision / nested Krylov / adaptive tile precision** ([EvoCG 2026](https://arxiv.org/html/2611.04469); [five-precision GMRES-IR 2024](https://epubs.siam.org/doi/10.1137/23M1549079); [nested FP16 Krylov 2025](https://arxiv.org/pdf/2505.20719); [Ginkgo mixed-precision AMG 2024](https://publikationen.bibliothek.kit.edu/1000168914/152351892)) | SOTA gains come from low precision in **preconditioner/coarse levels** or tile-wise control with FP64 true-residual checks, not from replacing the FP64 operator (our pure-FP32 error reaches 24.8% at k20; restarted refinement is 8.8x slower).  Ginkgo mixed-precision AMG gives ~12% extra; EvoCG reports 1.28x over FP64 CG on average on newer GPUs.  Safe path: FP64 outer CG + FP32/FP16 coarse-level AMG preconditioner once AMG exists. | medium after AMG; 10-20% incremental, large precision/engineering risk |
| **Symmetric half-storage SpMV** ([StiffGIPC 2025 SRBK, ~2x over cuSPARSE BSR](https://dl.acm.org/doi/full/10.1145/3735126)) | Storing only diagonal+upper blocks halves matrix values, but needs transposed-contribution reduction (hash/atomic or lower-SELL T buffer).  Our estimate with a deterministic T buffer was ~10-14% net bytes (and scatter-write risk); FP64 atomics are not portable OpenCL 1.2. | low-medium; <=10-15% solve, not first choice |
| **SpMV format/data-layout research** (SELL-C-sigma/CoD-SELL dictionary compression, CB-SpMV 2025/2026, BSAS 2025) | Claims 1.3-4x over cuSPARSE CSR on general unstructured matrices; our 3x3 nine-plane SELL-32 block layout is already within 9-16% of the card's triad bandwidth, and `nbi` is only 5% of bytes, so layout gains are small here. | low; micro-tuning only |
| **Tensor-core / warp-MMA SpMV, persistent-kernel / CUDA-graph PCG** ([warp-MMA PCG 2025](https://www.sciencedirect.com/science/article/pii/S0965997825000742); [triple-overlap pipelined Krylov 2026](https://www.computer.org/csdl/proceedings-article/sc-w/2026/122100c102/2lkuFY08Ofm)) | FP64 tensor-core MMA needs A100/H100-class hardware; consumer RTX 3060/Radeon RX have no FP64 tensor cores, and OpenCL 1.2 exposes neither MMA/Tensor cores nor CUDA graphs.  Single-GPU kernel launch/sync overhead is already <2% of this solve. | not applicable |
| **Direct sparse solvers / matrix-free element-by-element / communication-avoiding CG** | Direct factorization needs 20-32 GB for 1M DOFs (does not fit single consumer GPU); matrix-free needs element stiffness recomputation and has similar or larger traffic for assembled arbitrary decks; CA-CG reduces global syncs on multi-GPU, not matrix bytes on one GPU. | not applicable here |

Recommended next step (ordered): (1) **OpenCL SA-AMG preconditioner with rigid-mode
near-nullspace and Chebyshev smoother** as a drop-in SPD preconditioner for the current
FP64 block CG (start with two/three-level setup, block 3x3 operators, FP64 coarse
operators, FP32 later for coarse levels; target setup <1-2 s and V-cycle ~7-9 SpMVs);
(2) if GPU AMG setup proves too costly, **connectivity-enhanced MAS / two-level
subdomain rigid-mode coarse space** reusing the existing node graph and block format;
(3) consider mixed-precision coarse levels only after the preconditioner is in place.
Also note total wall at k20 is ~21 s of which the GPU solve is 12.7 s; host assembly /
matrix setup / IO outside the GPU solver is ~6-8 s, so solver-side AMG cannot reduce
total wall below ~1.6-2.0x without also optimizing the CalculiX host path.
Follow-up: the first implementation used the **unsmoothed-aggregation (UA)** variant
(greedy node aggregation + the six rigid modes + degree-1 Chebyshev/Jacobi smoother),
measured in the next section; smoothed aggregation / degree-3 Chebyshev remain candidates
for later if the UA V-cycle needs fewer iterations.

# First implementation of the recommendation: UA-AMG preconditioner (2026-12-18)

Status: **default on since round 5** (`CCX_GPU_AMG=0` returns to the FP64 block
SELL-32 PCG + rigid-mode additive coarse preconditioner, which also remains the
automatic fallback).  Until round 5 it was opt-in; the default-on evidence is in the
round-5 section.  The first measurements on the local laptop GPU (RTX 3050, Windows) are kept
below as historical reference; the cleaned defaults were re-measured on cfd-1 and
across the fleet (round 4 section below).

### What was implemented (`src/gpu_solver.c`)

This is the **unsmoothed-aggregation (UA)** AMG variant of the recommendation, with
the six physical rigid-body modes as near-nullspace vectors and a degree-1 polynomial
(Jacobi/Chebyshev) smoother.  It is a single SPD V-cycle applied as the preconditioner
of the existing FP64 block PCG (no change to the fine operator, scaling, tolerance
`1e-8`, or print-floor accuracy policy):

- **Greedy node aggregation on the host**: each unassigned active node is a root and
  takes every unassigned active neighbour (off-diagonal block graph; isolated leftover
  nodes attach to an adjacent aggregate).  Inactive (constrained/MPC) nodes are excluded
  from the hierarchy; inactive dofs of active nodes have zero prolongator rows.
  `BlockSell` now carries `deg` (off-diagonal neighbour count per node) for this pass.
- **Rigid-mode prolongator with local QR**: for every aggregate the six global rigid
  modes (the same `Qd` built by `build_rigid_modes`, zero on constrained/MPC dofs) are
  stacked as a local block `B_i` and factorised `B_i = Q_i R_i` by column-normalised
  Gram-Schmidt/QR (`Q_i` has 6 orthonormal columns, `R_i` is 6x6).  Rank-deficient local
  columns are completed with arbitrary orthonormal coordinate directions (with relative
  column scaling) so the prolongator stays full rank.  The prolongator is block-diagonal
  with `Q_i` per aggregate (6 values per scalar fine dof); restriction is its transpose.
  The next coarse level's near-nullspace blocks are `R_i`.
- **Galerkin coarse operators**: `A_c = P^T A P` assembled in 6x6 block CSR on the host.
  Level 0 reads the fine 3x3 block-SELL planes directly (`B->v` + `B->deg`), coarse
  levels read the previous level's block CSR.  Coarsening repeats until the coarsest
  level has `<= 400` scalar dofs (k=4: 3 levels, coarsest 258; k=10: 4 levels, 312;
  k=20: 5 levels, 312), where a dense Cholesky inverse is built on the host and solved
  by one GEMV kernel on the GPU.  Coarse operators remain FP64.
- **Smoother**: one damped-Jacobi / Chebyshev degree-1 step pre and post per level,
  `omega = 2 / (rho * (1.1 + 1/30))`, with `rho` of `D^{-1}A` estimated by 10 power
  iterations at level 0 (queued entirely on the GPU, state on device, initial vector is
  a deterministic hash-like random vector; factor 1.02 safety) and on intermediate
  coarse levels by `amg_rho_block` (6x6 block-CSR power iteration with the per-dof
  diagonal inverse: one index per six columns, iterate renormalised every step so the
  growth factor is a guaranteed lower bound on `rho`, at most 20 iterations, early stop
  once `it >= 9` and `|rho - rho_prev| <= 5e-4 rho`, result multiplied by 1.03 safety).
  Level 0's scaled diagonal is the identity.  Coarse levels are converted from their
  6x6 block CSR straight to a scalar SELL-32 layout for coalesced SpMV (round 5; before,
  through a transient scalar CSR), then the block CSR is freed.
- **Fused V-cycle kernels** (each level runs only 4 kernels, not 7): pre-smooth +
  SpMV (`ak_bspmv_jpre` / `ak_sell_jpre`), residual + restriction in one kernel
  (`ak_restrict_res`, which computes `Q^T (b - A x_pre)` without materialising a
  residual vector), prolong-add (`ak_prol_add`), and post-smooth + SpMV
  (`ak_bspmv_jpost` / `ak_sell_jpost`).  State flow per level: pre writes `x_pre` into
  `dT` and `A x_pre` into `dX`; restrict reads `dX`; prolong-add updates `dT`; post
  reads `dT` and writes the final `dX`, so no extra buffer or race is needed.  Since
  round 5, level 0 replaces prolong-add + post-smooth by one kernel (`ak_bpost_ap`) that
  uses `A x_pre = A x0 + (A P) e_c` and never reads the fine matrix (see round 5).
- **Device-state outer PCG**: `alpha`, `beta`, `r.r`, `p.y`, `r.z` and `b.b` live in an
  8-double device state buffer; `ak_bspmv_dot` fuses `y = A p` with `p.y`, `ak_xr` fuses
  `x += alpha p; r -= alpha y` with `r.r`, and final-reduction kernels compute `alpha`,
  `beta` and update `p`.  The host enqueues complete iterations and reads state only at
  the convergence check (default `CCX_GPU_AMG_BATCH=1`; one sync per iteration instead
  of the three blocking dot reads of a straightforward implementation).
- **Fallback**: hierarchy failure, upload failure, breakdown, or non-convergence returns
  from the AMG path and the existing rigid-mode block PCG is run; if that also fails the
  CPU fallback still applies.  `ocl_amg_src` includes the `cl_khr_fp64` pragma for
  OpenCL 1.2 portability.

### Measured on AR-LM2 laptop (RTX 3050 6 GB, Windows, MinGW, `OMP_NUM_THREADS=4`)

Paired same-session runs of the same binary (`CCX_GPU_AMG=0` vs `CCX_GPU_AMG=1`,
`CCX_GPU_AMG_BATCH=1`).  Absolute host times on the shared laptop drift noticeably
(one earlier quieter k=20 pair gave default 42.33 s total / 32.84 s solve versus AMG
15.66 s total / 4.97 s solve), so compare the ratios in one paired run rather than
absolute milliseconds across days.  `host_setup` is the AMG hierarchy build (aggregation,
local QR, Galerkin assembly, coarse SELL conversion, dense inverse); `upload+setup` is
all fine-matrix + AMG uploads; `solve` includes the 20-power-iteration `rho` estimate and
the PCG iterations.

| deck (nk / nvec) | solver | iters | relres | host_setup | upload+setup | solve | total CalculiX | speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| k4 (3,665 / 10,995) | default | 464 | 1.63e-9 | -- | 8.8 ms | 111.8 ms | 0.957 s | -- |
| | UA-AMG | **49** | 8.70e-9 | 59.5 ms | 11.6 ms | **50.3 ms** | 0.953 s | 2.2x solve, ~1.0x total (host-bound at k4) |
| k10 (46,541 / 139,623) | default | 1,104 | 8.85e-9 | -- | 42.6 ms | 2,381.4 ms | 5.914 s | -- |
| | UA-AMG | **57** | 9.43e-9 | 281.0 ms | 57.5 ms | **457.0 ms** | 4.042 s | 5.2x solve, 1.46x total |
| k20 (345,681 / 1,037,043) | default | 2,192 | 6.57e-9 | -- | 423.9 ms | 36,187.4 ms | 60.466 s | -- |
| | UA-AMG | **80** | 9.14e-9 | 879.7 ms | 318.6 ms | **4,943.7 ms** | 18.833 s | 7.3x solve, 3.21x total |

Closed-form accuracy (m8lib.py `check_bar`, prints at 7 significant digits) is
unchanged at the print floor for every rung:
k4 `field_err_rel = 1.7486884873144747e-07`, k10 `= 1.498875847115948e-07`,
k20 `= 1.7486884873144747e-07` (identical to the default solver's `.dat`, `tip_rel =
9.992505643489796e-08`).  Iteration counts (49 / 57 / 80) are in line with the CPU
pyamg prototype of greedy-aggregation UA-AMG + degree-1 Chebyshev (46 / 45 at k4/k6
with pyamg's iteration-counting prototype; the GPU power-iteration estimate and
up-front batched reductions change the last digit).  Level sizes at k20:
345,681 nodes (1,037,043 scalar dofs) -> 12,220 nodes (73,320) -> 1,835 (11,010) ->
234 (1,404) -> 52 (312, dense).

### Remaining work / limits of this AMG version

- **Default on since round 5** after a deck-by-deck A/B (round-5 section).  Not yet
  covered by tests: contact and MPC-heavy models; the hierarchy is rebuilt for every
  solve (no caching across steps/increments yet).
- **Preconditioner room**: no strength-of-connection filtering or energy-minimising
  aggregation yet; coarse operators use scalar SELL-32 (padding 1.9 % at k10 level 1)
  rather than a block-6x6 kernel.  Degree-3 Chebyshev would reduce iterations to ~28-30
  at k4/k6 in the pyamg prototype but costs three SpMVs per pre/post smooth (6 vs 2 per
  cycle), so degree 1 is the better time choice here.  The simple greedy aggregation
  already matched/beat pyamg default UA's 60/62 k4/k6 iteration counts in the prototype
  (46/45), so no strength-of-connection filtering was added yet.
- **Host setup**: addressed in rounds 4 and 5 (block-CSR coarse levels, Cholesky
  inverse rewrite, upload overlapped with the build).  What is left is listed at the end
  of the round-5 section.
- **Small patch decks**: with fewer than 2 active nodes the level-0 local QR has no
  rows and the hierarchy build deliberately fails, falling back to the rigid-mode block
  PCG (e01/e04/e06 patch decks -> 16 iterations, exact same answer).

## Host-setup optimisation and fleet validation (round 4, 2026-12-18)

All accuracy gates are unchanged (FP64 matrix/vectors, `1e-8` tolerance, closed-form
bar field error at the 7-digit print floor).  The source was cleaned of every temporary
debug knob before these runs: `CCX_GPU_AMG_PROF=1` is the only remaining diagnostic
(prints timings only), the experimental `CRHO/RHOIT/POWIT/DUMP/DUMPF/DBG` env vars,
`amg_rho_jacobi` and `amg_gershgorin` were removed, and the driver uses `powit = 10`.

### What changed in the host build

| change | detail |
|---|---|
| **Parallel aggregate QR** | QR of each aggregate's near-null block extracted into `amg_agg_qr()`; loop over aggregates is `#pragma omp parallel for schedule(dynamic, 64)` with one reused `bloc` workspace per thread (formerly serial with a single buffer).  Also verifies the returned 6-column basis is orthonormal to `1e-8`. |
| **Parallel, unrolled Galerkin assembly** | `amg_assemble()` accumulates each aggregate's 6x6 blocks with `#pragma omp for schedule(dynamic, 32)` over aggregates (thread-local `tmp` + `touched`/`seen` scratch); inner 3x6 / 6x6 `Q^T A Q` products unrolled to scalar locals (no `r,c,m` loops); per-aggregate row scratch moved to the heap; the serial CSR expansion tail is now a parallel per-level expansion (`schedule(dynamic, 16)`, disjoint output ranges per aggregate). |
| **`CCX_HOT` (`__attribute__((optimize("O3")))` under GCC, empty otherwise)** | applied to `build_sell32`, `amg_chol_inv`, `amg_assemble`, `amg_rho_block`, `amg_agg_qr` (translation unit is otherwise compiled without `-O3`). |
| **Block-CSR coarse rho** | `amg_rho_block()` replaces the scalar-CSR power iteration on intermediate coarse levels: 6x6 block-CSR matvec (one column index per 6 dofs), block-diagonal 6-dof inverse normalisation, iterate renormalised each step, max 20 iterations, early stop at `it >= 9 && abs(rho - rho_prev) <= 5e-4*rho`, then `rho *= 1.03` safety factor; `itout` reports iterations used. |
| **Level-0 GPU power iteration** | `powit` reduced from 20 to 10 in the driver (state stays on device; factor 1.02). |
| **Tiny-system safety** | `amg_build` returns 0 when fewer than 2 active nodes; a root with no unassigned active neighbour is paired with the next unassigned active node so every level-0 aggregate has at least 2 nodes (6 rows for the 3x6 QR). |
| **Profiler flag** | `CCX_GPU_AMG_PROF=1`: cached static flag, per-level assembly ms, coarse `dinv/rho_it/sell` ms, total split (`active, agg, qr, dof, asm, lv0, rho+sell, chol`), and driver `build | buf_writes | pow`. |

### Measured on cfd-1 (RTX 3060 12 GB, Linux, OpenCL 3.0 CUDA, `OMP_NUM_THREADS=4`)

Host CPU was shared with 12 STAR-CCM+ workers (load ~12.5/16), so the *host* columns
move with contention; the solve column is GPU-dominated and stable to ~0.2 %.

Final cleaned binary, bar ladder (`CCX_GPU_AMG=1`):

| rung | nk / nvec | levels / coarse_n | iters | relres | host_setup | upload+setup | solve | closed-form field error |
|---|---|---:|---:|---:|---:|---:|---:|---|
| k4 | 3,665 / 10,995 | 3 / 258 | 48 | 9.887e-9 | 8.4 ms | 2.1 ms | 21.9 ms | 1.7486884873144747e-07 |
| k10 | 46,541 / 139,623 | 4 / 312 | 59 | 7.796e-9 | 81.6 ms | 54.3 ms | 168.0 ms | 1.498875847115948e-07 |
| k20 | 345,681 / 1,037,043 | 5 / 312 | 81 | 8.687e-9 | 613-624 ms | 480-492 ms | 1571-1574 ms | 1.7486884873144747e-07 |

Closed-form check `m8lib.check_bar(..., m8lib.KNOWN)`: `tip_uy_min = -2.859286e-05`,
`tip_rel = 9.992505643489796e-08` unchanged at all rungs; `error condition = 0`.
(Baseline block PCG: k20 2,192 iters, solve ~12.7 s.)

Profiler breakdown with `CCX_GPU_AMG_PROF=1` (same busy host; `total` is host_setup):

| rung | total | active | agg | qr | dof | asm (L0 / higher) | lv0 | rho+sell (rho_it / sell / dinv) | chol | buf_writes | pow |
|---|---:|---:|---:|---:|---:|---|---:|---|---:|---:|---:|
| k4 | 11.3 | 0.0 | 0.2 | 0.3 | 0.0 | 3.1 (2.9 / 0.2) | 0.0 | 0.3 (0.1 / 0.2 / 0.0) | 7.2 | 6.5 | 1.2 |
| k10 | 61.6 | 0.1 | 0.7 | 2.7 | 0.3 | 30.8 (29.4 / 1.5) | 0.3 | 14.9 (5.3 / 9.2 / 0.7) | 11.6 | 98.9 | 10.2 |
| k20 | 527.6 | 0.8 | 2.4 | 18.9 | 1.9 | 182.2 (171.9 / 10.3) | 4.6 | 304.5 (241.0 / 56.6 / 6.8) | 12.3 | 519.3 | 68.2 |

Coarse level detail at k20: L1 n=73,320, 287,642 block rows (10.36 M scalar nnz),
`rho=2.015` after 20 iterations (190.3 ms), SELL conversion 48.9 ms; L2 n=11,010,
`rho=1.790` after 20 iterations (50.5 ms), SELL 7.4 ms; L3 n=1,404, `rho=1.943`
(0.2 ms), SELL 0.3 ms.  `pow=68.2 ms` is the 10 level-0 GPU power iterations and is
included in `solve`, not in `host_setup`/`upload+setup` (`buf_writes` alone is
`upload+setup`).  The obvious next host targets are therefore the coarse `rho`
iteration (~190 ms at k20 level 1), the coarse SELL conversion (~49 ms) and the
level-0 assembly (~172 ms).

### Multi-deck sweep

`ccx_lab` selected suite (`deck_sel.zip`, same 15 decks as earlier rounds; decks with
plain `*STATIC` get `, SOLVER=ITERATIVE SCALING` appended; `.dat` compared with
`CCX_NO_GPU=1` CPU fallback and printed-field max relative diff `md`).  Run on cfd-1
(`multi_amg5.out`) and repeated on ar-w01 (RTX 5070, Windows, identical GPU iteration
counts): **14 OK, 1 SKIP (m49_heat_steady: no `*STATIC` insert), 0 failures**.
Level-0 tiny systems e01/e04/e06 fall back to block PCG as designed (16 iterations,
exact matching `.dat`).

| deck | GPU iters | CPU iters | GPU t s | CPU t s | md (cfd-1) | md (ar-w01) |
|---|---:|---:|---:|---:|---:|---:|
| e01_patch_c3d8 (fallback) | 16 | 2 | 0.18 | 0.00 | 1.67e-05 | 1.67e-05 |
| e04_patch_c3d20r (fallback) | 16 | 2 | 0.34 | 0.01 | 2.19e-05 | 2.19e-05 |
| e06_patch_c3d10 (fallback) | 16 | 3 | 0.24 | 0.00 | 9.93e-16 | 6.67e-16 |
| m01_ortho_uniaxial | 12 | 16 | 0.15 | 0.00 | 3.10e-04 | 3.10e-04 |
| m02_aniso21_row | 12 | 16 | 0.15 | 0.00 | 3.10e-04 | 3.10e-04 |
| m05_lame_cax8 | 24 | 24 | 0.15 | 0.00 | 1.76e-23 | 0.00e+00 |
| m05_therm_3d (no solve) | - | - | 0.00 | 0.00 | 0.00e+00 | 0.00e+00 |
| m06_gravity | 56 | 56 | 0.17 | 0.00 | 1.86e-04 | 1.86e-04 |
| m07_composite_unsym | 2082 | 61591 | 0.84 | 3.72 | 1.78e-04 | 1.42e-04 |
| m6a_gmsh_c3d10_tension | 33 | 174 | 0.33 | 0.02 | 4.62e-05 | 4.67e-05 |
| m6c_gmsh_c3d20r_bending | 133 | 576 | 0.29 | 0.04 | 2.67e-05 | 2.70e-05 |
| m6o_midsurface_s8r | 103 | 2408 | 0.29 | 0.73 | 2.57e-08 | 2.84e-08 |
| m6p_gmsh_nafems_le1_cps8 | 51 | 628 | 0.37 | 0.16 | 1.10e-05 | 1.12e-05 |
| n03_nafems_le10 | 56 | 322 | 0.34 | 0.14 | 8.59e-10 | 9.34e-10 |

(`tGPU`/`tCPU` are total subprocess wall times; `md = max|a-b| / max|a|` over the
numbers printed in the `.dat`, so it mixes residual stopping-point differences and
printing noise; the exact accuracy gate is the closed-form bar check above.  Both
sweeps passed 14 OK / 1 SKIP with identical GPU iteration counts; `relres` agreed to
the printed digits except m07 (`9.695e-9` cfd-1 vs `9.376e-9` ar-w01, both below
tolerance).)

### Fleet validation (bar ladder, Windows + Linux, NVIDIA + AMD)

Same freshly built MinGW binary (hash `EB66FCFC664CE410` on ar-w01/ar-w05; identical
binary deployed to every Windows host) and the Linux/gcc build on cfd-1/cfd-2.
`CCX_GPU_AMG=1`, `OMP_NUM_THREADS=4`.  Every host produced **identical iteration
counts and residual** (k4 48 / 9.887e-9, k10 59 / 7.796e-9, k20 81 / 8.688e-9, cfd-1
k20 8.687e-9) and every copied-back `.dat` matched the closed-form reference to the
print floor (k4 `1.7486884873144747e-07`, k10 `1.498875847115948e-07`, k20
`1.7486884873144747e-07`).

Solve times are in ms (`host_setup / upload+setup / solve`); hosts are shared with
other users' GPU workloads, so absolute host-side times in particular move run to run:

| host / GPU (OpenCL) | k4 | k10 | k20 |
|---|---|---|---|
| cfd-1, RTX 3060 12 GB (Linux, CUDA 3.0) | 8.4 / 2.1 / 21.9 | 81.6 / 54.3 / 168.0 | 624 / 480 / 1573 |
| cfd-2, RTX 3060 12 GB (Linux, CUDA 3.0) | 8.8 / 2.0 / 26.2 | 67.1 / 62.9 / 196.2 | AMG hierarchy built; GPU alloc failed with co-tenant llama-server holding 10.5/12 GB -> fell back to block PCG |
| ar-w01, RTX 5070 (Windows, CUDA 3.0) | 9.6 / 2.6 / 16.7 | 34.7 / 15.4 / 83.3 | 196 / 98 / 723 |
| ar-w04, RX 7700 XT gfx1101 | 14.1 / 7.0 / 43.8 | 53.6 / 37.8 / 153.7 | 268 / 720 / 1413 |
| ar-w05, RX 6600 gfx1032 | 14.1 / 7.9 / 26.8 | 50.6 / 47.0 / 232.8 | 252 / 327 / 2216 (repeat 338 / 349 / 2224) |
| ar-w06, RX 6600 gfx1032 | 14.2 / 4.0 / 32.0 | 50.9 / 153.5 / 2541 | 261 / 1105 / 10731 |
| ar-w03, RX 6500 XT gfx1034 | 16.9 / 12.4 / 27.2 | 63.4 / 131.9 / 10225 | 401 / 1693 / 114172 (outlier; GPU/host contention) |
| aeroriver01, RX 460 "Baffin" | 32.9 / 10.6 / 117.5 | 130.7 / 71.7 / 725.8 | 699 / 538 / 7019 |

Notes:
- All three rungs verified end-to-end by copying the `.dat` back and running
  `m8lib.check_bar` on ar-w01, ar-w04, ar-w05, ar-w06, ar-w03, aeroriver01 and cfd-1;
  cfd-2 k4/k10 verified the same way (k20 on cfd-2 fell back because the co-tenant
  llama-server held 10.5 GB of the 12 GB card, leaving 1.34 GB free).
- ar-w03 is consistently the slowest card (RX 6500 XT); its k10/k20 times are dominated
  by contention, but its results are bit-for-bit the same iteration counts and `.dat`
  closed-form errors.  ar-w06's k10/k20 runs also hit co-tenant GPU load (the machine
  has a `ugraf` session using ~3.2 GB); earlier k4 was normal.
- ar-w02, ar-w07 were unreachable during this validation (LAN/VPN state unchanged).
- Cross-vendor/cross-OS consistency of iteration count and closed-form error is the
  key result: the UA-AMG algorithm is deterministic and not sensitive to the OpenCL
  implementation's rounding, and falls back cleanly when VRAM/GPU resources are
  unavailable.

## Round 5 (2026-12-18): one fine-matrix pass less per iteration, setup, locale bug

Accuracy gates unchanged and re-checked: FP64, tolerance `1e-8`, identical iteration
counts and residuals to round 4 on every rung and host, closed-form bar error
`1.7486884873144747e-07 / 1.4988758471159481e-07 / 1.7486884873144747e-07` (k4/k10/k20)
on every `.dat`, 15-deck sweep 14 OK / 1 SKIP with the same GPU iteration counts.
AMG was still opt-in for the measurements of this round; it became the default at
the end of the round (see "Default on" below).

### What the time was (AR-LM2 laptop, RTX 3050 6 GB, k20, `CCX_PROFILE=1`, before this round)

| phase | s |
|---|---:|
| input read (`readinput`) | 1.24 |
| `mastruct` (matrix structure) | 2.62 |
| `mafillsmmain` (stiffness assembly) | 1.20 |
| GPU solver call: OpenCL init 0.31, block build 0.49, AMG host build 0.28, uploads 0.31, **AMG-PCG solve 4.08** (81 iterations, ~50 ms each) | 5.64 |
| results + frd write | 0.43 |
| not instrumented (MPC decascading, rhs, .dat write, frees) | ~1.8 |
| **total** | **13.2** |

Per PCG iteration the fine matrix (19.8 M block slots x 76 B = 1.5 GB at k20, ~90 % of
the bytes) was read **three** times: CG `A p`, pre-smoother `A x0`, post-smoother `A x_pre`.

### Changes

| change | detail | measured |
|---|---|---|
| **Fused level-0 post-smoother with `A*P`** (`ak_bpost_ap`, default on the AMG path) | `x_pre = x0 + P e_c`, so `A x_pre = A x0 + (A P) e_c`; `A x0` is already in `dX` from the pre-smoother.  `A P` has one 3x6 block per (fine node, neighbouring aggregate) -- 6.3 real blocks per node at k20, stored node-sliced SELL-32 with 18 value planes + 1 index (148 B/slot, 20.8 % padding, 386 MB at k20, 52 MB at k10) vs 57 slots x 76 B = 4.3 kB/node for the fine matrix.  One kernel does prolong-add + post-smooth.  Exact in exact arithmetic (same operator, so PCG stays SPD); only rounding differs. | **solve -16 % (k4), -19 % (k10), -21 % (k20)** on the laptop (4.08 -> 3.23 s); same iterations 48/59/81 |
| **`A*P` built on the GPU** (`ak_ap_build`) | Host only builds the index (distinct neighbour aggregates per node, first-appearance order; `ap_build_index`, two parallel adjacency scans, 27 ms at k20); values are summed on the device from the fine block matrix and `Q`, which are already there.  A first version built the values on the host inside `amg_assemble`: level-0 assembly 155 -> 366 ms plus a 386 MB upload -- rejected. | host index 27 ms + device build inside `buf_writes+ap` (65-130 ms at k20) |
| **Coarse levels straight from 6x6 block CSR** | `amg_assemble` writes each coarse block row directly into the final block CSR (count pass + fill pass, no per-row scratch copies, no scalar CSR); `amg_make_dinv_block` and `build_sell32_block` read the block CSR; coarse block CSR freed after its SELL is built. | laptop k20 host build **588 -> 295 ms** (level-0 assembly 323 -> 155, coarse rho+SELL 177 -> 88) |
| **Dense coarse inverse** | `amg_chol_inv`: row-major left-looking Cholesky, `X = L^-1` by forward substitution, `A^-1 = X^T X` in parallel (was n column solves). | k20 19.6 -> 5.1 ms |
| **Fine-matrix upload overlapped with the AMG host build** | The 1.5 GB block matrix + rhs are uploaded by a helper pthread (blocking writes) while the main thread builds the hierarchy (which makes no OpenCL call); joined before the level uploads.  Enqueuing non-blocking writes before the build did **not** overlap on NVIDIA: with pageable host memory the enqueue itself took the whole transfer (275-292 ms). | laptop k20 build + uploads **0.70-0.77 -> 0.56-0.64 s**; the build runs ~20-30 % slower while the copy shares memory bandwidth, the transfer is hidden |
| Non-blocking AMG level uploads | `amg_write` is non-blocking; host arrays stay alive until the `clFinish` after the upload loop (or the one now at `amg_cleanup`); the only stack-buffer write (`d_state` init) is blocking. | -- |
| **Locale-independent `CCX_GPU_TOL` / `CCX_GPU_ETA`** | see the locale finding below | wrong-answer bug fixed |

Rejected in this round:

- **Fewer power iterations for `rho`** (coarse `maxit` 20 -> 8 with an earlier stop, GPU
  level-0 `powit` 10 -> 6): `rho` falls (level 1 2.06 -> 1.82, level 2 1.89 -> 1.69), the
  smoother over-relaxes, iterations 48 -> 53 (k4), 59 -> 73 (k10, solve 399 -> 484 ms).
  Costs far more than the ~15-20 ms of setup it saves.
- **Smoother damping** (`omega` scale, level 0 / coarse): k10 0.6x 61, 0.75x 57, 0.9x 56,
  1.0x 59 iterations, **1.1x breaks down** (preconditioner no longer SPD -> fallback to
  block PCG); coarse 0.75x 58, 1.25x 62; k4 1.0x/0.85x/0.75x = 48/51/54; k20 81/79/80.
  +-5 % with no consistent sign, so `omega` is unchanged.  The current `omega` sits
  ~10 % below the breakdown edge (power iteration under-estimates `rho`; the 1.02/1.03
  safety factors are what keep it SPD), which is a reason **not** to shorten the
  `rho` estimate.

### Measured after the round (`CCX_GPU_AMG=1`, `OMP_NUM_THREADS=4`; `host_setup / upload+setup / solve` in ms)

| host / GPU | rung | round 4 binary (`7c5fb8c`) | round 5 | solve |
|---|---|---|---|---:|
| AR-LM2 laptop, RTX 3050 6 GB (Windows; back-to-back pair) | k4 | 20.8 / 4.4 / 41.2 | 11.4 / 3.9 / 35.9 | -13 % |
| | k10 | 72.8 / 47.8 / 402.6 | 62.7 / 25.9 / 339.9 | -16 % |
| | k20 | 435 / 341 / 4087 | 490 / 127 / 3241 | **-21 %** |
| cfd-1, RTX 3060 (Linux, CPU load 12 from STAR-CCM+) | k4 | 36.2 / 6.3 / 22.1 | 8.6 / 4.1 / 22.1 | 0 % |
| | k10 | 72.6 / 71.2 / 168.9 | 140.7 / 19.7 / 137.6 | -19 % |
| | k20 | 326 / 168 / 1572 | 337 / 65 / 1247 | **-21 %** |
| ar-w04, RX 7700 XT gfx1101 (Windows; llama-server + NX open) | k4 | 14.4 / 3.5 / 43.2 | 7.3 / 7.2 / 36.4 | -16 % |
| | k10 | 50.5 / 20.1 / 152.3 | 35.0 / 15.0 / 128.4 | -16 % |
| ar-w01, RTX 5070 (Windows) | k4 | 5.1 / 2.0 / 16.6 | 6.0 / 1.8 / 14.4 | -13 % |
| | k10 | 24.8 / 15.1 / 83.4 | 32.4 / 7.1 / 69.0 | -17 % |
| | k20 | 172 / 99 / 724 | 220 / 37 / 577 | -20 % |

(`upload+setup` now only holds what is left after the overlapped fine upload: AMG level
uploads + the `A*P` device build; `host_setup` includes the overlap.  Host columns move
with co-tenant load, the solve column does not.)  Every `.dat` from these runs passes
the closed-form check at the print floor; `CCX_GPU_AMG_AP=0` reproduces the unfused
path (48/59 iterations, same answer).  Fleet runs were kept to k4/k10 on the AMD host
because its GPU was shared with an LLM server and an NX session.

### Locale finding: MinGW-UCRT builds run with a decimal comma (affects more than the solver)

On Windows builds made with the MinGW-w64 **UCRT** toolchain, `libgfortran` (no
`uselocale` there) wraps every formatted Fortran write in
`old = setlocale(LC_NUMERIC, NULL); setlocale(LC_NUMERIC, "C"); ... setlocale(LC_NUMERIC, old)`.
Under UCRT the saved pointer is freed by the middle call, so the restore gets garbage
the first time and `""` afterwards (seen with gdb on `setlocale`, called from
`_gfortrani_data_transfer_init_worker` / `st_write_done_worker` under `openfile_`).
`""` is the user default locale, so after the first Fortran write every C-side
`printf`/`strtod`/`atof` in the process uses the machine's decimal separator -- a comma
on pt-BR machines (this laptop, ar-w04, ar-w05; ar-w01's account is en-US and is not
affected).  Consequences measured on this laptop:

1. **`CCX_GPU_TOL=2.5e-7` was read as `2`**: block PCG stopped after 16 iterations with
   a **92 % field error**, AMG after 5 with 3.5 %, `error condition = 0`, no warning.
   Fixed in `gpu_solver.c` (`ccx_env_double`, locale-independent); `1e-8`-style values
   without a decimal point were never affected.
2. **`.frd` files are written with decimal commas** (`frd.c` uses `fprintf`), also on
   the CPU path (`CCX_NO_GPU=1`) -- not readable by CGX/ParaView/scripts.  **Not fixed
   here.**
3. **Decks with numbers the fast parser hands to `strtod`** (e.g. `1.3010426069826E-18`,
   `4.9577179238239E-14`, typical gmsh round-off coordinates) are rejected with
   `*ERROR reading *NODE`.  This is the "MinGW parser quirk" noted earlier: it is this
   locale bug, not the comma-space formatting.  m6c / m6p / n03 fail on pt-BR machines
   for this reason (they were run on ar-w01 for this round).  **Not fixed here.**

Linux builds are not affected (libgfortran uses `uselocale` there).

### Default on (2026-12-18)

AMG became the default after an A/B of every available deck on cfd-1 (RTX 3060, Linux,
same binary, `CCX_GPU_AMG=0` vs `=1`, `OMP_NUM_THREADS=4`); `md` = max difference of
all `.dat` numbers relative to their max.  Two new decks exercise repeated solves:
`bar_k10_2step` (second `*STEP` with the loads doubled) and `bar_k10_nlgeom`
(`NLGEOM`, two increments).

| deck | solves | iterations default -> AMG | solve ms default -> AMG | wall s default -> AMG | md |
|---|---:|---|---|---|---:|
| bar_k10_2step | 2 | 2432 -> 118 | 1873 -> 270 | 4.28 -> 2.53 | 2.2e-16 |
| bar_k10_nlgeom | 4 | 5776 -> 223 | 4450 -> 515 | 7.64 -> 3.66 | 2.2e-19 |
| e01 / e04 / e06 patches | 1 | 16 -> 16 (AMG declines: < 2 active nodes; block PCG) | 0.4 -> 0.4 | 0.2 -> 0.2 | <= 7e-17 |
| m01_ortho_uniaxial / m02_aniso21_row | 1 | 32 -> 12 | 0.7 -> 1.0 | 0.19 -> 0.18 | 5.6e-11 |
| m05_lame_cax8 | 1 | 48 -> 24 | 1.6 -> 2.4 | 0.18 -> 0.18 | 9e-24 |
| m06_gravity | 1 | 80 -> 56 | 2.1 -> 3.7 | 0.21 -> 0.18 | 1.5e-7 |
| m07_composite_unsym | 1 | **55616 -> 2082** | 4739 -> 554 | 4.96 -> 0.73 | 3.2e-7 |
| m6a_gmsh_c3d10_tension | 1 | 224 -> 33 | 16.8 -> 9.5 | 0.19 -> 0.20 | 3.3e-9 |
| m6c_gmsh_c3d20r_bending | 1 | 544 -> 133 | 48.6 -> 47.8 | 0.24 -> 0.23 | 2.5e-9 |
| m6o_midsurface_s8r | 1 | 3168 -> 103 | 318 -> 36 | 0.57 -> 0.30 | 5.3e-9 |
| m6p_gmsh_nafems_le1_cps8 | 1 | 672 -> 51 | 89 -> 23 | 0.42 -> 0.34 | 2.2e-8 |
| n03_nafems_le10 | 1 | 448 -> 56 | 46 -> 25 | 0.32 -> 0.27 | 0 |
| bar k20 (round 5 table) | 1 | 2192 -> 81 | ~12700 -> 1250 | | closed form exact |

(m05_therm_3d and m49_heat_steady have no `ITERATIVE SCALING` solve.)  AMG is never
slower in wall time; on the tiniest decks the hierarchy setup costs ~1 ms of solve
time, invisible in the wall time.  Both solvers stop at the same `1e-8` relative
residual, so `md` up to a few 1e-7 is the stopping-point difference, not an accuracy
change (the closed-form decks are exact for both).  The two-step deck's step 2 is
identical between the solvers (2e-16), but differs from twice step 1 by 1.5e-5 for
*both* -- the generated second step's loads are not exactly twice the first, a deck
artefact, not a solver effect.

Added with the switch: a **stagnation guard** in the AMG loop (`AMG_STALL_IT = 2000`:
if `r.r` has not dropped 4x within 2000 iterations, AMG stops and the block PCG
takes over).  m07, the hardest deck here, halves `||r||` every ~130 iterations; a
test build with the guard at 2 iterations confirmed the hand-over (k10: `stage=
stagnation` -> block PCG 1104 iterations -> closed-form error exact).  Without it a
problem AMG does not suit could run to `CCX_GPU_MAXIT` (100000) before falling back.

### Still open (ordered by expected value)

- **Iteration count** (81 at k20 vs 48 at k4: unsmoothed aggregation is not
  h-independent).  Cheapest next try: a W- or K-cycle on the coarse levels only (level 1
  is ~8 % of the fine bytes, so cycling it twice costs little); then smoothed
  aggregation on level 0 if the coarse cycle is not the weak part.
- **Level-0 `rho` by Lanczos** instead of 10 power iterations (160 ms of the 3.2 s k20
  solve on the laptop, ~65 ms on cfd-1): a sharper estimate in fewer SpMVs, but it must
  stay an upper bound given the breakdown margin above.
- **Pinned host memory** for the block matrix (`CL_MEM_ALLOC_HOST_PTR`) would make the
  upload a true DMA instead of a helper-thread copy.
- **Contact / MPC-heavy decks** have not been run through the AMG default yet, and
  the hierarchy is rebuilt for every solve (caching it across increments with an
  unchanged matrix pattern would save its setup in nonlinear runs).
- Outside the solver, at k20 the CalculiX host path is now the larger part of the wall
  time (input 1.2 s, `mastruct` 2.6 s, assembly 1.2 s, ~1.8 s uninstrumented on the
  laptop) -- and the Windows locale bug above.

## Optimization study (round 3, 2026-12-18): repeated calls, loads, loops and waits

Code audit of `src/gpu_solver.c` + host-side builder, measured without changing
accuracy (float64, tolerance `1e-8`, closed-form error stays at the 7-digit print floor
on every card and test deck).

| change | why it was wasteful | result |
|---|---|---|
| **Kernel arguments hoisted out of the CG loop** (both scalar and block solvers) | `clSetKernelArg` was called ~40 times per CG iteration (~110,000 API calls at k=20); arguments never change during a solve | all args set once per solve; per-iteration loop is 5 `clEnqueueNDRangeKernel` calls only |
| **Removed the unused `max\|r\|` reduction** (`pram` buffer, shared `sb[]`, `fmax` tree, `k_fin_rr` duplicate write) | the GPU stopping rule uses only `r.r` (`||r||/||b||`); the max reduction was leftover from the CPU rule, computed every iteration for nothing | `k_xr`/`k_fin_rr` each reduce one value instead of two; `d_pram` buffer removed; state shrunk 8 -> 5 doubles (`OCL_STATE_N`) |
| **Removed a redundant `clFinish`** before the final blocking readback (both solvers) | a blocking read on the in-order queue already joins all prior commands | one less full device wait |
| **Scalar path uploads non-blocking** (`CL_FALSE`) | scalar path issued 4 blocking `clEnqueueWriteBuffer` calls, each a device wait | 1 ordered stream, same lifetime contract as the block path |
| **Host scaling pass merged; `x_scaled` allocated lazily; GPU init skipped for zero RHS** | three OpenMP passes over `neq` (d_scale, b_scaled+mean, bnorm2) -> one; `x_scaled` (8 MB at k=20) was allocated and zeroed even when the block path returns directly into `b`; `ocl_init` (~0.2 s) ran before the zero-load early return | one pass over equations; block path never allocates `x_scaled`; zero-RHS step does not initialise OpenCL |
| **Block builder parallelised and de-duplicated** | old builder read `au`/`irow` three times (count pass, store pass, fill pass), built full `nbr` + `rev` (150 MB int arrays) serially around the parallel fill, and did random `rev` writes for lower edges that the fill never reads | one adjacency scan into per-thread growable buffers (single memcpy per thread), parallel prefix sums, parallel lower-neighbour counting/scatter straight into `nbi`, 16-bit `rev_up` for upper edges only, transposed slot offsets precomputed per node (`toff`) instead of per matrix entry; deterministic neighbour order independent of thread count. AR-LM2 k=20 block build **853 -> 696-718 ms**, k=10 **70 ms**; peak host arrays ~150 MB smaller; cfd-1 final setup **0.78 s** at k=20 (was 1.44 s) |
| **Zero-sentinel node map** (`node_eq` stores eq+1, `eq_node` node+1, `eq_dir` 0..2) | `make_node_map` initialised two ~1M-element arrays to -1 before filling them | relies on the already-zeroed `NNEW` allocations; arrays written once; block-monotonicity of equation numbers checked explicitly (fallback to CSR path if not) |
| **Padded-4 vector layout** (32-byte aligned node triplets + 1 pad double) | hypothesis: aligned gather reads 1 sector instead of 1.5 | k=10 solve 2707 vs 2592 ms (**+4.4 %** on RTX 3050, same conditions); extra vector traffic outweighs gather sector savings | **rejected** (kept 3-double stride; `VEC_STRIDE` parameter remains) |
| **3x3 block-Jacobi preconditioner** | diagonal scaling leaves nodal coupling; diagonal blocks are already available | k=4 dump CG 564 iters vs block-Jacobi PCG 562; k=6 829 vs 825 (~0.5 %): the 3x3 diagonal blocks are already nearly diagonal | **rejected** |
| **On-disk OpenCL binary cache** | `ocl_init` recompiles kernels every process | measured breakdown on Windows/NVIDIA laptop: platform+device enum **120.5 ms**, context+queue **78.4 ms**, source build **7.8 ms**, kernel creation 0.7 ms; cache hit saves only ~8 ms | **rejected** (removed; complexity not justified) |

Candidate further work (not implemented):

- A VRAM gate: when the card's free VRAM (e.g. shared with a co-tenant LLM) cannot hold
  the block matrix, switch to the scalar path or CPU instead of letting the driver spill.
- A GPU-resident multigrid with a stronger (block) smoother, only if a future problem
  class shows AMG iteration counts that stay flat with mesh size.
- Pipelined CG (Chronopoulos-Gear) to merge the x/r/p vector passes (~2-3 % of solve
  time); changes the rounding/A-norm path, so it needs a true-residual verification step.

### Functional checks

- Build: gcc/gfortran on cfd-1 (Ubuntu 24.04, gcc 10.5 / gfortran 13.3), WSL (gcc 13.3,
  CPU fallback path) and MinGW-w64 16.2 (Windows, OpenCL + OpenBLAS for link).
- `ccx_lab` bench subset with `SOLVER=ITERATIVE SCALING` added, GPU vs `CCX_NO_GPU=1`
  on the same binary: C3D8/C3D10/C3D20R/C3D4 patches, CAX8, CPS8, S8R shells, ortho and
  21-constant anisotropic, unsymmetric composite, gravity, gmsh NAFEMS LE1/LE10 -- all
  complete with matching `.dat` fields on the block path.  On `m01_ortho_uniaxial` the
  GPU result is exact to all printed digits (`u_y = -2.142857e-7`); the legacy CPU
  stopping rule returned `-2.093440e-7` (2.3 % off) after 16 iterations.
- Forced non-convergence (`CCX_GPU_MAXIT=5` on k=6): warning + CPU fallback, answer at
  the print floor.
- Determinism: two GPU runs of k=6 with `OMP_NUM_THREADS=1` are byte-identical; at
  `OMP_NUM_THREADS=4` the existing threaded assembly/results in CalculiX introduce
  round-off-level differences (observed identically on the CPU fallback), so it is not
  the GPU solver.
- Batch size (4 vs 64) and tolerance behave as expected.

## Files

- `src/gpu_solver.c` -- the whole solver (OpenCL loader, kernels, parallel direct 3x3
  block-SELL builder from `ad/au/icol/irow`, scalar SELL-32 builder and OpenMP CSR CG
  as fallbacks, block solver, scalar solver).
- `src/preiter.c`, `src/linstatic.c`, `src/nonlingeo.c`, `src/electromagnetics.c`,
  `src/CalculiX.h` -- pass `nactdof, nk, mt, co` through `preiter` to the solver
  (electromagnetics passes NULL/0/0/NULL -> scalar or CPU path).
- `src/gpu_f32_kernels.h` -- auto-generated float32 variant of the OpenCL kernel source
  (`double -> float`, kernel prefix `k_ -> fk_`) used by the experimental
  `CCX_GPU_PREC=1` pure-FP32 path; its OpenCL program is built lazily only when that
  path is requested, the default FP64 program ignores it.

## Known limits

- Only `SOLVER=ITERATIVE SCALING` (`isolver == 2`, symmetric matrices) is accelerated;
  `ITERATIVE CHOLESKY`, PARDISO, SPOOLES and ARPACK paths are untouched.
- 32-bit equation / value indices (`ITG == int`); systems above 2^31-1 equations or
  nonzeros fall back with an error message.
- The float32 matrix mode is for memory/speed experiments only and only exists on the
  scalar path.
- Block path requires mechanical 3-dof node numbering; other dof layouts use the scalar
  SELL-32 path.
- MinGW-UCRT Windows builds on decimal-comma machines: `libgfortran` leaves
  `LC_NUMERIC` at the user locale after the first Fortran write, so `.frd` output has
  decimal commas and decks whose numbers reach `strtod` (e.g. `6.9e-18` round-off
  coordinates) are rejected during input parsing.  Unrelated to the solver, not fixed
  yet; the solver's own environment variables are parsed locale-independently since
  round 5.  See the round-5 locale finding.
