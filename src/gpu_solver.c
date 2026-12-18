/*     CalculiX - A 3-dimensional finite element program                   */
/*     GPU (OpenCL) Mixed-Precision SELL-32 CG Solver + OpenMP CPU fallback */

/*
   Design follows the AeroRiver GPU CFD solvers (gpucfd core/gpu3d, engine v9):
     - plain OpenCL 1.2, runtime-loaded (OpenCL.dll on Windows, libOpenCL.so.1 on Linux);
       no build-time OpenCL dependency, one code path for AMD Radeon and NVIDIA GPUs;
     - symmetric diagonal scaling D*A*D (the FEM analogue of the pressure-matrix scaling);
     - SELL-32 sliced ELL layout: rows sorted in 32-row slices, slot 0 = diagonal, column
       major inside the slice so every warp reads contiguous slots (coalesced);
     - one fused SpMV + dot-product kernel (y = A p, p.y), one fused update + reduction
       kernel (x += a p, r -= a y, r.r, max|r|); all scalar CG state stays on the device
       and is only read back every BATCH iterations (no per-iteration host sync);
     - precision: default float64 matrix values + float64 vectors (FEM stiffness matrices
       of quadratic 3D elements reach cond ~1e7, where float32 matrix values were measured
       to cost 0.4 % solution error on the M8 pure-bending bar); CCX_GPU_FP32=1 switches to
       float32 matrix values with float64 unknowns/residual (the gpucfd mixed-precision
       policy: halved matrix traffic, f64 accumulation);
     - graceful fallback to the load-balanced OpenMP CSR CG when no OpenCL GPU is available
       or the device solve breaks down (CCX_NO_GPU=1 forces the CPU path).

   Environment:
     CCX_NO_GPU=1        disable the GPU path
     CCX_GPU_TOL=x       relative residual tolerance ||r||_2/||b||_2 (default 1e-8)
     CCX_GPU_MAXIT=n     iteration cap (default 100000)
     CCX_GPU_BATCH=n     iterations between host convergence checks (default 16)
     CCX_GPU_FP32=1      store matrix values in float32 (accumulate/vectors float64)
     CCX_GPU_DEVICE=s    pick the OpenCL device whose name contains s
     CCX_GPU_VERBOSE=1   print per-batch residuals and device details
*/

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <omp.h>
#ifdef _WIN32
#include <windows.h>
#include <immintrin.h>
#else
#include <dlfcn.h>
#endif
#include "CalculiX.h"
#include "ccx_prof.h"
#include "gpu_f32_kernels.h"

/* =====================================================================================
   OpenCL 1.2 runtime loader (minimal declarations, dynamically resolved)
   ===================================================================================== */
typedef int cl_int;
typedef unsigned int cl_uint;
typedef unsigned long long cl_ulong;
typedef intptr_t cl_context_properties;
typedef void *cl_platform_id;
typedef void *cl_device_id;
typedef void *cl_context;
typedef void *cl_command_queue;
typedef void *cl_program;
typedef void *cl_kernel;
typedef void *cl_mem;

#define CL_SUCCESS 0
#define CL_DEVICE_TYPE_GPU 4u
#define CL_DEVICE_NAME 0x102Bu
#define CL_DEVICE_MAX_COMPUTE_UNITS 0x1002u
#define CL_DEVICE_MAX_MEM_ALLOC_SIZE 0x1010u
#define CL_DEVICE_GLOBAL_MEM_SIZE 0x101Fu
#define CL_DEVICE_EXTENSIONS 0x1030u
#define CL_DEVICE_DOUBLE_FP_CONFIG 0x1032u
#define CL_DEVICE_VERSION 0x102Fu
#define CL_PROGRAM_BUILD_LOG 0x1183u
#define CL_MEM_READ_WRITE (1u << 0)
#define CL_MEM_COPY_HOST_PTR (1u << 5)
#define CL_TRUE 1
#define CL_FALSE 0

typedef cl_int (*fn_clGetPlatformIDs)(cl_uint, cl_platform_id *, cl_uint *);
typedef cl_int (*fn_clGetDeviceIDs)(cl_platform_id, cl_uint, cl_uint, cl_device_id *, cl_uint *);
typedef cl_int (*fn_clGetDeviceInfo)(cl_device_id, cl_uint, size_t, void *, size_t *);
typedef cl_context (*fn_clCreateContext)(const cl_context_properties *, cl_uint,
                                         const cl_device_id *, void *, void *, cl_int *);
typedef cl_command_queue (*fn_clCreateCommandQueue)(cl_context, cl_device_id, cl_ulong, cl_int *);
typedef cl_program (*fn_clCreateProgramWithSource)(cl_context, cl_uint, const char **,
                                                   const size_t *, cl_int *);
typedef cl_int (*fn_clBuildProgram)(cl_program, cl_uint, const cl_device_id *, const char *,
                                    void *, void *);
typedef cl_int (*fn_clGetProgramBuildInfo)(cl_program, cl_device_id, cl_uint, size_t, void *, size_t *);
typedef cl_kernel (*fn_clCreateKernel)(cl_program, const char *, cl_int *);
typedef cl_int (*fn_clSetKernelArg)(cl_kernel, cl_uint, size_t, const void *);
typedef cl_mem (*fn_clCreateBuffer)(cl_context, cl_ulong, size_t, void *, cl_int *);
typedef cl_int (*fn_clReleaseMemObject)(cl_mem);
typedef cl_int (*fn_clEnqueueWriteBuffer)(cl_command_queue, cl_mem, cl_uint, size_t, size_t,
                                          const void *, cl_uint, const void *, void *);
typedef cl_int (*fn_clEnqueueReadBuffer)(cl_command_queue, cl_mem, cl_uint, size_t, size_t,
                                         void *, cl_uint, const void *, void *);
typedef cl_int (*fn_clEnqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint,
                                            const size_t *, const size_t *, const size_t *,
                                            cl_uint, const void *, void *);
typedef cl_int (*fn_clFinish)(cl_command_queue);
typedef cl_int (*fn_clReleaseKernel)(cl_kernel);
typedef cl_int (*fn_clReleaseProgram)(cl_program);
typedef cl_int (*fn_clReleaseCommandQueue)(cl_command_queue);
typedef cl_int (*fn_clReleaseContext)(cl_context);

#ifdef _WIN32
static void *ocl_open_lib(void) {
  return (void *)LoadLibraryA("OpenCL.dll");
}
static void *ocl_get_sym(void *lib, const char *name) {
  return (void *)GetProcAddress((HMODULE)lib, name);
}
#else
static void *ocl_open_lib(void) {
  void *h = dlopen("libOpenCL.so.1", RTLD_NOW | RTLD_GLOBAL);
  if (!h) h = dlopen("libOpenCL.so", RTLD_NOW | RTLD_GLOBAL);
  return h;
}
static void *ocl_get_sym(void *lib, const char *name) {
  return dlsym(lib, name);
}
#endif

#define WG_SIZE 256
#define SELL_CS 32
#ifndef BLOCK_CS
#define BLOCK_CS 32   /* slice height of the 3x3 node-block SELL layout (kernel BCS) */
#endif
#ifndef VEC_STRIDE
#define VEC_STRIDE 3  /* doubles per node in block CG vectors (3 = x,y,z packed; 4 pads to 32 B) */
#endif
#define OCL_STATE_N 5
#define OCL_STATE_C 12  /* coarse-preconditioned block layout: + q[6], rz */

/* device-side scalar state layout (double[5] plain; double[12] with rigid-mode coarse preconditioner) */
#define ST_ALPHA 0
#define ST_BETA  1
#define ST_RR    2
#define ST_PY    3
#define ST_BNORM 4
#define ST_Q0    5
#define ST_RZ    11
#define COARSE_NQ 6

/* =====================================================================================
   OpenCL kernel source (runtime compiled)
   ===================================================================================== */
static const char *ocl_kernel_src =
"#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n"
"#define CS 32\n"
"#define WG 256\n"
"\n"
"/* SELL-32 SpMV y = A p and partial dot products p.y (one pass over A).            */\n"
"/* Row i lives in slice s = i/CS, lane = i - s*CS; slot k = so[s] + j*CS + lane,  */\n"
"/* slot 0 is the diagonal; padded slots carry value 0 and neighbour 0.            */\n"
"__kernel void k_pap64(int n, __global const int *so, __global const int *sw, __global const int *nbi,\n"
"                      __global const double *val, __global const double *p, __global double *y,\n"
"                      __global double *part) {\n"
"  __local double sh[WG];\n"
"  int i = get_global_id(0), l = get_local_id(0);\n"
"  double t = 0.0;\n"
"  if (i < n) {\n"
"    int s = i >> 5, lane = i & 31;\n"
"    int w = sw[s], base = so[s] + lane;\n"
"    double sum = 0.0;\n"
"    for (int j = 0; j < w; j++) { int k = base + (j << 5); sum += val[k] * p[nbi[k]]; }\n"
"    y[i] = sum; t = p[i] * sum;\n"
"  }\n"
"  sh[l] = t; barrier(CLK_LOCAL_MEM_FENCE);\n"
"  for (int st = WG >> 1; st > 0; st >>= 1) { if (l < st) sh[l] += sh[l + st]; barrier(CLK_LOCAL_MEM_FENCE); }\n"
"  if (l == 0) part[get_group_id(0)] = sh[0];\n"
"}\n"
"\n"
"__kernel void k_pap32(int n, __global const int *so, __global const int *sw, __global const int *nbi,\n"
"                      __global const float *val, __global const double *p, __global double *y,\n"
"                      __global double *part) {\n"
"  __local double sh[WG];\n"
"  int i = get_global_id(0), l = get_local_id(0);\n"
"  double t = 0.0;\n"
"  if (i < n) {\n"
"    int s = i >> 5, lane = i & 31;\n"
"    int w = sw[s], base = so[s] + lane;\n"
"    double sum = 0.0;\n"
"    for (int j = 0; j < w; j++) { int k = base + (j << 5); sum += (double)val[k] * p[nbi[k]]; }\n"
"    y[i] = sum; t = p[i] * sum;\n"
"  }\n"
"  sh[l] = t; barrier(CLK_LOCAL_MEM_FENCE);\n"
"  for (int st = WG >> 1; st > 0; st >>= 1) { if (l < st) sh[l] += sh[l + st]; barrier(CLK_LOCAL_MEM_FENCE); }\n"
"  if (l == 0) part[get_group_id(0)] = sh[0];\n"
"}\n"
"\n"
"/* reduce p.y partials -> py, alpha = rr / py                                          */\n"
"__kernel void k_fin_alpha(int ng, __global const double *part, __global double *s) {\n"
"  __local double sh[WG];\n"
"  int l = get_local_id(0); double t = 0.0;\n"
"  for (int k = l; k < ng; k += WG) t += part[k];\n"
"  sh[l] = t; barrier(CLK_LOCAL_MEM_FENCE);\n"
"  for (int st = WG >> 1; st > 0; st >>= 1) { if (l < st) sh[l] += sh[l + st]; barrier(CLK_LOCAL_MEM_FENCE); }\n"
"  if (l == 0) { double py = sh[0]; s[3] = py; s[0] = (py > 0.0) ? s[2] / py : 0.0; }\n"
"}\n"
"\n"
"/* x += alpha p; r -= alpha y; partial r.r                                            */\n"
"__kernel void k_xr(int n, __global const double *s, __global double *x, __global double *r,\n"
"                   __global const double *p, __global const double *y, __global double *prr) {\n"
"  __local double sh[WG];\n"
"  int i = get_global_id(0), l = get_local_id(0);\n"
"  double rr = 0.0;\n"
"  if (i < n) {\n"
"    double a = s[0];\n"
"    double ri = r[i] - a * y[i];\n"
"    x[i] += a * p[i];\n"
"    r[i] = ri; rr = ri * ri;\n"
"  }\n"
"  sh[l] = rr; barrier(CLK_LOCAL_MEM_FENCE);\n"
"  for (int st = WG >> 1; st > 0; st >>= 1) {\n"
"    if (l < st) sh[l] += sh[l + st];\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"  }\n"
"  if (l == 0) prr[get_group_id(0)] = sh[0];\n"
"}\n"
"\n"
"/* reduce r.r -> beta = rr_new/rr_old, rr = rr_new                                    */\n"
"__kernel void k_fin_rr(int ng, __global const double *prr, __global double *s) {\n"
"  __local double sh[WG];\n"
"  int l = get_local_id(0); double t = 0.0;\n"
"  for (int k = l; k < ng; k += WG) t += prr[k];\n"
"  sh[l] = t; barrier(CLK_LOCAL_MEM_FENCE);\n"
"  for (int st = WG >> 1; st > 0; st >>= 1) {\n"
"    if (l < st) sh[l] += sh[l + st];\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"  }\n"
"  if (l == 0) {\n"
"    double rr = sh[0];\n"
"    s[1] = (rr > 0.0 && s[2] > 0.0) ? rr / s[2] : 0.0;\n"
"    s[2] = rr;\n"
"  }\n"
"}\n"
"\n"
"/* p = r + beta p                                                                      */\n"
"__kernel void k_pz(int n, __global const double *s, __global const double *r, __global double *p) {\n"
"  int i = get_global_id(0); if (i >= n) return;\n"
"  p[i] = r[i] + s[1] * p[i];\n"
"}\n"
"\n"
"/* x = 0; p = b; partial b.b (b already in r)                                          */\n"
"__kernel void k_init(int n, __global double *x, __global const double *r, __global double *p,\n"
"                     __global double *part) {\n"
"  __local double sh[WG];\n"
"  int i = get_global_id(0), l = get_local_id(0);\n"
"  double t = 0.0;\n"
"  if (i < n) { double ri = r[i]; x[i] = 0.0; p[i] = ri; t = ri * ri; }\n"
"  sh[l] = t; barrier(CLK_LOCAL_MEM_FENCE);\n"
"  for (int st = WG >> 1; st > 0; st >>= 1) { if (l < st) sh[l] += sh[l + st]; barrier(CLK_LOCAL_MEM_FENCE); }\n"
"  if (l == 0) part[get_group_id(0)] = sh[0];\n"
"}\n"
"\n"
"__kernel void k_fin_init(int ng, __global const double *part, __global double *s) {\n"
"  __local double sh[WG];\n"
"  int l = get_local_id(0); double t = 0.0;\n"
"  for (int k = l; k < ng; k += WG) t += part[k];\n"
"  sh[l] = t; barrier(CLK_LOCAL_MEM_FENCE);\n"
"  for (int st = WG >> 1; st > 0; st >>= 1) { if (l < st) sh[l] += sh[l + st]; barrier(CLK_LOCAL_MEM_FENCE); }\n"
"  if (l == 0) {\n"
"    double rr = sh[0];\n"
"    s[0] = 0.0; s[1] = 0.0; s[2] = rr; s[3] = 0.0; s[4] = sqrt(rr);\n"
"  }\n"
"}\n"
"\n"
"/* 3x3 node-block SELL SpMV: row i = FE node i, three components AoS at VST*node+d.    */\n"
"/* The nine entries of a block live in nine planes vb[t*tot + slot] (t = rowdof*3+    */\n"
"/* coldof) so every warp load is a contiguous BCS-lane read; neighbour offset (already  */\n"
"/* scaled by VST) at nbi[slot].                                                        */\n"
"#ifndef BCS\n"
"#define BCS 32\n"
"#endif\n"
"#ifndef VST\n"
"#define VST 3\n"
"#endif\n"
"__kernel void k_bpap64(int nk, int tot, __global const int * restrict so, __global const int * restrict sw,\n"
"                       __global const int * restrict nbi, __global const double * restrict vb,\n"
"                       __global const double * restrict p, __global double * restrict y,\n"
"                       __global double * restrict part) {\n"
"  __local double sh[WG];\n"
"  int i = get_global_id(0), l = get_local_id(0);\n"
"  double t = 0.0;\n"
"  if (i < nk) {\n"
"    int s = i / BCS, lane = i - s * BCS;\n"
"    int w = sw[s], base = so[s] + lane;\n"
"    double y0 = 0.0, y1 = 0.0, y2 = 0.0;\n"
"    #pragma unroll 4\n"
"    for (int j = 0; j < w; j++) {\n"
"      int slot = base + j * BCS;\n"
"      int q = nbi[slot];\n"
"      double x0 = p[q], x1 = p[q + 1], x2 = p[q + 2];\n"
"      y0 += vb[slot] * x0 + vb[tot + slot] * x1 + vb[2 * tot + slot] * x2;\n"
"      y1 += vb[3 * tot + slot] * x0 + vb[4 * tot + slot] * x1 + vb[5 * tot + slot] * x2;\n"
"      y2 += vb[6 * tot + slot] * x0 + vb[7 * tot + slot] * x1 + vb[8 * tot + slot] * x2;\n"
"    }\n"
"    int qi = i * VST;\n"
"    y[qi] = y0; y[qi + 1] = y1; y[qi + 2] = y2;\n"
"#if VST == 4\n"
"    y[qi + 3] = 0.0;\n"
"#endif\n"
"    t = p[qi] * y0 + p[qi + 1] * y1 + p[qi + 2] * y2;\n"
"  }\n"
"  sh[l] = t; barrier(CLK_LOCAL_MEM_FENCE);\n"
"  for (int st = WG >> 1; st > 0; st >>= 1) { if (l < st) sh[l] += sh[l + st]; barrier(CLK_LOCAL_MEM_FENCE); }\n"
"  if (l == 0) part[get_group_id(0)] = sh[0];\n"
"}\n"
"\n"
"/* Mixed-precision SpMV: float32 block values, float64 vectors and accumulators.     */\n"
"__kernel void k_bpap64m(int nk, int tot, __global const int * restrict so, __global const int * restrict sw,\n"
"                        __global const int * restrict nbi, __global const float * restrict vb,\n"
"                        __global const double * restrict p, __global double * restrict y,\n"
"                        __global double * restrict part) {\n"
"  __local double sh[WG];\n"
"  int i = get_global_id(0), l = get_local_id(0);\n"
"  double t = 0.0;\n"
"  if (i < nk) {\n"
"    int s = i / BCS, lane = i - s * BCS;\n"
"    int w = sw[s], base = so[s] + lane;\n"
"    double y0 = 0.0, y1 = 0.0, y2 = 0.0;\n"
"    #pragma unroll 4\n"
"    for (int j = 0; j < w; j++) {\n"
"      int slot = base + j * BCS;\n"
"      int q = nbi[slot];\n"
"      double x0 = p[q], x1 = p[q + 1], x2 = p[q + 2];\n"
"      y0 += (double)vb[slot] * x0 + (double)vb[tot + slot] * x1 + (double)vb[2 * tot + slot] * x2;\n"
"      y1 += (double)vb[3 * tot + slot] * x0 + (double)vb[4 * tot + slot] * x1 + (double)vb[5 * tot + slot] * x2;\n"
"      y2 += (double)vb[6 * tot + slot] * x0 + (double)vb[7 * tot + slot] * x1 + (double)vb[8 * tot + slot] * x2;\n"
"    }\n"
"    int qi = i * VST;\n"
"    y[qi] = y0; y[qi + 1] = y1; y[qi + 2] = y2;\n"
"#if VST == 4\n"
"    y[qi + 3] = 0.0;\n"
"#endif\n"
"    t = p[qi] * y0 + p[qi + 1] * y1 + p[qi + 2] * y2;\n"
"  }\n"
"  sh[l] = t; barrier(CLK_LOCAL_MEM_FENCE);\n"
"  for (int st = WG >> 1; st > 0; st >>= 1) { if (l < st) sh[l] += sh[l + st]; barrier(CLK_LOCAL_MEM_FENCE); }\n"
"  if (l == 0) part[get_group_id(0)] = sh[0];\n"
"}\n"
"/* ===== coarse-preconditioned (rigid-body modes) block CG kernels ===== */\n"
"#define NQ 6\n"
"#define S_ALPHA 0\n#define S_BETA 1\n#define S_RR 2\n#define S_PY 3\n#define S_BNORM 4\n#define S_Q 5\n#define S_RZ 11\n"
"__kernel void k_init_c(int n, int ng, __global double *x, __global const double *r, __global double *p,\n"
"                       __global const float *Q, __global double *part) {\n"
"  __local double sh[7 * WG];\n"
"  int i = get_global_id(0), l = get_local_id(0);\n"
"  double v0 = 0.0, v1 = 0.0, v2 = 0.0, v3 = 0.0, v4 = 0.0, v5 = 0.0, v6 = 0.0;\n"
"  if (i < n) {\n"
"    double ri = r[i]; x[i] = 0.0; p[i] = ri; v0 = ri * ri;\n"
"    v1 = (double)Q[i] * ri;\n"
"    v2 = (double)Q[n + i] * ri;\n"
"    v3 = (double)Q[2 * n + i] * ri;\n"
"    v4 = (double)Q[3 * n + i] * ri;\n"
"    v5 = (double)Q[4 * n + i] * ri;\n"
"    v6 = (double)Q[5 * n + i] * ri;\n"
"  }\n"
"  sh[l] = v0; sh[WG + l] = v1; sh[2 * WG + l] = v2; sh[3 * WG + l] = v3;\n"
"  sh[4 * WG + l] = v4; sh[5 * WG + l] = v5; sh[6 * WG + l] = v6;\n"
"  barrier(CLK_LOCAL_MEM_FENCE);\n"
"  for (int st = WG >> 1; st > 0; st >>= 1) {\n"
"    if (l < st) {\n"
"      sh[l] += sh[l + st]; sh[WG + l] += sh[WG + l + st]; sh[2 * WG + l] += sh[2 * WG + l + st];\n"
"      sh[3 * WG + l] += sh[3 * WG + l + st]; sh[4 * WG + l] += sh[4 * WG + l + st];\n"
"      sh[5 * WG + l] += sh[5 * WG + l + st]; sh[6 * WG + l] += sh[6 * WG + l + st];\n"
"    }\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"  }\n"
"  if (l == 0) {\n"
"    int g = get_group_id(0);\n"
"    part[g] = sh[0]; part[ng + g] = sh[WG]; part[2 * ng + g] = sh[2 * WG];\n"
"    part[3 * ng + g] = sh[3 * WG]; part[4 * ng + g] = sh[4 * WG];\n"
"    part[5 * ng + g] = sh[5 * WG]; part[6 * ng + g] = sh[6 * WG];\n"
"  }\n"
"}\n"
"__kernel void k_xr_c(int n, int ng, __global const double *s, __global double *x, __global double *r,\n"
"                     __global const double *p, __global const double *y, __global const float *Q,\n"
"                     __global double *part) {\n"
"  __local double sh[7 * WG];\n"
"  int i = get_global_id(0), l = get_local_id(0);\n"
"  double v0 = 0.0, v1 = 0.0, v2 = 0.0, v3 = 0.0, v4 = 0.0, v5 = 0.0, v6 = 0.0;\n"
"  if (i < n) {\n"
"    double a = s[S_ALPHA];\n"
"    double ri = r[i] - a * y[i];\n"
"    x[i] += a * p[i];\n"
"    r[i] = ri; v0 = ri * ri;\n"
"    v1 = (double)Q[i] * ri;\n"
"    v2 = (double)Q[n + i] * ri;\n"
"    v3 = (double)Q[2 * n + i] * ri;\n"
"    v4 = (double)Q[3 * n + i] * ri;\n"
"    v5 = (double)Q[4 * n + i] * ri;\n"
"    v6 = (double)Q[5 * n + i] * ri;\n"
"  }\n"
"  sh[l] = v0; sh[WG + l] = v1; sh[2 * WG + l] = v2; sh[3 * WG + l] = v3;\n"
"  sh[4 * WG + l] = v4; sh[5 * WG + l] = v5; sh[6 * WG + l] = v6;\n"
"  barrier(CLK_LOCAL_MEM_FENCE);\n"
"  for (int st = WG >> 1; st > 0; st >>= 1) {\n"
"    if (l < st) {\n"
"      sh[l] += sh[l + st]; sh[WG + l] += sh[WG + l + st]; sh[2 * WG + l] += sh[2 * WG + l + st];\n"
"      sh[3 * WG + l] += sh[3 * WG + l + st]; sh[4 * WG + l] += sh[4 * WG + l + st];\n"
"      sh[5 * WG + l] += sh[5 * WG + l + st]; sh[6 * WG + l] += sh[6 * WG + l + st];\n"
"    }\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"  }\n"
"  if (l == 0) {\n"
"    int g = get_group_id(0);\n"
"    part[g] = sh[0]; part[ng + g] = sh[WG]; part[2 * ng + g] = sh[2 * WG];\n"
"    part[3 * ng + g] = sh[3 * WG]; part[4 * ng + g] = sh[4 * WG];\n"
"    part[5 * ng + g] = sh[5 * WG]; part[6 * ng + g] = sh[6 * WG];\n"
"  }\n"
"}\n"
"__kernel void k_pz_c(int n, __global const double *s, __global const double *r, __global double *p,\n"
"                     __global const float *Q) {\n"
"  int i = get_global_id(0); if (i >= n) return;\n"
"  double v = r[i] + s[S_BETA] * p[i];\n"
"  v += (double)Q[i] * s[S_Q] + (double)Q[n + i] * s[S_Q + 1] + (double)Q[2 * n + i] * s[S_Q + 2];\n"
"  v += (double)Q[3 * n + i] * s[S_Q + 3] + (double)Q[4 * n + i] * s[S_Q + 4] + (double)Q[5 * n + i] * s[S_Q + 5];\n"
"  p[i] = v;\n"
"}\n"
"__kernel void k_fin_alpha_c(int ng, __global const double *part, __global double *s) {\n"
"  __local double sh[WG];\n"
"  int l = get_local_id(0); double t = 0.0;\n"
"  for (int k = l; k < ng; k += WG) t += part[k];\n"
"  sh[l] = t; barrier(CLK_LOCAL_MEM_FENCE);\n"
"  for (int st = WG >> 1; st > 0; st >>= 1) { if (l < st) sh[l] += sh[l + st]; barrier(CLK_LOCAL_MEM_FENCE); }\n"
"  if (l == 0) { double py = sh[0]; s[S_PY] = py; s[S_ALPHA] = (py > 0.0) ? s[S_RZ] / py : 0.0; }\n"
"}\n"
"__kernel void k_fin_rr_c(int ng, __global const double *part, __global const double *Kinv, __global double *s) {\n"
"  __local double sh[7 * WG];\n"
"  int l = get_local_id(0);\n"
"  double v0 = 0.0, v1 = 0.0, v2 = 0.0, v3 = 0.0, v4 = 0.0, v5 = 0.0, v6 = 0.0;\n"
"  for (int g = l; g < ng; g += WG) {\n"
"    v0 += part[g]; v1 += part[ng + g]; v2 += part[2 * ng + g]; v3 += part[3 * ng + g];\n"
"    v4 += part[4 * ng + g]; v5 += part[5 * ng + g]; v6 += part[6 * ng + g];\n"
"  }\n"
"  sh[l] = v0; sh[WG + l] = v1; sh[2 * WG + l] = v2; sh[3 * WG + l] = v3;\n"
"  sh[4 * WG + l] = v4; sh[5 * WG + l] = v5; sh[6 * WG + l] = v6;\n"
"  barrier(CLK_LOCAL_MEM_FENCE);\n"
"  for (int st = WG >> 1; st > 0; st >>= 1) {\n"
"    if (l < st) {\n"
"      sh[l] += sh[l + st]; sh[WG + l] += sh[WG + l + st]; sh[2 * WG + l] += sh[2 * WG + l + st];\n"
"      sh[3 * WG + l] += sh[3 * WG + l + st]; sh[4 * WG + l] += sh[4 * WG + l + st];\n"
"      sh[5 * WG + l] += sh[5 * WG + l + st]; sh[6 * WG + l] += sh[6 * WG + l + st];\n"
"    }\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"  }\n"
"  if (l == 0) {\n"
"    double rr = sh[0];\n"
"    double w0 = sh[WG], w1 = sh[2 * WG], w2 = sh[3 * WG], w3 = sh[4 * WG], w4 = sh[5 * WG], w5 = sh[6 * WG];\n"
"    double q0 = Kinv[0] * w0 + Kinv[1] * w1 + Kinv[2] * w2 + Kinv[3] * w3 + Kinv[4] * w4 + Kinv[5] * w5;\n"
"    double q1 = Kinv[6] * w0 + Kinv[7] * w1 + Kinv[8] * w2 + Kinv[9] * w3 + Kinv[10] * w4 + Kinv[11] * w5;\n"
"    double q2 = Kinv[12] * w0 + Kinv[13] * w1 + Kinv[14] * w2 + Kinv[15] * w3 + Kinv[16] * w4 + Kinv[17] * w5;\n"
"    double q3 = Kinv[18] * w0 + Kinv[19] * w1 + Kinv[20] * w2 + Kinv[21] * w3 + Kinv[22] * w4 + Kinv[23] * w5;\n"
"    double q4 = Kinv[24] * w0 + Kinv[25] * w1 + Kinv[26] * w2 + Kinv[27] * w3 + Kinv[28] * w4 + Kinv[29] * w5;\n"
"    double q5 = Kinv[30] * w0 + Kinv[31] * w1 + Kinv[32] * w2 + Kinv[33] * w3 + Kinv[34] * w4 + Kinv[35] * w5;\n"
"    double wq = w0 * q0 + w1 * q1 + w2 * q2 + w3 * q3 + w4 * q4 + w5 * q5;\n"
"    double rz = rr + wq;\n"
"    double old = s[S_RZ];\n"
"    s[S_BETA] = (rz > 0.0 && old > 0.0) ? rz / old : 0.0;\n"
"    s[S_RR] = rr;\n"
"    s[S_Q] = q0; s[S_Q + 1] = q1; s[S_Q + 2] = q2; s[S_Q + 3] = q3; s[S_Q + 4] = q4; s[S_Q + 5] = q5;\n"
"    s[S_RZ] = rz;\n"
"  }\n"
"}\n"
"__kernel void k_fin_init_c(int ng, __global const double *part, __global const double *Kinv, __global double *s) {\n"
"  __local double sh[7 * WG];\n"
"  int l = get_local_id(0);\n"
"  double v0 = 0.0, v1 = 0.0, v2 = 0.0, v3 = 0.0, v4 = 0.0, v5 = 0.0, v6 = 0.0;\n"
"  for (int g = l; g < ng; g += WG) {\n"
"    v0 += part[g]; v1 += part[ng + g]; v2 += part[2 * ng + g]; v3 += part[3 * ng + g];\n"
"    v4 += part[4 * ng + g]; v5 += part[5 * ng + g]; v6 += part[6 * ng + g];\n"
"  }\n"
"  sh[l] = v0; sh[WG + l] = v1; sh[2 * WG + l] = v2; sh[3 * WG + l] = v3;\n"
"  sh[4 * WG + l] = v4; sh[5 * WG + l] = v5; sh[6 * WG + l] = v6;\n"
"  barrier(CLK_LOCAL_MEM_FENCE);\n"
"  for (int st = WG >> 1; st > 0; st >>= 1) {\n"
"    if (l < st) {\n"
"      sh[l] += sh[l + st]; sh[WG + l] += sh[WG + l + st]; sh[2 * WG + l] += sh[2 * WG + l + st];\n"
"      sh[3 * WG + l] += sh[3 * WG + l + st]; sh[4 * WG + l] += sh[4 * WG + l + st];\n"
"      sh[5 * WG + l] += sh[5 * WG + l + st]; sh[6 * WG + l] += sh[6 * WG + l + st];\n"
"    }\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"  }\n"
"  if (l == 0) {\n"
"    double rr = sh[0];\n"
"    double w0 = sh[WG], w1 = sh[2 * WG], w2 = sh[3 * WG], w3 = sh[4 * WG], w4 = sh[5 * WG], w5 = sh[6 * WG];\n"
"    double q0 = Kinv[0] * w0 + Kinv[1] * w1 + Kinv[2] * w2 + Kinv[3] * w3 + Kinv[4] * w4 + Kinv[5] * w5;\n"
"    double q1 = Kinv[6] * w0 + Kinv[7] * w1 + Kinv[8] * w2 + Kinv[9] * w3 + Kinv[10] * w4 + Kinv[11] * w5;\n"
"    double q2 = Kinv[12] * w0 + Kinv[13] * w1 + Kinv[14] * w2 + Kinv[15] * w3 + Kinv[16] * w4 + Kinv[17] * w5;\n"
"    double q3 = Kinv[18] * w0 + Kinv[19] * w1 + Kinv[20] * w2 + Kinv[21] * w3 + Kinv[22] * w4 + Kinv[23] * w5;\n"
"    double q4 = Kinv[24] * w0 + Kinv[25] * w1 + Kinv[26] * w2 + Kinv[27] * w3 + Kinv[28] * w4 + Kinv[29] * w5;\n"
"    double q5 = Kinv[30] * w0 + Kinv[31] * w1 + Kinv[32] * w2 + Kinv[33] * w3 + Kinv[34] * w4 + Kinv[35] * w5;\n"
"    double wq = w0 * q0 + w1 * q1 + w2 * q2 + w3 * q3 + w4 * q4 + w5 * q5;\n"
"    double rz = rr + wq;\n"
"    s[S_ALPHA] = 0.0; s[S_BETA] = 0.0; s[S_RR] = rr; s[S_PY] = 0.0; s[S_BNORM] = sqrt(rr);\n"
"    s[S_Q] = q0; s[S_Q + 1] = q1; s[S_Q + 2] = q2; s[S_Q + 3] = q3; s[S_Q + 4] = q4; s[S_Q + 5] = q5;\n"
"    s[S_RZ] = rz;\n"
"  }\n"
"}\n";

/* =====================================================================================
   OpenCL device state
   ===================================================================================== */
typedef struct {
  int state; /* 0 = untried, 1 = ready, -1 = unavailable */
  void *lib;
  fn_clGetPlatformIDs p_clGetPlatformIDs;
  fn_clGetDeviceIDs p_clGetDeviceIDs;
  fn_clGetDeviceInfo p_clGetDeviceInfo;
  fn_clCreateContext p_clCreateContext;
  fn_clCreateCommandQueue p_clCreateCommandQueue;
  fn_clCreateProgramWithSource p_clCreateProgramWithSource;
  fn_clBuildProgram p_clBuildProgram;
  fn_clGetProgramBuildInfo p_clGetProgramBuildInfo;
  fn_clCreateKernel p_clCreateKernel;
  fn_clSetKernelArg p_clSetKernelArg;
  fn_clCreateBuffer p_clCreateBuffer;
  fn_clReleaseMemObject p_clReleaseMemObject;
  fn_clEnqueueWriteBuffer p_clEnqueueWriteBuffer;
  fn_clEnqueueReadBuffer p_clEnqueueReadBuffer;
  fn_clEnqueueNDRangeKernel p_clEnqueueNDRangeKernel;
  fn_clFinish p_clFinish;
  fn_clReleaseKernel p_clReleaseKernel;
  cl_platform_id plat;
  cl_device_id dev;
  cl_context ctx;
  cl_command_queue q;
  cl_program prog;
  cl_kernel k_pap64, k_pap32, k_bpap64, k_fin_alpha, k_xr, k_fin_rr, k_pz, k_init, k_fin_init;
  cl_kernel k_init_c, k_xr_c, k_pz_c, k_fin_alpha_c, k_fin_rr_c, k_fin_init_c;
  cl_kernel k_bpap64m;
  /* lazy float32 program (CCX_GPU_PREC=1 pure-FP32 comparison path) */
  int f32_state;
  cl_program prog_f32;
  cl_kernel fk_bpap64, fk_fin_alpha, fk_xr, fk_fin_rr, fk_pz, fk_init, fk_fin_init;
  cl_kernel fk_init_c, fk_xr_c, fk_pz_c, fk_fin_alpha_c, fk_fin_rr_c, fk_fin_init_c;
  char devname[256];
  char devver[128];
  cl_uint cu;
  cl_ulong globmem, maxalloc;
  int fp64;
  /* persistent device buffers, grown on demand */
  cl_mem d_so, d_sw, d_nbi, d_val64, d_val32;
  cl_mem d_x, d_r, d_p, d_y, d_prr, d_state;
  cl_mem d_q, d_kinv;
  cl_mem d_val32b;
  cl_mem d_xf, d_rf, d_pf, d_yf, d_prrf, d_statef, d_kinvf;
  size_t c_so, c_sw, c_nbi, c_val64, c_val32;
  size_t c_x, c_r, c_p, c_y, c_prr, c_state;
  size_t c_q, c_kinv;
  size_t c_val32b, c_xf, c_rf, c_pf, c_yf, c_prrf, c_statef, c_kinvf;
} OclState;

static OclState g_ocl = {0};

static int ocl_ensure_buf(cl_mem *buf, size_t *cap, size_t bytes) {
  cl_int err = CL_SUCCESS;
  if (*buf && *cap >= bytes) return 1;
  if (*buf) { g_ocl.p_clReleaseMemObject(*buf); *buf = NULL; *cap = 0; }
  if (bytes < 64) bytes = 64;
  *buf = g_ocl.p_clCreateBuffer(g_ocl.ctx, CL_MEM_READ_WRITE, bytes, NULL, &err);
  if (!*buf || err != CL_SUCCESS) { *buf = NULL; return 0; }
  *cap = bytes;
  return 1;
}

static int ocl_init(void) {
  if (g_ocl.state != 0) return (g_ocl.state == 1);
  g_ocl.state = -1;

  const char *disable = getenv("CCX_NO_GPU");
  if (disable && atoi(disable) != 0) return 0;

  g_ocl.lib = ocl_open_lib();
  if (!g_ocl.lib) return 0;

#define OCL_LOAD(field, sym) \
  g_ocl.p_##field = (fn_##field)ocl_get_sym(g_ocl.lib, sym); \
  if (!g_ocl.p_##field) return 0;
  OCL_LOAD(clGetPlatformIDs, "clGetPlatformIDs");
  OCL_LOAD(clGetDeviceIDs, "clGetDeviceIDs");
  OCL_LOAD(clGetDeviceInfo, "clGetDeviceInfo");
  OCL_LOAD(clCreateContext, "clCreateContext");
  OCL_LOAD(clCreateCommandQueue, "clCreateCommandQueue");
  OCL_LOAD(clCreateProgramWithSource, "clCreateProgramWithSource");
  OCL_LOAD(clBuildProgram, "clBuildProgram");
  OCL_LOAD(clGetProgramBuildInfo, "clGetProgramBuildInfo");
  OCL_LOAD(clCreateKernel, "clCreateKernel");
  OCL_LOAD(clSetKernelArg, "clSetKernelArg");
  OCL_LOAD(clCreateBuffer, "clCreateBuffer");
  OCL_LOAD(clReleaseMemObject, "clReleaseMemObject");
  OCL_LOAD(clEnqueueWriteBuffer, "clEnqueueWriteBuffer");
  OCL_LOAD(clEnqueueReadBuffer, "clEnqueueReadBuffer");
  OCL_LOAD(clEnqueueNDRangeKernel, "clEnqueueNDRangeKernel");
  OCL_LOAD(clFinish, "clFinish");
  OCL_LOAD(clReleaseKernel, "clReleaseKernel");
#undef OCL_LOAD

  cl_uint nplat = 0;
  if (g_ocl.p_clGetPlatformIDs(0, NULL, &nplat) != CL_SUCCESS || nplat == 0) return 0;
  cl_platform_id plats[16];
  if (nplat > 16) nplat = 16;
  if (g_ocl.p_clGetPlatformIDs(nplat, plats, &nplat) != CL_SUCCESS) return 0;

  const char *prefer = getenv("CCX_GPU_DEVICE");
  cl_device_id best = NULL;
  cl_uint best_cu = 0;
  for (cl_uint p = 0; p < nplat; p++) {
    cl_uint ndev = 0;
    if (g_ocl.p_clGetDeviceIDs(plats[p], CL_DEVICE_TYPE_GPU, 0, NULL, &ndev) != CL_SUCCESS || ndev == 0)
      continue;
    if (ndev > 64) ndev = 64;
    cl_device_id devs[64];
    if (g_ocl.p_clGetDeviceIDs(plats[p], CL_DEVICE_TYPE_GPU, ndev, devs, &ndev) != CL_SUCCESS) continue;
    for (cl_uint d = 0; d < ndev; d++) {
      char name[256];
      name[0] = '\0';
      g_ocl.p_clGetDeviceInfo(devs[d], CL_DEVICE_NAME, sizeof(name), name, NULL);
      cl_uint cu = 0;
      g_ocl.p_clGetDeviceInfo(devs[d], CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(cu), &cu, NULL);
      int match = (!prefer || !prefer[0] || strstr(name, prefer) != NULL);
      if (match && (!best || cu > best_cu)) { best = devs[d]; best_cu = cu; }
    }
  }
  if (!best) return 0;
  g_ocl.dev = best;
  g_ocl.plat = NULL;
  g_ocl.devname[0] = '\0';
  g_ocl.p_clGetDeviceInfo(best, CL_DEVICE_NAME, sizeof(g_ocl.devname), g_ocl.devname, NULL);
  g_ocl.p_clGetDeviceInfo(best, CL_DEVICE_VERSION, sizeof(g_ocl.devver), g_ocl.devver, NULL);
  g_ocl.p_clGetDeviceInfo(best, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(g_ocl.cu), &g_ocl.cu, NULL);
  g_ocl.p_clGetDeviceInfo(best, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(g_ocl.globmem), &g_ocl.globmem, NULL);
  g_ocl.p_clGetDeviceInfo(best, CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof(g_ocl.maxalloc), &g_ocl.maxalloc, NULL);
  char ext[4096];
  ext[0] = '\0';
  g_ocl.p_clGetDeviceInfo(best, CL_DEVICE_EXTENSIONS, sizeof(ext), ext, NULL);
  cl_ulong fpcfg = 0;
  g_ocl.p_clGetDeviceInfo(best, CL_DEVICE_DOUBLE_FP_CONFIG, sizeof(fpcfg), &fpcfg, NULL);
  g_ocl.fp64 = (strstr(ext, "cl_khr_fp64") != NULL) || (fpcfg != 0);
  if (!g_ocl.fp64) return 0;

  cl_int err = CL_SUCCESS;
  g_ocl.ctx = g_ocl.p_clCreateContext(NULL, 1, &best, NULL, NULL, &err);
  if (!g_ocl.ctx || err != CL_SUCCESS) return 0;
  g_ocl.q = g_ocl.p_clCreateCommandQueue(g_ocl.ctx, best, 0, &err);
  if (!g_ocl.q || err != CL_SUCCESS) return 0;
  g_ocl.prog = g_ocl.p_clCreateProgramWithSource(g_ocl.ctx, 1, &ocl_kernel_src, NULL, &err);
  if (!g_ocl.prog || err != CL_SUCCESS) return 0;
  {
    char build_opts[64];
    snprintf(build_opts, sizeof(build_opts), "-DBCS=%d -DVST=%d", BLOCK_CS, VEC_STRIDE);
    err = g_ocl.p_clBuildProgram(g_ocl.prog, 1, &best, build_opts, NULL, NULL);
  }
  if (err != CL_SUCCESS) {
    char log[8192];
    size_t len = 0;
    log[0] = '\0';
    if (g_ocl.p_clGetProgramBuildInfo)
      g_ocl.p_clGetProgramBuildInfo(g_ocl.prog, best, CL_PROGRAM_BUILD_LOG, sizeof(log) - 1, log, &len);
    fprintf(stderr, "[GPU] OpenCL kernel build failed (%d): %s\n", err, log);
    return 0;
  }
  g_ocl.k_pap64 = g_ocl.p_clCreateKernel(g_ocl.prog, "k_pap64", &err);
  g_ocl.k_pap32 = g_ocl.p_clCreateKernel(g_ocl.prog, "k_pap32", &err);
  g_ocl.k_bpap64 = g_ocl.p_clCreateKernel(g_ocl.prog, "k_bpap64", &err);
  g_ocl.k_fin_alpha = g_ocl.p_clCreateKernel(g_ocl.prog, "k_fin_alpha", &err);
  g_ocl.k_xr = g_ocl.p_clCreateKernel(g_ocl.prog, "k_xr", &err);
  g_ocl.k_fin_rr = g_ocl.p_clCreateKernel(g_ocl.prog, "k_fin_rr", &err);
  g_ocl.k_pz = g_ocl.p_clCreateKernel(g_ocl.prog, "k_pz", &err);
  g_ocl.k_init = g_ocl.p_clCreateKernel(g_ocl.prog, "k_init", &err);
  g_ocl.k_fin_init = g_ocl.p_clCreateKernel(g_ocl.prog, "k_fin_init", &err);
  g_ocl.k_init_c = g_ocl.p_clCreateKernel(g_ocl.prog, "k_init_c", &err);
  g_ocl.k_xr_c = g_ocl.p_clCreateKernel(g_ocl.prog, "k_xr_c", &err);
  g_ocl.k_pz_c = g_ocl.p_clCreateKernel(g_ocl.prog, "k_pz_c", &err);
  g_ocl.k_fin_alpha_c = g_ocl.p_clCreateKernel(g_ocl.prog, "k_fin_alpha_c", &err);
  g_ocl.k_fin_rr_c = g_ocl.p_clCreateKernel(g_ocl.prog, "k_fin_rr_c", &err);
  g_ocl.k_fin_init_c = g_ocl.p_clCreateKernel(g_ocl.prog, "k_fin_init_c", &err);
  g_ocl.k_bpap64m = g_ocl.p_clCreateKernel(g_ocl.prog, "k_bpap64m", &err);
  if (!g_ocl.k_pap64 || !g_ocl.k_pap32 || !g_ocl.k_bpap64 || !g_ocl.k_fin_alpha || !g_ocl.k_xr ||
      !g_ocl.k_fin_rr || !g_ocl.k_pz || !g_ocl.k_init || !g_ocl.k_fin_init ||
      !g_ocl.k_init_c || !g_ocl.k_xr_c || !g_ocl.k_pz_c || !g_ocl.k_fin_alpha_c ||
      !g_ocl.k_fin_rr_c || !g_ocl.k_fin_init_c || !g_ocl.k_bpap64m)
    return 0;
  g_ocl.state = 1;
  return 1;
}

static int ocl_init_f32(void) {
  OclState *o = &g_ocl;
  if (o->f32_state != 0) return (o->f32_state == 1);
  o->f32_state = -1;
  if (o->state != 1) return 0;
  cl_int err = CL_SUCCESS;
  o->prog_f32 = o->p_clCreateProgramWithSource(o->ctx, 1, &ocl_kernel_src_f32, NULL, &err);
  if (!o->prog_f32 || err != CL_SUCCESS) return 0;
  char build_opts[64];
  snprintf(build_opts, sizeof(build_opts), "-DBCS=%d -DVST=%d", BLOCK_CS, VEC_STRIDE);
  err = o->p_clBuildProgram(o->prog_f32, 1, &o->dev, build_opts, NULL, NULL);
  if (err != CL_SUCCESS) return 0;
  o->fk_bpap64 = o->p_clCreateKernel(o->prog_f32, "fk_bpap64", &err);
  o->fk_fin_alpha = o->p_clCreateKernel(o->prog_f32, "fk_fin_alpha", &err);
  o->fk_xr = o->p_clCreateKernel(o->prog_f32, "fk_xr", &err);
  o->fk_fin_rr = o->p_clCreateKernel(o->prog_f32, "fk_fin_rr", &err);
  o->fk_pz = o->p_clCreateKernel(o->prog_f32, "fk_pz", &err);
  o->fk_init = o->p_clCreateKernel(o->prog_f32, "fk_init", &err);
  o->fk_fin_init = o->p_clCreateKernel(o->prog_f32, "fk_fin_init", &err);
  o->fk_init_c = o->p_clCreateKernel(o->prog_f32, "fk_init_c", &err);
  o->fk_xr_c = o->p_clCreateKernel(o->prog_f32, "fk_xr_c", &err);
  o->fk_pz_c = o->p_clCreateKernel(o->prog_f32, "fk_pz_c", &err);
  o->fk_fin_alpha_c = o->p_clCreateKernel(o->prog_f32, "fk_fin_alpha_c", &err);
  o->fk_fin_rr_c = o->p_clCreateKernel(o->prog_f32, "fk_fin_rr_c", &err);
  o->fk_fin_init_c = o->p_clCreateKernel(o->prog_f32, "fk_fin_init_c", &err);
  if (!o->fk_bpap64 || !o->fk_fin_alpha || !o->fk_xr || !o->fk_fin_rr || !o->fk_pz ||
      !o->fk_init || !o->fk_fin_init || !o->fk_init_c || !o->fk_xr_c || !o->fk_pz_c ||
      !o->fk_fin_alpha_c || !o->fk_fin_rr_c || !o->fk_fin_init_c)
    return 0;
  o->f32_state = 1;
  return 1;
}

/* =====================================================================================
   CPU fallback: lock-free parallel O(nzs) CSR builder + OpenMP Jacobi-scaled CG
   ===================================================================================== */
typedef struct {
  volatile int count;
  volatile int sense;
} SpinBarrier;

static inline void spin_barrier_wait(SpinBarrier *b, int nthreads, int *local_sense) {
  int s = !(*local_sense);
  *local_sense = s;
  if (__atomic_add_fetch(&b->count, 1, __ATOMIC_ACQ_REL) == nthreads) {
    __atomic_store_n(&b->count, 0, __ATOMIC_RELAXED);
    __atomic_store_n(&b->sense, s, __ATOMIC_RELEASE);
  } else {
    int spins = 0;
    while (__atomic_load_n(&b->sense, __ATOMIC_ACQUIRE) != s) {
#ifdef _WIN32
      if (++spins < 2000) {
        _mm_pause();
      } else {
        SwitchToThread();
        spins = 0;
      }
#endif
    }
  }
}

/* Full symmetric diagonally-scaled CSR matrix A_scaled = D * A * D (D = diag(d_scale)).
   Row layout: [upper entries ascending][diagonal][lower entries] (not sorted overall). */
static void build_scaled_full_csr(const double *ad, const double *au, const ITG *icol, const ITG *irow,
                                  ITG neq, ITG nzs, int nthreads,
                                  double *d_scale, int *row_ptr, int *col_idx, double *val_f64) {
  (void)ad; /* d_scale was already computed by the caller */
  ITG *col_offset = NULL;
  int *thread_counts = NULL;
  NNEW(col_offset, ITG, neq + 1);
  NNEW(thread_counts, int, (size_t)nthreads * (size_t)neq);

  col_offset[0] = 0;
  for (ITG i = 0; i < neq; i++) col_offset[i + 1] = col_offset[i] + icol[i];

  /* Pass 1: each thread counts the entries of its column chunk per row */
  #pragma omp parallel num_threads(nthreads)
  {
    int tid = omp_get_thread_num();
    ITG c_start = ((ITG)tid * neq) / nthreads;
    ITG c_end = ((ITG)(tid + 1) * neq) / nthreads;
    int *my_counts = &thread_counts[(size_t)tid * (size_t)neq];
    ITG k_start = col_offset[c_start];
    ITG k_end = col_offset[c_end];
    for (ITG k = k_start; k < k_end; k++) my_counts[irow[k] - 1]++;
  }

  /* Row lengths and per-thread write cursors */
  #pragma omp parallel for schedule(static) num_threads(nthreads)
  for (ITG r = 0; r < neq; r++) {
    int sum = 0;
    for (int t = 0; t < nthreads; t++) {
      int c = thread_counts[(size_t)t * (size_t)neq + r];
      thread_counts[(size_t)t * (size_t)neq + r] = sum;
      sum += c;
    }
    row_ptr[r + 1] = sum + 1 + (int)icol[r];
  }
  row_ptr[0] = 0;
  for (ITG r = 0; r < neq; r++) row_ptr[r + 1] += row_ptr[r];

  /* Pass 2: scatter the scaled values */
  #pragma omp parallel num_threads(nthreads)
  {
    int tid = omp_get_thread_num();
    ITG c_start = ((ITG)tid * neq) / nthreads;
    ITG c_end = ((ITG)(tid + 1) * neq) / nthreads;
    int *my_offsets = &thread_counts[(size_t)tid * (size_t)neq];
    for (ITG c = c_start; c < c_end; c++) {
      int u_pos = (row_ptr[c + 1] - (int)icol[c]) - 1;
      double diag_v = (ad[c] >= 0.0) ? 1.0 : -1.0;
      col_idx[u_pos] = (int)c;
      val_f64[u_pos] = diag_v;
      u_pos++;
      ITG kstart = col_offset[c];
      ITG kend = col_offset[c + 1];
      double dc = d_scale[c];
      for (ITG k = kstart; k < kend; k++) {
        ITG r = irow[k] - 1;
        double v = au[k] * dc * d_scale[r];
        col_idx[u_pos] = (int)r;
        val_f64[u_pos] = v;
        u_pos++;
        int l_pos = row_ptr[r] + (my_offsets[r]++);
        col_idx[l_pos] = (int)c;
        val_f64[l_pos] = v;
      }
    }
  }
  SFREE(col_offset);
  SFREE(thread_counts);
}

/* Load-balanced multi-threaded OpenMP full-CSR CG (CPU fallback) */
static int solve_cg_cpu_omp(int n, int nnz, const int *row_ptr, const int *col_idx,
                            const double *val_f64, const double *b_scaled, double *x_scaled,
                            double tol_limit, ITG max_iter, ITG *out_iter,
                            double *out_rr, int nthreads) {
  double *r = NULL, *p = NULL, *z = NULL;
  int *t_row_start = NULL;
  double *t_red = NULL;
  NNEW(r, double, n);
  NNEW(p, double, n);
  NNEW(z, double, n);
  NNEW(t_row_start, int, nthreads + 1);
  NNEW(t_red, double, (size_t)nthreads * 16);

  t_row_start[0] = 0;
  t_row_start[nthreads] = n;
  for (int t = 1; t < nthreads; t++) {
    int target_nnz = (int)(((long long)t * nnz) / nthreads);
    int lo = 0, hi = n;
    while (lo < hi) {
      int mid = (lo + hi) >> 1;
      if (row_ptr[mid] < target_nnz) lo = mid + 1;
      else hi = mid;
    }
    t_row_start[t] = lo;
  }

  double rr_init = 0.0;
  #pragma omp parallel for reduction(+:rr_init) schedule(static) num_threads(nthreads)
  for (int i = 0; i < n; i++) {
    x_scaled[i] = 0.0;
    double bi = b_scaled[i];
    r[i] = bi;
    p[i] = bi;
    rr_init += bi * bi;
  }

  ITG total_iters = 0;
  double final_rr = rr_init;
  SpinBarrier bar = { 0, 0 };

  #pragma omp parallel num_threads(nthreads)
  {
    int tid = omp_get_thread_num();
    int local_sense = 0;
    int rb = t_row_start[tid];
    int re = t_row_start[tid + 1];
    int vb = (int)(((long long)tid * n) / nthreads);
    int ve = (int)(((long long)(tid + 1) * n) / nthreads);
    double rr = rr_init;

    for (ITG k = 1; k <= max_iter; k++) {
      double local_pz = 0.0;
      for (int i = rb; i < re; i++) {
        int kstart = row_ptr[i], kend = row_ptr[i + 1];
        double sum = 0.0;
        for (int jj = kstart; jj < kend; jj++) sum += val_f64[jj] * p[col_idx[jj]];
        z[i] = sum;
        local_pz += p[i] * sum;
      }
      t_red[tid * 16 + 0] = local_pz;
      spin_barrier_wait(&bar, nthreads, &local_sense);

      double pz = 0.0;
      for (int t = 0; t < nthreads; t++) pz += t_red[t * 16 + 0];
      if (pz == 0.0) {
        if (tid == 0) { total_iters = k; final_rr = rr; }
        break;
      }
      double qk = rr / pz;

      double local_rr = 0.0, local_ram = 0.0;
      for (int i = vb; i < ve; i++) {
        x_scaled[i] += qk * p[i];
        double ri = r[i] - qk * z[i];
        r[i] = ri;
        local_rr += ri * ri;
        double ari = fabs(ri);
        if (ari > local_ram) local_ram = ari;
      }
      t_red[tid * 16 + 1] = local_rr;
      t_red[tid * 16 + 2] = local_ram;
      spin_barrier_wait(&bar, nthreads, &local_sense);

      double rr_new = 0.0, ram = 0.0;
      for (int t = 0; t < nthreads; t++) {
        rr_new += t_red[t * 16 + 1];
        double tr = t_red[t * 16 + 2];
        if (tr > ram) ram = tr;
      }
      if (ram <= tol_limit) {
        if (tid == 0) { total_iters = k; final_rr = rr_new; }
        break;
      }
      double ekm1 = rr_new / rr;
      rr = rr_new;
      for (int i = vb; i < ve; i++) p[i] = r[i] + ekm1 * p[i];
      spin_barrier_wait(&bar, nthreads, &local_sense);
    }
  }

  SFREE(t_red);
  SFREE(t_row_start);
  SFREE(r);
  SFREE(p);
  SFREE(z);
  *out_iter = total_iters;
  *out_rr = final_rr;
  return 0;
}

/* =====================================================================================
   SELL-32 conversion (CSR -> sliced ELL, slot 0 = diagonal, zero padded slots)
   ===================================================================================== */
typedef struct {
  int ns, tot;
  int *so, *sw, *nbi;
  double *v64;
  float *v32;
} SellMatrix;

static int build_sell32(int n, const int *row_ptr, const int *col_idx, const double *val64,
                        int use_fp32, SellMatrix *S, int nthreads) {
  int ns = (n + SELL_CS - 1) / SELL_CS;
  int *sw = (int *)calloc((size_t)ns, sizeof(int));
  int *so = (int *)malloc((size_t)ns * sizeof(int));
  if (!sw || !so) { free(sw); free(so); return 0; }
  for (int i = 0; i < n; i++) {
    int s = i >> 5;
    int len = row_ptr[i + 1] - row_ptr[i];
    if (len > sw[s]) sw[s] = len;
  }
  long long totll = 0;
  for (int s = 0; s < ns; s++) {
    so[s] = (int)totll;
    totll += (long long)sw[s] * SELL_CS;
  }
  if (totll > 2147480000LL) { free(sw); free(so); return 0; }
  int tot = (int)totll;
  int *nbi = (int *)calloc((size_t)tot, sizeof(int));
  double *v64 = (double *)calloc((size_t)tot, sizeof(double));
  float *v32 = use_fp32 ? (float *)calloc((size_t)tot, sizeof(float)) : NULL;
  if (!nbi || !v64 || (use_fp32 && !v32)) {
    free(sw); free(so); free(nbi); free(v64); free(v32);
    return 0;
  }
  #pragma omp parallel for schedule(static) num_threads(nthreads)
  for (int i = 0; i < n; i++) {
    int s = i >> 5, lane = i & 31;
    int base = so[s] + lane;
    int k0 = row_ptr[i], k1 = row_ptr[i + 1];
    int dpos = -1;
    for (int k = k0; k < k1; k++) { if (col_idx[k] == i) { dpos = k; break; } }
    if (dpos < 0) continue; /* cannot happen for the matrix built above */
    nbi[base] = i;
    v64[base] = val64[dpos];
    if (use_fp32) v32[base] = (float)val64[dpos];
    int jj = 1;
    for (int k = k0; k < k1; k++) {
      if (k == dpos) continue;
      int slot = base + (jj << 5);
      nbi[slot] = col_idx[k];
      v64[slot] = val64[k];
      if (use_fp32) v32[slot] = (float)val64[k];
      jj++;
    }
  }
  S->ns = ns; S->tot = tot; S->so = so; S->sw = sw; S->nbi = nbi; S->v64 = v64; S->v32 = v32;
  return 1;
}

static void free_sell32(SellMatrix *S) {
  free(S->so); free(S->sw); free(S->nbi); free(S->v64); free(S->v32);
  memset(S, 0, sizeof(*S));
}

/* =====================================================================================
   3x3 node-block (BSR) layout.
   Every FE node owns 3 consecutive expanded equations (3*node + 0..2, components x,y,z).
   Missing (constrained / MPC) equations are padded with identity rows (diag 1, rhs 0),
   so the expanded system is 3*nk x 3*nk and every node-node coupling is a dense 3x3 block.
   A block slot costs 9 doubles + 1 int32 = 76 B against 9*(8+4) = 108 B in the scalar SELL
   layout (-30 % bytes) and one neighbour gather serves all three components.
   ===================================================================================== */
typedef struct {
  int ns, tot, nb, nk, nfull;
  int *so, *sw, *nbi;
  double *v;  /* nine planes of tot doubles: v[t*tot + slot] */
} BlockSell;

static void free_block_sell(BlockSell *B) {
  free(B->so); free(B->sw); free(B->nbi); free(B->v);
  memset(B, 0, sizeof(*B));
}

/* Build eq -> (node, dir) and (node, dir) -> eq maps from CalculiX nactdof.
   nactdof is indexed [mt*node + j], j=1..3 are x,y,z (j=0 is temperature).
   Returns 1 only if every one of the neq equations maps to exactly one (node, dir 0..2)
   and no dof beyond the three mechanical ones is active. */
static int make_node_map(const ITG *nactdof, ITG nk, ITG mt, ITG neq,
                         int *eq_node, int *eq_dir, int *node_eq, int *nfull_out) {
  if (!nactdof || nk <= 0 || mt < 4) return 0;
  if ((long long)nk * 3 > 2147480000LL) return 0;
  int nfull = (int)(3 * (long long)nk);
  /* The arrays arrive zeroed (NNEW): node_eq stores eq+1 (0 = inactive dof),
     eq_node stores node+1 (0 = unset), eq_dir stores the direction 0..2. */
  ITG count = 0, last_max = 0;
  for (ITG n = 0; n < nk; n++) {
    const ITG *row = nactdof + (size_t)mt * (size_t)n;
    ITG nmin = 0, nmax = 0;
    for (int d = 0; d < 3; d++) {
      ITG e = row[d + 1];
      if (e > 0) {
        if (e > neq) return 0;
        if (node_eq[3 * n + d] != 0 || eq_node[e - 1] != 0) return 0;
        node_eq[3 * n + d] = (int)e;
        eq_node[e - 1] = (int)(n + 1);
        eq_dir[e - 1] = d;
        count++;
        if (nmin == 0 || e < nmin) nmin = e;
        if (e > nmax) nmax = e;
      }
    }
    if (nmin > 0) {
      /* equation numbers must be block-monotone in node order (direct builder relies on it) */
      if (nmin <= last_max) return 0;
      last_max = nmax;
    }
    for (ITG j = 4; j < mt; j++) {
      if (row[j] > 0) return 0;
    }
  }
  if (count != neq) return 0;
  *nfull_out = nfull;
  return 1;
}

/* =====================================================================================
   Rigid-body-mode coarse preconditioner for the block path.

   The plain diagonal-scaled system (As = D A D) converges slowly on elasticity problems
   because of the near-null rigid-body modes.  Six physical rigid modes (3 translations,
   3 rotations about the coordinate centroid) mapped into the scaled coordinates
   x = D^{-1} u, orthonormalised and stored as float32 vectors Q (6 x nvec), define an
   additive low-rank SPD preconditioner  z = r + Q K^{-1} Q^T r  with K = Q^T As Q.
   PCG then needs ~20 % fewer iterations at ~3 % extra vector traffic (Q read twice per
   iteration).  K must be built from the same float32-rounded Q used by the kernels so
   that the preconditioner stays SPD; it is computed on the GPU with six block SpMVs
   during setup and inverted with a 6x6 Cholesky (any failure disables the coarse
   correction and leaves the plain PCG path untouched).
   ===================================================================================== */
static double par_dot(const double *a, const double *b, int n, int nthreads) {
  double s = 0.0;
  #pragma omp parallel for reduction(+:s) schedule(static) num_threads(nthreads)
  for (int i = 0; i < n; i++) s += a[i] * b[i];
  return s;
}

static void par_sub_mul(double *y, const double *x, double a, int n, int nthreads) {
  #pragma omp parallel for schedule(static) num_threads(nthreads)
  for (int i = 0; i < n; i++) y[i] -= a * x[i];
}

static int build_rigid_modes(const double *co, const int *node_eq, const double *d_scale,
                             int nk, int nthreads, double *Qd, float *Qf, int active[COARSE_NQ]) {
  if (!co || nk <= 0) return 0;
  int nvec = nk * VEC_STRIDE;
  double cx = 0.0, cy = 0.0, cz = 0.0;
  #pragma omp parallel for reduction(+:cx,cy,cz) schedule(static) num_threads(nthreads)
  for (int n = 0; n < nk; n++) {
    cx += co[3 * n]; cy += co[3 * n + 1]; cz += co[3 * n + 2];
  }
  cx /= (double)nk; cy /= (double)nk; cz /= (double)nk;
  memset(Qd, 0, (size_t)COARSE_NQ * (size_t)nvec * sizeof(double));
  #pragma omp parallel for schedule(static) num_threads(nthreads)
  for (int n = 0; n < nk; n++) {
    double rx = co[3 * n] - cx, ry = co[3 * n + 1] - cy, rz = co[3 * n + 2] - cz;
    int base = VEC_STRIDE * n;
    for (int d = 0; d < 3; d++) {
      int e1 = node_eq[3 * n + d];
      if (e1 == 0) continue;              /* constrained / MPC dof: zero in the modes */
      double inv = 1.0 / d_scale[e1 - 1]; /* x = D^{-1} u */
      if (d == 0) {
        Qd[(size_t)0 * nvec + base] = inv;
        Qd[(size_t)4 * nvec + base] = rz * inv;
        Qd[(size_t)5 * nvec + base] = -ry * inv;
      } else if (d == 1) {
        Qd[(size_t)1 * nvec + base + 1] = inv;
        Qd[(size_t)3 * nvec + base + 1] = -rz * inv;
        Qd[(size_t)5 * nvec + base + 1] = rx * inv;
      } else {
        Qd[(size_t)2 * nvec + base + 2] = inv;
        Qd[(size_t)3 * nvec + base + 2] = ry * inv;
        Qd[(size_t)4 * nvec + base + 2] = -rx * inv;
      }
    }
  }
  double raw[COARSE_NQ], maxraw = 0.0;
  for (int m = 0; m < COARSE_NQ; m++) {
    raw[m] = sqrt(par_dot(Qd + (size_t)m * nvec, Qd + (size_t)m * nvec, nvec, nthreads));
    if (raw[m] > maxraw) maxraw = raw[m];
    active[m] = 0;
  }
  if (!(maxraw > 0.0)) return 0;
  int nact = 0;
  for (int m = 0; m < COARSE_NQ; m++) {
    double *col = Qd + (size_t)m * nvec;
    if (raw[m] <= 1e-12 * maxraw) continue; /* degenerate geometry: drop zero modes */
    double n0 = raw[m] * raw[m];
    for (int p = 0; p < m; p++) {
      if (!active[p]) continue;
      double d = par_dot(col, Qd + (size_t)p * nvec, nvec, nthreads);
      par_sub_mul(col, Qd + (size_t)p * nvec, d, nvec, nthreads);
    }
    double n1 = par_dot(col, col, nvec, nthreads);
    if (!(n1 > 1e-16 * n0)) { memset(col, 0, (size_t)nvec * sizeof(double)); continue; }
    double inv = 1.0 / sqrt(n1);
    #pragma omp parallel for schedule(static) num_threads(nthreads)
    for (int i = 0; i < nvec; i++) col[i] *= inv;
    active[m] = 1;
    nact++;
  }
  if (nact == 0) return 0;
  /* kernels consume Q as float32: round now and keep Qd identical to the rounded values */
  #pragma omp parallel for schedule(static) num_threads(nthreads)
  for (int64_t idx = 0; idx < (int64_t)COARSE_NQ * (int64_t)nvec; idx++) {
    float f = (float)Qd[idx];
    Qd[idx] = (double)f;
    Qf[idx] = f;
  }
  return 1;
}

static int cholesky_inv6(const double *K, const int *active, double *Kinv) {
  int idx[COARSE_NQ], n = 0;
  for (int m = 0; m < COARSE_NQ; m++) if (active[m]) idx[n++] = m;
  for (int i = 0; i < 36; i++) Kinv[i] = 0.0;
  if (n <= 0) return 0;
  double maxd = 0.0;
  for (int i = 0; i < n; i++) {
    double d = K[idx[i] * COARSE_NQ + idx[i]];
    if (d > maxd) maxd = d;
  }
  if (!(maxd > 0.0)) return 0;
  double L[COARSE_NQ][COARSE_NQ];
  for (int i = 0; i < COARSE_NQ; i++) for (int j = 0; j < COARSE_NQ; j++) L[i][j] = 0.0;
  for (int i = 0; i < n; i++) {
    for (int j = 0; j <= i; j++) {
      double s = K[idx[i] * COARSE_NQ + idx[j]];
      for (int k = 0; k < j; k++) s -= L[i][k] * L[j][k];
      if (i == j) {
        if (!(s > 1e-13 * maxd)) return 0;
        L[i][j] = sqrt(s);
      } else {
        L[i][j] = s / L[j][j];
      }
    }
  }
  double Linv[COARSE_NQ][COARSE_NQ];
  for (int i = 0; i < COARSE_NQ; i++) for (int j = 0; j < COARSE_NQ; j++) Linv[i][j] = 0.0;
  for (int i = 0; i < n; i++) {
    Linv[i][i] = 1.0 / L[i][i];
    for (int j = 0; j < i; j++) {
      double s = 0.0;
      for (int k = j; k < i; k++) s += L[i][k] * Linv[k][j];
      Linv[i][j] = -s / L[i][i];
    }
  }
  for (int a = 0; a < n; a++) {
    for (int b = 0; b < n; b++) {
      double s = 0.0;
      int i0 = (a > b) ? a : b;
      for (int i = i0; i < n; i++) s += Linv[i][a] * Linv[i][b];
      Kinv[idx[a] * COARSE_NQ + idx[b]] = s;
    }
  }
  return 1;
}

/* Direct block-SELL builder from CalculiX's column storage (ad, au, icol, irow).
   Skips the eq-CSR entirely (saves ~2 GB of host arrays and ~1 s at k=20).
   Requires: au entries have row equation >= column equation, and equation numbers are
   block-monotone in node index (checked in make_node_map); otherwise returns 0 and the
   caller uses the CSR path.

   Node graph:
     up list of node i  = neighbours j > i discovered in the columns of i (deduped,
     in discovery order).  Lower neighbours of j are appended after the up list, in
     ascending node order (assembled from per-thread segments in thread order, so the
     result is independent of the thread count).
     rev_up[k] (16-bit) = 0-based position of the source node in the target node's
     neighbour list, for the k-th up edge; this is all the fill pass needs, because it
     only visits upper (row >= col) entries.  The full neighbour list is written straight
     into nbi (diagonal slot 0, up slots 1..updeg, lower slots after).
*/
static int build_block_direct(const double *ad, const double *au, const ITG *icol, const ITG *irow,
                              ITG neq, ITG nzs, const int *eq_node, const int *eq_dir,
                              const int *node_eq, int nk, int nfull,
                              const double *d_scale, BlockSell *B, int nthreads) {
  double tp0 = ccx_prof_ms(), tp1, tp2, tp3, tp4, tp5;
  int ns = (nk + BLOCK_CS - 1) / BLOCK_CS;
  ITG *col_off = (ITG *)malloc((size_t)(neq + 1) * sizeof(ITG));
  ITG *csum = (ITG *)calloc((size_t)nthreads, sizeof(ITG));
  int *updeg = (int *)calloc((size_t)nk, sizeof(int));
  int **tbuf = (int **)calloc((size_t)nthreads, sizeof(int *));
  long *tlen = (long *)calloc((size_t)nthreads, sizeof(long));
  long *tcap = (long *)calloc((size_t)nthreads, sizeof(long));
  int *stamp = (int *)calloc((size_t)nthreads * (size_t)nk, sizeof(int));
  if (!col_off || !csum || !updeg || !tbuf || !tlen || !tcap || !stamp) {
    free(col_off); free(csum); free(updeg); free(tbuf); free(tlen); free(tcap); free(stamp);
    return 0;
  }
  for (int t = 0; t < nthreads; t++) {
    tcap[t] = 1 << 15;
    tbuf[t] = (int *)malloc((size_t)tcap[t] * sizeof(int));
    if (!tbuf[t]) { free(col_off); free(csum); free(updeg); free(stamp); for (int q = 0; q < t; q++) free(tbuf[q]); free(tbuf); free(tlen); free(tcap); return 0; }
  }

  /* parallel prefix sum of the column lengths into col_off[0..neq] */
  #pragma omp parallel num_threads(nthreads)
  {
    int tid = omp_get_thread_num();
    ITG cb = ((ITG)tid * neq) / nthreads, ce = ((ITG)(tid + 1) * neq) / nthreads;
    ITG s = 0;
    for (ITG c = cb; c < ce; c++) s += icol[c];
    csum[tid] = s;
  }
  ITG acc = 0;
  for (int t = 0; t < nthreads; t++) { ITG s = csum[t]; csum[t] = acc; acc += s; }
  if (acc != nzs) {
    free(col_off); free(csum); free(updeg); free(stamp); free(tlen); free(tcap);
    for (int t = 0; t < nthreads; t++) free(tbuf[t]);
    free(tbuf);
    return 0;
  }
  col_off[0] = 0;
  #pragma omp parallel num_threads(nthreads)
  {
    int tid = omp_get_thread_num();
    ITG cb = ((ITG)tid * neq) / nthreads, ce = ((ITG)(tid + 1) * neq) / nthreads;
    ITG s = csum[tid];
    for (ITG c = cb; c < ce; c++) { col_off[c] = s; s += icol[c]; }
  }
  col_off[neq] = nzs;
  tp1 = ccx_prof_ms();

  /* Pass A: count up-neighbours and park them in per-thread growable buffers */
  int bad = 0;
  #pragma omp parallel num_threads(nthreads) reduction(|:bad)
  {
    int tid = omp_get_thread_num();
    int *st = stamp + (size_t)tid * (size_t)nk;
    int gen = 0;
    ITG cb = ((ITG)tid * nk) / nthreads, ce = ((ITG)(tid + 1) * nk) / nthreads;
    int *buf = tbuf[tid];
    long len = 0, cap = tcap[tid];
    for (int i = (int)cb; i < (int)ce && !bad; i++) {
      gen++;
      int cnt = 0;
      for (int d = 0; d < 3 && !bad; d++) {
        int e1 = node_eq[3 * i + d];
        if (e1 == 0) continue;
        int e = e1 - 1;
        ITG k0 = col_off[e], k1 = col_off[e + 1];
        for (ITG k = k0; k < k1; k++) {
          ITG r = irow[k] - 1;
          if (r < e) { bad = 1; break; }
          int nr = eq_node[r] - 1;
          if (nr == i || st[nr] == gen) continue;
          st[nr] = gen;
          if (len >= cap) {
            cap *= 2;
            int *nb = (int *)realloc(buf, (size_t)cap * sizeof(int));
            if (!nb) { bad = 1; break; }
            buf = nb;
          }
          buf[len++] = nr;
          cnt++;
        }
      }
      updeg[i] = cnt;
    }
    tbuf[tid] = buf;
    tlen[tid] = len;
    tcap[tid] = cap;
  }
  if (bad) {
    free(col_off); free(csum); free(updeg); free(stamp); free(tlen); free(tcap);
    for (int t = 0; t < nthreads; t++) free(tbuf[t]);
    free(tbuf);
    return 0;
  }
  int *up_off = (int *)malloc((size_t)(nk + 1) * sizeof(int));
  if (!up_off) {
    free(col_off); free(csum); free(updeg); free(stamp); free(tlen); free(tcap);
    for (int t = 0; t < nthreads; t++) free(tbuf[t]);
    free(tbuf);
    return 0;
  }
  up_off[0] = 0;
  for (int i = 0; i < nk; i++) up_off[i + 1] = up_off[i] + updeg[i];
  int nup = up_off[nk];
  int *up_nbr = (int *)malloc((size_t)(nup > 0 ? nup : 1) * sizeof(int));
  if (!up_nbr) {
    free(col_off); free(csum); free(updeg); free(up_off); free(stamp); free(tlen); free(tcap);
    for (int t = 0; t < nthreads; t++) free(tbuf[t]);
    free(tbuf);
    return 0;
  }
  /* each thread's buffer is already in node order and the global up list is contiguous
     across a thread's node chunk, so one memcpy per thread suffices */
  for (int t = 0; t < nthreads; t++) {
    ITG cb = ((ITG)t * nk) / nthreads, ce = ((ITG)(t + 1) * nk) / nthreads;
    if (tlen[t] != (long)(up_off[ce] - up_off[cb])) {
      for (int q = 0; q < nthreads; q++) free(tbuf[q]);
      free(tbuf); free(tlen); free(tcap); free(col_off); free(csum); free(updeg); free(up_off); free(up_nbr); free(stamp);
      return 0;
    }
  }
  #pragma omp parallel num_threads(nthreads)
  {
    int tid = omp_get_thread_num();
    ITG cb = ((ITG)tid * nk) / nthreads;
    if (tlen[tid] > 0) memcpy(up_nbr + up_off[cb], tbuf[tid], (size_t)tlen[tid] * sizeof(int));
  }
  for (int t = 0; t < nthreads; t++) free(tbuf[t]);
  free(tbuf); free(tlen); free(tcap);
  tp2 = ccx_prof_ms();

  /* lower-neighbour counts per (thread, target node); become segment start cursors */
  int *cnt = (int *)calloc((size_t)nthreads * (size_t)nk, sizeof(int));
  int *deg = (int *)malloc((size_t)nk * sizeof(int));
  int *sw = (int *)calloc((size_t)ns, sizeof(int));
  int *so = (int *)malloc((size_t)ns * sizeof(int));
  if (!cnt || !deg || !sw || !so) {
    free(col_off); free(csum); free(updeg); free(up_off); free(up_nbr); free(stamp);
    free(cnt); free(deg); free(sw); free(so);
    return 0;
  }
  #pragma omp parallel num_threads(nthreads)
  {
    int tid = omp_get_thread_num();
    int *myc = cnt + (size_t)tid * (size_t)nk;
    ITG cb = ((ITG)tid * nk) / nthreads, ce = ((ITG)(tid + 1) * nk) / nthreads;
    for (int i = (int)cb; i < (int)ce; i++) {
      int uo = up_off[i], di = updeg[i];
      for (int t = 0; t < di; t++) myc[up_nbr[uo + t]]++;
    }
  }
  int maxdeg = 0;
  #pragma omp parallel for schedule(static) reduction(max:maxdeg) num_threads(nthreads)
  for (int j = 0; j < nk; j++) {
    int a = updeg[j];
    for (int t = 0; t < nthreads; t++) {
      int c = cnt[(size_t)t * (size_t)nk + j];
      cnt[(size_t)t * (size_t)nk + j] = a;
      a += c;
    }
    deg[j] = a;
    if (a > maxdeg) maxdeg = a;
  }
  if (maxdeg > 65534 || 2LL * nup + nk > 2147480000LL / 9) {
    free(col_off); free(csum); free(updeg); free(up_off); free(up_nbr); free(stamp);
    free(cnt); free(deg); free(sw); free(so);
    return 0;
  }
  for (int i = 0; i < nk; i++) {
    int s = i / BLOCK_CS, len = deg[i] + 1;
    if (len > sw[s]) sw[s] = len;
  }
  long long totll = 0;
  for (int s = 0; s < ns; s++) { so[s] = (int)totll; totll += (long long)sw[s] * BLOCK_CS; }
  if (totll > 2147480000LL / 9) {
    free(col_off); free(csum); free(updeg); free(up_off); free(up_nbr); free(stamp);
    free(cnt); free(deg); free(sw); free(so);
    return 0;
  }
  int tot = (int)totll;
  int *nbi = (int *)calloc((size_t)tot, sizeof(int));
  double *v = (double *)calloc((size_t)tot * 9, sizeof(double));
  unsigned short *rev_up = (unsigned short *)malloc((size_t)(nup > 0 ? nup : 1) * sizeof(unsigned short));
  int *loc = (int *)malloc((size_t)nthreads * (size_t)nk * sizeof(int));
  int stride_deg = (maxdeg > 0) ? maxdeg : 1;
  size_t *toff_all = (size_t *)malloc((size_t)nthreads * (size_t)stride_deg * sizeof(size_t));
  if (!nbi || !v || !rev_up || !loc || !toff_all) {
    free(col_off); free(csum); free(updeg); free(up_off); free(up_nbr); free(stamp);
    free(cnt); free(deg); free(sw); free(so); free(nbi); free(v); free(rev_up); free(loc); free(toff_all);
    return 0;
  }
  tp3 = ccx_prof_ms();

  /* diagonal + up-slot neighbour ids + identity rows for inactive dofs */
  #pragma omp parallel for schedule(static) num_threads(nthreads)
  for (int i = 0; i < nk; i++) {
    int base = so[i / BLOCK_CS] + (i % BLOCK_CS);
    nbi[base] = i * VEC_STRIDE;
    int uo = up_off[i], di = updeg[i];
    for (int t = 0; t < di; t++) nbi[base + (t + 1) * BLOCK_CS] = up_nbr[uo + t] * VEC_STRIDE;
    for (int d = 0; d < 3; d++) {
      if (node_eq[3 * i + d] == 0) v[(size_t)(d * 3 + d) * (size_t)tot + (size_t)base] = 1.0;
    }
  }
  /* lower-neighbour slots into nbi and reverse positions rev_up (parallel, per-thread
     segments in thread order = ascending node order) */
  #pragma omp parallel num_threads(nthreads)
  {
    int tid = omp_get_thread_num();
    int *cur = cnt + (size_t)tid * (size_t)nk;
    ITG cb = ((ITG)tid * nk) / nthreads, ce = ((ITG)(tid + 1) * nk) / nthreads;
    for (int i = (int)cb; i < (int)ce; i++) {
      int uo = up_off[i], di = updeg[i];
      for (int t = 0; t < di; t++) {
        int j = up_nbr[uo + t];
        int pos = cur[j]++;
        rev_up[uo + t] = (unsigned short)pos;
        nbi[so[j / BLOCK_CS] + (j % BLOCK_CS) + (pos + 1) * BLOCK_CS] = i * VEC_STRIDE;
      }
    }
  }
  tp4 = ccx_prof_ms();

  /* Pass B: fill the 3x3 blocks (nine planes v[t*tot + slot]).  The per-neighbour
     transposed slot offsets are precomputed once per node into a thread-local array so
     the inner entry loop does no random rev_up/so lookups per matrix entry. */
  size_t plane_off[9];
  for (int t = 0; t < 9; t++) plane_off[t] = (size_t)t * (size_t)tot;
  #pragma omp parallel num_threads(nthreads)
  {
    int tid = omp_get_thread_num();
    int *lc = loc + (size_t)tid * (size_t)nk;
    size_t *toff = toff_all + (size_t)tid * (size_t)stride_deg;
    ITG cb = ((ITG)tid * nk) / nthreads, ce = ((ITG)(tid + 1) * nk) / nthreads;
    for (int i = (int)cb; i < (int)ce; i++) {
      int base = so[i / BLOCK_CS] + (i % BLOCK_CS);
      int uo = up_off[i], di = updeg[i];
      for (int t = 0; t < di; t++) {
        int j = up_nbr[uo + t];
        lc[j] = t + 1;
        toff[t] = (size_t)so[j / BLOCK_CS] + (size_t)(j % BLOCK_CS) +
                  (size_t)((int)rev_up[uo + t] + 1) * BLOCK_CS;
      }
      for (int d = 0; d < 3; d++) {
        int e1 = node_eq[3 * i + d];
        if (e1 == 0) continue;
        int e = e1 - 1;
        v[plane_off[d * 3 + d] + (size_t)base] = ad[e] * d_scale[e] * d_scale[e];
        ITG k0 = col_off[e], k1 = col_off[e + 1];
        for (ITG k = k0; k < k1; k++) {
          ITG r = irow[k] - 1;
          if (r < e) continue;
          double a = au[k] * d_scale[e] * d_scale[r];
          int nr = eq_node[r] - 1;
          int dr = eq_dir[r];
          if (nr == i) {
            v[plane_off[d * 3 + dr] + (size_t)base] = a;
            if (dr != d) v[plane_off[dr * 3 + d] + (size_t)base] = a;
          } else {
            int pi = lc[nr];
            v[plane_off[d * 3 + dr] + (size_t)base + (size_t)pi * BLOCK_CS] = a;
            v[plane_off[dr * 3 + d] + toff[pi - 1]] = a;
          }
        }
      }
    }
  }
  free(col_off); free(csum); free(stamp); free(updeg); free(up_off); free(up_nbr);
  free(cnt); free(deg); free(loc); free(rev_up); free(toff_all);
  tp5 = ccx_prof_ms();
  CCX_PROF_LOG("block_build: coloff=%.1f adj=%.1f alloc=%.1f nbi_rev=%.1f fill=%.1f ms (nt=%d)",
               tp1 - tp0, tp2 - tp1, tp3 - tp2, tp4 - tp3, tp5 - tp4, nthreads);
  B->ns = ns; B->tot = tot; B->nb = (int)((long long)nk + 2LL * nup); B->nk = nk; B->nfull = nfull;
  B->so = so; B->sw = sw; B->nbi = nbi; B->v = v;
  return 1;
}

/* =====================================================================================
   OpenCL GPU CG solve
   ===================================================================================== */
static int solve_cg_opencl(int n, int nnz, const SellMatrix *S, int use_fp32,
                           const double *b_scaled, double *x_scaled,
                           double tol, ITG max_iter, int batch,
                           ITG *out_iter, double *out_rr, int verbose,
                           double *t_setup_ms, double *t_up_ms, double *t_solve_ms) {
  OclState *o = &g_ocl;
  cl_int err = CL_SUCCESS;
  int ng = (n + WG_SIZE - 1) / WG_SIZE;
  size_t gs_vec = (size_t)ng * WG_SIZE;
  size_t ls_vec = WG_SIZE;
  size_t gs_one = WG_SIZE;

  /* device buffers (grown on demand, kept across solves) */
  if (!ocl_ensure_buf(&o->d_so, &o->c_so, (size_t)S->ns * sizeof(cl_int))) return 0;
  if (!ocl_ensure_buf(&o->d_sw, &o->c_sw, (size_t)S->ns * sizeof(cl_int))) return 0;
  if (!ocl_ensure_buf(&o->d_nbi, &o->c_nbi, (size_t)S->tot * sizeof(cl_int))) return 0;
  if (use_fp32) {
    if (!ocl_ensure_buf(&o->d_val32, &o->c_val32, (size_t)S->tot * sizeof(float))) return 0;
  } else {
    if (!ocl_ensure_buf(&o->d_val64, &o->c_val64, (size_t)S->tot * sizeof(double))) return 0;
  }
  size_t vbytes = (size_t)n * sizeof(double);
  if (!ocl_ensure_buf(&o->d_x, &o->c_x, vbytes)) return 0;
  if (!ocl_ensure_buf(&o->d_r, &o->c_r, vbytes)) return 0;
  if (!ocl_ensure_buf(&o->d_p, &o->c_p, vbytes)) return 0;
  if (!ocl_ensure_buf(&o->d_y, &o->c_y, vbytes)) return 0;
  if (!ocl_ensure_buf(&o->d_prr, &o->c_prr, (size_t)ng * sizeof(double))) return 0;
  if (!ocl_ensure_buf(&o->d_state, &o->c_state, OCL_STATE_N * sizeof(double))) return 0;

  double t0 = ccx_prof_ms();
  /* non-blocking uploads on the in-order queue (host arrays stay alive until the solve returns) */
  if (o->p_clEnqueueWriteBuffer(o->q, o->d_so, CL_FALSE, 0, (size_t)S->ns * sizeof(cl_int), S->so, 0, NULL, NULL) != CL_SUCCESS) return 0;
  if (o->p_clEnqueueWriteBuffer(o->q, o->d_sw, CL_FALSE, 0, (size_t)S->ns * sizeof(cl_int), S->sw, 0, NULL, NULL) != CL_SUCCESS) return 0;
  if (o->p_clEnqueueWriteBuffer(o->q, o->d_nbi, CL_FALSE, 0, (size_t)S->tot * sizeof(cl_int), S->nbi, 0, NULL, NULL) != CL_SUCCESS) return 0;
  if (use_fp32) {
    if (o->p_clEnqueueWriteBuffer(o->q, o->d_val32, CL_FALSE, 0, (size_t)S->tot * sizeof(float), S->v32, 0, NULL, NULL) != CL_SUCCESS) return 0;
  } else {
    if (o->p_clEnqueueWriteBuffer(o->q, o->d_val64, CL_FALSE, 0, (size_t)S->tot * sizeof(double), S->v64, 0, NULL, NULL) != CL_SUCCESS) return 0;
  }
  if (o->p_clEnqueueWriteBuffer(o->q, o->d_r, CL_FALSE, 0, vbytes, b_scaled, 0, NULL, NULL) != CL_SUCCESS) return 0;
  if (ccx_prof_enabled()) o->p_clFinish(o->q);
  double t1 = ccx_prof_ms();

  double tol2 = tol * tol;
  int iter = 0;
  double s[OCL_STATE_N];
  memset(s, 0, sizeof(s));
  int converged = 0, failed = 0;

  /* kernels and their static arguments: all set once per solve, never inside the CG loop */
  cl_kernel k_pap = use_fp32 ? o->k_pap32 : o->k_pap64;
  cl_mem d_val = use_fp32 ? o->d_val32 : o->d_val64;
  cl_int c_n = (cl_int)n, c_ng = (cl_int)ng;
#define OCL_SETARG(k, i, v) do { if (o->p_clSetKernelArg((k), (i), sizeof(v), &(v)) != CL_SUCCESS) failed = 1; } while (0)
  OCL_SETARG(k_pap, 0, c_n);
  OCL_SETARG(k_pap, 1, o->d_so);
  OCL_SETARG(k_pap, 2, o->d_sw);
  OCL_SETARG(k_pap, 3, o->d_nbi);
  OCL_SETARG(k_pap, 4, d_val);
  OCL_SETARG(k_pap, 5, o->d_p);
  OCL_SETARG(k_pap, 6, o->d_y);
  OCL_SETARG(k_pap, 7, o->d_prr);
  OCL_SETARG(o->k_fin_alpha, 0, c_ng);
  OCL_SETARG(o->k_fin_alpha, 1, o->d_prr);
  OCL_SETARG(o->k_fin_alpha, 2, o->d_state);
  OCL_SETARG(o->k_xr, 0, c_n);
  OCL_SETARG(o->k_xr, 1, o->d_state);
  OCL_SETARG(o->k_xr, 2, o->d_x);
  OCL_SETARG(o->k_xr, 3, o->d_r);
  OCL_SETARG(o->k_xr, 4, o->d_p);
  OCL_SETARG(o->k_xr, 5, o->d_y);
  OCL_SETARG(o->k_xr, 6, o->d_prr);
  OCL_SETARG(o->k_fin_rr, 0, c_ng);
  OCL_SETARG(o->k_fin_rr, 1, o->d_prr);
  OCL_SETARG(o->k_fin_rr, 2, o->d_state);
  OCL_SETARG(o->k_pz, 0, c_n);
  OCL_SETARG(o->k_pz, 1, o->d_state);
  OCL_SETARG(o->k_pz, 2, o->d_r);
  OCL_SETARG(o->k_pz, 3, o->d_p);
  OCL_SETARG(o->k_init, 0, c_n);
  OCL_SETARG(o->k_init, 1, o->d_x);
  OCL_SETARG(o->k_init, 2, o->d_r);
  OCL_SETARG(o->k_init, 3, o->d_p);
  OCL_SETARG(o->k_init, 4, o->d_prr);
  OCL_SETARG(o->k_fin_init, 0, c_ng);
  OCL_SETARG(o->k_fin_init, 1, o->d_prr);
  OCL_SETARG(o->k_fin_init, 2, o->d_state);
  if (failed) return 0;

  /* init: x = 0, p = r = b; rr = b.b */
  if (o->p_clEnqueueNDRangeKernel(o->q, o->k_init, 1, NULL, &gs_vec, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) return 0;
  if (o->p_clEnqueueNDRangeKernel(o->q, o->k_fin_init, 1, NULL, &gs_one, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) return 0;

  double t2 = ccx_prof_ms();

  while (iter < (int)max_iter && !converged && !failed) {
    int bend = iter + batch;
    if (bend > (int)max_iter) bend = (int)max_iter;
    for (; iter < bend; iter++) {
      /* y = A p and p.y; alpha = rr/(p.y); x += alpha p, r -= alpha y, r.r; beta; p = r + beta p */
      if (o->p_clEnqueueNDRangeKernel(o->q, k_pap, 1, NULL, &gs_vec, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) { failed = 1; break; }
      if (o->p_clEnqueueNDRangeKernel(o->q, o->k_fin_alpha, 1, NULL, &gs_one, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) { failed = 1; break; }
      if (o->p_clEnqueueNDRangeKernel(o->q, o->k_xr, 1, NULL, &gs_vec, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) { failed = 1; break; }
      if (o->p_clEnqueueNDRangeKernel(o->q, o->k_fin_rr, 1, NULL, &gs_one, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) { failed = 1; break; }
      if (o->p_clEnqueueNDRangeKernel(o->q, o->k_pz, 1, NULL, &gs_vec, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) { failed = 1; break; }
    }
    if (failed) break;
    if (o->p_clEnqueueReadBuffer(o->q, o->d_state, CL_TRUE, 0, sizeof(s), s, 0, NULL, NULL) != CL_SUCCESS) { failed = 1; break; }
    double bnorm2 = s[ST_BNORM] * s[ST_BNORM];
    if (!(s[ST_RR] == s[ST_RR]) || !(s[ST_ALPHA] == s[ST_ALPHA])) { failed = 1; break; }
    if (s[ST_RR] <= tol2 * bnorm2) converged = 1;
    else if (s[ST_PY] <= 0.0 || s[ST_ALPHA] <= 0.0) { failed = 1; break; }
    if (verbose) {
      printf("  [GPU-CG] it=%d rel.res=%.3e (p.y=%.3e alpha=%.3e)\n", iter,
             (s[ST_BNORM] > 0.0) ? sqrt(s[ST_RR]) / s[ST_BNORM] : 0.0, s[ST_PY], s[ST_ALPHA]);
    }
  }

  double t3 = ccx_prof_ms();
  if (failed) return 0;
  /* blocking read on the in-order queue joins all prior work (no extra clFinish wait) */
  if (o->p_clEnqueueReadBuffer(o->q, o->d_x, CL_TRUE, 0, (size_t)n * sizeof(double), x_scaled, 0, NULL, NULL) != CL_SUCCESS) return 0;
  double t4 = ccx_prof_ms();

  *out_iter = iter;
  *out_rr = s[ST_RR];
  if (t_setup_ms) *t_setup_ms = t1 - t0;
  if (t_up_ms) *t_up_ms = t2 - t1;
  if (t_solve_ms) *t_solve_ms = (t3 - t2) + (t4 - t3);

  {
    double bytes_iter = (double)S->tot * (use_fp32 ? 8.0 : 12.0) + (double)n * 8.0 * 8.0;
    double bw = (iter > 0) ? (bytes_iter * iter) / ((t3 - t2) * 1e-3) / 1e9 : 0.0;
    printf(" OpenCL SELL-32 CG: n=%d nnz=%d (SELL slots %d, %.1f%% padded) | fp32-matrix=%d | iters=%d | "
           "relres=%.3e | upload %.1f ms | solve %.1f ms (%.0f GB/s eff.)\n",
           n, nnz, S->tot, 100.0 * (S->tot - (double)nnz) / (double)S->tot, use_fp32, iter,
           (s[ST_BNORM] > 0.0) ? sqrt(s[ST_RR]) / s[ST_BNORM] : 0.0, t1 - t0, t3 - t2, bw);
    fflush(stdout);
  }
  return converged ? 1 : 2;
}

/* OpenCL CG on the 3x3 node-block system: vectors are flat double[VEC_STRIDE*nk]
   (node-major, three components plus padding to VEC_STRIDE doubles per node). */
static int solve_cg_opencl_block(const BlockSell *B, const double *b_full, double *x_full,
                                 double tol, ITG max_iter, int batch,
                                 ITG *out_iter, double *out_rr, int verbose,
                                 double *t_up_ms, double *t_solve_ms, int nthreads,
                                 const double *Qd, const float *Qf, const int *q_active) {
  OclState *o = &g_ocl;
  int nk = B->nk, nfull = B->nfull;
  int nvec = nk * VEC_STRIDE;
  int ngv = (nvec + WG_SIZE - 1) / WG_SIZE;
  int ngr = (nk + WG_SIZE - 1) / WG_SIZE;
  size_t gs_v = (size_t)ngv * WG_SIZE;
  size_t gs_r = (size_t)ngr * WG_SIZE;
  size_t ls_vec = WG_SIZE;
  size_t gs_one = WG_SIZE;

  if (!ocl_ensure_buf(&o->d_so, &o->c_so, (size_t)B->ns * sizeof(cl_int))) return 0;
  if (!ocl_ensure_buf(&o->d_sw, &o->c_sw, (size_t)B->ns * sizeof(cl_int))) return 0;
  if (!ocl_ensure_buf(&o->d_nbi, &o->c_nbi, (size_t)B->tot * sizeof(cl_int))) return 0;
  if (!ocl_ensure_buf(&o->d_val64, &o->c_val64, (size_t)B->tot * 9 * sizeof(double))) return 0;
  size_t vbytes = (size_t)nvec * sizeof(double);
  if (!ocl_ensure_buf(&o->d_x, &o->c_x, vbytes)) return 0;
  if (!ocl_ensure_buf(&o->d_r, &o->c_r, vbytes)) return 0;
  if (!ocl_ensure_buf(&o->d_p, &o->c_p, vbytes)) return 0;
  if (!ocl_ensure_buf(&o->d_y, &o->c_y, vbytes)) return 0;
  if (!ocl_ensure_buf(&o->d_prr, &o->c_prr, (size_t)7 * (size_t)ngv * sizeof(double))) return 0;
  if (!ocl_ensure_buf(&o->d_state, &o->c_state, OCL_STATE_C * sizeof(double))) return 0;

  double t0 = ccx_prof_ms();
  /* non-blocking uploads: the in-order queue starts the init kernels only after the copies
     finish, and the host arrays stay alive for the whole call */
  if (o->p_clEnqueueWriteBuffer(o->q, o->d_so, CL_FALSE, 0, (size_t)B->ns * sizeof(cl_int), B->so, 0, NULL, NULL) != CL_SUCCESS) return 0;
  if (o->p_clEnqueueWriteBuffer(o->q, o->d_sw, CL_FALSE, 0, (size_t)B->ns * sizeof(cl_int), B->sw, 0, NULL, NULL) != CL_SUCCESS) return 0;
  if (o->p_clEnqueueWriteBuffer(o->q, o->d_nbi, CL_FALSE, 0, (size_t)B->tot * sizeof(cl_int), B->nbi, 0, NULL, NULL) != CL_SUCCESS) return 0;
  if (o->p_clEnqueueWriteBuffer(o->q, o->d_val64, CL_FALSE, 0, (size_t)B->tot * 9 * sizeof(double), B->v, 0, NULL, NULL) != CL_SUCCESS) return 0;
  if (o->p_clEnqueueWriteBuffer(o->q, o->d_r, CL_FALSE, 0, vbytes, b_full, 0, NULL, NULL) != CL_SUCCESS) return 0;
  if (ccx_prof_enabled()) o->p_clFinish(o->q);
  double t1 = ccx_prof_ms();

  double tol2 = tol * tol;
  int iter = 0;
  double s[OCL_STATE_C];
  memset(s, 0, sizeof(s));
  int converged = 0, failed = 0;
  cl_int c_nk = (cl_int)nk, c_nvec = (cl_int)nvec, c_tot = (cl_int)B->tot;
  cl_int c_ngv = (cl_int)ngv, c_ngr = (cl_int)ngr;

  /* arguments shared by the plain and coarse paths */
  OCL_SETARG(o->k_bpap64, 0, c_nk);
  OCL_SETARG(o->k_bpap64, 1, c_tot);
  OCL_SETARG(o->k_bpap64, 2, o->d_so);
  OCL_SETARG(o->k_bpap64, 3, o->d_sw);
  OCL_SETARG(o->k_bpap64, 4, o->d_nbi);
  OCL_SETARG(o->k_bpap64, 5, o->d_val64);
  OCL_SETARG(o->k_bpap64, 6, o->d_p);
  OCL_SETARG(o->k_bpap64, 7, o->d_y);
  OCL_SETARG(o->k_bpap64, 8, o->d_prr);
  if (failed) return 0;

  int coarse = 0;
  double Kinv[COARSE_NQ * COARSE_NQ];
  if (Qd && Qf && q_active) {
    /* K = Q^T As Q, computed with the same float32-rounded Q that the kernels use.
       Six block SpMVs on the already-uploaded matrix; A*Q_col lands in d_y. */
    double K[COARSE_NQ * COARSE_NQ];
    for (int i = 0; i < COARSE_NQ * COARSE_NQ; i++) K[i] = 0.0;
    double *tmp = (double *)malloc((size_t)nvec * sizeof(double));
    int ok = (tmp != NULL);
    if (ok) {
      for (int col = 0; col < COARSE_NQ && ok; col++) {
        if (!q_active[col]) continue;
        if (o->p_clEnqueueWriteBuffer(o->q, o->d_p, CL_TRUE, 0, vbytes,
                                      Qd + (size_t)col * (size_t)nvec, 0, NULL, NULL) != CL_SUCCESS) { ok = 0; break; }
        if (o->p_clEnqueueNDRangeKernel(o->q, o->k_bpap64, 1, NULL, &gs_r, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) { ok = 0; break; }
        if (o->p_clEnqueueReadBuffer(o->q, o->d_y, CL_TRUE, 0, vbytes, tmp, 0, NULL, NULL) != CL_SUCCESS) { ok = 0; break; }
        double kcol[COARSE_NQ];
        for (int a = 0; a < COARSE_NQ; a++) kcol[a] = 0.0;
        #pragma omp parallel num_threads(nthreads)
        {
          double acc[COARSE_NQ];
          for (int a = 0; a < COARSE_NQ; a++) acc[a] = 0.0;
          const double *c0 = Qd;
          const double *c1 = Qd + (size_t)1 * nvec;
          const double *c2 = Qd + (size_t)2 * nvec;
          const double *c3 = Qd + (size_t)3 * nvec;
          const double *c4 = Qd + (size_t)4 * nvec;
          const double *c5 = Qd + (size_t)5 * nvec;
          #pragma omp for schedule(static)
          for (int i = 0; i < nvec; i++) {
            double t = tmp[i];
            acc[0] += c0[i] * t; acc[1] += c1[i] * t; acc[2] += c2[i] * t;
            acc[3] += c3[i] * t; acc[4] += c4[i] * t; acc[5] += c5[i] * t;
          }
          #pragma omp critical
          {
            for (int a = 0; a < COARSE_NQ; a++) kcol[a] += acc[a];
          }
        }
        for (int a = 0; a < COARSE_NQ; a++) K[a * COARSE_NQ + col] = kcol[a];
      }
    }
    if (tmp) free(tmp);
    if (ok) {
      for (int a = 0; a < COARSE_NQ; a++) {
        for (int b = a + 1; b < COARSE_NQ; b++) {
          double sym = 0.5 * (K[a * COARSE_NQ + b] + K[b * COARSE_NQ + a]);
          K[a * COARSE_NQ + b] = sym;
          K[b * COARSE_NQ + a] = sym;
        }
      }
      if (cholesky_inv6(K, q_active, Kinv) &&
          ocl_ensure_buf(&o->d_q, &o->c_q, (size_t)COARSE_NQ * (size_t)nvec * sizeof(float)) &&
          ocl_ensure_buf(&o->d_kinv, &o->c_kinv, 64 * sizeof(double))) {
        if (o->p_clEnqueueWriteBuffer(o->q, o->d_kinv, CL_FALSE, 0,
                                      COARSE_NQ * COARSE_NQ * sizeof(double), Kinv, 0, NULL, NULL) == CL_SUCCESS &&
            o->p_clEnqueueWriteBuffer(o->q, o->d_q, CL_FALSE, 0,
                                      (size_t)COARSE_NQ * (size_t)nvec * sizeof(float), Qf, 0, NULL, NULL) == CL_SUCCESS) {
          OCL_SETARG(o->k_fin_alpha_c, 0, c_ngr);
          OCL_SETARG(o->k_fin_alpha_c, 1, o->d_prr);
          OCL_SETARG(o->k_fin_alpha_c, 2, o->d_state);
          OCL_SETARG(o->k_xr_c, 0, c_nvec);
          OCL_SETARG(o->k_xr_c, 1, c_ngv);
          OCL_SETARG(o->k_xr_c, 2, o->d_state);
          OCL_SETARG(o->k_xr_c, 3, o->d_x);
          OCL_SETARG(o->k_xr_c, 4, o->d_r);
          OCL_SETARG(o->k_xr_c, 5, o->d_p);
          OCL_SETARG(o->k_xr_c, 6, o->d_y);
          OCL_SETARG(o->k_xr_c, 7, o->d_q);
          OCL_SETARG(o->k_xr_c, 8, o->d_prr);
          OCL_SETARG(o->k_fin_rr_c, 0, c_ngv);
          OCL_SETARG(o->k_fin_rr_c, 1, o->d_prr);
          OCL_SETARG(o->k_fin_rr_c, 2, o->d_kinv);
          OCL_SETARG(o->k_fin_rr_c, 3, o->d_state);
          OCL_SETARG(o->k_pz_c, 0, c_nvec);
          OCL_SETARG(o->k_pz_c, 1, o->d_state);
          OCL_SETARG(o->k_pz_c, 2, o->d_r);
          OCL_SETARG(o->k_pz_c, 3, o->d_p);
          OCL_SETARG(o->k_pz_c, 4, o->d_q);
          OCL_SETARG(o->k_init_c, 0, c_nvec);
          OCL_SETARG(o->k_init_c, 1, c_ngv);
          OCL_SETARG(o->k_init_c, 2, o->d_x);
          OCL_SETARG(o->k_init_c, 3, o->d_r);
          OCL_SETARG(o->k_init_c, 4, o->d_p);
          OCL_SETARG(o->k_init_c, 5, o->d_q);
          OCL_SETARG(o->k_init_c, 6, o->d_prr);
          OCL_SETARG(o->k_fin_init_c, 0, c_ngv);
          OCL_SETARG(o->k_fin_init_c, 1, o->d_prr);
          OCL_SETARG(o->k_fin_init_c, 2, o->d_kinv);
          OCL_SETARG(o->k_fin_init_c, 3, o->d_state);
          if (!failed) coarse = 1;
        }
      }
    }
  }

  if (!coarse) {
    /* plain block PCG: identity preconditioner (previous path) */
    OCL_SETARG(o->k_fin_alpha, 0, c_ngr);
    OCL_SETARG(o->k_fin_alpha, 1, o->d_prr);
    OCL_SETARG(o->k_fin_alpha, 2, o->d_state);
    OCL_SETARG(o->k_xr, 0, c_nvec);
    OCL_SETARG(o->k_xr, 1, o->d_state);
    OCL_SETARG(o->k_xr, 2, o->d_x);
    OCL_SETARG(o->k_xr, 3, o->d_r);
    OCL_SETARG(o->k_xr, 4, o->d_p);
    OCL_SETARG(o->k_xr, 5, o->d_y);
    OCL_SETARG(o->k_xr, 6, o->d_prr);
    OCL_SETARG(o->k_fin_rr, 0, c_ngv);
    OCL_SETARG(o->k_fin_rr, 1, o->d_prr);
    OCL_SETARG(o->k_fin_rr, 2, o->d_state);
    OCL_SETARG(o->k_pz, 0, c_nvec);
    OCL_SETARG(o->k_pz, 1, o->d_state);
    OCL_SETARG(o->k_pz, 2, o->d_r);
    OCL_SETARG(o->k_pz, 3, o->d_p);
    OCL_SETARG(o->k_init, 0, c_nvec);
    OCL_SETARG(o->k_init, 1, o->d_x);
    OCL_SETARG(o->k_init, 2, o->d_r);
    OCL_SETARG(o->k_init, 3, o->d_p);
    OCL_SETARG(o->k_init, 4, o->d_prr);
    OCL_SETARG(o->k_fin_init, 0, c_ngv);
    OCL_SETARG(o->k_fin_init, 1, o->d_prr);
    OCL_SETARG(o->k_fin_init, 2, o->d_state);
    if (failed) return 0;
    if (o->p_clEnqueueNDRangeKernel(o->q, o->k_init, 1, NULL, &gs_v, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) return 0;
    if (o->p_clEnqueueNDRangeKernel(o->q, o->k_fin_init, 1, NULL, &gs_one, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) return 0;
  } else {
    /* coarse preconditioned init: x=0, p=r=b; q0, rz0; then p0 = b + Q q0 */
    if (failed) return 0;
    if (o->p_clEnqueueNDRangeKernel(o->q, o->k_init_c, 1, NULL, &gs_v, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) return 0;
    if (o->p_clEnqueueNDRangeKernel(o->q, o->k_fin_init_c, 1, NULL, &gs_one, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) return 0;
    if (o->p_clEnqueueNDRangeKernel(o->q, o->k_pz_c, 1, NULL, &gs_v, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) return 0;
  }
  double t2 = ccx_prof_ms();

  while (iter < (int)max_iter && !converged && !failed) {
    int bend = iter + batch;
    if (bend > (int)max_iter) bend = (int)max_iter;
    for (; iter < bend; iter++) {
      if (coarse) {
        if (o->p_clEnqueueNDRangeKernel(o->q, o->k_bpap64, 1, NULL, &gs_r, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) { failed = 1; break; }
        if (o->p_clEnqueueNDRangeKernel(o->q, o->k_fin_alpha_c, 1, NULL, &gs_one, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) { failed = 1; break; }
        if (o->p_clEnqueueNDRangeKernel(o->q, o->k_xr_c, 1, NULL, &gs_v, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) { failed = 1; break; }
        if (o->p_clEnqueueNDRangeKernel(o->q, o->k_fin_rr_c, 1, NULL, &gs_one, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) { failed = 1; break; }
        if (o->p_clEnqueueNDRangeKernel(o->q, o->k_pz_c, 1, NULL, &gs_v, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) { failed = 1; break; }
      } else {
        /* y = A p (3x3 blocks) and p.y; alpha; x/r update and r.r; beta; p = r + beta p */
        if (o->p_clEnqueueNDRangeKernel(o->q, o->k_bpap64, 1, NULL, &gs_r, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) { failed = 1; break; }
        if (o->p_clEnqueueNDRangeKernel(o->q, o->k_fin_alpha, 1, NULL, &gs_one, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) { failed = 1; break; }
        if (o->p_clEnqueueNDRangeKernel(o->q, o->k_xr, 1, NULL, &gs_v, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) { failed = 1; break; }
        if (o->p_clEnqueueNDRangeKernel(o->q, o->k_fin_rr, 1, NULL, &gs_one, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) { failed = 1; break; }
        if (o->p_clEnqueueNDRangeKernel(o->q, o->k_pz, 1, NULL, &gs_v, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) { failed = 1; break; }
      }
    }
    if (failed) break;
    if (o->p_clEnqueueReadBuffer(o->q, o->d_state, CL_TRUE, 0, sizeof(s), s, 0, NULL, NULL) != CL_SUCCESS) { failed = 1; break; }
    double bnorm2 = s[ST_BNORM] * s[ST_BNORM];
    if (!(s[ST_RR] == s[ST_RR]) || !(s[ST_ALPHA] == s[ST_ALPHA])) { failed = 1; break; }
    if (s[ST_RR] <= tol2 * bnorm2) converged = 1;
    else if (s[ST_PY] <= 0.0 || s[ST_ALPHA] <= 0.0) { failed = 1; break; }
    if (verbose) {
      printf("  [GPU-CG blk] it=%d rel.res=%.3e (p.y=%.3e alpha=%.3e)\n", iter,
             (s[ST_BNORM] > 0.0) ? sqrt(s[ST_RR]) / s[ST_BNORM] : 0.0, s[ST_PY], s[ST_ALPHA]);
    }
  }

  double t3 = ccx_prof_ms();
  if (failed) return 0;
  /* blocking read on the in-order queue joins all prior work (no extra clFinish wait) */
  if (o->p_clEnqueueReadBuffer(o->q, o->d_x, CL_TRUE, 0, vbytes, x_full, 0, NULL, NULL) != CL_SUCCESS) return 0;
  double t4 = ccx_prof_ms();

  *out_iter = iter;
  *out_rr = s[ST_RR];
  if (t_up_ms) *t_up_ms = t1 - t0;
  if (t_solve_ms) *t_solve_ms = (t3 - t2) + (t4 - t3);
  {
    double bytes_iter = (double)B->tot * 76.0 + (double)nvec * 8.0 * 8.0;
    if (coarse) bytes_iter += (double)nvec * 4.0 * 2.0 * (double)COARSE_NQ;
    double bw = (iter > 0) ? (bytes_iter * iter) / ((t3 - t2) * 1e-3) / 1e9 : 0.0;
    printf(" OpenCL block-SELL-32 (3x3) CG: nk=%d nfull=%d blocks=%d (slots %d, %.1f%% padded) | coarse=%d | iters=%d | "
           "relres=%.3e | upload %.1f ms | solve %.1f ms (%.0f GB/s eff.)\n",
           nk, nfull, B->nb, B->tot, 100.0 * (B->tot - (double)B->nb) / (double)B->tot, coarse, iter,
           (s[ST_BNORM] > 0.0) ? sqrt(s[ST_RR]) / s[ST_BNORM] : 0.0, t1 - t0, t3 - t2, bw);
    fflush(stdout);
  }
  return converged ? 1 : 2;
}

/* =====================================================================================
   Experimental precision variants for comparison (CCX_GPU_PREC=1 pure FP32 block PCG,
   CCX_GPU_PREC=2 FP32 matrix + FP64 vectors with FP64 iterative refinement).
   ===================================================================================== */
static float *block_values_to_f32(const BlockSell *B, int nthreads) {
  size_t nv = (size_t)B->tot * 9;
  float *v32 = (float *)malloc(nv * sizeof(float));
  if (!v32) return NULL;
  #pragma omp parallel for schedule(static) num_threads(nthreads)
  for (int64_t i = 0; i < (int64_t)nv; i++) v32[i] = (float)B->v[i];
  return v32;
}

static int solve_cg_opencl_block_f32(const BlockSell *B, const double *b_full, double *x_full,
                                     double tol, ITG max_iter, int batch,
                                     ITG *out_iter, double *out_rr, int verbose,
                                     double *t_up_ms, double *t_solve_ms, int nthreads,
                                     const double *Qd, const float *Qf, const int *q_active) {
  OclState *o = &g_ocl;
  int nk = B->nk;
  int nvec = nk * VEC_STRIDE;
  int ngv = (nvec + WG_SIZE - 1) / WG_SIZE;
  int ngr = (nk + WG_SIZE - 1) / WG_SIZE;
  size_t gs_v = (size_t)ngv * WG_SIZE;
  size_t gs_r = (size_t)ngr * WG_SIZE;
  size_t ls_vec = WG_SIZE;
  size_t gs_one = WG_SIZE;
  if (!ocl_init_f32()) return 0;

  float *v32 = block_values_to_f32(B, nthreads);
  float *bf = (float *)calloc((size_t)nvec, sizeof(float));
  float *xf = (float *)malloc((size_t)nvec * sizeof(float));
  float *tmpf = (float *)malloc((size_t)nvec * sizeof(float));
  if (!v32 || !bf || !xf || !tmpf) {
    free(v32); free(bf); free(xf); free(tmpf); return 0;
  }
  #pragma omp parallel for schedule(static) num_threads(nthreads)
  for (int i = 0; i < nvec; i++) bf[i] = (float)b_full[i];

  if (!ocl_ensure_buf(&o->d_so, &o->c_so, (size_t)B->ns * sizeof(cl_int))) return 0;
  if (!ocl_ensure_buf(&o->d_sw, &o->c_sw, (size_t)B->ns * sizeof(cl_int))) return 0;
  if (!ocl_ensure_buf(&o->d_nbi, &o->c_nbi, (size_t)B->tot * sizeof(cl_int))) return 0;
  if (!ocl_ensure_buf(&o->d_val32b, &o->c_val32b, (size_t)B->tot * 9 * sizeof(float))) return 0;
  size_t vb4 = (size_t)nvec * sizeof(float);
  if (!ocl_ensure_buf(&o->d_xf, &o->c_xf, vb4)) return 0;
  if (!ocl_ensure_buf(&o->d_rf, &o->c_rf, vb4)) return 0;
  if (!ocl_ensure_buf(&o->d_pf, &o->c_pf, vb4)) return 0;
  if (!ocl_ensure_buf(&o->d_yf, &o->c_yf, vb4)) return 0;
  if (!ocl_ensure_buf(&o->d_prrf, &o->c_prrf, (size_t)7 * (size_t)ngv * sizeof(float))) return 0;
  if (!ocl_ensure_buf(&o->d_statef, &o->c_statef, (size_t)OCL_STATE_C * sizeof(float))) return 0;
  if (!ocl_ensure_buf(&o->d_q, &o->c_q, (size_t)COARSE_NQ * (size_t)nvec * sizeof(float))) return 0;
  if (!ocl_ensure_buf(&o->d_kinvf, &o->c_kinvf, 64 * sizeof(float))) return 0;

  double t0 = ccx_prof_ms();
  if (o->p_clEnqueueWriteBuffer(o->q, o->d_so, CL_FALSE, 0, (size_t)B->ns * sizeof(cl_int), B->so, 0, NULL, NULL) != CL_SUCCESS) return 0;
  if (o->p_clEnqueueWriteBuffer(o->q, o->d_sw, CL_FALSE, 0, (size_t)B->ns * sizeof(cl_int), B->sw, 0, NULL, NULL) != CL_SUCCESS) return 0;
  if (o->p_clEnqueueWriteBuffer(o->q, o->d_nbi, CL_FALSE, 0, (size_t)B->tot * sizeof(cl_int), B->nbi, 0, NULL, NULL) != CL_SUCCESS) return 0;
  if (o->p_clEnqueueWriteBuffer(o->q, o->d_val32b, CL_FALSE, 0, (size_t)B->tot * 9 * sizeof(float), v32, 0, NULL, NULL) != CL_SUCCESS) return 0;
  if (o->p_clEnqueueWriteBuffer(o->q, o->d_rf, CL_FALSE, 0, vb4, bf, 0, NULL, NULL) != CL_SUCCESS) return 0;
  if (ccx_prof_enabled()) o->p_clFinish(o->q);
  double t1 = ccx_prof_ms();

  int converged = 0, failed = 0, coarse = 0;
  cl_int c_nk = (cl_int)nk, c_nvec = (cl_int)nvec, c_tot = (cl_int)B->tot;
  cl_int c_ngv = (cl_int)ngv, c_ngr = (cl_int)ngr;

  OCL_SETARG(o->fk_bpap64, 0, c_nk);
  OCL_SETARG(o->fk_bpap64, 1, c_tot);
  OCL_SETARG(o->fk_bpap64, 2, o->d_so);
  OCL_SETARG(o->fk_bpap64, 3, o->d_sw);
  OCL_SETARG(o->fk_bpap64, 4, o->d_nbi);
  OCL_SETARG(o->fk_bpap64, 5, o->d_val32b);
  OCL_SETARG(o->fk_bpap64, 6, o->d_pf);
  OCL_SETARG(o->fk_bpap64, 7, o->d_yf);
  OCL_SETARG(o->fk_bpap64, 8, o->d_prrf);
  if (failed) return 0;

  if (Qf && q_active) {
    double K[COARSE_NQ * COARSE_NQ];
    for (int i = 0; i < COARSE_NQ * COARSE_NQ; i++) K[i] = 0.0;
    int ok = 1;
    for (int col = 0; col < COARSE_NQ && ok; col++) {
      if (!q_active[col]) continue;
      if (o->p_clEnqueueWriteBuffer(o->q, o->d_pf, CL_TRUE, 0, vb4,
                                    Qf + (size_t)col * (size_t)nvec, 0, NULL, NULL) != CL_SUCCESS) { ok = 0; break; }
      if (o->p_clEnqueueNDRangeKernel(o->q, o->fk_bpap64, 1, NULL, &gs_r, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) { ok = 0; break; }
      if (o->p_clEnqueueReadBuffer(o->q, o->d_yf, CL_TRUE, 0, vb4, tmpf, 0, NULL, NULL) != CL_SUCCESS) { ok = 0; break; }
      double kcol[COARSE_NQ];
      for (int a = 0; a < COARSE_NQ; a++) kcol[a] = 0.0;
      #pragma omp parallel num_threads(nthreads)
      {
        double acc[COARSE_NQ];
        for (int a = 0; a < COARSE_NQ; a++) acc[a] = 0.0;
        #pragma omp for schedule(static)
        for (int i = 0; i < nvec; i++) {
          double t = (double)tmpf[i];
          acc[0] += (double)Qf[i] * t; acc[1] += (double)Qf[nvec + i] * t;
          acc[2] += (double)Qf[2 * nvec + i] * t; acc[3] += (double)Qf[3 * nvec + i] * t;
          acc[4] += (double)Qf[4 * nvec + i] * t; acc[5] += (double)Qf[5 * nvec + i] * t;
        }
        #pragma omp critical
        { for (int a = 0; a < COARSE_NQ; a++) kcol[a] += acc[a]; }
      }
      for (int a = 0; a < COARSE_NQ; a++) K[a * COARSE_NQ + col] = kcol[a];
    }
    if (ok) {
      for (int a = 0; a < COARSE_NQ; a++) for (int b = a + 1; b < COARSE_NQ; b++) {
        double sym = 0.5 * (K[a * COARSE_NQ + b] + K[b * COARSE_NQ + a]);
        K[a * COARSE_NQ + b] = sym; K[b * COARSE_NQ + a] = sym;
      }
      double Kinv[COARSE_NQ * COARSE_NQ];
      if (cholesky_inv6(K, q_active, Kinv)) {
        float Kinvf[COARSE_NQ * COARSE_NQ];
        for (int i = 0; i < 36; i++) Kinvf[i] = (float)Kinv[i];
        if (o->p_clEnqueueWriteBuffer(o->q, o->d_kinvf, CL_FALSE, 0, sizeof(Kinvf), Kinvf, 0, NULL, NULL) == CL_SUCCESS &&
            o->p_clEnqueueWriteBuffer(o->q, o->d_q, CL_FALSE, 0,
                                      (size_t)COARSE_NQ * (size_t)nvec * sizeof(float), Qf, 0, NULL, NULL) == CL_SUCCESS) {
          OCL_SETARG(o->fk_fin_alpha_c, 0, c_ngr);
          OCL_SETARG(o->fk_fin_alpha_c, 1, o->d_prrf);
          OCL_SETARG(o->fk_fin_alpha_c, 2, o->d_statef);
          OCL_SETARG(o->fk_xr_c, 0, c_nvec);
          OCL_SETARG(o->fk_xr_c, 1, c_ngv);
          OCL_SETARG(o->fk_xr_c, 2, o->d_statef);
          OCL_SETARG(o->fk_xr_c, 3, o->d_xf);
          OCL_SETARG(o->fk_xr_c, 4, o->d_rf);
          OCL_SETARG(o->fk_xr_c, 5, o->d_pf);
          OCL_SETARG(o->fk_xr_c, 6, o->d_yf);
          OCL_SETARG(o->fk_xr_c, 7, o->d_q);
          OCL_SETARG(o->fk_xr_c, 8, o->d_prrf);
          OCL_SETARG(o->fk_fin_rr_c, 0, c_ngv);
          OCL_SETARG(o->fk_fin_rr_c, 1, o->d_prrf);
          OCL_SETARG(o->fk_fin_rr_c, 2, o->d_kinvf);
          OCL_SETARG(o->fk_fin_rr_c, 3, o->d_statef);
          OCL_SETARG(o->fk_pz_c, 0, c_nvec);
          OCL_SETARG(o->fk_pz_c, 1, o->d_statef);
          OCL_SETARG(o->fk_pz_c, 2, o->d_rf);
          OCL_SETARG(o->fk_pz_c, 3, o->d_pf);
          OCL_SETARG(o->fk_pz_c, 4, o->d_q);
          OCL_SETARG(o->fk_init_c, 0, c_nvec);
          OCL_SETARG(o->fk_init_c, 1, c_ngv);
          OCL_SETARG(o->fk_init_c, 2, o->d_xf);
          OCL_SETARG(o->fk_init_c, 3, o->d_rf);
          OCL_SETARG(o->fk_init_c, 4, o->d_pf);
          OCL_SETARG(o->fk_init_c, 5, o->d_q);
          OCL_SETARG(o->fk_init_c, 6, o->d_prrf);
          OCL_SETARG(o->fk_fin_init_c, 0, c_ngv);
          OCL_SETARG(o->fk_fin_init_c, 1, o->d_prrf);
          OCL_SETARG(o->fk_fin_init_c, 2, o->d_kinvf);
          OCL_SETARG(o->fk_fin_init_c, 3, o->d_statef);
          if (!failed) coarse = 1;
        }
      }
    }
  }
  if (!coarse) {
    OCL_SETARG(o->fk_fin_alpha, 0, c_ngr);
    OCL_SETARG(o->fk_fin_alpha, 1, o->d_prrf);
    OCL_SETARG(o->fk_fin_alpha, 2, o->d_statef);
    OCL_SETARG(o->fk_xr, 0, c_nvec);
    OCL_SETARG(o->fk_xr, 1, o->d_statef);
    OCL_SETARG(o->fk_xr, 2, o->d_xf);
    OCL_SETARG(o->fk_xr, 3, o->d_rf);
    OCL_SETARG(o->fk_xr, 4, o->d_pf);
    OCL_SETARG(o->fk_xr, 5, o->d_yf);
    OCL_SETARG(o->fk_xr, 6, o->d_prrf);
    OCL_SETARG(o->fk_fin_rr, 0, c_ngv);
    OCL_SETARG(o->fk_fin_rr, 1, o->d_prrf);
    OCL_SETARG(o->fk_fin_rr, 2, o->d_statef);
    OCL_SETARG(o->fk_pz, 0, c_nvec);
    OCL_SETARG(o->fk_pz, 1, o->d_statef);
    OCL_SETARG(o->fk_pz, 2, o->d_rf);
    OCL_SETARG(o->fk_pz, 3, o->d_pf);
    OCL_SETARG(o->fk_init, 0, c_nvec);
    OCL_SETARG(o->fk_init, 1, o->d_xf);
    OCL_SETARG(o->fk_init, 2, o->d_rf);
    OCL_SETARG(o->fk_init, 3, o->d_pf);
    OCL_SETARG(o->fk_init, 4, o->d_prrf);
    OCL_SETARG(o->fk_fin_init, 0, c_ngv);
    OCL_SETARG(o->fk_fin_init, 1, o->d_prrf);
    OCL_SETARG(o->fk_fin_init, 2, o->d_statef);
  }
  if (failed) return 0;
  if (coarse) {
    if (o->p_clEnqueueNDRangeKernel(o->q, o->fk_init_c, 1, NULL, &gs_v, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) return 0;
    if (o->p_clEnqueueNDRangeKernel(o->q, o->fk_fin_init_c, 1, NULL, &gs_one, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) return 0;
    if (o->p_clEnqueueNDRangeKernel(o->q, o->fk_pz_c, 1, NULL, &gs_v, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) return 0;
  } else {
    if (o->p_clEnqueueNDRangeKernel(o->q, o->fk_init, 1, NULL, &gs_v, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) return 0;
    if (o->p_clEnqueueNDRangeKernel(o->q, o->fk_fin_init, 1, NULL, &gs_one, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) return 0;
  }
  double t2 = ccx_prof_ms();
  double tol2 = tol * tol;
  int iter = 0;
  float sf[OCL_STATE_C];
  memset(sf, 0, sizeof(sf));
  while (iter < (int)max_iter && !converged && !failed) {
    int bend = iter + batch;
    if (bend > (int)max_iter) bend = (int)max_iter;
    for (; iter < bend; iter++) {
      cl_kernel kpap = o->fk_bpap64;
      if (o->p_clEnqueueNDRangeKernel(o->q, kpap, 1, NULL, &gs_r, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) { failed = 1; break; }
      if (coarse) {
        if (o->p_clEnqueueNDRangeKernel(o->q, o->fk_fin_alpha_c, 1, NULL, &gs_one, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) { failed = 1; break; }
        if (o->p_clEnqueueNDRangeKernel(o->q, o->fk_xr_c, 1, NULL, &gs_v, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) { failed = 1; break; }
        if (o->p_clEnqueueNDRangeKernel(o->q, o->fk_fin_rr_c, 1, NULL, &gs_one, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) { failed = 1; break; }
        if (o->p_clEnqueueNDRangeKernel(o->q, o->fk_pz_c, 1, NULL, &gs_v, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) { failed = 1; break; }
      } else {
        if (o->p_clEnqueueNDRangeKernel(o->q, o->fk_fin_alpha, 1, NULL, &gs_one, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) { failed = 1; break; }
        if (o->p_clEnqueueNDRangeKernel(o->q, o->fk_xr, 1, NULL, &gs_v, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) { failed = 1; break; }
        if (o->p_clEnqueueNDRangeKernel(o->q, o->fk_fin_rr, 1, NULL, &gs_one, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) { failed = 1; break; }
        if (o->p_clEnqueueNDRangeKernel(o->q, o->fk_pz, 1, NULL, &gs_v, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) { failed = 1; break; }
      }
    }
    if (failed) break;
    if (o->p_clEnqueueReadBuffer(o->q, o->d_statef, CL_TRUE, 0, sizeof(sf), sf, 0, NULL, NULL) != CL_SUCCESS) { failed = 1; break; }
    double rr = (double)sf[ST_RR], bn = (double)sf[ST_BNORM];
    if (!(rr == rr) || !(sf[ST_ALPHA] == sf[ST_ALPHA])) { failed = 1; break; }
    if (rr <= tol2 * bn * bn) converged = 1;
    else if (sf[ST_PY] <= 0.0f || sf[ST_ALPHA] <= 0.0f) { failed = 1; break; }
    if (verbose) printf("  [GPU-CG f32] it=%d rel.res=%.3e\n", iter, (bn > 0.0) ? sqrt(rr) / bn : 0.0);
  }
  double t3 = ccx_prof_ms();
  if (!failed && converged) {
    if (o->p_clEnqueueReadBuffer(o->q, o->d_xf, CL_TRUE, 0, vb4, xf, 0, NULL, NULL) != CL_SUCCESS) failed = 1;
  }
  if (failed || !converged) {
    printf(" OpenCL pure-FP32 block PCG: FAILED/non-converged at iter %d\n", iter);
    free(v32); free(bf); free(xf); free(tmpf);
    return 0;
  }
  #pragma omp parallel for schedule(static) num_threads(nthreads)
  for (int i = 0; i < nvec; i++) x_full[i] = (double)xf[i];
  double t4 = ccx_prof_ms();
  *out_iter = iter;
  *out_rr = (double)sf[ST_RR];
  if (t_up_ms) *t_up_ms = t1 - t0;
  if (t_solve_ms) *t_solve_ms = (t3 - t2) + (t4 - t3);
  {
    double bytes_iter = (double)B->tot * 40.0 + (double)nvec * 4.0 * 8.0;
    if (coarse) bytes_iter += (double)nvec * 4.0 * 2.0 * (double)COARSE_NQ;
    double bw = (iter > 0) ? (bytes_iter * iter) / ((t3 - t2) * 1e-3) / 1e9 : 0.0;
    printf(" OpenCL pure-FP32 block-SELL-32 CG: nk=%d nvec=%d | coarse=%d | iters=%d | relres=%.3e | upload %.1f ms | solve %.1f ms (%.0f GB/s eff.)\n",
           nk, nvec, coarse, iter, (sf[ST_BNORM] > 0.0f) ? sqrt((double)sf[ST_RR]) / (double)sf[ST_BNORM] : 0.0,
           t1 - t0, t3 - t2, bw);
    fflush(stdout);
  }
  free(v32); free(bf); free(xf); free(tmpf);
  return 1;
}

static int solve_cg_opencl_block_mixed(const BlockSell *B, const double *b_full, double *x_full,
                                       double tol, ITG max_iter, int batch,
                                       ITG *out_iter, double *out_rr, int verbose,
                                       double *t_up_ms, double *t_solve_ms, int nthreads,
                                       const double *Qd, const float *Qf, const int *q_active,
                                       double eta) {
  OclState *o = &g_ocl;
  int nk = B->nk;
  int nvec = nk * VEC_STRIDE;
  int ngv = (nvec + WG_SIZE - 1) / WG_SIZE;
  int ngr = (nk + WG_SIZE - 1) / WG_SIZE;
  size_t gs_v = (size_t)ngv * WG_SIZE;
  size_t gs_r = (size_t)ngr * WG_SIZE;
  size_t ls_vec = WG_SIZE;
  size_t gs_one = WG_SIZE;
  size_t vbytes = (size_t)nvec * sizeof(double);
  float *v32 = block_values_to_f32(B, nthreads);
  double *tmpd = (double *)malloc(vbytes);
  if (!v32 || !tmpd) { free(v32); free(tmpd); return 0; }

  if (!ocl_ensure_buf(&o->d_so, &o->c_so, (size_t)B->ns * sizeof(cl_int))) return 0;
  if (!ocl_ensure_buf(&o->d_sw, &o->c_sw, (size_t)B->ns * sizeof(cl_int))) return 0;
  if (!ocl_ensure_buf(&o->d_nbi, &o->c_nbi, (size_t)B->tot * sizeof(cl_int))) return 0;
  if (!ocl_ensure_buf(&o->d_val64, &o->c_val64, (size_t)B->tot * 9 * sizeof(double))) return 0;
  if (!ocl_ensure_buf(&o->d_val32b, &o->c_val32b, (size_t)B->tot * 9 * sizeof(float))) return 0;
  if (!ocl_ensure_buf(&o->d_x, &o->c_x, vbytes)) return 0;
  if (!ocl_ensure_buf(&o->d_r, &o->c_r, vbytes)) return 0;
  if (!ocl_ensure_buf(&o->d_p, &o->c_p, vbytes)) return 0;
  if (!ocl_ensure_buf(&o->d_y, &o->c_y, vbytes)) return 0;
  if (!ocl_ensure_buf(&o->d_prr, &o->c_prr, (size_t)7 * (size_t)ngv * sizeof(double))) return 0;
  if (!ocl_ensure_buf(&o->d_state, &o->c_state, (size_t)OCL_STATE_C * sizeof(double))) return 0;
  if (!ocl_ensure_buf(&o->d_q, &o->c_q, (size_t)COARSE_NQ * (size_t)nvec * sizeof(float))) return 0;
  if (!ocl_ensure_buf(&o->d_kinv, &o->c_kinv, 64 * sizeof(double))) return 0;

  double t0 = ccx_prof_ms();
  if (o->p_clEnqueueWriteBuffer(o->q, o->d_so, CL_FALSE, 0, (size_t)B->ns * sizeof(cl_int), B->so, 0, NULL, NULL) != CL_SUCCESS) return 0;
  if (o->p_clEnqueueWriteBuffer(o->q, o->d_sw, CL_FALSE, 0, (size_t)B->ns * sizeof(cl_int), B->sw, 0, NULL, NULL) != CL_SUCCESS) return 0;
  if (o->p_clEnqueueWriteBuffer(o->q, o->d_nbi, CL_FALSE, 0, (size_t)B->tot * sizeof(cl_int), B->nbi, 0, NULL, NULL) != CL_SUCCESS) return 0;
  if (o->p_clEnqueueWriteBuffer(o->q, o->d_val64, CL_FALSE, 0, (size_t)B->tot * 9 * sizeof(double), B->v, 0, NULL, NULL) != CL_SUCCESS) return 0;
  if (o->p_clEnqueueWriteBuffer(o->q, o->d_val32b, CL_FALSE, 0, (size_t)B->tot * 9 * sizeof(float), v32, 0, NULL, NULL) != CL_SUCCESS) return 0;
  if (ccx_prof_enabled()) o->p_clFinish(o->q);
  double t1 = ccx_prof_ms();

  int failed = 0, coarse = 0;
  cl_int c_nk = (cl_int)nk, c_nvec = (cl_int)nvec, c_tot = (cl_int)B->tot;
  cl_int c_ngv = (cl_int)ngv, c_ngr = (cl_int)ngr;
  /* k_bpap64m: inner SpMV (float32 matrix, float64 vectors); k_bpap64: FP64 outer residual */
  OCL_SETARG(o->k_bpap64m, 0, c_nk);
  OCL_SETARG(o->k_bpap64m, 1, c_tot);
  OCL_SETARG(o->k_bpap64m, 2, o->d_so);
  OCL_SETARG(o->k_bpap64m, 3, o->d_sw);
  OCL_SETARG(o->k_bpap64m, 4, o->d_nbi);
  OCL_SETARG(o->k_bpap64m, 5, o->d_val32b);
  OCL_SETARG(o->k_bpap64m, 6, o->d_p);
  OCL_SETARG(o->k_bpap64m, 7, o->d_y);
  OCL_SETARG(o->k_bpap64m, 8, o->d_prr);
  OCL_SETARG(o->k_bpap64, 0, c_nk);
  OCL_SETARG(o->k_bpap64, 1, c_tot);
  OCL_SETARG(o->k_bpap64, 2, o->d_so);
  OCL_SETARG(o->k_bpap64, 3, o->d_sw);
  OCL_SETARG(o->k_bpap64, 4, o->d_nbi);
  OCL_SETARG(o->k_bpap64, 5, o->d_val64);
  OCL_SETARG(o->k_bpap64, 6, o->d_p);
  OCL_SETARG(o->k_bpap64, 7, o->d_y);
  OCL_SETARG(o->k_bpap64, 8, o->d_prr);
  if (failed) return 0;

  /* coarse preconditioner for the inner A32 operator: K = Q^T A32 Q via k_bpap64m */
  if (Qd && Qf && q_active) {
    double K[COARSE_NQ * COARSE_NQ];
    for (int i = 0; i < COARSE_NQ * COARSE_NQ; i++) K[i] = 0.0;
    int ok = 1;
    for (int col = 0; col < COARSE_NQ && ok; col++) {
      if (!q_active[col]) continue;
      if (o->p_clEnqueueWriteBuffer(o->q, o->d_p, CL_TRUE, 0, vbytes,
                                    Qd + (size_t)col * (size_t)nvec, 0, NULL, NULL) != CL_SUCCESS) { ok = 0; break; }
      if (o->p_clEnqueueNDRangeKernel(o->q, o->k_bpap64m, 1, NULL, &gs_r, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) { ok = 0; break; }
      if (o->p_clEnqueueReadBuffer(o->q, o->d_y, CL_TRUE, 0, vbytes, tmpd, 0, NULL, NULL) != CL_SUCCESS) { ok = 0; break; }
      double kcol[COARSE_NQ]; for (int a = 0; a < COARSE_NQ; a++) kcol[a] = 0.0;
      #pragma omp parallel num_threads(nthreads)
      {
        double acc[COARSE_NQ]; for (int a = 0; a < COARSE_NQ; a++) acc[a] = 0.0;
        #pragma omp for schedule(static)
        for (int i = 0; i < nvec; i++) {
          double t = tmpd[i];
          acc[0] += Qd[i] * t; acc[1] += Qd[nvec + i] * t; acc[2] += Qd[2 * nvec + i] * t;
          acc[3] += Qd[3 * nvec + i] * t; acc[4] += Qd[4 * nvec + i] * t; acc[5] += Qd[5 * nvec + i] * t;
        }
        #pragma omp critical
        { for (int a = 0; a < COARSE_NQ; a++) kcol[a] += acc[a]; }
      }
      for (int a = 0; a < COARSE_NQ; a++) K[a * COARSE_NQ + col] = kcol[a];
    }
    if (ok) {
      for (int a = 0; a < COARSE_NQ; a++) for (int b = a + 1; b < COARSE_NQ; b++) {
        double sym = 0.5 * (K[a * COARSE_NQ + b] + K[b * COARSE_NQ + a]);
        K[a * COARSE_NQ + b] = sym; K[b * COARSE_NQ + a] = sym;
      }
      double Kinv[COARSE_NQ * COARSE_NQ];
      if (cholesky_inv6(K, q_active, Kinv)) {
        if (o->p_clEnqueueWriteBuffer(o->q, o->d_kinv, CL_FALSE, 0, sizeof(Kinv), Kinv, 0, NULL, NULL) == CL_SUCCESS &&
            o->p_clEnqueueWriteBuffer(o->q, o->d_q, CL_FALSE, 0,
                                      (size_t)COARSE_NQ * (size_t)nvec * sizeof(float), Qf, 0, NULL, NULL) == CL_SUCCESS) {
          OCL_SETARG(o->k_fin_alpha_c, 0, c_ngr);
          OCL_SETARG(o->k_fin_alpha_c, 1, o->d_prr);
          OCL_SETARG(o->k_fin_alpha_c, 2, o->d_state);
          OCL_SETARG(o->k_xr_c, 0, c_nvec);
          OCL_SETARG(o->k_xr_c, 1, c_ngv);
          OCL_SETARG(o->k_xr_c, 2, o->d_state);
          OCL_SETARG(o->k_xr_c, 3, o->d_x);
          OCL_SETARG(o->k_xr_c, 4, o->d_r);
          OCL_SETARG(o->k_xr_c, 5, o->d_p);
          OCL_SETARG(o->k_xr_c, 6, o->d_y);
          OCL_SETARG(o->k_xr_c, 7, o->d_q);
          OCL_SETARG(o->k_xr_c, 8, o->d_prr);
          OCL_SETARG(o->k_fin_rr_c, 0, c_ngv);
          OCL_SETARG(o->k_fin_rr_c, 1, o->d_prr);
          OCL_SETARG(o->k_fin_rr_c, 2, o->d_kinv);
          OCL_SETARG(o->k_fin_rr_c, 3, o->d_state);
          OCL_SETARG(o->k_pz_c, 0, c_nvec);
          OCL_SETARG(o->k_pz_c, 1, o->d_state);
          OCL_SETARG(o->k_pz_c, 2, o->d_r);
          OCL_SETARG(o->k_pz_c, 3, o->d_p);
          OCL_SETARG(o->k_pz_c, 4, o->d_q);
          OCL_SETARG(o->k_init_c, 0, c_nvec);
          OCL_SETARG(o->k_init_c, 1, c_ngv);
          OCL_SETARG(o->k_init_c, 2, o->d_x);
          OCL_SETARG(o->k_init_c, 3, o->d_r);
          OCL_SETARG(o->k_init_c, 4, o->d_p);
          OCL_SETARG(o->k_init_c, 5, o->d_q);
          OCL_SETARG(o->k_init_c, 6, o->d_prr);
          OCL_SETARG(o->k_fin_init_c, 0, c_ngv);
          OCL_SETARG(o->k_fin_init_c, 1, o->d_prr);
          OCL_SETARG(o->k_fin_init_c, 2, o->d_kinv);
          OCL_SETARG(o->k_fin_init_c, 3, o->d_state);
          if (!failed) coarse = 1;
        }
      }
    }
  }
  if (!coarse) {
    OCL_SETARG(o->k_fin_alpha, 0, c_ngr);
    OCL_SETARG(o->k_fin_alpha, 1, o->d_prr);
    OCL_SETARG(o->k_fin_alpha, 2, o->d_state);
    OCL_SETARG(o->k_xr, 0, c_nvec);
    OCL_SETARG(o->k_xr, 1, o->d_state);
    OCL_SETARG(o->k_xr, 2, o->d_x);
    OCL_SETARG(o->k_xr, 3, o->d_r);
    OCL_SETARG(o->k_xr, 4, o->d_p);
    OCL_SETARG(o->k_xr, 5, o->d_y);
    OCL_SETARG(o->k_xr, 6, o->d_prr);
    OCL_SETARG(o->k_fin_rr, 0, c_ngv);
    OCL_SETARG(o->k_fin_rr, 1, o->d_prr);
    OCL_SETARG(o->k_fin_rr, 2, o->d_state);
    OCL_SETARG(o->k_pz, 0, c_nvec);
    OCL_SETARG(o->k_pz, 1, o->d_state);
    OCL_SETARG(o->k_pz, 2, o->d_r);
    OCL_SETARG(o->k_pz, 3, o->d_p);
    OCL_SETARG(o->k_init, 0, c_nvec);
    OCL_SETARG(o->k_init, 1, o->d_x);
    OCL_SETARG(o->k_init, 2, o->d_r);
    OCL_SETARG(o->k_init, 3, o->d_p);
    OCL_SETARG(o->k_init, 4, o->d_prr);
    OCL_SETARG(o->k_fin_init, 0, c_ngv);
    OCL_SETARG(o->k_fin_init, 1, o->d_prr);
    OCL_SETARG(o->k_fin_init, 2, o->d_state);
  }
  if (failed) return 0;
  double t2 = ccx_prof_ms();

  double *xt = (double *)calloc((size_t)nvec, sizeof(double));
  double *r64 = (double *)malloc(vbytes);
  double *dvec = (double *)malloc(vbytes);
  if (!xt || !r64 || !dvec) { free(xt); free(r64); free(dvec); free(v32); free(tmpd); return 0; }
  memcpy(r64, b_full, vbytes);
  double bn2 = 0.0;
  for (int i = 0; i < nvec; i++) bn2 += b_full[i] * b_full[i];
  double rn2 = bn2;
  ITG total_inner = 0;
  int refinements = 0, outer_ok = 0, failed_all = 0;
  double eta2 = eta * eta;
  OCL_SETARG(o->k_fin_alpha_c, 0, c_ngr); /* ensure args remain bound after k_bpap64m setup */
  /* k_fin_alpha_c reads part partials from k_bpap64m; coarse path uses it */
  if (coarse) {
    OCL_SETARG(o->k_fin_alpha_c, 1, o->d_prr);
    OCL_SETARG(o->k_fin_alpha_c, 2, o->d_state);
  }
  for (int ref = 0; ref < 30 && !outer_ok && !failed_all; ref++) {
    if ((int)(sqrt(rn2 / (bn2 > 0 ? bn2 : 1.0)) <= tol)) { outer_ok = 1; break; }
    /* inner PCG for A32 d = r64 */
    if (o->p_clEnqueueWriteBuffer(o->q, o->d_r, CL_TRUE, 0, vbytes, r64, 0, NULL, NULL) != CL_SUCCESS) { failed_all = 1; break; }
    if (coarse) {
      if (o->p_clEnqueueNDRangeKernel(o->q, o->k_init_c, 1, NULL, &gs_v, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) { failed_all = 1; break; }
      if (o->p_clEnqueueNDRangeKernel(o->q, o->k_fin_init_c, 1, NULL, &gs_one, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) { failed_all = 1; break; }
      if (o->p_clEnqueueNDRangeKernel(o->q, o->k_pz_c, 1, NULL, &gs_v, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) { failed_all = 1; break; }
    } else {
      if (o->p_clEnqueueNDRangeKernel(o->q, o->k_init, 1, NULL, &gs_v, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) { failed_all = 1; break; }
      if (o->p_clEnqueueNDRangeKernel(o->q, o->k_fin_init, 1, NULL, &gs_one, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) { failed_all = 1; break; }
    }
    int inner_iter = 0, inner_conv = 0, inner_fail = 0;
    double s[OCL_STATE_C]; memset(s, 0, sizeof(s));
    while (inner_iter < (int)max_iter && !inner_conv && !inner_fail) {
      int bend = inner_iter + batch;
      for (; inner_iter < bend; inner_iter++) {
        if (o->p_clEnqueueNDRangeKernel(o->q, o->k_bpap64m, 1, NULL, &gs_r, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) { inner_fail = 1; break; }
        if (coarse) {
          if (o->p_clEnqueueNDRangeKernel(o->q, o->k_fin_alpha_c, 1, NULL, &gs_one, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) { inner_fail = 1; break; }
          if (o->p_clEnqueueNDRangeKernel(o->q, o->k_xr_c, 1, NULL, &gs_v, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) { inner_fail = 1; break; }
          if (o->p_clEnqueueNDRangeKernel(o->q, o->k_fin_rr_c, 1, NULL, &gs_one, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) { inner_fail = 1; break; }
          if (o->p_clEnqueueNDRangeKernel(o->q, o->k_pz_c, 1, NULL, &gs_v, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) { inner_fail = 1; break; }
        } else {
          if (o->p_clEnqueueNDRangeKernel(o->q, o->k_fin_alpha, 1, NULL, &gs_one, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) { inner_fail = 1; break; }
          if (o->p_clEnqueueNDRangeKernel(o->q, o->k_xr, 1, NULL, &gs_v, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) { inner_fail = 1; break; }
          if (o->p_clEnqueueNDRangeKernel(o->q, o->k_fin_rr, 1, NULL, &gs_one, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) { inner_fail = 1; break; }
          if (o->p_clEnqueueNDRangeKernel(o->q, o->k_pz, 1, NULL, &gs_v, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) { inner_fail = 1; break; }
        }
      }
      if (inner_fail) break;
      if (o->p_clEnqueueReadBuffer(o->q, o->d_state, CL_TRUE, 0, sizeof(s), s, 0, NULL, NULL) != CL_SUCCESS) { inner_fail = 1; break; }
      if (!(s[ST_RR] == s[ST_RR]) || !(s[ST_ALPHA] == s[ST_ALPHA])) { inner_fail = 1; break; }
      double bn2i = s[ST_BNORM] * s[ST_BNORM];
      if (s[ST_RR] <= eta2 * bn2i) inner_conv = 1;
      else if (s[ST_PY] <= 0.0 || s[ST_ALPHA] <= 0.0) { inner_fail = 1; break; }
    }
    total_inner += inner_iter;
    if (inner_fail || !inner_conv || total_inner > max_iter) { failed_all = 1; break; }
    if (o->p_clEnqueueReadBuffer(o->q, o->d_x, CL_TRUE, 0, vbytes, dvec, 0, NULL, NULL) != CL_SUCCESS) { failed_all = 1; break; }
    #pragma omp parallel for schedule(static) num_threads(nthreads)
    for (int i = 0; i < nvec; i++) xt[i] += dvec[i];
    /* outer residual r64 = b - A64 xt (FP64 SpMV on the double matrix) */
    if (o->p_clEnqueueWriteBuffer(o->q, o->d_p, CL_TRUE, 0, vbytes, xt, 0, NULL, NULL) != CL_SUCCESS) { failed_all = 1; break; }
    if (o->p_clEnqueueNDRangeKernel(o->q, o->k_bpap64, 1, NULL, &gs_r, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) { failed_all = 1; break; }
    if (o->p_clEnqueueReadBuffer(o->q, o->d_y, CL_TRUE, 0, vbytes, tmpd, 0, NULL, NULL) != CL_SUCCESS) { failed_all = 1; break; }
    double rn2_new = 0.0;
    #pragma omp parallel for reduction(+:rn2_new) schedule(static) num_threads(nthreads)
    for (int i = 0; i < nvec; i++) {
      double ri = b_full[i] - tmpd[i];
      r64[i] = ri;
      rn2_new += ri * ri;
    }
    rn2 = rn2_new;
    refinements++;
    if (verbose) {
      printf("  [GPU-CG mixed] ref=%d inner_it=%d outer_relres=%.3e\n", refinements, inner_iter,
             (bn2 > 0.0) ? sqrt(rn2 / bn2) : 0.0);
    }
  }
  if (!outer_ok && !failed_all) {
    if (sqrt(rn2 / (bn2 > 0 ? bn2 : 1.0)) <= tol) outer_ok = 1;
  }
  double t3 = ccx_prof_ms();
  if (!outer_ok || failed_all) {
    printf(" OpenCL mixed FP32-matrix/FP64-refine PCG: FAILED/non-converged (refs=%d, inner=%d, relres=%.3e)\n",
           refinements, (int)total_inner, (bn2 > 0.0) ? sqrt(rn2 / bn2) : 0.0);
    free(xt); free(r64); free(dvec); free(tmpd); free(v32);
    return 0;
  }
  for (int i = 0; i < nvec; i++) x_full[i] = xt[i];
  *out_iter = total_inner;
  *out_rr = rn2;
  if (t_up_ms) *t_up_ms = t1 - t0;
  if (t_solve_ms) *t_solve_ms = t3 - t2;
  printf(" OpenCL mixed FP32-matrix/FP64-refine block PCG: nk=%d nvec=%d | coarse=%d | refs=%d inner_iters=%d | relres=%.3e | upload(2 matrices) %.1f ms | solve %.1f ms\n",
         nk, nvec, coarse, refinements, (int)total_inner,
         (bn2 > 0.0) ? sqrt(rn2 / bn2) : 0.0, t1 - t0, t3 - t2);
  fflush(stdout);
  free(xt); free(r64); free(dvec); free(tmpd); free(v32);
  return 1;
}

/* =====================================================================================
   Entry point (called from preiter.c for isolver == 2, SOLVER=ITERATIVE SCALING)
   ===================================================================================== */
ITG ccx_fast_cg_solve(const double *ad, const double *au, double *b,
                      const ITG *icol, const ITG *irow, ITG neq, ITG nzs,
                      double *eps, ITG *niter,
                      const ITG *nactdof, ITG nk, ITG mt,
                      const double *co) {
  int nthreads = omp_get_max_threads();
  const char *env_omp = getenv("OMP_NUM_THREADS");
  if (env_omp && atoi(env_omp) > 0) nthreads = atoi(env_omp);
  if (nthreads < 1) nthreads = 1;

  if (neq == 0) { *niter = 0; *eps = 0.0; return 0; }
  if (neq > 2147480000LL || nzs > 1073740000LL) {
    printf(" *ERROR in ccx_fast_cg_solve: system too large for the 32-bit GPU solver path\n");
    *niter = 0; *eps = 0.0; return 1;
  }

  double t_all0 = ccx_prof_ms();
  int n = (int)neq;
  int nnz_full = (int)(neq + 2 * nzs);
  int use_gpu = 0;

  double *d_scale = NULL, *b_scaled = NULL, *x_scaled = NULL;
  NNEW(d_scale, double, neq);
  NNEW(b_scaled, double, neq);

  /* single pass over the equations: diagonal scaling, scaled rhs, mean |b|, ||b||^2 */
  double qam = 0.0, bnorm2 = 0.0;
  ITG iam = 0;
  #pragma omp parallel for reduction(+:qam,bnorm2,iam) schedule(static) num_threads(nthreads)
  for (ITG i = 0; i < neq; i++) {
    double aii = fabs(ad[i]);
    double ds = (aii > 0.0) ? (1.0 / sqrt(aii)) : 1.0;
    d_scale[i] = ds;
    double bs = b[i] * ds;
    b_scaled[i] = bs;
    bnorm2 += bs * bs;
    double abs_bs = fabs(bs);
    if (abs_bs > 1.e-20) { qam += abs_bs; iam++; }
  }
  if (iam > 0) qam = qam / (double)neq;

  if (iam == 0) {
    /* zero right-hand side: solution is zero (no GPU init needed) */
    memset(b, 0, (size_t)neq * sizeof(double));
    *niter = 0; *eps = 0.0;
    SFREE(d_scale); SFREE(b_scaled);
    return 0;
  }

  use_gpu = ocl_init();
  double t_ocl = ccx_prof_ms();
  CCX_PROF_LOG("gpu_solver: ocl_init=%.1f ms (gpu=%d)", t_ocl - t_all0, use_gpu);

  const char *env_tol = getenv("CCX_GPU_TOL");
  double tol = (env_tol && atof(env_tol) > 0.0) ? atof(env_tol) : 1e-8;
  const char *env_maxit = getenv("CCX_GPU_MAXIT");
  ITG max_iter = (env_maxit && atol(env_maxit) > 0) ? (ITG)atol(env_maxit) : (ITG)100000;
  const char *env_batch = getenv("CCX_GPU_BATCH");
  int batch = (env_batch && atoi(env_batch) > 0) ? atoi(env_batch) : 16;
  const char *env_fp32 = getenv("CCX_GPU_FP32");
  int use_fp32 = (env_fp32 && atoi(env_fp32) != 0) ? 1 : 0;
  const char *env_verbose = getenv("CCX_GPU_VERBOSE");
  int verbose = (env_verbose && atoi(env_verbose) != 0) ? 1 : 0;
  const char *env_coarse = getenv("CCX_GPU_COARSE");
  int allow_coarse = !(env_coarse && atoi(env_coarse) == 0);
  const char *env_prec = getenv("CCX_GPU_PREC");
  int prec_mode = (env_prec && atoi(env_prec) > 0) ? atoi(env_prec) : 0;
  const char *env_eta = getenv("CCX_GPU_ETA");
  double refine_eta = (env_eta && atof(env_eta) > 0.0 && atof(env_eta) < 1.0) ? atof(env_eta) : 1e-2;
  int gpu_printed = 0;

  ITG iters_done = 0;
  double rr_final = 0.0;
  int gpu_result = 0;
  int block_attempted = 0, block_done = 0;
  double t_setup_end = 0.0;
  int *row_ptr = NULL, *col_idx = NULL;
  double *val_f64 = NULL;

  /* Phase 1: direct 3x3 node-block path, built straight from CalculiX's column storage
     (no eq-CSR, so ~2 GB less host memory and ~1 s less setup at k=20).
     Enabled when the equation numbering maps onto mechanical 3-dof nodes; CCX_GPU_BLOCK=0
     disables it. */
  if (use_gpu && !use_fp32) {
    const char *env_block = getenv("CCX_GPU_BLOCK");
    int allow_block = !(env_block && atoi(env_block) == 0);
    if (allow_block && nactdof && nk > 0 && mt >= 4) {
      int nfull = 0;
      int *eq_node = NULL, *eq_dir = NULL, *node_eq = NULL;
      NNEW(eq_node, int, neq); NNEW(eq_dir, int, neq); NNEW(node_eq, int, 3 * (size_t)nk);
      double t_map0 = ccx_prof_ms();
      int map_ok = make_node_map(nactdof, nk, mt, neq, eq_node, eq_dir, node_eq, &nfull);
      double t_map1 = ccx_prof_ms();
      CCX_PROF_LOG("gpu_solver: node_map=%.1f ms (ok=%d)", t_map1 - t_map0, map_ok);
      if (map_ok) {
        int nvec = (int)nk * VEC_STRIDE;
        double *b_full = NULL, *x_full = NULL;
        NNEW(b_full, double, nvec);
        NNEW(x_full, double, nvec);
        BlockSell B;
        memset(&B, 0, sizeof(B));
        double t_up = 0.0, t_solve = 0.0;
        double t_b0 = ccx_prof_ms();
        int build_ok = build_block_direct(ad, au, icol, irow, neq, nzs, eq_node, eq_dir, node_eq,
                               (int)nk, nfull, d_scale, &B, nthreads);
        CCX_PROF_LOG("gpu_solver: block_build=%.1f ms (ok=%d)", ccx_prof_ms() - t_b0, build_ok);
        if (build_ok) {
          block_attempted = 1;
          t_setup_end = ccx_prof_ms();
          #pragma omp parallel for schedule(static) num_threads(nthreads)
          for (ITG e = 0; e < neq; e++) b_full[VEC_STRIDE * (eq_node[e] - 1) + eq_dir[e]] = b_scaled[e];
          double *Qd = NULL;
          float *Qf = NULL;
          int q_active[COARSE_NQ];
          memset(q_active, 0, sizeof(q_active));
          if (allow_coarse && co) {
            Qd = (double *)malloc((size_t)COARSE_NQ * (size_t)nvec * sizeof(double));
            Qf = (float *)malloc((size_t)COARSE_NQ * (size_t)nvec * sizeof(float));
            if (!Qd || !Qf || !build_rigid_modes(co, node_eq, d_scale, (int)nk, nthreads, Qd, Qf, q_active)) {
              if (Qd) free(Qd);
              if (Qf) free(Qf);
              Qd = NULL; Qf = NULL;
              memset(q_active, 0, sizeof(q_active));
            }
          }
          if (!gpu_printed) {
            printf(" Solving the system of equations using the OpenCL GPU float64 block-SELL-32 (3x3 node-block) CG solver (%s)\n", g_ocl.devname);
            fflush(stdout);
            gpu_printed = 1;
          }
          if (prec_mode == 1) {
            gpu_result = solve_cg_opencl_block_f32(&B, b_full, x_full, tol, max_iter, batch,
                                                   &iters_done, &rr_final, verbose, &t_up, &t_solve,
                                                   nthreads, Qd, Qf, q_active);
          } else if (prec_mode == 2) {
            gpu_result = solve_cg_opencl_block_mixed(&B, b_full, x_full, tol, max_iter, batch,
                                                     &iters_done, &rr_final, verbose, &t_up, &t_solve,
                                                     nthreads, Qd, Qf, q_active, refine_eta);
          } else {
            gpu_result = solve_cg_opencl_block(&B, b_full, x_full, tol, max_iter, batch,
                                               &iters_done, &rr_final, verbose, &t_up, &t_solve,
                                               nthreads, Qd, Qf, q_active);
          }
          if (gpu_result == 1) {
            block_done = 1;
            #pragma omp parallel for schedule(static) num_threads(nthreads)
            for (ITG e = 0; e < neq; e++) b[e] = x_full[VEC_STRIDE * (eq_node[e] - 1) + eq_dir[e]] * d_scale[e];
          }
          if (Qd) free(Qd);
          if (Qf) free(Qf);
          free_block_sell(&B);
        }
        SFREE(b_full);
        SFREE(x_full);
      }
      SFREE(eq_node);
      SFREE(eq_dir);
      SFREE(node_eq);
    }
  }

  /* Phase 2: scalar SELL-32 / CPU fallback need the full symmetric eq-CSR; build it
     only when the direct block path was not used or did not finish. */
  if (!block_done) {
    NNEW(x_scaled, double, neq);
    NNEW(row_ptr, int, neq + 1);
    NNEW(col_idx, int, nnz_full);
    NNEW(val_f64, double, nnz_full);
    build_scaled_full_csr(ad, au, icol, irow, neq, nzs, nthreads, d_scale, row_ptr, col_idx, val_f64);
    t_setup_end = ccx_prof_ms();
    if (use_gpu && !block_attempted) {
      SellMatrix S;
      memset(&S, 0, sizeof(S));
      double t_setup = 0.0, t_up = 0.0, t_solve = 0.0;
      if (build_sell32(n, row_ptr, col_idx, val_f64, use_fp32, &S, nthreads)) {
        if (!gpu_printed) {
          printf(" Solving the system of equations using the OpenCL GPU %s SELL-32 CG solver (%s)\n",
                 use_fp32 ? "float32-matrix/float64-vector" : "float64", g_ocl.devname);
          fflush(stdout);
          gpu_printed = 1;
        }
        gpu_result = solve_cg_opencl(n, nnz_full, &S, use_fp32,
                                     b_scaled, x_scaled, tol, max_iter, batch,
                                     &iters_done, &rr_final, verbose,
                                     &t_setup, &t_up, &t_solve);
        free_sell32(&S);
      }
    }
  }

  int ran_on_gpu = (gpu_result == 1);
  if (gpu_result == 2) {
    /* did not reach the requested tolerance: fall back to the CPU solver for a safe answer */
    printf(" *WARNING in ccx_fast_cg_solve: OpenCL CG stopped at rel.residual %.3e after %d iterations;"
           " falling back to the OpenMP CSR CG\n", sqrt(rr_final / (bnorm2 > 0 ? bnorm2 : 1.0)), (int)iters_done);
  }

  if (!ran_on_gpu) {
    double tol_limit = 0.005 * qam; /* same stopping rule as pcgsolver / previous CPU fallback */
    printf(" Solving the system of equations using the OpenMP CSR iterative solver (%d threads)\n\n", nthreads);
    solve_cg_cpu_omp(n, nnz_full, row_ptr, col_idx, val_f64, b_scaled, x_scaled,
                     tol_limit, 5000000, &iters_done, &rr_final, nthreads);
  }

  if (!block_done) {
    #pragma omp parallel for schedule(static) num_threads(nthreads)
    for (ITG i = 0; i < neq; i++) b[i] = x_scaled[i] * d_scale[i];
  }

  double t_end = ccx_prof_ms();
  CCX_PROF_LOG("fast_cg_solve: total=%.2f ms (setup=%.2f ms, gpu=%d, block=%d, fp32=%d, nt=%d, niter=%d, neq=%d, nnz=%d)",
               t_end - t_all0, (t_setup_end > 0.0) ? t_setup_end - t_all0 : 0.0,
               ran_on_gpu, block_done, use_fp32, nthreads, (int)iters_done, (int)neq, nnz_full);

  *eps = rr_final;
  *niter = iters_done;

  SFREE(d_scale);
  SFREE(b_scaled);
  if (x_scaled) SFREE(x_scaled);
  if (row_ptr) SFREE(row_ptr);
  if (col_idx) SFREE(col_idx);
  if (val_f64) SFREE(val_f64);
  return 0;
}
