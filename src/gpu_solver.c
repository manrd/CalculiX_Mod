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
#define OCL_STATE_N 8

/* device-side scalar state layout (double[8]) */
#define ST_ALPHA 0
#define ST_BETA  1
#define ST_RR    2
#define ST_PY    3
#define ST_RAM   4
#define ST_RRNEW 5
#define ST_BNORM 6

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
"/* x += alpha p; r -= alpha y; partial r.r and max|r|                                   */\n"
"__kernel void k_xr(int n, __global const double *s, __global double *x, __global double *r,\n"
"                   __global const double *p, __global const double *y,\n"
"                   __global double *prr, __global double *pram) {\n"
"  __local double sa[WG]; __local double sb[WG];\n"
"  int i = get_global_id(0), l = get_local_id(0);\n"
"  double rr = 0.0, rm = 0.0;\n"
"  if (i < n) {\n"
"    double a = s[0];\n"
"    double ri = r[i] - a * y[i];\n"
"    x[i] += a * p[i];\n"
"    r[i] = ri; rr = ri * ri; rm = fabs(ri);\n"
"  }\n"
"  sa[l] = rr; sb[l] = rm; barrier(CLK_LOCAL_MEM_FENCE);\n"
"  for (int st = WG >> 1; st > 0; st >>= 1) {\n"
"    if (l < st) { sa[l] += sa[l + st]; sb[l] = fmax(sb[l], sb[l + st]); }\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"  }\n"
"  if (l == 0) { int g = get_group_id(0); prr[g] = sa[0]; pram[g] = sb[0]; }\n"
"}\n"
"\n"
"/* reduce r.r and max|r| -> beta = rr_new/rr_old, rr = rr_new                         */\n"
"__kernel void k_fin_rr(int ng, __global const double *prr, __global const double *pram, __global double *s) {\n"
"  __local double sa[WG]; __local double sb[WG];\n"
"  int l = get_local_id(0); double t = 0.0, m = 0.0;\n"
"  for (int k = l; k < ng; k += WG) { t += prr[k]; m = fmax(m, pram[k]); }\n"
"  sa[l] = t; sb[l] = m; barrier(CLK_LOCAL_MEM_FENCE);\n"
"  for (int st = WG >> 1; st > 0; st >>= 1) {\n"
"    if (l < st) { sa[l] += sa[l + st]; sb[l] = fmax(sb[l], sb[l + st]); }\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"  }\n"
"  if (l == 0) {\n"
"    double rr = sa[0];\n"
"    s[5] = rr; s[4] = sb[0];\n"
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
"    s[0] = 0.0; s[1] = 0.0; s[2] = rr; s[3] = 0.0; s[4] = 0.0; s[5] = rr; s[6] = sqrt(rr);\n"
"  }\n"
"}\n"
"\n"
"/* 3x3 node-block SELL SpMV: row i = FE node i, three components AoS at 3*node+d.     */\n"
"/* The nine entries of a block live in nine planes vb[t*tot + slot] (t = rowdof*3+    */\n"
"/* coldof) so every warp load is a contiguous BCS-lane read; neighbour node at nbi[slot].*/\n"
"#ifndef BCS\n"
"#define BCS 32\n"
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
"      int q = 3 * nbi[slot];\n"
"      double x0 = p[q], x1 = p[q + 1], x2 = p[q + 2];\n"
"      y0 += vb[slot] * x0 + vb[tot + slot] * x1 + vb[2 * tot + slot] * x2;\n"
"      y1 += vb[3 * tot + slot] * x0 + vb[4 * tot + slot] * x1 + vb[5 * tot + slot] * x2;\n"
"      y2 += vb[6 * tot + slot] * x0 + vb[7 * tot + slot] * x1 + vb[8 * tot + slot] * x2;\n"
"    }\n"
"    int qi = 3 * i;\n"
"    y[qi] = y0; y[qi + 1] = y1; y[qi + 2] = y2;\n"
"    t = p[qi] * y0 + p[qi + 1] * y1 + p[qi + 2] * y2;\n"
"  }\n"
"  sh[l] = t; barrier(CLK_LOCAL_MEM_FENCE);\n"
"  for (int st = WG >> 1; st > 0; st >>= 1) { if (l < st) sh[l] += sh[l + st]; barrier(CLK_LOCAL_MEM_FENCE); }\n"
"  if (l == 0) part[get_group_id(0)] = sh[0];\n"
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
  char devname[256];
  char devver[128];
  cl_uint cu;
  cl_ulong globmem, maxalloc;
  int fp64;
  /* persistent device buffers, grown on demand */
  cl_mem d_so, d_sw, d_nbi, d_val64, d_val32;
  cl_mem d_x, d_r, d_p, d_y, d_prr, d_pram, d_state;
  size_t c_so, c_sw, c_nbi, c_val64, c_val32;
  size_t c_x, c_r, c_p, c_y, c_prr, c_pram, c_state;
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
    snprintf(build_opts, sizeof(build_opts), "-DBCS=%d", BLOCK_CS);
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
  if (!g_ocl.k_pap64 || !g_ocl.k_pap32 || !g_ocl.k_bpap64 || !g_ocl.k_fin_alpha || !g_ocl.k_xr ||
      !g_ocl.k_fin_rr || !g_ocl.k_pz || !g_ocl.k_init || !g_ocl.k_fin_init)
    return 0;
  g_ocl.state = 1;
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
  #pragma omp parallel for schedule(static) num_threads(nthreads)
  for (ITG i = 0; i < neq; i++) {
    double aii = fabs(ad[i]);
    d_scale[i] = (aii > 0.0) ? (1.0 / sqrt(aii)) : 1.0;
  }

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
  for (int i = 0; i < nfull; i++) node_eq[i] = -1;
  for (ITG i = 0; i < neq; i++) { eq_node[i] = -1; eq_dir[i] = -1; }
  ITG count = 0;
  for (ITG n = 0; n < nk; n++) {
    const ITG *row = nactdof + (size_t)mt * (size_t)n;
    for (int d = 0; d < 3; d++) {
      ITG e = row[d + 1];
      if (e > 0) {
        if (e > neq) return 0;
        if (node_eq[3 * n + d] != -1 || eq_node[e - 1] != -1) return 0;
        node_eq[3 * n + d] = (int)(e - 1);
        eq_node[e - 1] = (int)n;
        eq_dir[e - 1] = d;
        count++;
      }
    }
    for (ITG j = 4; j < mt; j++) {
      if (row[j] > 0) return 0;
    }
  }
  if (count != neq) return 0;
  *nfull_out = nfull;
  return 1;
}

/* Convert the scaled symmetric eq-CSR into block-SELL-32 (node rows, dense 3x3 blocks). */
static int build_block_sell32(int nk, int nfull, const int *row_ptr, const int *col_idx,
                              const double *val64, const int *eq_node, const int *eq_dir,
                              const int *node_eq, BlockSell *B, int nthreads) {
  int ns = (nk + BLOCK_CS - 1) / BLOCK_CS;
  int *sw = (int *)calloc((size_t)ns, sizeof(int));
  int *so = (int *)malloc((size_t)ns * sizeof(int));
  int *deg = (int *)calloc((size_t)nk, sizeof(int));
  int *stamp = (int *)calloc((size_t)nthreads * (size_t)nk, sizeof(int));
  int *loc = (int *)malloc((size_t)nthreads * (size_t)nk * sizeof(int));
  if (!sw || !so || !deg || !stamp || !loc) {
    free(sw); free(so); free(deg); free(stamp); free(loc); return 0;
  }
  /* Pass A: degree of every node (distinct neighbouring nodes).  The stamp array is
     shared by all rows of a thread, so every row uses a fresh generation value. */
  #pragma omp parallel num_threads(nthreads)
  {
    int tid = omp_get_thread_num();
    int *st = stamp + (size_t)tid * (size_t)nk;
    int gen = 0;
    #pragma omp for schedule(static)
    for (int i = 0; i < nk; i++) {
      int cnt = 0;
      gen++;
      for (int d = 0; d < 3; d++) {
        int e = node_eq[3 * i + d];
        if (e < 0) continue;
        for (int k = row_ptr[e]; k < row_ptr[e + 1]; k++) {
          int j = eq_node[col_idx[k]];
          if (j == i || st[j] == gen) continue;
          st[j] = gen; cnt++;
        }
      }
      deg[i] = cnt;
    }
  }
  int *nbr_off = (int *)malloc((size_t)(nk + 1) * sizeof(int));
  if (!nbr_off) { free(sw); free(so); free(deg); free(stamp); free(loc); return 0; }
  nbr_off[0] = 0;
  for (int i = 0; i < nk; i++) nbr_off[i + 1] = nbr_off[i] + deg[i];
  long long nb_nbr = nbr_off[nk];
  int *nbr = (int *)malloc((size_t)(nb_nbr > 0 ? nb_nbr : 1) * sizeof(int));
  if (!nbr) { free(nbr_off); free(sw); free(so); free(deg); free(stamp); free(loc); return 0; }
  memset(stamp, 0, (size_t)nthreads * (size_t)nk * sizeof(int)); /* sentinel below is tid+1; reset */
  /* Pass B: store neighbour lists (discovery order = deterministic) */
  #pragma omp parallel num_threads(nthreads)
  {
    int tid = omp_get_thread_num();
    int *st = stamp + (size_t)tid * (size_t)nk;
    int gen = 0;
    #pragma omp for schedule(static)
    for (int i = 0; i < nk; i++) {
      int cnt = 0;
      gen++;
      int *dst = nbr + nbr_off[i];
      for (int d = 0; d < 3; d++) {
        int e = node_eq[3 * i + d];
        if (e < 0) continue;
        for (int k = row_ptr[e]; k < row_ptr[e + 1]; k++) {
          int j = eq_node[col_idx[k]];
          if (j == i || st[j] == gen) continue;
          st[j] = gen; dst[cnt++] = j;
        }
      }
    }
  }
  /* slice widths and offsets, block row length = deg + 1 (slot 0 = diagonal block).
     Natural node order is kept on purpose: degree-sorting the rows cut the SELL padding
     from 6.7 % to 0.1 % at k=10 but cost 3 % in solve time because consecutive lanes no
     longer touch nearby nodes, so the neighbour gathers lost their cache locality. */
  for (int i = 0; i < nk; i++) {
    int s = i / BLOCK_CS, len = deg[i] + 1;
    if (len > sw[s]) sw[s] = len;
  }
  long long totll = 0;
  for (int s = 0; s < ns; s++) { so[s] = (int)totll; totll += (long long)sw[s] * BLOCK_CS; }
  if (totll > 2147480000LL / 9) { free(nbr_off); free(nbr); free(sw); free(so); free(deg); free(stamp); free(loc); return 0; }
  int tot = (int)totll;
  int *nbi = (int *)calloc((size_t)tot, sizeof(int));
  double *v = (double *)calloc((size_t)tot * 9, sizeof(double));
  if (!nbi || !v) {
    free(nbr_off); free(nbr); free(sw); free(so); free(deg); free(stamp); free(loc);
    free(nbi); free(v); return 0;
  }
  memset(stamp, 0, (size_t)nthreads * (size_t)nk * sizeof(int));
  /* Pass C: fill the 3x3 blocks in the slice-local layout
     v[9*so[sl] + j*(9*BCS) + t*BCS + lane], t = rowdof*3 + coldof                */
  #pragma omp parallel num_threads(nthreads)
  {
    int tid = omp_get_thread_num();
    int *st = stamp + (size_t)tid * (size_t)nk;
    int *lc = loc + (size_t)tid * (size_t)nk;
    int gen = 0;
    #pragma omp for schedule(static)
    for (int i = 0; i < nk; i++) {
      int sl = i / BLOCK_CS, lane = i - sl * BLOCK_CS;
      int so_s = so[sl], base = so_s + lane;
      gen++;
      /* local slots: 0 = diagonal, 1..deg = neighbours in stored order */
      st[i] = gen; lc[i] = 0;
      int *nb_i = nbr + nbr_off[i];
      for (int t = 0; t < deg[i]; t++) { st[nb_i[t]] = gen; lc[nb_i[t]] = t + 1; }
      /* neighbour ids: slot 0 is the diagonal block; nbi of padded slots stays 0 (value 0) */
      for (int t = 0; t < deg[i]; t++) nbi[base + (t + 1) * BLOCK_CS] = nb_i[t];
      nbi[base] = i;
      /* diagonal block: identity on inactive dofs (nine planes v[t*tot + slot]) */
      for (int d = 0; d < 3; d++) {
        if (node_eq[3 * i + d] < 0) v[(size_t)(d * 3 + d) * (size_t)tot + (size_t)base] = 1.0;
      }
      /* scatter the three active equation rows (already symmetrically scaled) */
      for (int d = 0; d < 3; d++) {
        int e = node_eq[3 * i + d];
        if (e < 0) continue;
        for (int k = row_ptr[e]; k < row_ptr[e + 1]; k++) {
          int c = col_idx[k];
          int j = eq_node[c];
          int bit = lc[j];
          size_t slot = (size_t)(base + bit * BLOCK_CS);
          v[(size_t)(d * 3 + eq_dir[c]) * (size_t)tot + slot] = val64[k];
        }
      }
    }
  }
  long long nbll = (long long)nk + nb_nbr; /* diagonal blocks + neighbour blocks */
  free(nbr_off); free(nbr); free(deg); free(stamp); free(loc);
  B->ns = ns; B->tot = tot; B->nb = (int)nbll; B->nk = nk; B->nfull = nfull;
  B->so = so; B->sw = sw; B->nbi = nbi; B->v = v;
  return 1;
}

/* Direct block-SELL builder from CalculiX's column storage (ad, au, icol, irow).
   Skips the eq-CSR entirely (saves ~2 GB of host arrays and ~1 s at k=20).
   Runs only when the quota of CalculiX storage holds: au entries have row equation >=
   column equation and equation numbering is monotone in node index (guaranteed by
   mastruct); otherwise it returns 0 and the caller goes through the CSR path.

   Layout of the node graph:
     up list of node i  = neighbours j > i, discovered in the columns of i (deduped);
     full neighbour list of node i = [up neighbours | lower neighbours appended in
     ascending lower-node order]; rev[] gives, for every neighbour-list position of i,
     the position of i in that neighbour's list (needed for the transposed 3x3 block). */
static int build_block_direct(const double *ad, const double *au, const ITG *icol, const ITG *irow,
                              ITG neq, ITG nzs, const int *eq_node, const int *eq_dir,
                              const int *node_eq, int nk, int nfull,
                              const double *d_scale, BlockSell *B, int nthreads) {
  (void)neq;
  int ns = (nk + BLOCK_CS - 1) / BLOCK_CS;
  ITG *col_off = (ITG *)malloc((size_t)(neq + 1) * sizeof(ITG));
  int *updeg = (int *)calloc((size_t)nk, sizeof(int));
  int *stamp = (int *)calloc((size_t)nthreads * (size_t)nk, sizeof(int));
  if (!col_off || !updeg || !stamp) {
    free(col_off); free(updeg); free(stamp); return 0;
  }
  col_off[0] = 0;
  for (ITG c = 0; c < neq; c++) col_off[c + 1] = col_off[c] + icol[c];
  if (col_off[neq] != nzs) { free(col_off); free(updeg); free(stamp); return 0; }
  int bad = 0;
  /* Pass A1: count up-neighbours per node */
  #pragma omp parallel num_threads(nthreads)
  {
    int tid = omp_get_thread_num();
    int *st = stamp + (size_t)tid * (size_t)nk;
    int gen = 0;
    #pragma omp for schedule(static)
    for (int i = 0; i < nk; i++) {
      int cnt = 0;
      gen++;
      for (int d = 0; d < 3; d++) {
        int e = node_eq[3 * i + d];
        if (e < 0) continue;
        for (ITG k = col_off[e]; k < col_off[e + 1]; k++) {
          ITG r = irow[k] - 1;
          if (r < e) { bad = 1; continue; }
          int nr = eq_node[r];
          if (nr == i || st[nr] == gen) continue;
          st[nr] = gen; cnt++;
        }
      }
      updeg[i] = cnt;
    }
  }
  if (bad) { free(col_off); free(updeg); free(stamp); return 0; }
  int *up_off = (int *)malloc((size_t)(nk + 1) * sizeof(int));
  if (!up_off) { free(col_off); free(updeg); free(stamp); return 0; }
  up_off[0] = 0;
  for (int i = 0; i < nk; i++) up_off[i + 1] = up_off[i] + updeg[i];
  int nup = up_off[nk];
  int *up_nbr = (int *)malloc((size_t)(nup > 0 ? nup : 1) * sizeof(int));
  int *deg = (int *)calloc((size_t)nk, sizeof(int));
  if (!up_nbr || !deg) { free(up_nbr); free(deg); free(up_off); free(col_off); free(updeg); free(stamp); return 0; }
  memset(stamp, 0, (size_t)nthreads * (size_t)nk * sizeof(int));
  /* Pass A2: store up-neighbour lists */
  #pragma omp parallel num_threads(nthreads)
  {
    int tid = omp_get_thread_num();
    int *st = stamp + (size_t)tid * (size_t)nk;
    int gen = 0;
    #pragma omp for schedule(static)
    for (int i = 0; i < nk; i++) {
      int cnt = 0;
      gen++;
      int *dst = up_nbr + up_off[i];
      for (int d = 0; d < 3; d++) {
        int e = node_eq[3 * i + d];
        if (e < 0) continue;
        for (ITG k = col_off[e]; k < col_off[e + 1]; k++) {
          ITG r = irow[k] - 1;
          if (r < e) continue;
          int nr = eq_node[r];
          if (nr == i || st[nr] == gen) continue;
          st[nr] = gen; dst[cnt++] = nr;
        }
      }
    }
  }
  free(stamp);
  /* symmetric merge: full neighbour list [up | lower] and reverse position map */
  int *nbr_off = (int *)malloc((size_t)(nk + 1) * sizeof(int));
  int *cursor = (int *)malloc((size_t)nk * sizeof(int));
  if (!nbr_off || !cursor) {
    free(cursor); free(nbr_off); free(up_nbr); free(deg); free(up_off); free(col_off); free(updeg); return 0;
  }
  for (int e = 0; e < nup; e++) deg[up_nbr[e]]++; /* lower counts */
  for (int i = 0; i < nk; i++) deg[i] += updeg[i];
  nbr_off[0] = 0;
  for (int i = 0; i < nk; i++) nbr_off[i + 1] = nbr_off[i] + deg[i];
  long long nedgell = nbr_off[nk];
  int *nbr = (int *)malloc((size_t)(nedgell > 0 ? nedgell : 1) * sizeof(int));
  int *rev = (int *)malloc((size_t)(nedgell > 0 ? nedgell : 1) * sizeof(int));
  if (!nbr || !rev) {
    free(nbr); free(rev); free(cursor); free(nbr_off); free(up_nbr); free(deg); free(up_off); free(col_off); free(updeg);
    return 0;
  }
  for (int i = 0; i < nk; i++) {
    memcpy(nbr + nbr_off[i], up_nbr + up_off[i], (size_t)updeg[i] * sizeof(int));
    cursor[i] = nbr_off[i] + updeg[i];
  }
  for (int i = 0; i < nk; i++) {
    int base = nbr_off[i];
    for (int t = 0; t < updeg[i]; t++) {
      int j = nbr[base + t];
      int pj = cursor[j]++;
      nbr[pj] = i;
      rev[base + t] = pj - nbr_off[j];
      rev[pj] = t;
    }
  }
  free(cursor); free(up_nbr); free(up_off); free(updeg);
  /* slice widths, offsets and allocations */
  int *sw = (int *)calloc((size_t)ns, sizeof(int));
  int *so = (int *)malloc((size_t)ns * sizeof(int));
  if (!sw || !so) {
    free(sw); free(so); free(nbr); free(rev); free(deg); free(nbr_off); free(col_off); return 0;
  }
  for (int i = 0; i < nk; i++) {
    int s = i / BLOCK_CS, len = deg[i] + 1;
    if (len > sw[s]) sw[s] = len;
  }
  long long totll = 0;
  for (int s = 0; s < ns; s++) { so[s] = (int)totll; totll += (long long)sw[s] * BLOCK_CS; }
  if (totll > 2147480000LL / 9) {
    free(sw); free(so); free(nbr); free(rev); free(deg); free(nbr_off); free(col_off); return 0;
  }
  int tot = (int)totll;
  int *nbi = (int *)calloc((size_t)tot, sizeof(int));
  double *v = (double *)calloc((size_t)tot * 9, sizeof(double));
  int *stamp2 = (int *)calloc((size_t)nthreads * (size_t)nk, sizeof(int));
  int *loc = (int *)malloc((size_t)nthreads * (size_t)nk * sizeof(int));
  if (!nbi || !v || !stamp2 || !loc) {
    free(sw); free(so); free(nbr); free(rev); free(deg); free(nbr_off); free(col_off);
    free(nbi); free(v); free(stamp2); free(loc); return 0;
  }
  long long nbll = (long long)nk + nedgell; /* diagonal blocks + directed neighbour blocks */
  /* Pass B: fill the 3x3 blocks (see build_block_sell32 for the layout) */
  #pragma omp parallel num_threads(nthreads)
  {
    int tid = omp_get_thread_num();
    int *st = stamp2 + (size_t)tid * (size_t)nk;
    int *lc = loc + (size_t)tid * (size_t)nk;
    int gen = 0;
    #pragma omp for schedule(static)
    for (int i = 0; i < nk; i++) {
      int sl = i / BLOCK_CS, lane = i - sl * BLOCK_CS;
      int base = so[sl] + lane;
      gen++;
      st[i] = gen; lc[i] = 0;
      int *nbr_i = nbr + nbr_off[i];
      int di = deg[i];
      for (int t = 0; t < di; t++) { st[nbr_i[t]] = gen; lc[nbr_i[t]] = t + 1; }
      for (int t = 0; t < di; t++) nbi[base + (t + 1) * BLOCK_CS] = nbr_i[t];
      nbi[base] = i;
      /* diagonal block: identity on inactive dofs (nine planes v[t*tot + slot]) */
      for (int d = 0; d < 3; d++) {
        if (node_eq[3 * i + d] < 0) v[(size_t)(d * 3 + d) * (size_t)tot + (size_t)base] = 1.0;
      }
      for (int d = 0; d < 3; d++) {
        int e = node_eq[3 * i + d];
        if (e < 0) continue;
        v[(size_t)(d * 3 + d) * (size_t)tot + (size_t)base] = ad[e] * d_scale[e] * d_scale[e];
        for (ITG k = col_off[e]; k < col_off[e + 1]; k++) {
          ITG r = irow[k] - 1;
          if (r < e) continue;
          double a = au[k] * d_scale[e] * d_scale[r];
          int nr = eq_node[r];
          int dr = eq_dir[r];
          if (nr == i) {
            v[(size_t)(d * 3 + dr) * (size_t)tot + (size_t)base] = a;
            if (dr != d) v[(size_t)(dr * 3 + d) * (size_t)tot + (size_t)base] = a;
          } else {
            int pi = lc[nr];
            int pj = rev[nbr_off[i] + pi - 1] + 1;
            v[(size_t)(d * 3 + dr) * (size_t)tot + (size_t)(base + pi * BLOCK_CS)] = a;
            size_t base_nr = (size_t)so[nr / BLOCK_CS] + (size_t)(nr % BLOCK_CS);
            v[(size_t)(dr * 3 + d) * (size_t)tot + base_nr + (size_t)(pj * BLOCK_CS)] = a;
          }
        }
      }
    }
  }
  free(nbr); free(rev); free(deg); free(nbr_off); free(col_off); free(stamp2); free(loc);
  B->ns = ns; B->tot = tot; B->nb = (int)nbll; B->nk = nk; B->nfull = nfull;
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
  if (!ocl_ensure_buf(&o->d_pram, &o->c_pram, (size_t)ng * sizeof(double))) return 0;
  if (!ocl_ensure_buf(&o->d_state, &o->c_state, OCL_STATE_N * sizeof(double))) return 0;

  double t0 = ccx_prof_ms();
  /* upload pattern + values + right-hand side */
  if (o->p_clEnqueueWriteBuffer(o->q, o->d_so, CL_TRUE, 0, (size_t)S->ns * sizeof(cl_int), S->so, 0, NULL, NULL) != CL_SUCCESS) return 0;
  if (o->p_clEnqueueWriteBuffer(o->q, o->d_sw, CL_TRUE, 0, (size_t)S->ns * sizeof(cl_int), S->sw, 0, NULL, NULL) != CL_SUCCESS) return 0;
  if (o->p_clEnqueueWriteBuffer(o->q, o->d_nbi, CL_TRUE, 0, (size_t)S->tot * sizeof(cl_int), S->nbi, 0, NULL, NULL) != CL_SUCCESS) return 0;
  if (use_fp32) {
    if (o->p_clEnqueueWriteBuffer(o->q, o->d_val32, CL_TRUE, 0, (size_t)S->tot * sizeof(float), S->v32, 0, NULL, NULL) != CL_SUCCESS) return 0;
  } else {
    if (o->p_clEnqueueWriteBuffer(o->q, o->d_val64, CL_TRUE, 0, (size_t)S->tot * sizeof(double), S->v64, 0, NULL, NULL) != CL_SUCCESS) return 0;
  }
  if (o->p_clEnqueueWriteBuffer(o->q, o->d_r, CL_TRUE, 0, vbytes, b_scaled, 0, NULL, NULL) != CL_SUCCESS) return 0;
  double t1 = ccx_prof_ms();

  double tol2 = tol * tol;
  int iter = 0;
  double s[OCL_STATE_N];
  memset(s, 0, sizeof(s));
  int converged = 0, failed = 0;

  /* kernels and their static arguments */
  cl_kernel k_pap = use_fp32 ? o->k_pap32 : o->k_pap64;
  cl_mem d_val = use_fp32 ? o->d_val32 : o->d_val64;
  cl_int c_n = (cl_int)n, c_ng = (cl_int)ng;

  /* init: x = 0, p = r = b; rr = b.b */
  o->p_clSetKernelArg(o->k_init, 0, sizeof(cl_int), &c_n);
  o->p_clSetKernelArg(o->k_init, 1, sizeof(cl_mem), &o->d_x);
  o->p_clSetKernelArg(o->k_init, 2, sizeof(cl_mem), &o->d_r);
  o->p_clSetKernelArg(o->k_init, 3, sizeof(cl_mem), &o->d_p);
  o->p_clSetKernelArg(o->k_init, 4, sizeof(cl_mem), &o->d_prr);
  if (o->p_clEnqueueNDRangeKernel(o->q, o->k_init, 1, NULL, &gs_vec, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) return 0;
  o->p_clSetKernelArg(o->k_fin_init, 0, sizeof(cl_int), &c_ng);
  o->p_clSetKernelArg(o->k_fin_init, 1, sizeof(cl_mem), &o->d_prr);
  o->p_clSetKernelArg(o->k_fin_init, 2, sizeof(cl_mem), &o->d_state);
  if (o->p_clEnqueueNDRangeKernel(o->q, o->k_fin_init, 1, NULL, &gs_one, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) return 0;

  double t2 = ccx_prof_ms();

  while (iter < (int)max_iter && !converged && !failed) {
    int bend = iter + batch;
    if (bend > (int)max_iter) bend = (int)max_iter;
    for (; iter < bend; iter++) {
      /* y = A p and p.y */
      o->p_clSetKernelArg(k_pap, 0, sizeof(cl_int), &c_n);
      o->p_clSetKernelArg(k_pap, 1, sizeof(cl_mem), &o->d_so);
      o->p_clSetKernelArg(k_pap, 2, sizeof(cl_mem), &o->d_sw);
      o->p_clSetKernelArg(k_pap, 3, sizeof(cl_mem), &o->d_nbi);
      o->p_clSetKernelArg(k_pap, 4, sizeof(cl_mem), &d_val);
      o->p_clSetKernelArg(k_pap, 5, sizeof(cl_mem), &o->d_p);
      o->p_clSetKernelArg(k_pap, 6, sizeof(cl_mem), &o->d_y);
      o->p_clSetKernelArg(k_pap, 7, sizeof(cl_mem), &o->d_prr);
      if (o->p_clEnqueueNDRangeKernel(o->q, k_pap, 1, NULL, &gs_vec, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) { failed = 1; break; }
      /* alpha = rr / (p.y) */
      o->p_clSetKernelArg(o->k_fin_alpha, 0, sizeof(cl_int), &c_ng);
      o->p_clSetKernelArg(o->k_fin_alpha, 1, sizeof(cl_mem), &o->d_prr);
      o->p_clSetKernelArg(o->k_fin_alpha, 2, sizeof(cl_mem), &o->d_state);
      if (o->p_clEnqueueNDRangeKernel(o->q, o->k_fin_alpha, 1, NULL, &gs_one, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) { failed = 1; break; }
      /* x += alpha p; r -= alpha y; partial r.r, max|r| */
      o->p_clSetKernelArg(o->k_xr, 0, sizeof(cl_int), &c_n);
      o->p_clSetKernelArg(o->k_xr, 1, sizeof(cl_mem), &o->d_state);
      o->p_clSetKernelArg(o->k_xr, 2, sizeof(cl_mem), &o->d_x);
      o->p_clSetKernelArg(o->k_xr, 3, sizeof(cl_mem), &o->d_r);
      o->p_clSetKernelArg(o->k_xr, 4, sizeof(cl_mem), &o->d_p);
      o->p_clSetKernelArg(o->k_xr, 5, sizeof(cl_mem), &o->d_y);
      o->p_clSetKernelArg(o->k_xr, 6, sizeof(cl_mem), &o->d_prr);
      o->p_clSetKernelArg(o->k_xr, 7, sizeof(cl_mem), &o->d_pram);
      if (o->p_clEnqueueNDRangeKernel(o->q, o->k_xr, 1, NULL, &gs_vec, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) { failed = 1; break; }
      /* beta = rr_new / rr_old; rr = rr_new */
      o->p_clSetKernelArg(o->k_fin_rr, 0, sizeof(cl_int), &c_ng);
      o->p_clSetKernelArg(o->k_fin_rr, 1, sizeof(cl_mem), &o->d_prr);
      o->p_clSetKernelArg(o->k_fin_rr, 2, sizeof(cl_mem), &o->d_pram);
      o->p_clSetKernelArg(o->k_fin_rr, 3, sizeof(cl_mem), &o->d_state);
      if (o->p_clEnqueueNDRangeKernel(o->q, o->k_fin_rr, 1, NULL, &gs_one, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) { failed = 1; break; }
      /* p = r + beta p */
      o->p_clSetKernelArg(o->k_pz, 0, sizeof(cl_int), &c_n);
      o->p_clSetKernelArg(o->k_pz, 1, sizeof(cl_mem), &o->d_state);
      o->p_clSetKernelArg(o->k_pz, 2, sizeof(cl_mem), &o->d_r);
      o->p_clSetKernelArg(o->k_pz, 3, sizeof(cl_mem), &o->d_p);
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
  if (o->p_clFinish(o->q) != CL_SUCCESS) return 0;
  /* read back scaled solution */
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

/* OpenCL CG on the 3x3 node-block system: vectors are flat double[nfull] (AoS 3*node+d). */
static int solve_cg_opencl_block(const BlockSell *B, const double *b_full, double *x_full,
                                 double tol, ITG max_iter, int batch,
                                 ITG *out_iter, double *out_rr, int verbose,
                                 double *t_up_ms, double *t_solve_ms) {
  OclState *o = &g_ocl;
  int nk = B->nk, nfull = B->nfull;
  int ngv = (nfull + WG_SIZE - 1) / WG_SIZE;
  int ngr = (nk + WG_SIZE - 1) / WG_SIZE;
  size_t gs_v = (size_t)ngv * WG_SIZE;
  size_t gs_r = (size_t)ngr * WG_SIZE;
  size_t ls_vec = WG_SIZE;
  size_t gs_one = WG_SIZE;

  if (!ocl_ensure_buf(&o->d_so, &o->c_so, (size_t)B->ns * sizeof(cl_int))) return 0;
  if (!ocl_ensure_buf(&o->d_sw, &o->c_sw, (size_t)B->ns * sizeof(cl_int))) return 0;
  if (!ocl_ensure_buf(&o->d_nbi, &o->c_nbi, (size_t)B->tot * sizeof(cl_int))) return 0;
  if (!ocl_ensure_buf(&o->d_val64, &o->c_val64, (size_t)B->tot * 9 * sizeof(double))) return 0;
  size_t vbytes = (size_t)nfull * sizeof(double);
  if (!ocl_ensure_buf(&o->d_x, &o->c_x, vbytes)) return 0;
  if (!ocl_ensure_buf(&o->d_r, &o->c_r, vbytes)) return 0;
  if (!ocl_ensure_buf(&o->d_p, &o->c_p, vbytes)) return 0;
  if (!ocl_ensure_buf(&o->d_y, &o->c_y, vbytes)) return 0;
  if (!ocl_ensure_buf(&o->d_prr, &o->c_prr, (size_t)ngv * sizeof(double))) return 0;
  if (!ocl_ensure_buf(&o->d_pram, &o->c_pram, (size_t)ngv * sizeof(double))) return 0;
  if (!ocl_ensure_buf(&o->d_state, &o->c_state, OCL_STATE_N * sizeof(double))) return 0;

  double t0 = ccx_prof_ms();
  /* non-blocking uploads: the in-order queue starts the init kernels only after the copies
     finish, and the host arrays stay alive for the whole call */
  if (o->p_clEnqueueWriteBuffer(o->q, o->d_so, CL_FALSE, 0, (size_t)B->ns * sizeof(cl_int), B->so, 0, NULL, NULL) != CL_SUCCESS) return 0;
  if (o->p_clEnqueueWriteBuffer(o->q, o->d_sw, CL_FALSE, 0, (size_t)B->ns * sizeof(cl_int), B->sw, 0, NULL, NULL) != CL_SUCCESS) return 0;
  if (o->p_clEnqueueWriteBuffer(o->q, o->d_nbi, CL_FALSE, 0, (size_t)B->tot * sizeof(cl_int), B->nbi, 0, NULL, NULL) != CL_SUCCESS) return 0;
  if (o->p_clEnqueueWriteBuffer(o->q, o->d_val64, CL_FALSE, 0, (size_t)B->tot * 9 * sizeof(double), B->v, 0, NULL, NULL) != CL_SUCCESS) return 0;
  if (o->p_clEnqueueWriteBuffer(o->q, o->d_r, CL_FALSE, 0, vbytes, b_full, 0, NULL, NULL) != CL_SUCCESS) return 0;
  double t1 = ccx_prof_ms();

  double tol2 = tol * tol;
  int iter = 0;
  double s[OCL_STATE_N];
  memset(s, 0, sizeof(s));
  int converged = 0, failed = 0;
  cl_int c_nk = (cl_int)nk, c_nfull = (cl_int)nfull, c_tot = (cl_int)B->tot;
  cl_int c_ngv = (cl_int)ngv, c_ngr = (cl_int)ngr;

  /* init: x = 0, p = r = b; rr = b.b (vector length nfull) */
  o->p_clSetKernelArg(o->k_init, 0, sizeof(cl_int), &c_nfull);
  o->p_clSetKernelArg(o->k_init, 1, sizeof(cl_mem), &o->d_x);
  o->p_clSetKernelArg(o->k_init, 2, sizeof(cl_mem), &o->d_r);
  o->p_clSetKernelArg(o->k_init, 3, sizeof(cl_mem), &o->d_p);
  o->p_clSetKernelArg(o->k_init, 4, sizeof(cl_mem), &o->d_prr);
  if (o->p_clEnqueueNDRangeKernel(o->q, o->k_init, 1, NULL, &gs_v, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) return 0;
  o->p_clSetKernelArg(o->k_fin_init, 0, sizeof(cl_int), &c_ngv);
  o->p_clSetKernelArg(o->k_fin_init, 1, sizeof(cl_mem), &o->d_prr);
  o->p_clSetKernelArg(o->k_fin_init, 2, sizeof(cl_mem), &o->d_state);
  if (o->p_clEnqueueNDRangeKernel(o->q, o->k_fin_init, 1, NULL, &gs_one, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) return 0;
  double t2 = ccx_prof_ms();

  while (iter < (int)max_iter && !converged && !failed) {
    int bend = iter + batch;
    if (bend > (int)max_iter) bend = (int)max_iter;
    for (; iter < bend; iter++) {
      /* y = A p (3x3 blocks) and p.y */
      o->p_clSetKernelArg(o->k_bpap64, 0, sizeof(cl_int), &c_nk);
      o->p_clSetKernelArg(o->k_bpap64, 1, sizeof(cl_int), &c_tot);
      o->p_clSetKernelArg(o->k_bpap64, 2, sizeof(cl_mem), &o->d_so);
      o->p_clSetKernelArg(o->k_bpap64, 3, sizeof(cl_mem), &o->d_sw);
      o->p_clSetKernelArg(o->k_bpap64, 4, sizeof(cl_mem), &o->d_nbi);
      o->p_clSetKernelArg(o->k_bpap64, 5, sizeof(cl_mem), &o->d_val64);
      o->p_clSetKernelArg(o->k_bpap64, 6, sizeof(cl_mem), &o->d_p);
      o->p_clSetKernelArg(o->k_bpap64, 7, sizeof(cl_mem), &o->d_y);
      o->p_clSetKernelArg(o->k_bpap64, 8, sizeof(cl_mem), &o->d_prr);
      if (o->p_clEnqueueNDRangeKernel(o->q, o->k_bpap64, 1, NULL, &gs_r, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) { failed = 1; break; }
      o->p_clSetKernelArg(o->k_fin_alpha, 0, sizeof(cl_int), &c_ngr);
      o->p_clSetKernelArg(o->k_fin_alpha, 1, sizeof(cl_mem), &o->d_prr);
      o->p_clSetKernelArg(o->k_fin_alpha, 2, sizeof(cl_mem), &o->d_state);
      if (o->p_clEnqueueNDRangeKernel(o->q, o->k_fin_alpha, 1, NULL, &gs_one, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) { failed = 1; break; }
      o->p_clSetKernelArg(o->k_xr, 0, sizeof(cl_int), &c_nfull);
      o->p_clSetKernelArg(o->k_xr, 1, sizeof(cl_mem), &o->d_state);
      o->p_clSetKernelArg(o->k_xr, 2, sizeof(cl_mem), &o->d_x);
      o->p_clSetKernelArg(o->k_xr, 3, sizeof(cl_mem), &o->d_r);
      o->p_clSetKernelArg(o->k_xr, 4, sizeof(cl_mem), &o->d_p);
      o->p_clSetKernelArg(o->k_xr, 5, sizeof(cl_mem), &o->d_y);
      o->p_clSetKernelArg(o->k_xr, 6, sizeof(cl_mem), &o->d_prr);
      o->p_clSetKernelArg(o->k_xr, 7, sizeof(cl_mem), &o->d_pram);
      if (o->p_clEnqueueNDRangeKernel(o->q, o->k_xr, 1, NULL, &gs_v, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) { failed = 1; break; }
      o->p_clSetKernelArg(o->k_fin_rr, 0, sizeof(cl_int), &c_ngv);
      o->p_clSetKernelArg(o->k_fin_rr, 1, sizeof(cl_mem), &o->d_prr);
      o->p_clSetKernelArg(o->k_fin_rr, 2, sizeof(cl_mem), &o->d_pram);
      o->p_clSetKernelArg(o->k_fin_rr, 3, sizeof(cl_mem), &o->d_state);
      if (o->p_clEnqueueNDRangeKernel(o->q, o->k_fin_rr, 1, NULL, &gs_one, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) { failed = 1; break; }
      o->p_clSetKernelArg(o->k_pz, 0, sizeof(cl_int), &c_nfull);
      o->p_clSetKernelArg(o->k_pz, 1, sizeof(cl_mem), &o->d_state);
      o->p_clSetKernelArg(o->k_pz, 2, sizeof(cl_mem), &o->d_r);
      o->p_clSetKernelArg(o->k_pz, 3, sizeof(cl_mem), &o->d_p);
      if (o->p_clEnqueueNDRangeKernel(o->q, o->k_pz, 1, NULL, &gs_v, &ls_vec, 0, NULL, NULL) != CL_SUCCESS) { failed = 1; break; }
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
  if (o->p_clFinish(o->q) != CL_SUCCESS) return 0;
  if (o->p_clEnqueueReadBuffer(o->q, o->d_x, CL_TRUE, 0, vbytes, x_full, 0, NULL, NULL) != CL_SUCCESS) return 0;
  double t4 = ccx_prof_ms();

  *out_iter = iter;
  *out_rr = s[ST_RR];
  if (t_up_ms) *t_up_ms = t1 - t0;
  if (t_solve_ms) *t_solve_ms = (t3 - t2) + (t4 - t3);
  {
    double bytes_iter = (double)B->tot * 76.0 + (double)nfull * 8.0 * 8.0;
    double bw = (iter > 0) ? (bytes_iter * iter) / ((t3 - t2) * 1e-3) / 1e9 : 0.0;
    printf(" OpenCL block-SELL-32 (3x3) CG: nk=%d nfull=%d blocks=%d (slots %d, %.1f%% padded) | iters=%d | "
           "relres=%.3e | upload %.1f ms | solve %.1f ms (%.0f GB/s eff.)\n",
           nk, nfull, B->nb, B->tot, 100.0 * (B->tot - (double)B->nb) / (double)B->tot, iter,
           (s[ST_BNORM] > 0.0) ? sqrt(s[ST_RR]) / s[ST_BNORM] : 0.0, t1 - t0, t3 - t2, bw);
    fflush(stdout);
  }
  return converged ? 1 : 2;
}

/* =====================================================================================
   Entry point (called from preiter.c for isolver == 2, SOLVER=ITERATIVE SCALING)
   ===================================================================================== */
ITG ccx_fast_cg_solve(const double *ad, const double *au, double *b,
                      const ITG *icol, const ITG *irow, ITG neq, ITG nzs,
                      double *eps, ITG *niter,
                      const ITG *nactdof, ITG nk, ITG mt) {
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
  int use_gpu = ocl_init();

  double *d_scale = NULL, *b_scaled = NULL, *x_scaled = NULL;
  NNEW(d_scale, double, neq);
  NNEW(b_scaled, double, neq);
  NNEW(x_scaled, double, neq);

  #pragma omp parallel for schedule(static) num_threads(nthreads)
  for (ITG i = 0; i < neq; i++) {
    double aii = fabs(ad[i]);
    d_scale[i] = (aii > 0.0) ? (1.0 / sqrt(aii)) : 1.0;
  }

  double qam = 0.0;
  ITG iam = 0;
  #pragma omp parallel for reduction(+:qam,iam) schedule(static) num_threads(nthreads)
  for (ITG i = 0; i < neq; i++) {
    double bs = b[i] * d_scale[i];
    b_scaled[i] = bs;
    double abs_bs = fabs(bs);
    if (abs_bs > 1.e-20) { qam += abs_bs; iam++; }
  }
  if (iam > 0) qam = qam / (double)neq;
  double bnorm2 = 0.0;
  #pragma omp parallel for reduction(+:bnorm2) schedule(static) num_threads(nthreads)
  for (ITG i = 0; i < neq; i++) bnorm2 += b_scaled[i] * b_scaled[i];

  if (iam == 0) {
    /* zero right-hand side: solution is zero */
    memset(b, 0, (size_t)neq * sizeof(double));
    *niter = 0; *eps = 0.0;
    SFREE(d_scale); SFREE(b_scaled); SFREE(x_scaled);
    return 0;
  }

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
      if (make_node_map(nactdof, nk, mt, neq, eq_node, eq_dir, node_eq, &nfull)) {
        double *b_full = NULL, *x_full = NULL;
        NNEW(b_full, double, nfull);
        NNEW(x_full, double, nfull);
        BlockSell B;
        memset(&B, 0, sizeof(B));
        double t_up = 0.0, t_solve = 0.0;
        if (build_block_direct(ad, au, icol, irow, neq, nzs, eq_node, eq_dir, node_eq,
                               (int)nk, nfull, d_scale, &B, nthreads)) {
          block_attempted = 1;
          t_setup_end = ccx_prof_ms();
          #pragma omp parallel for schedule(static) num_threads(nthreads)
          for (ITG e = 0; e < neq; e++) b_full[3 * eq_node[e] + eq_dir[e]] = b_scaled[e];
          if (!gpu_printed) {
            printf(" Solving the system of equations using the OpenCL GPU float64 block-SELL-32 (3x3 node-block) CG solver (%s)\n", g_ocl.devname);
            fflush(stdout);
            gpu_printed = 1;
          }
          gpu_result = solve_cg_opencl_block(&B, b_full, x_full, tol, max_iter, batch,
                                             &iters_done, &rr_final, verbose, &t_up, &t_solve);
          if (gpu_result == 1) {
            block_done = 1;
            #pragma omp parallel for schedule(static) num_threads(nthreads)
            for (ITG e = 0; e < neq; e++) b[e] = x_full[3 * eq_node[e] + eq_dir[e]] * d_scale[e];
          }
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
  SFREE(x_scaled);
  if (row_ptr) SFREE(row_ptr);
  if (col_idx) SFREE(col_idx);
  if (val_f64) SFREE(val_f64);
  return 0;
}
