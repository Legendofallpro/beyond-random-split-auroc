#!/usr/bin/env python3
"""Exact CUDA / C++ backend for physical-optics forward, back-projection, and ground-bounce (Task C).

Mirrors tools/physics_metal_exact.py and tools/physics_study5_metal.py line-for-line in numerical formulation:
  1. Host-side float64 shift of z by the focus range ref before casting to float32 (zs = z - ref).
  2. Exact factorisation d^2 - ref^2 = dx^2 + dy^2 + zs^2 + 2 zs ref (with array elements in z = 0) divided by (d + ref),
     so two ~25 m quantities are never subtracted in float32.
  3. Phase wrapping via rint(a / (2 pi)) and stepped-frequency phasor recursion across equally spaced frequencies.

Execution modes (`mode` argument):
  - "auto": compiled CUDA C++ kernel on NVIDIA GPUs if nvcc is available, else exact torch-CUDA tensors on GPU.
  - "cuda": compiled CUDA C++ kernel via torch.utils.cpp_extension.load_inline (with_cuda=True, -O3, IEEE-754 sinf/cosf).
  - "cpp" : compiled host C++ kernel via load_inline (with_cuda=False, -O3) sharing the exact __host__ __device__ math core
            (used on Mac to unit-test the C++/CUDA kernel source before pod execution).
  - "torch": vectorised PyTorch exact implementation using the same factored d^2 - ref^2 formula on CUDA or CPU.

Polymorphic aliases `forward_metal`, `backproject_metal`, `ground_forward_metal` are provided so study drivers can swap
backend modules without branching at call sites.
"""
import ctypes
import hashlib
import math
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

try:
    from . import physics_model as m
except ImportError:
    import physics_model as m

# Shared single-source C++ / CUDA mathematical core (identical equations to physics_metal_exact.py & physics_study5_metal.py)
_COMMON_MATH = r"""
#include <cmath>
#ifndef __CUDACC__
#define HD_INLINE static inline
#else
#define HD_INLINE __host__ __device__ __forceinline__
#endif

HD_INLINE float sinc1_f(float x) {
    return fabsf(x) < 1e-3f ? 1.0f - x * x * (1.0f / 6.0f) : sinf(x) / x;
}

HD_INLINE void bp_pixel_core(
    int tid, int E, int K,
    const float* pix, const float* el, const float* dre, const float* dim_,
    const float* par, float* out)
{
    float px = pix[3 * tid], py = pix[3 * tid + 1], pz = pix[3 * tid + 2];
    float ref = par[0], ks2 = par[1], dk2 = par[2];
    float tr = 0.0f, ti = 0.0f;
    for (int e = 0; e < E; e++) {
        float dx = px - el[3 * e], dy = py - el[3 * e + 1];
        float q = dx * dx + dy * dy + pz * pz + 2.0f * pz * ref;   // d^2 - ref^2 (pz is z - ref, elements at z = 0)
        float d = sqrtf(ref * ref + q);
        float w = d * d, dd = q / (d + ref);
        float a = ks2 * dd, b = dk2 * dd;
        a -= 6.2831853f * rintf(a * 0.15915494f);
        float sa = sinf(a), ca = cosf(a), sb = sinf(b), cb = cosf(b);
        float zr = ca, zi = sa, ar = 0.0f, ai = 0.0f;
        for (int i = 0; i < K; i++) {
            float dr = dre[i * E + e], di = dim_[i * E + e];
            ar += zr * dr - zi * di;
            ai += zr * di + zi * dr;
            float t = zr * cb - zi * sb;
            zi = zr * sb + zi * cb;
            zr = t;
        }
        tr += w * ar;
        ti += w * ai;
    }
    out[2 * tid] = tr;
    out[2 * tid + 1] = ti;
}

HD_INLINE void fwd_elem_core(
    int tid, int F, int E, int K,
    const float* cen, const float* nrm, const float* uax, const float* vax,
    const float* sus, const float* svs, const float* gam, const float* el,
    const float* par, float* out)
{
    float ex = el[3 * tid], ey = el[3 * tid + 1], ez = el[3 * tid + 2];
    float ref = par[0], ks = par[1], dk = par[2], f0 = par[3], df = par[4];
    float accr[64], acci[64];
    for (int i = 0; i < K; i++) { accr[i] = 0.0f; acci[i] = 0.0f; }
    const float s4pi = 3.5449077f, invc = 3.3356410e-9f;
    for (int f = 0; f < F; f++) {
        float zs = cen[3 * f + 2];                                 // z - ref
        float dx = cen[3 * f] - ex, dy = cen[3 * f + 1] - ey, dz = zs + ref - ez;
        float qq = dx * dx + dy * dy + zs * zs + 2.0f * zs * ref;  // dist^2 - ref^2 (elements at z = 0)
        float dist = sqrtf(ref * ref + qq);
        float inv = 1.0f / dist;
        float ix = dx * inv, iy = dy * inv, iz = dz * inv;
        float cosob = -(ix * nrm[3 * f] + iy * nrm[3 * f + 1] + iz * nrm[3 * f + 2]);
        if (cosob <= 0.0f) continue;
        float qu = ix * uax[3 * f] + iy * uax[3 * f + 1] + iz * uax[3 * f + 2];
        float qv = ix * vax[3 * f] + iy * vax[3 * f + 1] + iz * vax[3 * f + 2];
        float su = sus[f], sv = svs[f];
        float g = gam[f] * su * sv * cosob * inv * inv;
        float dd = qq / (dist + ref);
        float a = -2.0f * ks * dd, b = -2.0f * dk * dd;
        a -= 6.2831853f * rintf(a * 0.15915494f);
        float zr = cosf(a), zi = sinf(a), cb = cosf(b), sb = sinf(b);
        float xu = ks * qu * su, xv = ks * qv * sv, dxu = dk * qu * su, dxv = dk * qv * sv;
        for (int i = 0; i < K; i++) {
            float amp = g * sinc1_f(xu + i * dxu) * sinc1_f(xv + i * dxv) * s4pi * (f0 + i * df) * invc;
            accr[i] += amp * zr;
            acci[i] += amp * zi;
            float t = zr * cb - zi * sb;
            zi = zr * sb + zi * cb;
            zr = t;
        }
    }
    for (int i = 0; i < K; i++) {
        out[(i * E + tid) * 2] = accr[i];
        out[(i * E + tid) * 2 + 1] = acci[i];
    }
}

HD_INLINE void fwdg_elem_core(
    int tid, int F, int E, int K,
    const float* cen, const float* nrm, const float* uax, const float* vax,
    const float* sus, const float* svs, const float* gam, const float* el,
    const float* par, float* out)
{
    float ex = el[3 * tid], ey = el[3 * tid + 1], ez = el[3 * tid + 2];
    float ref = par[0], ks = par[1], dk = par[2], f0 = par[3], df = par[4];
    float yg = par[5], eps = par[6], gfix = par[7];
    float accr[64], acci[64];
    for (int i = 0; i < K; i++) { accr[i] = 0.0f; acci[i] = 0.0f; }
    const float s4pi = 3.5449077f, invc = 3.3356410e-9f;
    for (int f = 0; f < F; f++) {
        float zs = cen[3 * f + 2];
        float dx = cen[3 * f] - ex, dy = cen[3 * f + 1] - ey, dz = zs + ref - ez;
        float qq1 = dx * dx + dy * dy + zs * zs + 2.0f * zs * ref;
        float dist = sqrtf(ref * ref + qq1), inv = 1.0f / dist;
        float ix = dx * inv, iy = dy * inv, iz = dz * inv;
        float dy2 = (2.0f * yg - cen[3 * f + 1]) - ey;
        float qq2 = dx * dx + dy2 * dy2 + zs * zs + 2.0f * zs * ref;
        float dist2 = sqrtf(ref * ref + qq2), inv2 = 1.0f / dist2;
        float gx = dx * inv2, gy = -dy2 * inv2, gz = dz * inv2;
        float nx = nrm[3 * f], ny = nrm[3 * f + 1], nz = nrm[3 * f + 2];
        float cosg = -(gx * nx + gy * ny + gz * nz);
        if (cosg <= 0.0f) continue;
        float cos1 = -(ix * nx + iy * ny + iz * nz);
        float sg = -dy2 * inv2;
        float root = sqrtf(eps - (1.0f - sg * sg));
        float G = 0.5f * ((sg - root) / (sg + root) + (eps * sg - root) / (eps * sg + root));
        if (gfix > -90.0f) G = gfix;
        float su = sus[f], sv = svs[f], gm = gam[f] * su * sv;
        float ux = uax[3 * f], uy = uax[3 * f + 1], uz = uax[3 * f + 2];
        float vx = vax[3 * f], vy = vax[3 * f + 1], vz = vax[3 * f + 2];
        float dd1 = qq1 / (dist + ref), dd2 = qq2 / (dist2 + ref);
        // double bounce
        float qu = gx * ux + gy * uy + gz * uz, qv = gx * vx + gy * vy + gz * vz;
        float g2 = G * G * gm * cosg * inv2 * inv2;
        float a2 = -2.0f * ks * dd2, b2 = -2.0f * dk * dd2;
        a2 -= 6.2831853f * rintf(a2 * 0.15915494f);
        float z2r = cosf(a2), z2i = sinf(a2), c2 = cosf(b2), s2 = sinf(b2);
        float xu2 = ks * qu * su, xv2 = ks * qv * sv, dxu2 = dk * qu * su, dxv2 = dk * qv * sv;
        // single bounce
        bool xc = cos1 > 0.0f;
        float g1 = 0.0f, z1r = 0.0f, z1i = 0.0f, c1 = 1.0f, s1 = 0.0f, xu1 = 0.0f, xv1 = 0.0f, dxu1 = 0.0f, dxv1 = 0.0f;
        if (xc) {
            float qcu = 0.5f * ((gx + ix) * ux + (gy + iy) * uy + (gz + iz) * uz);
            float qcv = 0.5f * ((gx + ix) * vx + (gy + iy) * vy + (gz + iz) * vz);
            g1 = 2.0f * G * gm * 0.5f * (cos1 + cosg) * inv * inv2;
            float a1 = -ks * (dd1 + dd2), b1 = -dk * (dd1 + dd2);
            a1 -= 6.2831853f * rintf(a1 * 0.15915494f);
            z1r = cosf(a1); z1i = sinf(a1); c1 = cosf(b1); s1 = sinf(b1);
            xu1 = ks * qcu * su; xv1 = ks * qcv * sv; dxu1 = dk * qcu * su; dxv1 = dk * qcv * sv;
        }
        for (int i = 0; i < K; i++) {
            float pre = s4pi * (f0 + i * df) * invc;
            float amp2 = g2 * sinc1_f(xu2 + i * dxu2) * sinc1_f(xv2 + i * dxv2) * pre;
            accr[i] += amp2 * z2r; acci[i] += amp2 * z2i;
            float t = z2r * c2 - z2i * s2; z2i = z2r * s2 + z2i * c2; z2r = t;
            if (xc) {
                float amp1 = g1 * sinc1_f(xu1 + i * dxu1) * sinc1_f(xv1 + i * dxv1) * pre;
                accr[i] += amp1 * z1r; acci[i] += amp1 * z1i;
                float t1 = z1r * c1 - z1i * s1; z1i = z1r * s1 + z1i * c1; z1r = t1;
            }
        }
    }
    for (int i = 0; i < K; i++) {
        out[(i * E + tid) * 2] = accr[i];
        out[(i * E + tid) * 2 + 1] = acci[i];
    }
}
"""

_CPU_CPP_SRC = _COMMON_MATH + r"""
extern "C" {
void bp_c(const float* pix, const float* el, const float* dre, const float* dim_,
          float* out, const float* par, int P, int E, int K) {
    for (int tid = 0; tid < P; tid++) {
        bp_pixel_core(tid, E, K, pix, el, dre, dim_, par, out);
    }
}

void fwd_c(const float* cen, const float* nrm, const float* uax, const float* vax,
           const float* sus, const float* svs, const float* gam, const float* el,
           float* out, const float* par, int F, int E, int K) {
    for (int tid = 0; tid < E; tid++) {
        fwd_elem_core(tid, F, E, K, cen, nrm, uax, vax, sus, svs, gam, el, par, out);
    }
}

void fwdg_c(const float* cen, const float* nrm, const float* uax, const float* vax,
            const float* sus, const float* svs, const float* gam, const float* el,
            float* out, const float* par, int F, int E, int K) {
    for (int tid = 0; tid < E; tid++) {
        fwdg_elem_core(tid, F, E, K, cen, nrm, uax, vax, sus, svs, gam, el, par, out);
    }
}
}
"""

_CUDA_KERNEL_SRC = _COMMON_MATH + r"""
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void bp_kernel(
    const float* __restrict__ pix, const float* __restrict__ el,
    const float* __restrict__ dre, const float* __restrict__ dim_,
    float* __restrict__ out, const float* __restrict__ par,
    int P, int E, int K)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= P) return;
    bp_pixel_core(tid, E, K, pix, el, dre, dim_, par, out);
}

__global__ void fwd_kernel(
    const float* __restrict__ cen, const float* __restrict__ nrm,
    const float* __restrict__ uax, const float* __restrict__ vax,
    const float* __restrict__ sus, const float* __restrict__ svs,
    const float* __restrict__ gam, const float* __restrict__ el,
    float* __restrict__ out, const float* __restrict__ par,
    int F, int E, int K)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= E) return;
    fwd_elem_core(tid, F, E, K, cen, nrm, uax, vax, sus, svs, gam, el, par, out);
}

__global__ void fwdg_kernel(
    const float* __restrict__ cen, const float* __restrict__ nrm,
    const float* __restrict__ uax, const float* __restrict__ vax,
    const float* __restrict__ sus, const float* __restrict__ svs,
    const float* __restrict__ gam, const float* __restrict__ el,
    float* __restrict__ out, const float* __restrict__ par,
    int F, int E, int K)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= E) return;
    fwdg_elem_core(tid, F, E, K, cen, nrm, uax, vax, sus, svs, gam, el, par, out);
}

extern "C" {
void bp_cuda_c(const float* pix, const float* el, const float* dre, const float* dim_,
               float* out, const float* par, int P, int E, int K) {
    const int threads = 256;
    const int blocks = (P + threads - 1) / threads;
    bp_kernel<<<blocks, threads>>>(pix, el, dre, dim_, out, par, P, E, K);
}

void fwd_cuda_c(const float* cen, const float* nrm, const float* uax, const float* vax,
                const float* sus, const float* svs, const float* gam, const float* el,
                float* out, const float* par, int F, int E, int K) {
    const int threads = 256;
    const int blocks = (E + threads - 1) / threads;
    fwd_kernel<<<blocks, threads>>>(cen, nrm, uax, vax, sus, svs, gam, el, out, par, F, E, K);
}

void fwdg_cuda_c(const float* cen, const float* nrm, const float* uax, const float* vax,
                 const float* sus, const float* svs, const float* gam, const float* el,
                 float* out, const float* par, int F, int E, int K) {
    const int threads = 256;
    const int blocks = (E + threads - 1) / threads;
    fwdg_kernel<<<blocks, threads>>>(cen, nrm, uax, vax, sus, svs, gam, el, out, par, F, E, K);
}
}
"""

_EXT_CACHE = {}


def _torch():
    return m._torch()


def available():
    """True when NVIDIA CUDA is available in PyTorch."""
    torch = _torch()
    return torch is not None and torch.cuda.is_available()


def _build_dir(sub):
    d = Path(os.environ.get("TORCH_EXTENSIONS_DIR", Path("cache/torch_extensions"))) / sub
    d.mkdir(parents=True, exist_ok=True)
    return d


class _CtypesExt:
    """Thin wrapper around a ctypes CDLL with bp / fwd / fwdg symbols accepting torch Tensors."""

    def __init__(self, lib_path, fn_suffix):
        self.lib = ctypes.CDLL(str(lib_path))
        vp = ctypes.c_void_p
        ci = ctypes.c_int
        self._bp = getattr(self.lib, f"bp{fn_suffix}")
        self._bp.argtypes = [vp, vp, vp, vp, vp, vp, ci, ci, ci]
        self._fwd = getattr(self.lib, f"fwd{fn_suffix}")
        self._fwd.argtypes = [vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, ci]
        self._fwdg = getattr(self.lib, f"fwdg{fn_suffix}")
        self._fwdg.argtypes = [vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, ci]

    @staticmethod
    def _p(t):
        return ctypes.c_void_p(t.data_ptr())

    def bp(self, pix, el, dre, dim_, out, par, P, E, K):
        self._bp(self._p(pix), self._p(el), self._p(dre), self._p(dim_), self._p(out), self._p(par), int(P), int(E), int(K))
        self._keep = (pix, el, dre, dim_, out, par)

    def fwd(self, cen, nrm, uax, vax, sus, svs, gam, el, out, par, F, E, K):
        self._fwd(self._p(cen), self._p(nrm), self._p(uax), self._p(vax), self._p(sus), self._p(svs),
                  self._p(gam), self._p(el), self._p(out), self._p(par), int(F), int(E), int(K))
        self._keep = (cen, nrm, uax, vax, sus, svs, gam, el, out, par)

    def fwdg(self, cen, nrm, uax, vax, sus, svs, gam, el, out, par, F, E, K):
        self._fwdg(self._p(cen), self._p(nrm), self._p(uax), self._p(vax), self._p(sus), self._p(svs),
                   self._p(gam), self._p(el), self._p(out), self._p(par), int(F), int(E), int(K))
        self._keep = (cen, nrm, uax, vax, sus, svs, gam, el, out, par)


def _get_cpp_ext():
    if "cpp" not in _EXT_CACHE:
        try:
            cxx = shutil.which("c++") or shutil.which("clang++") or shutil.which("g++")
            if cxx is None:
                _EXT_CACHE["cpp"] = None
                return None
            bdir = _build_dir("cpp")
            h = hashlib.sha256(_CPU_CPP_SRC.encode()).hexdigest()[:12]
            src_f = bdir / f"kern_{h}.cpp"
            so_f = bdir / f"kern_{h}.so"
            if not so_f.exists():
                src_f.write_text(_CPU_CPP_SRC)
                subprocess.run([cxx, "-O3", "-shared", "-fPIC", str(src_f), "-o", str(so_f)], check=True, capture_output=True)
            _EXT_CACHE["cpp"] = _CtypesExt(so_f, "_c")
        except Exception:
            _EXT_CACHE["cpp"] = None
    return _EXT_CACHE["cpp"]


def _get_cuda_ext():
    if "cuda" not in _EXT_CACHE:
        if not available():
            _EXT_CACHE["cuda"] = None
        else:
            try:
                nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
                if not Path(nvcc).exists():
                    _EXT_CACHE["cuda"] = None
                    return None
                bdir = _build_dir("cuda")
                h = hashlib.sha256(_CUDA_KERNEL_SRC.encode()).hexdigest()[:12]
                src_f = bdir / f"kern_{h}.cu"
                so_f = bdir / f"kern_{h}.so"
                if not so_f.exists():
                    src_f.write_text(_CUDA_KERNEL_SRC)
                    subprocess.run([nvcc, "-O3", "--shared", "-Xcompiler", "-fPIC", str(src_f), "-o", str(so_f)],
                                   check=True, capture_output=True)
                _EXT_CACHE["cuda"] = _CtypesExt(so_f, "_cuda_c")
            except Exception:
                _EXT_CACHE["cuda"] = None
    return _EXT_CACHE["cuda"]


def cpp_cpu_available():
    return _get_cpp_ext() is not None


def _lin(freqs):
    ks = 2 * np.pi * np.asarray(freqs, float) / m.C
    if len(ks) > 1:
        assert np.allclose(np.diff(ks), ks[1] - ks[0], rtol=1e-9), "frequencies must be equally spaced"
    return ks, (ks[1] - ks[0] if len(ks) > 1 else 0.0)


def _t(torch, a, dev, dtype=None):
    return torch.tensor(np.ascontiguousarray(a), dtype=dtype or torch.float32, device=dev)


def _sinc1_torch(torch, x):
    return torch.where(torch.abs(x) < 1e-3, 1.0 - x * x * (1.0 / 6.0), torch.sin(x) / x)


# ---- Pure-PyTorch exact fallback (uses identical z - ref shift and d^2 - ref^2 factorisation) ----
def _forward_torch_exact(scene, cfg, dev, chunk=256):
    torch = _torch()
    cen, nrm, uax, vax, su, sv, gam = (np.asarray(a, np.float64 if i == 0 else np.float32) for i, a in enumerate(scene))
    cen = cen.copy()
    ref = float(cfg["range"])
    cen[:, 2] -= ref
    cen = _t(torch, cen, dev)
    nrm, uax, vax = _t(torch, nrm, dev), _t(torch, uax, dev), _t(torch, vax, dev)
    su, sv, gam = _t(torch, su, dev), _t(torch, sv, dev), _t(torch, gam, dev)
    el = _t(torch, cfg["elements"], dev)
    ks, dk = _lin(cfg["freqs"])
    fr = np.asarray(cfg["freqs"], float)
    K, E, F = len(ks), len(el), len(cen)
    ks0, dk_f, f0, df = float(ks[0]), float(dk), float(fr[0]), float(fr[1] - fr[0] if K > 1 else 0.0)
    s4pi_invc = float(3.5449077 * 3.3356410e-9)
    accr = torch.zeros((K, E), dtype=torch.float32, device=dev)
    acci = torch.zeros((K, E), dtype=torch.float32, device=dev)
    for s0 in range(0, F, chunk):
        sl = slice(s0, min(s0 + chunk, F))
        c = cen[sl]                                                # (C, 3), c[:, 2] is zs = z - ref
        zs = c[:, 2:3]                                             # (C, 1)
        dx = c[:, 0:1] - el[None, :, 0]                            # (C, E)
        dy = c[:, 1:2] - el[None, :, 1]
        dz = zs + ref - el[None, :, 2]
        qq = dx * dx + dy * dy + zs * zs + 2.0 * zs * ref          # dist^2 - ref^2
        dist = torch.sqrt(ref * ref + qq)
        inv = 1.0 / dist
        ix, iy, iz = dx * inv, dy * inv, dz * inv
        n = nrm[sl]
        cosob = -(ix * n[:, 0:1] + iy * n[:, 1:2] + iz * n[:, 2:3])
        mask = cosob > 0.0
        cosob = torch.where(mask, cosob, torch.zeros_like(cosob))
        u, v = uax[sl], vax[sl]
        qu = ix * u[:, 0:1] + iy * u[:, 1:2] + iz * u[:, 2:3]
        qv = ix * v[:, 0:1] + iy * v[:, 1:2] + iz * v[:, 2:3]
        su_c, sv_c = su[sl, None], sv[sl, None]
        g = gam[sl, None] * su_c * sv_c * cosob * inv * inv
        dd = qq / (dist + ref)
        a = -2.0 * ks0 * dd
        b = -2.0 * dk_f * dd
        a = a - 6.2831853 * torch.round(a * 0.15915494)
        zr, zi = torch.cos(a), torch.sin(a)
        cb, sb = torch.cos(b), torch.sin(b)
        xu, xv = ks0 * qu * su_c, ks0 * qv * sv_c
        dxu, dxv = dk_f * qu * su_c, dk_f * qv * sv_c
        for i in range(K):
            amp = g * _sinc1_torch(torch, xu + i * dxu) * _sinc1_torch(torch, xv + i * dxv) * s4pi_invc * (f0 + i * df)
            accr[i] += (amp * zr).sum(0)
            acci[i] += (amp * zi).sum(0)
            t = zr * cb - zi * sb
            zi = zr * sb + zi * cb
            zr = t
    out = accr.cpu().numpy() + 1j * acci.cpu().numpy()
    return (out * np.exp(-2j * ks * ref)[:, None]).astype(np.complex64)


def _backproject_torch_exact(data, cfg, pix, dev, chunk=512):
    torch = _torch()
    ref = float(cfg["range"])
    ks, dk = _lin(cfg["freqs"])
    pix_s = np.array(pix, float)
    pix_s[:, 2] -= ref
    data_s = np.asarray(data) * np.exp(2j * ks * ref)[:, None]
    P_t = _t(torch, pix_s, dev)
    el = _t(torch, cfg["elements"], dev)
    dre = _t(torch, data_s.real, dev)
    dim_ = _t(torch, data_s.imag, dev)
    P, E, K = len(pix_s), len(el), len(ks)
    ks2, dk2 = float(2 * ks[0]), float(2 * dk)
    out_r = torch.zeros(P, dtype=torch.float32, device=dev)
    out_i = torch.zeros(P, dtype=torch.float32, device=dev)
    for p0 in range(0, P, chunk):
        sl = slice(p0, min(p0 + chunk, P))
        p = P_t[sl]
        pz = p[:, 2:3]
        dx = p[:, 0:1] - el[None, :, 0]
        dy = p[:, 1:2] - el[None, :, 1]
        q = dx * dx + dy * dy + pz * pz + 2.0 * pz * ref
        d = torch.sqrt(ref * ref + q)
        w = d * d
        dd = q / (d + ref)
        a = ks2 * dd
        b = dk2 * dd
        a = a - 6.2831853 * torch.round(a * 0.15915494)
        zr, zi = torch.cos(a), torch.sin(a)
        cb, sb = torch.cos(b), torch.sin(b)
        ar = torch.zeros_like(w)
        ai = torch.zeros_like(w)
        for i in range(K):
            dr_i = dre[i][None, :]
            di_i = dim_[i][None, :]
            ar = ar + (zr * dr_i - zi * di_i)
            ai = ai + (zr * di_i + zi * dr_i)
            t = zr * cb - zi * sb
            zi = zr * sb + zi * cb
            zr = t
        out_r[sl] = (w * ar).sum(1)
        out_i[sl] = (w * ai).sum(1)
    img = (out_r.cpu().numpy() + 1j * out_i.cpu().numpy()).astype(np.complex128)
    n = cfg["n_pix"]
    return img.reshape(n, n) if len(img) == n * n else img


def _ground_forward_torch_exact(scene, cfg, ground, dev, chunk=256):
    torch = _torch()
    cen, nrm, uax, vax, su, sv, gam = (np.asarray(a, np.float64 if i == 0 else np.float32) for i, a in enumerate(scene))
    ref = float(cfg["range"])
    cen = cen.copy()
    cen[:, 2] -= ref
    cen = _t(torch, cen, dev)
    nrm, uax, vax = _t(torch, nrm, dev), _t(torch, uax, dev), _t(torch, vax, dev)
    su, sv, gam = _t(torch, su, dev), _t(torch, sv, dev), _t(torch, gam, dev)
    el = _t(torch, cfg["elements"], dev)
    ks, dk = _lin(cfg["freqs"])
    fr = np.asarray(cfg["freqs"], float)
    K, E, F = len(ks), len(el), len(cen)
    ks0, dk_f, f0, df = float(ks[0]), float(dk), float(fr[0]), float(fr[1] - fr[0] if K > 1 else 0.0)
    yg, eps = float(ground["y_ground"]), float(ground["eps_r"])
    gfix = ground.get("gamma")
    s4pi_invc = float(3.5449077 * 3.3356410e-9)
    accr = torch.zeros((K, E), dtype=torch.float32, device=dev)
    acci = torch.zeros((K, E), dtype=torch.float32, device=dev)
    for s0 in range(0, F, chunk):
        sl = slice(s0, min(s0 + chunk, F))
        c = cen[sl]
        zs = c[:, 2:3]
        dx = c[:, 0:1] - el[None, :, 0]
        dy = c[:, 1:2] - el[None, :, 1]
        dz = zs + ref - el[None, :, 2]
        qq1 = dx * dx + dy * dy + zs * zs + 2.0 * zs * ref
        dist = torch.sqrt(ref * ref + qq1)
        inv = 1.0 / dist
        ix, iy, iz = dx * inv, dy * inv, dz * inv
        dy2 = (2.0 * yg - c[:, 1:2]) - el[None, :, 1]
        qq2 = dx * dx + dy2 * dy2 + zs * zs + 2.0 * zs * ref
        dist2 = torch.sqrt(ref * ref + qq2)
        inv2 = 1.0 / dist2
        gx, gy, gz = dx * inv2, -dy2 * inv2, dz * inv2
        n = nrm[sl]
        cosg = -(gx * n[:, 0:1] + gy * n[:, 1:2] + gz * n[:, 2:3])
        okd = cosg > 0.0
        cos1 = -(ix * n[:, 0:1] + iy * n[:, 1:2] + iz * n[:, 2:3])
        okc = okd & (cos1 > 0.0)
        sg = -dy2 * inv2
        root = torch.sqrt(torch.clamp(eps - (1.0 - sg * sg), min=0.0))
        G = 0.5 * ((sg - root) / (sg + root) + (eps * sg - root) / (eps * sg + root)) if gfix is None else torch.full_like(sg, float(gfix))
        su_c, sv_c = su[sl, None], sv[sl, None]
        gm = gam[sl, None] * su_c * sv_c
        u, v = uax[sl], vax[sl]
        dd1, dd2 = qq1 / (dist + ref), qq2 / (dist2 + ref)
        qu = gx * u[:, 0:1] + gy * u[:, 1:2] + gz * u[:, 2:3]
        qv = gx * v[:, 0:1] + gy * v[:, 1:2] + gz * v[:, 2:3]
        g2 = torch.where(okd, G * G * gm * cosg * inv2 * inv2, torch.zeros_like(cosg))
        a2 = -2.0 * ks0 * dd2
        b2 = -2.0 * dk_f * dd2
        a2 = a2 - 6.2831853 * torch.round(a2 * 0.15915494)
        z2r, z2i = torch.cos(a2), torch.sin(a2)
        c2, s2 = torch.cos(b2), torch.sin(b2)
        xu2, xv2 = ks0 * qu * su_c, ks0 * qv * sv_c
        dxu2, dxv2 = dk_f * qu * su_c, dk_f * qv * sv_c

        qcu = 0.5 * ((gx + ix) * u[:, 0:1] + (gy + iy) * u[:, 1:2] + (gz + iz) * u[:, 2:3])
        qcv = 0.5 * ((gx + ix) * v[:, 0:1] + (gy + iy) * v[:, 1:2] + (gz + iz) * v[:, 2:3])
        g1 = torch.where(okc, 2.0 * G * gm * 0.5 * (cos1 + cosg) * inv * inv2, torch.zeros_like(cosg))
        a1 = -ks0 * (dd1 + dd2)
        b1 = -dk_f * (dd1 + dd2)
        a1 = a1 - 6.2831853 * torch.round(a1 * 0.15915494)
        z1r, z1i = torch.cos(a1), torch.sin(a1)
        c1, s1 = torch.cos(b1), torch.sin(b1)
        xu1, xv1 = ks0 * qcu * su_c, ks0 * qcv * sv_c
        dxu1, dxv1 = dk_f * qcu * su_c, dk_f * qcv * sv_c

        for i in range(K):
            pre = s4pi_invc * (f0 + i * df)
            amp2 = g2 * _sinc1_torch(torch, xu2 + i * dxu2) * _sinc1_torch(torch, xv2 + i * dxv2) * pre
            amp1 = g1 * _sinc1_torch(torch, xu1 + i * dxu1) * _sinc1_torch(torch, xv1 + i * dxv1) * pre
            accr[i] += (amp2 * z2r + amp1 * z1r).sum(0)
            acci[i] += (amp2 * z2i + amp1 * z1i).sum(0)
            t2 = z2r * c2 - z2i * s2
            z2i = z2r * s2 + z2i * c2
            z2r = t2
            t1 = z1r * c1 - z1i * s1
            z1i = z1r * s1 + z1i * c1
            z1r = t1
    out = accr.cpu().numpy() + 1j * acci.cpu().numpy()
    return (out * np.exp(-2j * ks * ref)[:, None]).astype(np.complex64)


# ---- Public API ---------------------------------------------------------------------------------
def _resolve_mode_and_ext(device, mode):
    if device is None:
        device = "cuda" if available() else "cpu"
    if mode == "auto":
        if str(device).startswith("cuda") and _get_cuda_ext() is not None:
            return "cuda", _get_cuda_ext(), device
        if str(device) == "cpu" and _get_cpp_ext() is not None:
            return "cpp", _get_cpp_ext(), "cpu"
        return "torch", None, device
    if mode == "cuda":
        ext = _get_cuda_ext()
        if ext is None:
            return "torch", None, device
        return "cuda", ext, "cuda"
    if mode == "cpp":
        ext = _get_cpp_ext()
        if ext is None:
            raise RuntimeError("C++ host extension could not be compiled")
        return "cpp", ext, "cpu"
    if mode == "torch":
        return "torch", None, device
    raise ValueError(f"unknown mode: {mode}")


def forward_cuda(scene, cfg, device=None, mode="auto"):
    """Drop-in for physics_metal_exact.forward_metal (complex64 [n_freq, n_elem])."""
    torch = _torch()
    assert np.allclose(cfg["elements"][:, 2], 0), "the factored d^2 - ref^2 assumes array elements in the plane z = 0"
    ks, dk = _lin(cfg["freqs"])
    chosen_mode, ext, dev = _resolve_mode_and_ext(device, mode)
    if chosen_mode == "torch":
        return _forward_torch_exact(scene, cfg, dev)
    cen, nrm, uax, vax, su, sv, gam = (np.asarray(a, np.float64 if i == 0 else np.float32) for i, a in enumerate(scene))
    ref = float(cfg["range"])
    cen = cen.copy()
    cen[:, 2] -= ref
    cen = cen.astype(np.float32)
    E, F, K = len(cfg["elements"]), len(cen), len(cfg["freqs"])
    assert K <= 64, f"compiled kernel supports up to 64 frequencies, got {K}"
    fr = np.asarray(cfg["freqs"], float)
    out = torch.zeros(K * E * 2, dtype=torch.float32, device=dev)
    par = _t(torch, [ref, ks[0], dk, fr[0], fr[1] - fr[0] if K > 1 else 0.0], dev)
    ext.fwd(
        _t(torch, cen.ravel(), dev), _t(torch, nrm.ravel(), dev),
        _t(torch, uax.ravel(), dev), _t(torch, vax.ravel(), dev),
        _t(torch, su, dev), _t(torch, sv, dev), _t(torch, gam, dev),
        _t(torch, cfg["elements"].ravel(), dev), out, par, F, E, K,
    )
    o = out.cpu().numpy().reshape(K, E, 2)
    return ((o[..., 0] + 1j * o[..., 1]) * np.exp(-2j * ks * ref)[:, None]).astype(np.complex64)


def backproject_cuda(data, cfg, pix=None, device=None, mode="auto"):
    """Drop-in for physics_metal_exact.backproject_metal (complex128 image)."""
    torch = _torch()
    assert np.allclose(cfg["elements"][:, 2], 0), "the factored d^2 - ref^2 assumes array elements in the plane z = 0"
    pix = m.image_plane(cfg) if pix is None else pix
    ks, dk = _lin(cfg["freqs"])
    chosen_mode, ext, dev = _resolve_mode_and_ext(device, mode)
    if chosen_mode == "torch":
        return _backproject_torch_exact(data, cfg, pix, dev)
    ref = float(cfg["range"])
    pix_s = np.array(pix, float)
    pix_s[:, 2] -= ref
    data_s = np.asarray(data) * np.exp(2j * ks * ref)[:, None]
    P, E, K = len(pix_s), len(cfg["elements"]), len(ks)
    out = torch.zeros(P * 2, dtype=torch.float32, device=dev)
    par = _t(torch, [ref, 2 * ks[0], 2 * dk], dev)
    ext.bp(
        _t(torch, pix_s.ravel(), dev), _t(torch, cfg["elements"].ravel(), dev),
        _t(torch, data_s.real.ravel(), dev), _t(torch, data_s.imag.ravel(), dev),
        out, par, P, E, K,
    )
    o = out.cpu().numpy().reshape(P, 2)
    img = (o[:, 0] + 1j * o[:, 1]).astype(np.complex128)
    n = cfg["n_pix"]
    return img.reshape(n, n) if len(img) == n * n else img


def ground_forward_cuda(scene, cfg, ground, device=None, mode="auto"):
    """Drop-in for physics_study5_metal.ground_forward_metal (complex64 [n_freq, n_elem])."""
    torch = _torch()
    assert np.allclose(cfg["elements"][:, 2], 0), "the factored d^2 - ref^2 assumes array elements in the plane z = 0"
    ks, dk = _lin(cfg["freqs"])
    chosen_mode, ext, dev = _resolve_mode_and_ext(device, mode)
    if chosen_mode == "torch":
        return _ground_forward_torch_exact(scene, cfg, ground, dev)
    cen, nrm, uax, vax, su, sv, gam = (np.asarray(a, np.float64 if i == 0 else np.float32) for i, a in enumerate(scene))
    ref = float(cfg["range"])
    cen = cen.copy()
    cen[:, 2] -= ref
    cen = cen.astype(np.float32)
    E, F, K = len(cfg["elements"]), len(cen), len(cfg["freqs"])
    assert K <= 64, f"compiled kernel supports up to 64 frequencies, got {K}"
    fr = np.asarray(cfg["freqs"], float)
    gfix = ground.get("gamma")
    par = _t(torch, [
        ref, ks[0], dk, fr[0], fr[1] - fr[0] if K > 1 else 0.0,
        ground["y_ground"], ground["eps_r"], -100.0 if gfix is None else gfix,
    ], dev)
    out = torch.zeros(K * E * 2, dtype=torch.float32, device=dev)
    ext.fwdg(
        _t(torch, cen.ravel(), dev), _t(torch, nrm.ravel(), dev),
        _t(torch, uax.ravel(), dev), _t(torch, vax.ravel(), dev),
        _t(torch, su, dev), _t(torch, sv, dev), _t(torch, gam, dev),
        _t(torch, cfg["elements"].ravel(), dev), out, par, F, E, K,
    )
    o = out.cpu().numpy().reshape(K, E, 2)
    return ((o[..., 0] + 1j * o[..., 1]) * np.exp(-2j * ks * ref)[:, None]).astype(np.complex64)


# Polymorphic aliases so study drivers calling backend.forward_metal / backproject_metal / ground_forward_metal work seamlessly
forward_metal = forward_cuda
backproject_metal = backproject_cuda
ground_forward_metal = ground_forward_cuda
