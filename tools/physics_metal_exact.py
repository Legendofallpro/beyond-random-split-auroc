#!/usr/bin/env python3
"""OPT-IN higher-precision variant of tools/physics_metal.py (study 4 driver: --metal exact). physics_metal.py is untouched.

Why: in physics_metal / the torch-MPS path the phase is 2 k (d - ref) with d computed in float32 at d ~ 8-25 m, so d carries
an absolute error of ~1e-6 m and the phase an error of 2 k * 1e-6 ~ 3e-3 rad per term: relative L2 errors of 1e-3 to 6e-3 (the
G0a measurement). Here (i) the z coordinates are shifted by the focus range ref on the host (float64) before the float32 cast,
and (ii) d - ref is formed from the exact factorisation d^2 - ref^2 = dx^2 + dy^2 + zs^2 + 2 zs ref (zs = z - ref; array
elements lie in the plane z = 0) divided by (d + ref), so no 25 m quantity is ever subtracted from another. Everything else
(recursion over equally spaced frequencies, back-face skip, thread layout, cost) is as in physics_metal.py.
Measured against float64 on study-4 scenes: relative L2 error 1e-5 to 3e-5 instead of 1e-3 to 6e-3.
"""
import numpy as np

try:
    from . import physics_model as m
except ImportError:
    import physics_model as m

_SRC_BP = r"""
#include <metal_stdlib>
using namespace metal;
kernel void bp(device const float* pix [[buffer(0)]], device const float* el [[buffer(1)]],
               device const float* dre [[buffer(2)]], device const float* dim_ [[buffer(3)]],
               device float* out [[buffer(4)]], device const float* par [[buffer(5)]],
               device const int* dims [[buffer(6)]], uint tid [[thread_position_in_grid]]) {
    int P = dims[0], E = dims[1], K = dims[2];
    if ((int)tid >= P) return;
    float px = pix[3*tid], py = pix[3*tid+1], pz = pix[3*tid+2];
    float ref = par[0], ks2 = par[1], dk2 = par[2];
    float tr = 0.0f, ti = 0.0f;
    for (int e = 0; e < E; e++) {
        float dx = px - el[3*e], dy = py - el[3*e+1];
        float q = dx*dx + dy*dy + pz*pz + 2.0f*pz*ref;       // d^2 - ref^2 (pz is z - ref, elements at z = 0)
        float d = sqrt(ref*ref + q);
        float w = d*d, dd = q/(d + ref);
        float a = ks2*dd, b = dk2*dd;
        a -= 6.2831853f*rint(a*0.15915494f);
        float sa = precise::sin(a), ca = precise::cos(a), sb = precise::sin(b), cb = precise::cos(b);
        float zr = ca, zi = sa, ar = 0.0f, ai = 0.0f;
        for (int i = 0; i < K; i++) {
            float dr = dre[i*E+e], di = dim_[i*E+e];
            ar += zr*dr - zi*di; ai += zr*di + zi*dr;
            float t = zr*cb - zi*sb; zi = zr*sb + zi*cb; zr = t;
        }
        tr += w*ar; ti += w*ai;
    }
    out[2*tid] = tr; out[2*tid+1] = ti;
}
"""

_SRC_FWD = r"""
#include <metal_stdlib>
using namespace metal;
#define K __K__
static inline float sinc1(float x) { return fabs(x) < 1e-3f ? 1.0f - x*x*(1.0f/6.0f) : precise::sin(x)/x; }
kernel void fwd(device const float* cen [[buffer(0)]], device const float* nrm [[buffer(1)]],
                device const float* uax [[buffer(2)]], device const float* vax [[buffer(3)]],
                device const float* sus [[buffer(4)]], device const float* svs [[buffer(5)]],
                device const float* gam [[buffer(6)]], device const float* el [[buffer(7)]],
                device float* out [[buffer(8)]], device const float* par [[buffer(9)]],
                device const int* dims [[buffer(10)]], uint tid [[thread_position_in_grid]]) {
    int F = dims[0], E = dims[1];
    if ((int)tid >= E) return;
    float ex = el[3*tid], ey = el[3*tid+1], ez = el[3*tid+2];
    float ref = par[0], ks = par[1], dk = par[2], f0 = par[3], df = par[4];
    float accr[K], acci[K];
    for (int i = 0; i < K; i++) { accr[i] = 0.0f; acci[i] = 0.0f; }
    const float s4pi = 3.5449077f, invc = 3.3356410e-9f;
    for (int f = 0; f < F; f++) {
        float zs = cen[3*f+2];                                 // z - ref
        float dx = cen[3*f] - ex, dy = cen[3*f+1] - ey, dz = zs + ref - ez;
        float qq = dx*dx + dy*dy + zs*zs + 2.0f*zs*ref;       // dist^2 - ref^2 (elements at z = 0)
        float dist = sqrt(ref*ref + qq);
        float inv = 1.0f/dist;
        float ix = dx*inv, iy = dy*inv, iz = dz*inv;
        float cosob = -(ix*nrm[3*f] + iy*nrm[3*f+1] + iz*nrm[3*f+2]);
        if (cosob <= 0.0f) continue;                     // facet faces away: exactly zero contribution
        float qu = ix*uax[3*f] + iy*uax[3*f+1] + iz*uax[3*f+2];
        float qv = ix*vax[3*f] + iy*vax[3*f+1] + iz*vax[3*f+2];
        float su = sus[f], sv = svs[f];
        float g = gam[f]*su*sv*cosob*inv*inv;
        float dd = qq/(dist + ref);
        float a = -2.0f*ks*dd, b = -2.0f*dk*dd;
        a -= 6.2831853f*rint(a*0.15915494f);
        float zr = precise::cos(a), zi = precise::sin(a), cb = precise::cos(b), sb = precise::sin(b);
        float xu = ks*qu*su, xv = ks*qv*sv, dxu = dk*qu*su, dxv = dk*qv*sv;
        for (int i = 0; i < K; i++) {
            float amp = g*sinc1(xu + i*dxu)*sinc1(xv + i*dxv)*s4pi*(f0 + i*df)*invc;
            accr[i] += amp*zr; acci[i] += amp*zi;
            float t = zr*cb - zi*sb; zi = zr*sb + zi*cb; zr = t;
        }
    }
    for (int i = 0; i < K; i++) { out[(i*E + (int)tid)*2] = accr[i]; out[(i*E + (int)tid)*2+1] = acci[i]; }
}
"""

_LIBS = {}


def available():
    torch = m._mps()
    return torch is not None and hasattr(torch.mps, "compile_shader")


def _lib(name, K=0):
    key = (name, K)
    if key not in _LIBS:
        torch = m._mps()
        _LIBS[key] = torch.mps.compile_shader(_SRC_BP if name == "bp" else _SRC_FWD.replace("__K__", str(K)))
    return _LIBS[key]


def _t(torch, a, dtype=None):
    return torch.tensor(np.ascontiguousarray(a), dtype=dtype or torch.float32, device="mps")


def _lin(freqs):
    ks = 2 * np.pi * np.asarray(freqs, float) / m.C
    if len(ks) > 1:
        assert np.allclose(np.diff(ks), ks[1] - ks[0], rtol=1e-9), "frequencies must be equally spaced"
    return ks, (ks[1] - ks[0] if len(ks) > 1 else 0.0)


def forward_metal(scene, cfg):
    """Drop-in for physics_model.forward_gpu (complex64 [n_freq, n_elem])."""
    torch = m._mps()
    assert np.allclose(cfg["elements"][:, 2], 0), "the factored d^2 - ref^2 assumes array elements in the plane z = 0"
    cen, nrm, uax, vax, su, sv, gam = (np.asarray(a, np.float64 if i == 0 else np.float32) for i, a in enumerate(scene))
    cen = cen.copy(); cen[:, 2] -= float(cfg["range"]); cen = cen.astype(np.float32)               # z - ref, precise in float32
    E, F, K = len(cfg["elements"]), len(cen), len(cfg["freqs"])
    ks, dk = _lin(cfg["freqs"]); fr = np.asarray(cfg["freqs"], float)
    ref = float(cfg["range"])
    out = torch.zeros(K * E * 2, device="mps")
    par = _t(torch, [ref, ks[0], dk, fr[0], fr[1] - fr[0] if K > 1 else 0.0])
    dims = _t(torch, [F, E], torch.int32)
    _lib("fwd", K).fwd(_t(torch, cen.ravel()), _t(torch, nrm.ravel()), _t(torch, uax.ravel()), _t(torch, vax.ravel()),
                       _t(torch, su), _t(torch, sv), _t(torch, gam), _t(torch, cfg["elements"].ravel()), out, par, dims,
                       threads=(E,))
    o = out.cpu().numpy().reshape(K, E, 2)
    return ((o[..., 0] + 1j * o[..., 1]) * np.exp(-2j * ks * ref)[:, None]).astype(np.complex64)


def backproject_metal(data, cfg, pix=None):
    """Drop-in for physics_model.backproject_gpu (complex128 image)."""
    torch = m._mps()
    assert np.allclose(cfg["elements"][:, 2], 0), "the factored d^2 - ref^2 assumes array elements in the plane z = 0"
    pix = m.image_plane(cfg) if pix is None else pix
    ref = float(cfg["range"]); ks, dk = _lin(cfg["freqs"])
    pix = np.array(pix, float); pix[:, 2] -= ref                                                    # z - ref
    data = np.asarray(data) * np.exp(2j * ks * ref)[:, None]
    P, E, K = len(pix), len(cfg["elements"]), len(ks)
    out = torch.zeros(P * 2, device="mps")
    par = _t(torch, [ref, 2 * ks[0], 2 * dk]); dims = _t(torch, [P, E, K], torch.int32)
    _lib("bp").bp(_t(torch, pix.ravel()), _t(torch, cfg["elements"].ravel()), _t(torch, data.real.ravel()),
                  _t(torch, data.imag.ravel()), out, par, dims, threads=(P,))
    o = out.cpu().numpy().reshape(P, 2)
    img = (o[:, 0] + 1j * o[:, 1]).astype(np.complex128)
    n = cfg["n_pix"]
    return img.reshape(n, n) if len(img) == n * n else img
