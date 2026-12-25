#!/usr/bin/env python3
"""Study 5 F1: fused Metal kernel for the ground-bounce terms (single-bounce 'cross' + double-bounce) of the PO forward model.

Why it exists: the study-4 precise kernel (physics_metal_exact.forward_metal) is monostatic: one distance per (facet, element)
pair. The single-bounce path E -> ground -> T -> E has phase k (|ET| + |ET'|), a sum of two distances, which no choice of facet
positions can reproduce. This kernel is physics_metal_exact's forward kernel with the same precise formulation (z shifted by the
focus range on the host, d^2 - ref^2 formed exactly, frequency recursion, `precise::` sin/cos) and a second distance to the mirror
image of the facet. The direct term is still computed by physics_metal_exact.forward_metal, untouched. Same device, same
precision class, same interface (complex64 [n_freq, n_elem]); checked against a float64 CPU reference in the tests.

Per (facet, element): Gamma = (Fresnel TE + TM)/2 at the grazing angle of the path (sin = -d2_y/|d2|, d2 = T' - E), eps_r real.
  double: Gamma^2 * g * cos_g / |d2|^2       * sinc(k (dg.u) su) sinc(k (dg.v) sv)           * exp(-2jk|d2|)
  cross : 2 Gamma * g * (cos_1 + cos_g)/2 / (|d1||d2|) * sinc(k ((dg+di).u/2) su) sinc(...)  * exp(-jk(|d1|+|d2|))
with dg = (di2_x, -di2_y, di2_z) the arrival direction at the facet after the specular bounce, di the direct direction.
"""
import numpy as np

try:
    from . import physics_model as m
except ImportError:
    import physics_model as m

_SRC = r"""
#include <metal_stdlib>
using namespace metal;
#define K __K__
static inline float sinc1(float x) { return fabs(x) < 1e-3f ? 1.0f - x*x*(1.0f/6.0f) : precise::sin(x)/x; }
kernel void fwdg(device const float* cen [[buffer(0)]], device const float* nrm [[buffer(1)]],
                 device const float* uax [[buffer(2)]], device const float* vax [[buffer(3)]],
                 device const float* sus [[buffer(4)]], device const float* svs [[buffer(5)]],
                 device const float* gam [[buffer(6)]], device const float* el [[buffer(7)]],
                 device float* out [[buffer(8)]], device const float* par [[buffer(9)]],
                 device const int* dims [[buffer(10)]], uint tid [[thread_position_in_grid]]) {
    int F = dims[0], E = dims[1];
    if ((int)tid >= E) return;
    float ex = el[3*tid], ey = el[3*tid+1], ez = el[3*tid+2];
    float ref = par[0], ks = par[1], dk = par[2], f0 = par[3], df = par[4], yg = par[5], eps = par[6], gfix = par[7];
    float accr[K], acci[K];
    for (int i = 0; i < K; i++) { accr[i] = 0.0f; acci[i] = 0.0f; }
    const float s4pi = 3.5449077f, invc = 3.3356410e-9f;
    for (int f = 0; f < F; f++) {
        float zs = cen[3*f+2];                                   // z - ref
        float dx = cen[3*f] - ex, dy = cen[3*f+1] - ey, dz = zs + ref - ez;
        float qq1 = dx*dx + dy*dy + zs*zs + 2.0f*zs*ref;         // |d1|^2 - ref^2
        float dist = sqrt(ref*ref + qq1), inv = 1.0f/dist;
        float ix = dx*inv, iy = dy*inv, iz = dz*inv;
        float dy2 = (2.0f*yg - cen[3*f+1]) - ey;                // mirror image of the facet
        float qq2 = dx*dx + dy2*dy2 + zs*zs + 2.0f*zs*ref;
        float dist2 = sqrt(ref*ref + qq2), inv2 = 1.0f/dist2;
        float gx = dx*inv2, gy = -dy2*inv2, gz = dz*inv2;        // arrival direction after the bounce
        float nx = nrm[3*f], ny = nrm[3*f+1], nz = nrm[3*f+2];
        float cosg = -(gx*nx + gy*ny + gz*nz);
        if (cosg <= 0.0f) continue;                              // not lit by the bounced ray: both ground terms vanish
        float cos1 = -(ix*nx + iy*ny + iz*nz);
        float sg = -dy2*inv2;                                    // sine of the grazing angle
        float root = sqrt(eps - (1.0f - sg*sg));
        float G = 0.5f*((sg - root)/(sg + root) + (eps*sg - root)/(eps*sg + root));
        if (gfix > -90.0f) G = gfix;
        float su = sus[f], sv = svs[f], gm = gam[f]*su*sv;
        float ux = uax[3*f], uy = uax[3*f+1], uz = uax[3*f+2], vx = vax[3*f], vy = vax[3*f+1], vz = vax[3*f+2];
        float dd1 = qq1/(dist + ref), dd2 = qq2/(dist2 + ref);
        // double bounce
        float qu = gx*ux + gy*uy + gz*uz, qv = gx*vx + gy*vy + gz*vz;
        float g2 = G*G*gm*cosg*inv2*inv2;
        float a2 = -2.0f*ks*dd2, b2 = -2.0f*dk*dd2;
        a2 -= 6.2831853f*rint(a2*0.15915494f);
        float z2r = precise::cos(a2), z2i = precise::sin(a2), c2 = precise::cos(b2), s2 = precise::sin(b2);
        float xu2 = ks*qu*su, xv2 = ks*qv*sv, dxu2 = dk*qu*su, dxv2 = dk*qv*sv;
        // single bounce (both orderings, factor 2), needs the direct ray to light the facet too
        bool xc = cos1 > 0.0f;
        float g1 = 0.0f, z1r = 0.0f, z1i = 0.0f, c1 = 1.0f, s1 = 0.0f, xu1 = 0.0f, xv1 = 0.0f, dxu1 = 0.0f, dxv1 = 0.0f;
        if (xc) {
            float qcu = 0.5f*((gx+ix)*ux + (gy+iy)*uy + (gz+iz)*uz), qcv = 0.5f*((gx+ix)*vx + (gy+iy)*vy + (gz+iz)*vz);
            g1 = 2.0f*G*gm*0.5f*(cos1 + cosg)*inv*inv2;
            float a1 = -ks*(dd1 + dd2), b1 = -dk*(dd1 + dd2);
            a1 -= 6.2831853f*rint(a1*0.15915494f);
            z1r = precise::cos(a1); z1i = precise::sin(a1); c1 = precise::cos(b1); s1 = precise::sin(b1);
            xu1 = ks*qcu*su; xv1 = ks*qcv*sv; dxu1 = dk*qcu*su; dxv1 = dk*qcv*sv;
        }
        for (int i = 0; i < K; i++) {
            float pre = s4pi*(f0 + i*df)*invc;
            float amp2 = g2*sinc1(xu2 + i*dxu2)*sinc1(xv2 + i*dxv2)*pre;
            accr[i] += amp2*z2r; acci[i] += amp2*z2i;
            float t = z2r*c2 - z2i*s2; z2i = z2r*s2 + z2i*c2; z2r = t;
            if (xc) {
                float amp1 = g1*sinc1(xu1 + i*dxu1)*sinc1(xv1 + i*dxv1)*pre;
                accr[i] += amp1*z1r; acci[i] += amp1*z1i;
                float t1 = z1r*c1 - z1i*s1; z1i = z1r*s1 + z1i*c1; z1r = t1;
            }
        }
    }
    for (int i = 0; i < K; i++) { out[(i*E + (int)tid)*2] = accr[i]; out[(i*E + (int)tid)*2+1] = acci[i]; }
}
"""

_LIBS = {}


def available():
    torch = m._mps()
    return torch is not None and hasattr(torch.mps, "compile_shader")


def _lib(K):
    if K not in _LIBS:
        _LIBS[K] = m._mps().mps.compile_shader(_SRC.replace("__K__", str(K)))
    return _LIBS[K]


def _t(torch, a, dtype=None):
    return torch.tensor(np.ascontiguousarray(a), dtype=dtype or torch.float32, device="mps")


def ground_forward_metal(scene, cfg, ground):
    """Single-bounce + double-bounce data (complex64 [n_freq, n_elem], same convention as physics_metal_exact.forward_metal).
    ground = dict(eps_r, y_ground, gamma=None)."""
    torch = m._mps()
    assert np.allclose(cfg["elements"][:, 2], 0), "the factored d^2 - ref^2 assumes array elements in the plane z = 0"
    cen, nrm, uax, vax, su, sv, gam = (np.asarray(a, np.float64 if i == 0 else np.float32) for i, a in enumerate(scene))
    cen = cen.copy(); cen[:, 2] -= float(cfg["range"]); cen = cen.astype(np.float32)
    E, F, K = len(cfg["elements"]), len(cen), len(cfg["freqs"])
    fr = np.asarray(cfg["freqs"], float)
    ks = 2 * np.pi * fr / m.C
    if K > 1:
        assert np.allclose(np.diff(ks), ks[1] - ks[0], rtol=1e-9), "frequencies must be equally spaced"
    dk = ks[1] - ks[0] if K > 1 else 0.0
    ref = float(cfg["range"])
    gfix = ground.get("gamma")
    par = _t(torch, [ref, ks[0], dk, fr[0], fr[1] - fr[0] if K > 1 else 0.0, ground["y_ground"], ground["eps_r"],
                     -100.0 if gfix is None else gfix])
    out = torch.zeros(K * E * 2, device="mps")
    dims = _t(torch, [F, E], torch.int32)
    _lib(K).fwdg(_t(torch, cen.ravel()), _t(torch, nrm.ravel()), _t(torch, uax.ravel()), _t(torch, vax.ravel()), _t(torch, su),
                 _t(torch, sv), _t(torch, gam), _t(torch, cfg["elements"].ravel()), out, par, dims, threads=(E,))
    o = out.cpu().numpy().reshape(K, E, 2)
    return ((o[..., 0] + 1j * o[..., 1]) * np.exp(-2j * ks * ref)[:, None]).astype(np.complex64)
