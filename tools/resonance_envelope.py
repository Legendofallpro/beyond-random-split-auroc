"""Back-of-envelope check for resonance (natural-frequency) radar on long guns vs long lookalikes.

Not a simulation. Uses the study-4 object models' METAL lengths (tools/physics_study4_geometry.py; polymer/wooden parts
do not resonate), the thin-conductor half-wave rule f1 ~ k * c / (2 L) with k = 0.95, and an assumed pole quality factor Q.
For each lookalike it reports the overlap of its fundamental-frequency distribution with the rifle's, where each draw's
frequency is smeared by the resonance linewidth f/Q (a Lorentzian estimate cannot be read more finely than its width at
realistic SNR, so the linewidth is used as the measurement spread). Also prints the VHF beam and range-resolution numbers.

    .venv/bin/python tools/resonance_envelope.py
"""
import numpy as np

C = 299_792_458.0
K_END = 0.95                      # end-effect shortening for a thin conductor
JIT = 0.10                        # study-4 dimension jitter, +-10 % per dimension
# metal path length along the object's long axis (m), from long_object() nominal dimensions
METAL = {
    "rifle":    [("receiver", 0.20), ("barrel", 0.41)],      # polymer stock excluded
    "shotgun":  [("receiver", 0.22), ("barrel", 0.48)],      # wooden stock excluded; receiver overlaps barrel by 5 cm
    "umbrella": [("shaft", 0.80)],
    "crutch":   [("tube", 1.00)],
    "tripod":   [("legs", 0.60), ("head", 0.08)],
}
OVERLAP_CM = {"shotgun": 0.05}


def metal_length(kind, rng):
    return sum(L * rng.uniform(1 - JIT, 1 + JIT) for _, L in METAL[kind]) - OVERLAP_CM.get(kind, 0.0)


def f1(L):
    return K_END * C / (2 * L)


def sample(kind, n, Q, rng):
    f = np.array([f1(metal_length(kind, rng)) for _ in range(n)])
    return f + rng.standard_cauchy(n).clip(-20, 20) * f / (2 * Q)     # Lorentzian half-width f/(2Q)


def auroc(a, b):
    """P(rifle score < lookalike score) with score = frequency; reported as max(A, 1-A): separability by frequency alone."""
    d = a[:, None] - b[None, :]
    A = float(((d < 0).sum() + 0.5 * (d == 0).sum()) / d.size)
    return max(A, 1 - A)


def main():
    rng = np.random.default_rng(2026)
    print("Nominal fundamentals (free space):")
    for k in METAL:
        L = sum(x for _, x in METAL[k]) - OVERLAP_CM.get(k, 0.0)
        print(f"  {k:9s} metal length {L:.2f} m -> f1 {f1(L) / 1e6:5.0f} MHz (second mode ~{2 * f1(L) / 1e6:.0f} MHz)")
    for Q in (10.0, 5.0, 2.0):
        r = sample("rifle", 2000, Q, rng)
        row = {k: auroc(r, sample(k, 2000, Q, rng)) for k in METAL if k != "rifle"}
        print(f"Q = {Q:>4}: separability of rifle by fundamental frequency alone (AUROC): "
              + ", ".join(f"{k} {v:.2f}" for k, v in row.items()))
    for f in (150e6, 250e6):
        lam = C / f
        for D in (1.0, 2.0):
            bw = lam / D
            print(f"{f / 1e6:.0f} MHz, aperture {D:.0f} m: beamwidth ~{np.degrees(bw):.0f} deg -> footprint ~{bw * 15:.0f} m at 15 m, "
                  f"~{bw * 25:.0f} m at 25 m")
    for B in (300e6, 400e6):
        print(f"bandwidth {B / 1e6:.0f} MHz -> range resolution c/2B = {C / (2 * B):.2f} m")
    for Q, f in ((10, 230e6), (5, 230e6), (2, 230e6)):
        tau = Q / (np.pi * f)
        print(f"Q {Q}, {f / 1e6:.0f} MHz: 1/e ring-down {tau * 1e9:.1f} ns = {tau * C / 2:.1f} m of range")


if __name__ == "__main__":
    main()
