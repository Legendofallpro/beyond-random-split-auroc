#!/usr/bin/env python3
"""Reader/processing helpers for Gao et al. 77 GHz cascaded raw-ADC carry-object data.

Source: github.com/Xiangyu-Gao/Raw_2D_MIMO_radar_dataset_for_carry_object_detection
(commit df8a607, config.py). Data NOT downloaded at time of writing (61 GB ZIP;
data-use terms unstated, see DATA_RIGHTS.md). Everything here is verified only on
synthetic cubes. The axis order of the .mat cube is UNVERIFIED (README lists two
orders); callers must pass `axes` explicitly after inspecting a real file.

Numpy only. Scipy is used lazily for .mat loading if installed.

Processing modes are explicit: STATIC_PRESERVING keeps zero-Doppler returns (static
people, concealed objects on a still person, furniture); CLUTTER_SUPPRESSED subtracts
the per-range mean over chirps and therefore REMOVES anything stationary, including a
stationary person. Choose per protocol; never rely on a default.

Antenna geometry is explicit. IDEALIZED_ULA (virtual index = tx*numRx + rx at lambda/2)
exists only for synthetic tests. GAO_TIDEP_01012 (the real cascaded layout) is refused
until element positions are taken from upstream documentation and checked on a real
capture. TDM: transmitters fire sequentially, so a moving target adds a per-Tx phase
4*pi*v*k*Tc/lambda that couples velocity into angle; see tdm_motion_compensation.
"""
import argparse
import json
import math
import re
from pathlib import Path

import numpy as np

C = 299_792_458.0

# Verbatim from upstream config.py (df8a607). Paper Table I says 50 chirps; config says 61.
RADAR_CONFIG = {
    "startFreqConst_GHz": 77.0,
    "bandwidth_GHz": 2.5,
    "chirpDuration_usec": 45.0,
    "freqSlopeConst_MHz_usec": 78.986000061035156,
    "numAdcSamples": 256,
    "digOutSampleRate": 8000.0,
    "numLoops": 61,
    "framePeriodicity_msec": 33.33333,
    "numTx": 12,
    "numRx": 16,
}

# Upstream single-object codes; combos are two-digit concatenations (e.g. 12 = phone+knife).
BASE_CLASSES = {1: "phone", 2: "knife_or_butter_knife", 4: "key", 5: "laptop"}
LABEL_TOKENS = {"ph": "phone", "lp": "laptop", "kf": "knife", "bk": "butter_knife", "ke": "key"}


def derived_parameters(cfg=RADAR_CONFIG):
    fc = cfg["startFreqConst_GHz"] * 1e9
    lam = C / fc
    slope = cfg["freqSlopeConst_MHz_usec"] * 1e12
    fs = cfg["digOutSampleRate"] * 1e3
    tc_loop = cfg["chirpDuration_usec"] * 1e-6 * cfg["numTx"]  # TDM: one loop = all Tx
    sampled_bw = slope * cfg["numAdcSamples"] / fs
    return {
        "wavelength_m": lam,
        "range_resolution_nominal_m": C / (2 * cfg["bandwidth_GHz"] * 1e9),
        "range_resolution_sampled_m": C / (2 * sampled_bw),
        "max_range_m": fs * C / (2 * slope),
        "range_bin_m": C * fs / (2 * slope * cfg["numAdcSamples"]),
        "max_velocity_mps": lam / (4 * tc_loop),
        "velocity_resolution_mps": lam / (2 * cfg["numLoops"] * tc_loop),
        "frame_rate_hz": 1000.0 / cfg["framePeriodicity_msec"],
        "virtual_elements": cfg["numTx"] * cfg["numRx"],
    }


def decode_class(code):
    """Decode upstream class ID (1,2,4,5 or two-digit combos) into a tuple of names."""
    code = int(code)
    if code in BASE_CLASSES:
        return (BASE_CLASSES[code],)
    digits = str(code)
    if len(digits) == 2 and all(int(d) in BASE_CLASSES for d in digits):
        return tuple(BASE_CLASSES[int(d)] for d in digits)
    raise ValueError(f"unknown class code {code}")


def parse_label_file(path):
    """Rows: frame_id uid px py wid len class (whitespace or comma separated)."""
    rows = []
    for ln, line in enumerate(Path(path).read_text().splitlines(), 1):
        parts = [p for p in re.split(r"[\s,]+", line.strip()) if p]
        if not parts:
            continue
        if len(parts) != 7:
            raise ValueError(f"{path}:{ln}: expected 7 fields, got {len(parts)}")
        f, uid, px, py, w, l, cls = parts
        rows.append({"frame_id": int(float(f)), "uid": int(float(uid)), "px": float(px), "py": float(py),
                     "wid": float(w), "len": float(l), "class_code": int(float(cls)),
                     "classes": decode_class(cls)})
    return rows


SEQ_RE = re.compile(r"^(?P<date>\d{4}_\d{2}_\d{2})_(?P<obj>[a-z]+)_(?P<tag>[a-z]+)(?P<idx>\d+)$")


def parse_sequence_name(name):
    """e.g. 2021_05_11_bk_cc000. `tag` meaning (e.g. 'cc') is UNDOCUMENTED upstream; keep raw.

    uid in label files is sequence-local tracking ID: never treat as a global subject ID.
    """
    m = SEQ_RE.match(name)
    if not m:
        return None
    d = m.groupdict()
    d["objects"] = [LABEL_TOKENS.get(d["obj"][i:i + 2], "?") for i in range(0, len(d["obj"]), 2)]
    d["index"] = int(d.pop("idx"))
    return d


def to_canonical(cube, axes):
    """Reorder a raw cube to (samples, chirps, rx, tx). `axes` names the input order."""
    want = ("samples", "chirps", "rx", "tx")
    if sorted(axes) != sorted(want):
        raise ValueError(f"axes must be a permutation of {want}")
    return np.transpose(np.asarray(cube), [axes.index(a) for a in want])


def range_fft(cube, window=True):
    x = cube - cube.mean(axis=0, keepdims=True)
    if window:
        x = x * np.hanning(x.shape[0])[:, None, None, None]
    return np.fft.fft(x, axis=0)


def range_profile(cube):
    """Non-coherent range profile (dB) averaged over chirps and virtual channels.

    Static-preserving (only per-chirp DC is removed, not the mean over chirps)."""
    r = range_fft(cube)
    return 20 * np.log10(np.abs(r).mean(axis=(1, 2, 3)) + 1e-12)


STATIC_PRESERVING = "static_preserving"
CLUTTER_SUPPRESSED = "clutter_suppressed"
MODES = (STATIC_PRESERVING, CLUTTER_SUPPRESSED)

IDEALIZED_ULA = "idealized_ula_synthetic_only"
GAO_TIDEP_01012 = "gao_tidep_01012_cascade"


def _apply_mode(r, mode):
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    return r - r.mean(axis=1, keepdims=True) if mode == CLUTTER_SUPPRESSED else r


def virtual_positions(geometry, cfg=RADAR_CONFIG):
    """Azimuth position of each (rx, tx) virtual element in half-wavelength units."""
    if geometry == IDEALIZED_ULA:
        return np.arange(cfg["numTx"])[None, :] * cfg["numRx"] + np.arange(cfg["numRx"])[:, None]
    if geometry == GAO_TIDEP_01012:
        raise NotImplementedError(
            "Gao/TIDEP-01012 virtual-array positions are unverified: take Tx/Rx coordinates from upstream "
            "docs (antenna array figure, TI TIDUEN5A), add per-channel calibration, and confirm on a real capture "
            "with a corner reflector before use")
    raise ValueError(f"unknown geometry {geometry!r}")


def tdm_motion_compensation(cube, velocity_mps, cfg=RADAR_CONFIG):
    """Remove the per-Tx phase a target at `velocity_mps` gains under TDM (canonical cube).

    Assumes Tx k fires k*chirpDuration after Tx 0 in every loop, in index order. The real
    Tx firing order, idle time and chirp timing must be read from the capture config.
    Velocity must come from an unambiguous Doppler estimate (|v| < max_velocity_mps).
    """
    lam = derived_parameters(cfg)["wavelength_m"]
    k = np.arange(np.asarray(cube).shape[3])
    return cube * np.exp(-4j * np.pi * velocity_mps * k * cfg["chirpDuration_usec"] * 1e-6 / lam)[None, None, None, :]


def range_doppler(cube, *, mode):
    r = _apply_mode(range_fft(cube), mode)
    r = r * np.hanning(r.shape[1])[None, :, None, None]
    rd = np.fft.fftshift(np.fft.fft(r, axis=1), axes=1)
    return 20 * np.log10(np.abs(rd).sum(axis=(2, 3)) + 1e-12)


def range_angle(cube, rx_order, tx_order, *, geometry, mode, n_angle=86):
    """Range-azimuth map from a *uniform azimuth row* of the virtual array.

    rx_order/tx_order select (rx, tx) pairs forming a contiguous half-wavelength row;
    the real TIDEP-01012 layout must be taken from upstream docs/antenna array.png
    before use. Unselected pairs are ignored. Returns dB map (range, angle bins).
    """
    pos = virtual_positions(geometry)
    sel = [pos[rx, tx] for rx, tx in zip(rx_order, tx_order)]
    if sorted(sel) != list(range(min(sel), min(sel) + len(sel))):
        raise ValueError("selected (rx, tx) pairs do not form a contiguous half-wavelength row in this geometry")
    order = np.argsort(sel)
    rx_order = [rx_order[i] for i in order]; tx_order = [tx_order[i] for i in order]
    r = _apply_mode(range_fft(cube), mode)
    row = np.stack([r[:, :, rx, tx] for rx, tx in zip(rx_order, tx_order)], axis=-1)
    ra = np.fft.fftshift(np.fft.fft(row, n=n_angle, axis=-1), axes=-1)
    return 20 * np.log10(np.abs(ra).mean(axis=1) + 1e-12)


def synthetic_cube(range_m, velocity_mps=0.0, azimuth_deg=0.0, n_virtual_row=None, cfg=RADAR_CONFIG, noise=0.0, seed=0,
                   tdm=False):
    """Ideal point target, canonical order, IDEALIZED_ULA geometry (test only).

    tdm=False treats all Tx as simultaneous (MIMO idealisation); tdm=True adds the per-Tx
    motion phase from sequential transmission."""
    p = derived_parameters(cfg)
    ns, nc, nr, nt = cfg["numAdcSamples"], cfg["numLoops"], cfg["numRx"], cfg["numTx"]
    fs = cfg["digOutSampleRate"] * 1e3
    slope = cfg["freqSlopeConst_MHz_usec"] * 1e12
    t = np.arange(ns) / fs
    tc = cfg["chirpDuration_usec"] * 1e-6 * nt
    fb = 2 * slope * range_m / C
    lam = p["wavelength_m"]
    s = np.exp(2j * np.pi * fb * t)[:, None, None, None]
    dop = np.exp(4j * np.pi * velocity_mps * np.arange(nc) * tc / lam)[None, :, None, None]
    v = (np.arange(nt)[None, :] * nr + np.arange(nr)[:, None])  # (rx, tx)
    ang = np.exp(1j * np.pi * v * math.sin(math.radians(azimuth_deg)))[None, None]
    cube = s * dop * ang
    if tdm:
        k = np.arange(nt)
        cube = cube * np.exp(4j * np.pi * velocity_mps * k * cfg["chirpDuration_usec"] * 1e-6 / lam)[None, None, None, :]
    if noise:
        rng = np.random.default_rng(seed)
        cube = cube + noise * (rng.standard_normal(cube.shape) + 1j * rng.standard_normal(cube.shape))
    return cube


# Must be confirmed on a genuine source file before any real-data claim.
MAT_UNCONFIRMED = [
    "array variable name(s) inside each .mat file",
    "axis order (README lists two orders)",
    "real vs complex samples (TI cascade can emit complex I/Q; DCA format differs)",
    "dtype and scaling (int16 counts vs float)",
    "MATLAB v5 vs v7.3/HDF5 container (v7.3 needs h5py and is stored transposed)",
    "chirps per frame actually stored (config 61 vs paper 50)",
    "Tx firing order/timing within a loop and per-channel phase calibration",
    "frame timestamps and alignment with camera images/labels",
]


def validate_cube(cube, axes, cfg=RADAR_CONFIG):
    """Validate a raw cube against the config before processing; returns a report."""
    cube = np.asarray(cube)
    if cube.ndim != 4:
        raise ValueError(f"expected a 4-D raw cube, got {cube.ndim}-D shape {cube.shape}")
    if not np.issubdtype(cube.dtype, np.number):
        raise ValueError(f"non-numeric dtype {cube.dtype}")
    canon = to_canonical(cube, tuple(axes))
    want = (cfg["numAdcSamples"], cfg["numLoops"], cfg["numRx"], cfg["numTx"])
    if canon.shape != want:
        raise ValueError(f"canonical shape {canon.shape} != config {want} (samples, chirps, rx, tx); "
                         "check --axes or chirp count")
    if not np.isfinite(canon).all():
        raise ValueError("cube contains non-finite values")
    return {"canonical_shape": list(canon.shape), "dtype": str(cube.dtype), "complex": bool(np.iscomplexobj(cube)),
            "still_unconfirmed": MAT_UNCONFIRMED}


def load_mat(path, key=None):
    try:
        from scipy.io import loadmat
    except ImportError as e:  # pragma: no cover
        raise SystemExit("scipy required to read .mat (or h5py for v7.3); not installed in .venv") from e
    try:
        m = {k: v for k, v in loadmat(path).items() if not k.startswith("__")}
    except NotImplementedError as e:
        raise ValueError(f"{path} looks like MATLAB v7.3 (HDF5): read with h5py and reverse axis order") from e
    if key is None:
        if len(m) != 1:
            raise ValueError(f"multiple arrays {list(m)}; pass --key")
        key = next(iter(m))
    return m[key]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--params", action="store_true", help="print derived radar parameters")
    ap.add_argument("--mat")
    ap.add_argument("--key")
    ap.add_argument("--axes", default="samples,chirps,rx,tx")
    a = ap.parse_args()
    if a.params or not a.mat:
        print(json.dumps(derived_parameters(), indent=2))
        return
    raw = load_mat(a.mat, a.key)
    report = validate_cube(raw, tuple(a.axes.split(",")))
    cube = to_canonical(raw, tuple(a.axes.split(",")))
    print(json.dumps({**report, "processing": "range_profile (static-preserving)",
                      "peak_range_bin": int(np.argmax(range_profile(cube)[: cube.shape[0] // 2]))}))


if __name__ == "__main__":
    main()
