"""Isolated scalar transfer references; no scene, learner or Study 7 imports.

Transfer arguments are spectral Rayleigh-Jeans-equivalent brightness in K.
Convert physical temperatures explicitly when needed. These functions do not
trace garment paths, supply material parameters, model scattering or validate
three-dimensional coats. See the dated component verification plan/specification.
"""

from dataclasses import dataclass
import math
from numbers import Real
from typing import Optional


COEFFICIENT_SUM_TOLERANCE = 1e-12
H_OVER_K = 6.62607015e-34 / 1.380649e-23  # exact SI h and k, ratio in K s


def _finite(name, value):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite real number")
    return value


def _unit(name, value):
    value = _finite(name, value)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be in [0, 1]")
    return value


def _brightness(name, value):
    value = _finite(name, value)
    if value < 0.0:
        raise ValueError(f"{name} must be nonnegative")
    return value


def _frequency(value):
    value = _finite("frequency_hz", value)
    if value <= 0.0:
        raise ValueError("frequency_hz must be positive")
    return value


@dataclass(frozen=True)
class PowerLayer:
    """Absolute power fractions for one specified frequency/angle/polarization.

    No angular or scattering model is implied. The cavity reference assumes
    the same coefficients from both sides of the layer. Unit-sum residuals
    within tolerance are representation error, not an extra physical loss.
    Cavity escape uses transmission+absorption rather than 1-reflection.
    """

    transmission: float
    reflection: float
    absorption: float

    def __post_init__(self):
        for name in ("transmission", "reflection", "absorption"):
            object.__setattr__(self, name, _unit(name, getattr(self, name)))
        values = (self.transmission, self.reflection, self.absorption)
        if abs(math.fsum(values) - 1.0) > COEFFICIENT_SUM_TOLERANCE:
            raise ValueError("power fractions must sum to one")
        if any(v == 1.0 for v in values) and sum(v != 0.0 for v in values) != 1:
            raise ValueError("a pure unit coefficient requires the others to be zero")
        if sum(v != 0.0 for v in values) == 1 and max(values) != 1.0:
            raise ValueError("a pure layer requires its nonzero coefficient to equal one")

    @classmethod
    def from_conditional_reflection(cls, transmission, nontransmitted_share):
        """Map tau,r to absolute rho=(1-tau)r and alpha=(1-tau)(1-r)."""
        tau = _unit("transmission", transmission)
        share = _unit("nontransmitted_share", nontransmitted_share)
        return cls(tau, (1.0 - tau) * share, (1.0 - tau) * (1.0 - share))


@dataclass(frozen=True)
class TransferResult:
    object_incident_k: Optional[float]
    object_leaving_k: Optional[float]
    exterior_k: float

    @property
    def internal_state_defined(self):
        return self.object_leaving_k is not None


@dataclass(frozen=True)
class ExteriorWeights:
    object: float
    environment: float
    cloth: float


def _internal_source_weights(layer, reflectance):
    # Energy-identity form of 1-R*rho. Subtraction near R=rho=1 magnifies
    # harmless representation residuals and breaks even isothermal limits.
    # Normalize physical source/escape terms; no small-denominator clamp.
    terms = (1.0 - reflectance,
             reflectance * layer.transmission,
             reflectance * layer.absorption)
    escape = math.fsum(terms)
    if escape == 0.0:
        return None
    return tuple(x / escape for x in terms)


def physical_to_rj_k(physical_temperature_k, frequency_hz):
    """Planck blackbody brightness expressed as equivalent RJ temperature."""
    temperature = _brightness("physical_temperature_k", physical_temperature_k)
    theta = H_OVER_K * _frequency(frequency_hz)
    if temperature == 0.0:
        return 0.0
    x = theta / temperature
    if x == 0.0:
        return temperature
    # Equivalent to theta/expm1(x), avoiding exp(x) overflow for cold inputs.
    return theta * math.exp(-x) / (-math.expm1(-x))


def rj_to_physical_k(brightness_k, frequency_hz):
    """Inverse Planck conversion for nonnegative spectral RJ brightness."""
    brightness = _brightness("brightness_k", brightness_k)
    theta = H_OVER_K * _frequency(frequency_hz)
    if brightness == 0.0:
        return 0.0
    ratio = theta / brightness
    if ratio == 0.0:
        return brightness
    denominator = (math.log(theta) - math.log(brightness)
                   if math.isinf(ratio) else math.log1p(ratio))
    return theta / denominator


def opaque_brightness(*, reflectance, object_brightness_k, incident_brightness_k):
    """Opaque nonscattering surface, emissivity=1-reflectance in this mode."""
    r = _unit("reflectance", reflectance)
    p = _brightness("object_brightness_k", object_brightness_k)
    e = _brightness("incident_brightness_k", incident_brightness_k)
    return (1.0 - r) * p + r * e


def nonreflecting_two_path(*, transmission_in, transmission_out, reflectance,
                          object_brightness_k, cloth_brightness_k,
                          environment_brightness_k):
    """Both rays cross isothermal nonreflecting cloth; no cavity return.

    Unequal transmissions may describe different ray angles. This function
    does not determine whether a ray actually crosses cloth.
    """
    a = _unit("transmission_in", transmission_in)
    b = _unit("transmission_out", transmission_out)
    f = _brightness("cloth_brightness_k", cloth_brightness_k)
    e = _brightness("environment_brightness_k", environment_brightness_k)
    incident = a * e + (1.0 - a) * f
    leaving = opaque_brightness(reflectance=reflectance,
                               object_brightness_k=object_brightness_k,
                               incident_brightness_k=incident)
    return TransferResult(incident, leaving, b * leaving + (1.0 - b) * f)


def planar_cavity_weights(*, layer, reflectance):
    """External source weights for the symmetric closed ray-family limit."""
    if not isinstance(layer, PowerLayer):
        raise ValueError("layer must be a PowerLayer")
    r = _unit("reflectance", reflectance)
    tau, rho, alpha = layer.transmission, layer.reflection, layer.absorption
    internal = _internal_source_weights(layer, r)
    if internal is None:
        # Passive pure reflecting layer: external state is still determined.
        return ExteriorWeights(0.0, 1.0, 0.0)
    wp, we, wf = internal
    return ExteriorWeights(tau * wp, rho + tau * we, alpha + tau * wf)


def planar_cavity(*, layer, reflectance, object_brightness_k,
                  cloth_brightness_k, environment_brightness_k):
    """Incoherent opaque-object/cloth planar cavity, fixed reciprocal mode.

    Requires a closed ray family and symmetric specified layer coefficients.
    Does not apply automatically to draped, scattering, finite or open coats.
    Singular isolated lossless cavity: internal brightness is undefined by
    these boundary conditions, exterior brightness equals environment.
    """
    if not isinstance(layer, PowerLayer):
        raise ValueError("layer must be a PowerLayer")
    r = _unit("reflectance", reflectance)
    p = _brightness("object_brightness_k", object_brightness_k)
    f = _brightness("cloth_brightness_k", cloth_brightness_k)
    e = _brightness("environment_brightness_k", environment_brightness_k)
    tau, rho, alpha = layer.transmission, layer.reflection, layer.absorption
    internal = _internal_source_weights(layer, r)
    if internal is None:
        return TransferResult(None, None, e)
    wp, we, wf = internal
    leaving = math.fsum((wp * p, we * e, wf * f))
    incident = math.fsum((tau * e, alpha * f, rho * leaving))
    exterior = math.fsum((tau * leaving, alpha * f, rho * e))
    return TransferResult(incident, leaving, exterior)
