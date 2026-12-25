#!/usr/bin/env python3
"""Idealized sensing scales, NOT predictions of concealed-object performance.

Aperture scale D=lambda/theta uses coefficient 1. A circular-aperture Rayleigh
criterion would multiply this by 1.22; near-field focused MIMO/SAR geometries
require their own forward model. Range penalty assumes fixed monostatic point
RCS, power, gain, bandwidth, integration and losses. No absolute SNR is inferred.
"""
import argparse
import csv
import json
import math
from pathlib import Path

C = 299_792_458.0


def calculate(frequency_hz, bandwidth_hz, range_m, object_width_m, reference_range_m=3):
    values = (frequency_hz, bandwidth_hz, range_m, object_width_m, reference_range_m)
    if not all(math.isfinite(v) and v > 0 for v in values):
        raise ValueError('frequency, bandwidth, range, object width and reference must be finite and positive')
    wavelength = C/frequency_hz
    angle = 2*math.atan(object_width_m/(2*range_m))
    aperture = wavelength/angle
    return dict(frequency_hz=frequency_hz, bandwidth_hz=bandwidth_hz,
                range_m=range_m, object_width_m=object_width_m,
                reference_range_m=reference_range_m, wavelength_m=wavelength,
                ideal_range_resolution_m=C/(2*bandwidth_hz),
                object_angle_deg=math.degrees(angle), aperture_scale_m=aperture,
                circular_rayleigh_aperture_m=1.22*aperture,
                fraunhofer_distance_at_aperture_m=2*aperture**2/wavelength,
                received_power_change_db=-40*math.log10(range_m/reference_range_m))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--frequency-ghz',type=float,default=60)
    p.add_argument('--bandwidth-ghz',type=float,default=4)
    p.add_argument('--ranges',type=float,nargs='+',default=[.5,1,2,3,5,10,15,20])
    p.add_argument('--object-width-m',type=float,default=.1)
    p.add_argument('--reference-range-m',type=float,default=3)
    p.add_argument('--out',type=Path,default=Path('results/rf_feasibility'))
    a=p.parse_args()
    try:
        rows=[calculate(a.frequency_ghz*1e9,a.bandwidth_ghz*1e9,r,a.object_width_m,a.reference_range_m) for r in a.ranges]
    except ValueError as e:p.error(str(e))
    a.out.mkdir(parents=True,exist_ok=True)
    with (a.out/'idealized_scales.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    result={'status':'analytical_calculation_not_RF_measurement','speed_of_light_m_s':C,
            'assumptions':['D=lambda/theta coefficient 1, order of magnitude; circular Rayleigh coefficient 1.22 also shown',
                           'Angular extent computed by 2*atan(width/(2*range)); projected object width assumed broadside',
                           'Range resolution uses usable bandwidth, not ADC sample spacing or zero padding',
                           'R^-4 uses constant monostatic point RCS, gains, power, integration, and losses',
                           'Large apertures at these ranges are near-field; focused array/SAR model required',
                           'No noise figure, transmit power, gain, RCS, attenuation or measured SNR supplied; cannot calculate absolute detectability'],
            'rows':rows}
    (a.out/'idealized_scales.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps(result,indent=2,allow_nan=False))

if __name__=='__main__':main()
