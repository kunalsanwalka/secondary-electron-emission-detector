"""
Same SOL, different core transport: which of the two do the limiter calorimeters test?

The limiter calorimeters (LIM_CAL, 2026-07-09) see the heat fall off faster outside a0 than in the Bohm runs of
bohm_mv_scan and a little slower than in the core-only interchange runs of interchange_core_scan. Those runs differ in the
core and in the SOL. Here every run has the same constant diffusion coefficient D_SOL_const on the SOL bins
(D_anom_SOL = False), under two core models on the classical D_ie:
    Bohm        : D_anom = C T_e / (16 e B0), C = 4
    Interchange : D_anom = C T_e / (16 e B0) max(0, G - G_c), C = 100, G_c = 0.25, G averaged over D_anom_width = 0.04 m
    x D_SOL_const = 0, 0.3, 1, 3 m^2/s  x  nH_at_wall = 1.75e18, 2e18, 2.5e18 m^-3
The interchange runs at D_SOL_const = 0 are those of interchange_core_scan and are not repeated.
Every other setting from impurity_check/reference.

The driver (main_fsolve.py of the scan directory) is interchange_core_scan/main_fsolve.py plus D_SOL_const. Needs
ReducedMirrorTransport branch limiter-bias: keep it checked out until the scan has finished.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from run_scans import scan_launcher
from run_scans.scan_launcher import Scan, number_label

bohm = {'D_anom': '"Bohm"', 'D_anom_coeff': 4.0, 'Drr_ie_coeff': 1.0}
interchange = {'D_anom': '"Interchange"', 'D_anom_coeff': 100.0, 'D_anom_crit': 0.25, 'D_anom_width': 0.04, 'Drr_ie_coeff': 1.0}

scan = Scan(name='limiter_heat_scan',
            cases={f'{core}_DSOL_{dSol:g}_mainVessel_{number_label(mv)}':
                   {**model, 'D_SOL_const': dSol, 'nH_at_wall': mv, 'D_anom_relax': 0.2, 'D_anom_SOL': 'False'}
                   for mv in (1.75e18, 2e18, 2.5e18) for dSol in (0.0, 0.3, 1.0, 3.0)
                   for core, model in (('bohm_4', bohm), ('interchange_100_crit_0.25', interchange))
                   if not (dSol == 0 and model is interchange)},     # those are in interchange_core_scan
            driver='D_SOL_const', dIePerBin=True, maxParallel=11, runPlots=False)


if __name__ == '__main__':
    scan_launcher.main(scan)
