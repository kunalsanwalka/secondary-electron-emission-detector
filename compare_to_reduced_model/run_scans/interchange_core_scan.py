"""
As interchange_scan, but without interchange transport on the SOL bins (D_anom_SOL = False), the flux tubes outside a0 that end on the
limiter (line-tied, and where the biasing shear flow is): with it, the edge density fell smoothly across a0, against the shoulder of the
Bohm runs and the high outer Thomson points. Also, G is averaged over a 2D Gaussian patch of standard deviation D_anom_width = 0.04 m (~a0/4) in
the midplane cross-section, core and SOL separately (main_fsolve.py, interchange_average_matrix()). In interchange_scan
the local G -> 0 on the axis (kappa ~ r) and the axis had no interchange transport, so the density piled up there.

D_anom = C D_B max(0, G - G_c), G = -d ln p / d ln r, with p = (2/3) W_i + n T_e the total midplane pressure (fast ions
included) and D_B = T_e / (16 e B0) (main_fsolve.py, D_anom = "Interchange"; G_c = D_anom_crit), on the classical D_ie
(Drr_ie_coeff = 1), as the Bohm and gyro-Bohm runs, so the interchange term is the only anomalous transport.
Why G: the flute drive is kappa . grad p; the field-line curvature of this field is bad for 0.3 < z < 0.64 m and good
from there to the throat (net bad along the line), and paraxially kappa is proportional to the flux-surface radius, so
the drive is r |dp/dr| / p up to a constant. Only pressure falling outwards drives. G_c stands for the stabilization
that the model lacks (FLR, end/expander plasma, line tying, sheared rotation). In the reference run G is ~0.1 in the
core and 2-5 beyond r = 0.13 m, because the hot ions make the pressure fall outwards even where the density is hollow.
    C = 1, 3, 10, 30, 100  x  G_c = 0.25, 0.5, 1  x  nH_at_wall = 2.5e18, 3e18 m^-3,  D_anom_width = 0.04 m
    + C = 3, 10, 30, 100  x  G_c = 0.25, 0.5  x  nH_at_wall = 1.5e18, 2e18 m^-3 (EXTRA)
    + C = 10, 30, 100 at G_c = 0.25 and C = 10, 30 at G_c = 0.5, nH_at_wall = 1.75e18 (EXTRA)
Every other setting from impurity_check/reference.

The driver (main_fsolve.py of the scan directory) is interchange_scan/main_fsolve.py plus D_anom_width (the final averaged and
local G saved as the attributes interchange_G_final and interchange_G_local_final) and D_anom_SOL.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from run_scans import scan_launcher
from run_scans.scan_launcher import Scan, number_label

# (C, G_c, nH_at_wall [m^-3])
grid = ([(c, g, mv) for mv in (2.5e18, 3e18) for g in (0.25, 0.5, 1.0) for c in (1.0, 3.0, 10.0, 30.0, 100.0)]
        + [(c, g, mv) for mv in (1.5e18, 2e18) for g in (0.25, 0.5) for c in (3.0, 10.0, 30.0, 100.0)]
        # where the level of the G_c = 0.25 runs crosses 1 at steady state
        + [(c, 0.25, 1.75e18) for c in (10.0, 30.0, 100.0)] + [(c, 0.5, 1.75e18) for c in (10.0, 30.0)])

scan = Scan(name='interchange_core_scan',
            cases={f'interchange_{c:g}_crit_{g:g}_mainVessel_{number_label(mv)}':
                   {'D_anom': '"Interchange"', 'D_anom_coeff': c, 'D_anom_crit': g, 'Drr_ie_coeff': 1.0, 'nH_at_wall': mv,
                    'D_anom_relax': 0.2, 'D_anom_width': 0.04, 'D_anom_SOL': 'False'} for c, g, mv in grid},
            driver='D_anom_SOL', dIePerBin=True, maxParallel=16)


if __name__ == '__main__':
    scan_launcher.main(scan)
