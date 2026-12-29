"""
Interchange-driven anomalous transport against the main vessel neutral density.

D_anom = C D_B max(0, G - G_c), G = -d ln p / d ln r, with p = (2/3) W_i + n T_e the total midplane pressure (fast ions
included) and D_B = T_e / (16 e B0) (main_fsolve.py, D_anom = "Interchange"; G_c = D_anom_crit), on the classical D_ie
(Drr_ie_coeff = 1), as the Bohm and gyro-Bohm runs, so the interchange term is the only anomalous transport.
Why G: the flute drive is kappa . grad p; the field-line curvature of this field is bad for 0.3 < z < 0.64 m and good
from there to the throat (net bad along the line), and paraxially kappa is proportional to the flux-surface radius, so
the drive is r |dp/dr| / p up to a constant. Only pressure falling outwards drives. G_c stands for the stabilization
that the model lacks (FLR, end/expander plasma, line tying, sheared rotation). In the reference run G is ~0.1 in the
core and 2-5 beyond r = 0.13 m, because the hot ions make the pressure fall outwards even where the density is hollow.
    C = 10, 30, 100  x  G_c = 0.25, 0.5, 1  x  nH_at_wall = 2e18, 3e18 m^-3
Every other setting from impurity_check/reference.

The driver (main_fsolve.py of the scan directory) is gyrobohm_scan/main_fsolve.py plus D_anom = "Interchange" (and the final G
saved as the attribute interchange_G_final).
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from run_scans import scan_launcher
from run_scans.scan_launcher import Scan, number_label

scan = Scan(name='interchange_scan',
            cases={f'interchange_{c:g}_crit_{g:g}_mainVessel_{number_label(mv)}':
                   {'D_anom': '"Interchange"', 'D_anom_coeff': c, 'D_anom_crit': g, 'Drr_ie_coeff': 1.0, 'nH_at_wall': mv,
                    'D_anom_relax': 0.2}
                   for mv in (2e18, 3e18) for g in (0.25, 0.5, 1.0) for c in (10.0, 30.0, 100.0)},
            driver='"Interchange"', dIePerBin=True, maxParallel=9)


if __name__ == '__main__':
    scan_launcher.main(scan)
