"""
2D scan of the edge D_ie multiplier Drr_ie_coeff_edge and the main vessel neutral density nH_at_wall.

The D_ie multiplier is Drr_ie_coeff = 100 inside the midplane radius Drr_ie_r_rise = 0.10 m and rises linearly in R
to Drr_ie_coeff_edge at the limiter radius a0; the SOL bins take the edge value (as in drr_ie_profile_scan, where an
edge value >= 1000 removed the hollow edge density peak but left the density ~1.4x too high in shine-through
fraction). nH_at_wall sets the level (coarse_dens_scan: 2e18 m^-3 matched it). Every other setting from
impurity_check/reference (nH_at_wall = 5e18, nH_at_wall_GB = 1e16).
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from run_scans import scan_launcher
from run_scans.scan_launcher import Scan, number_label

edgeValues = [1000, 2000, 5000]          # D_ie multiplier at the limiter radius a0 (and on the SOL bins)
mainVesselDens = [1e18, 2e18, 3e18]      # nH_at_wall [m^-3]

scan = Scan(name='drr_ie_edge_mv_scan',
            cases={f'edge_{edge}_mainVessel_{number_label(mv)}': {'Drr_ie_coeff_edge': edge, 'nH_at_wall': mv, 'Drr_ie_r_rise': 0.10}
                   for edge in edgeValues for mv in mainVesselDens},
            driver='Drr_ie_coeff_edge', dIePerBin=True, maxParallel=9)


if __name__ == '__main__':
    scan_launcher.main(scan)
