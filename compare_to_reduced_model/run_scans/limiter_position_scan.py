"""
The best runs so far with the limiter at its real position (2026-12-28).

Every earlier scan had Z_lim = 0.67 m (Z_GB = 0.775 m). The tree has the limiter at SHOT_PARAMS:LIMITER_Z = 0.7757 m
(LIMITER_R = 0.0558 m), so here Z_lim = 0.775 m. The model needs the gas box beyond the limiter: Z_GB = 0.80 m,
Z_GB_wid = 0.025 m, as in ReducedMirrorTransport/examples/WHAMR/inputs.py.
    cores      : Bohm C = 4 and interchange C = 100, G_c = 0.25, D_SOL_const = 0, 0.1, 0.3 m^2/s x nH_at_wall = 1.5, 1.75,
                 2e18 m^-3, and D_SOL_const = 1 at 1.75e18
    everywhere : the best run of each explanation with transport on the SOL too (Bohm, critical gradient, edge D_ie,
                 gyro-Bohm), the first three also at a lower neutral density
    control    : Z_lim = 0.67 m with the gas box at 0.80 m, i.e. only the gas box moved

Each case is the inputs.py of an earlier run (its template) with the parameters below replaced, so all else is as before. The driver is
limiter_heat_scan/main_fsolve.py, unchanged.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from run_scans import scan_launcher
from run_scans.scan_launcher import Scan, number_label

position = {'Z_lim': 0.775, 'Z_GB': 0.8}     # [m]

# Core transport models with a constant D on the SOL bins, and the run each inputs.py is made from
heat = 'limiter_heat_scan/'
coreTemplates = {'bohm_4': heat + 'bohm_4_DSOL_0.3_mainVessel_1.75e18',
                 'interchange_100_crit_0.25': heat + 'interchange_100_crit_0.25_DSOL_0.3_mainVessel_1.75e18'}
# Transport models that act on the SOL too: template, nH_at_wall [m^-3]
everywhere = {'bohm_4': ('bohm_mv_scan/bohm_4_mainVessel_2.5e18', (2.5e18, 2e18)),
              'critgrad_30_crit_0.5': ('anomalous_transport_scan/critgrad_30_crit_0.5_mainVessel_3e18', (3e18, 2.5e18)),
              'edge_1000': ('drr_ie_edge_mv_scan/edge_1000_mainVessel_3e18', (3e18, 2.5e18)),
              'gyrobohm_600': ('gyrobohm_scan/gyrobohm_600_mainVessel_2.5e18', (2.5e18,))}

cases, templates = {}, {}


def add(runName, template, changes):
    cases[runName], templates[runName] = changes, template


# The most useful first
for mv, dSolValues in ((1.75e18, (0.0, 0.1, 0.3, 1.0)), (1.5e18, (0.0, 0.1, 0.3)), (2e18, (0.0, 0.1, 0.3))):
    for dSol in dSolValues:
        for core, template in coreTemplates.items():
            add(f'{core}_DSOL_{dSol:g}_mainVessel_{number_label(mv)}', template, {**position, 'D_SOL_const': dSol, 'nH_at_wall': mv})
    if mv == 1.75e18:
        add('control_gasbox_only_' + os.path.basename(coreTemplates['bohm_4']), coreTemplates['bohm_4'], {'Z_lim': 0.67, 'Z_GB': 0.8})
for model, (template, mainVesselDens) in everywhere.items():
    for mv in mainVesselDens:
        add(f'{model}_everywhere_mainVessel_{number_label(mv)}', template, {**position, 'nH_at_wall': mv})

scan = Scan(name='limiter_position_scan', cases=cases, template=templates, driver='D_SOL_const', dIePerBin=True, maxParallel=9,
            runPlots=False)


if __name__ == '__main__':
    scan_launcher.main(scan)
