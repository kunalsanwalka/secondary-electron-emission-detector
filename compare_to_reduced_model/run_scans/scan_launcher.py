"""
Starts a scan of the reduced mirror model (main_fsolve.py): shared by the scripts of this directory, one per scan.

A scan script holds only what is particular to the scan: its cases, {run name: {inputs.py parameter: value}}, and the options of Scan.
For every case, a sub-directory <scan directory>/<run name>/ is made in reduced_mirror_model/<scan>/ with
    inputs.py               that of the template run, with RUN_NAME and the parameters of the case replaced
    main_fsolve.py          the driver: that of the scan directory, or of the template run
    plot_outputs_fsolve.py  copied from the template run
and main_fsolve.py, then plot_outputs_fsolve.py, are run there (logs: run.out, plot.out). Up to maxParallel simulations run at once.
A case that already has its <run name>_fsolve_output.h5 is left alone. The outcome of every case is written to scan_status.txt.

Run a scan script from anywhere, with the simulation environment active:

    conda activate reduced_mirror_model_env
    python run_scans/<scan>.py list                      # print the cases, and which are done; starts nothing
    nohup python run_scans/<scan>.py > scan.out 2>&1 &   # run those that are not done

The library reduced_mirror_transport is imported by every run from the working tree of the ReducedMirrorTransport repository when it
starts: keep the branch that the scan needs (limiter-bias, for those with their own driver) checked out until the scan has finished.
"""

import inspect
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from helpers import paths

# Template of most scans: D_ie multiplier 100, Drr = "None", nH_at_wall = 5e18 m^-3, nH_at_wall_GB = 1e16 m^-3, Z_eff = 1.5 (W)
reference = 'impurity_check/reference'

# Inputs of the drivers that the reference inputs.py does not have: the parameter after whose line each is inserted, and its comment
newInputs = {
    'Drr_ie_coeff_SOL': ('Drr_ie_coeff', 'multiplier of D_ie on the SOL bins (d_SOL > 0); None = Drr_ie_coeff'),
    'Drr_ie_coeff_edge': ('Drr_ie_coeff', 'D_ie multiplier at the limiter radius a0, rising linearly in R from Drr_ie_coeff at '
                                          'Drr_ie_r_rise; also on the SOL bins. None = no profile'),
    'Drr_ie_r_rise': ('Drr_ie_coeff_edge', '[m] midplane radius where the D_ie multiplier starts to rise'),
    'I_BIAS': ('NR_SOL', '[A] net electron current the limiter collects from the SOL flux tubes (> 0: electron collection, '
                         '0: floating)'),
    'D_anom': ('Drr_ie_coeff', 'anomalous radial diffusion added to D_ie: "None", "Bohm", "CritGrad", "GyroBohm" or "Interchange" '
                               '(main_fsolve.py)'),
    'D_anom_coeff': ('D_anom', 'C: D_anom = C T_e/(16 e B0) [x max(0, a0/L_n - D_anom_crit) for CritGrad, x max(0, -dlnp/dlnr - '
                               'D_anom_crit) for Interchange]'),
    'D_anom_crit': ('D_anom_coeff', 'critical a0/L_n of CritGrad, critical -dlnp/dlnr of Interchange'),
    'D_anom_SOL': ('D_anom_coeff', 'False: D_anom = 0 on the SOL bins (outside a0)'),
    'D_SOL_const': ('D_anom_coeff', '[m^2/s] constant D on the SOL bins (with D_anom_SOL = False)'),
    'D_anom_width': ('D_anom_coeff', '[m] width of the 2D Gaussian average of G of Interchange (0 = local)'),
    'D_anom_relax': ('D_anom_coeff', 'relaxation of D_anom towards its value per step (1 = none)'),
}


@dataclass
class Scan:
    """
    name : scan directory in reduced_mirror_model/
    cases : {run name: {parameter: value}}. Numbers are written as floats, strings as they are ('"Bohm"', 'False').
    template : run that the inputs.py comes from, relative to reduced_mirror_model/; or {run name: template}
    driver : name of a parameter that the main_fsolve.py of the scan directory must know, to run with that driver. None runs with the
        main_fsolve.py of the template.
    dIePerBin : the library must take a D_ie multiplier per radial bin (branch limiter-bias)
    maxParallel : simulations running at once (each also starts 2 KN1DC servers x KN1DC_THREADS)
    numbaThreads : numba threads per simulation (unset, numba takes every core of the machine)
    runPlots : run plot_outputs_fsolve.py after each simulation
    """

    name: str
    cases: dict
    template: str | dict = reference
    driver: str | None = None
    dIePerBin: bool = False
    maxParallel: int = 6
    numbaThreads: int = 4
    runPlots: bool = True

    @property
    def directory(self):
        return paths.scan_dir(self.name)

    def template_dir(self, runName):
        return os.path.join(paths.scansDir, self.template if isinstance(self.template, str) else self.template[runName])

    def is_done(self, runName):
        return os.path.isfile(os.path.join(self.directory, runName, runName + '_fsolve_output.h5'))


def number_label(x, digits=6):
    """2e17 -> '2e17', 1.75e18 -> '1.75e18', 50 -> '50': the numbers in the run names."""

    return f'{x:.{digits}g}'.replace('e+', 'e')


def set_parameter(text, name, value):
    """Replace the value in the line `name = ...` of an inputs.py (keeping its comment); insert the line if it is one of newInputs."""

    pattern = re.compile(rf'^({re.escape(name)}\s*=\s*)([^#\n]*?)(\s*#.*)?$', re.MULTILINE)
    text, n = pattern.subn(lambda m: f"{m.group(1)}{value}{m.group(3) or ''}", text)
    if n == 1:
        return text
    if n > 1 or name not in newInputs:
        raise RuntimeError(f"expected one line '{name} = ...' in the template inputs.py, found {n}")

    anchor, comment = newInputs[name]
    m = re.search(rf'^{re.escape(anchor)}\s*=.*$', text, re.MULTILINE)
    if m is None:
        raise RuntimeError(f"no line '{anchor} = ...' to insert {name} after")
    return text[:m.end()] + '\n' + f'{name} = {value}'.ljust(24) + f' # {comment}' + text[m.end():]


def case_inputs(scan, runName):
    """The text of the inputs.py of a case."""

    with open(os.path.join(scan.template_dir(runName), 'inputs.py')) as f:
        text = f.read()
    text = set_parameter(text, 'RUN_NAME', f'"{runName}"')
    for name, value in scan.cases[runName].items():
        text = set_parameter(text, name, value if isinstance(value, str) else repr(float(value)))
    return set_parameter(text, 'plot_snapshots', 'False')     # the plots are made afterwards, logged to plot.out


def setup_case(scan, runName):
    """Make the directory of a case and its files. The outputs of an earlier (failed) run in it are removed."""

    caseDir = os.path.join(scan.directory, runName)
    text = case_inputs(scan, runName)
    os.makedirs(caseDir, exist_ok=True)

    for name in (f'{runName}_fsolve_output.h5', f'{runName}_kn1dc_server.log', f'{runName}_kn1dc_gb_server.log', 'run.out', 'plot.out'):
        path = os.path.join(caseDir, name)
        if os.path.isfile(path):
            os.remove(path)
    for name in ('plots', '__pycache__'):
        shutil.rmtree(os.path.join(caseDir, name), ignore_errors=True)

    with open(os.path.join(caseDir, 'inputs.py'), 'w') as f:
        f.write(text)
    template = scan.template_dir(runName)
    shutil.copy2(os.path.join(scan.directory if scan.driver else template, 'main_fsolve.py'), caseDir)
    shutil.copy2(os.path.join(template, 'plot_outputs_fsolve.py'), caseDir)


def run_case(scan, runName):
    """Run a case that has been set up, then its plots. Returns (run name, status, wall time [s])."""

    caseDir = os.path.join(scan.directory, runName)
    env = {**os.environ, 'NUMBA_NUM_THREADS': str(scan.numbaThreads)}

    def run(log, *command):
        with open(os.path.join(caseDir, log), 'w') as f:
            return subprocess.run([sys.executable, *command], cwd=caseDir, env=env, stdout=f, stderr=subprocess.STDOUT).returncode

    t0 = time.time()
    print(f"[{time.strftime('%H:%M:%S')}] start  {runName}", flush=True)
    code = run('run.out', 'main_fsolve.py')
    if code != 0 or not scan.is_done(runName):
        status = f'FAILED (exit code {code}, see {runName}/run.out)'
    else:
        status = 'ok'
        if scan.runPlots:
            code = run('plot.out', 'plot_outputs_fsolve.py', runName)
            if code != 0:
                status = f'ok, plots FAILED (exit code {code}, see {runName}/plot.out)'
    dt = time.time() - t0
    print(f"[{time.strftime('%H:%M:%S')}] done   {runName}: {status} ({dt / 60:.1f} min)", flush=True)

    return runName, status, dt


def check_driver(scan):
    """Raise if the driver of the scan directory, or the library, is not the one that the scan needs."""

    if scan.driver:
        path = os.path.join(scan.directory, 'main_fsolve.py')
        with open(path) as f:
            if scan.driver not in f.read():
                raise RuntimeError(f"{path} does not know {scan.driver}: it must be this scan's own driver")

    if scan.dIePerBin:
        from reduced_mirror_transport import radial_diffusion
        if 'one value per cell' not in inspect.getsource(radial_diffusion.RadialDiffusion):
            raise RuntimeError('the installed reduced_mirror_transport takes no D_ie multiplier per bin: check out the limiter-bias '
                               'branch of ReducedMirrorTransport')


def list_cases(scan):

    for runName, changes in scan.cases.items():
        print(f"{'done' if scan.is_done(runName) else 'TO RUN':7s} {runName}  <- {os.path.relpath(scan.template_dir(runName), paths.scansDir)}  "
              + ', '.join(f'{name} = {value}' for name, value in changes.items()))
    print(f'{len(scan.cases)} cases in {scan.directory}, {sum(not scan.is_done(runName) for runName in scan.cases)} to run, '
          f'up to {scan.maxParallel} at once')


def main(scan):
    """Run the cases that are not done; with `list` on the command line, only print them."""

    if sys.argv[1:] == ['list']:
        return list_cases(scan)
    if sys.argv[1:]:
        sys.exit(f'usage: {os.path.basename(sys.argv[0])} [list]')

    toRun = [runName for runName in scan.cases if not scan.is_done(runName)]
    results = {runName: ('skipped (output exists)', 0.0) for runName in scan.cases if runName not in toRun}

    print(f'python: {sys.executable}')
    list_cases(scan)
    sys.stdout.flush()
    if not toRun:
        return

    check_driver(scan)
    for runName in toRun:
        setup_case(scan, runName)

    with ThreadPoolExecutor(max_workers=scan.maxParallel) as pool:
        for future in as_completed([pool.submit(run_case, scan, runName) for runName in toRun]):
            runName, *result = future.result()
            results[runName] = result

    width = max(len(runName) for runName in scan.cases)
    summary = '\n'.join(f'{runName:{width}s} {results[runName][0]}  ({results[runName][1] / 60:.1f} min)' for runName in scan.cases)
    with open(os.path.join(scan.directory, 'scan_status.txt'), 'w') as f:
        f.write(summary + '\n')
    print('\nSUMMARY\n' + summary)
