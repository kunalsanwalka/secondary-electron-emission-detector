"""
The figure of the simulated midplane density profile (bottom) and the synthetic SEE signal against the measured one, in int n dl (top),
at one simulated time per curve. Shared by the scripts that compare one or several simulations with the SEE array this way:
reduced_model_radial_profiles, parameter_scans, drr_scan, impurity_check.

    figure = DensitySeeFigure(shotnum, detectorsToDrop)
    figure.add_simulation(name, directory, tSim, color='C0', label='...')      # once per curve
    figure.add_measurement(tExp)
    figure.finish()
    figure.density_text(...), figure.time_legend(...), figure.save(saveName)
"""

import matplotlib.pyplot as plt
import numpy as np

from helpers import paths, model_output as mo, plotting     # paths: puts the directories of the next imports on sys.path
import cql3d_vs_data as cvd
from experiment import see_data


class DensitySeeFigure:
    """
    Parameters
    ----------
    shotnum : int
        Shot the measured signal is taken from.
    detectorsToDrop : list of int
        Indices (0-indexed, in detDictList) of the detectors with bad data, which are left out.
        Default is None, which discards see_data.defaultDetectorsToDrop.
    axes : tuple of matplotlib.axes.Axes
        (density axis, SEE axis) to draw into. Default is None, which makes a new figure with figureArgs.
    """

    def __init__(self, shotnum, detectorsToDrop=None, axes=None, **figureArgs):

        self.shotnum = shotnum
        self.detectorsToDrop = see_data.defaultDetectorsToDrop if detectorsToDrop is None else detectorsToDrop
        self.detDictList = see_data.load_experimental_data(shotnum, detectorsToDrop=self.detectorsToDrop)

        # [detector x time], and the impact parameters [m] of the detectors with data, sorted by impact parameter
        self.expTime, expData, expSigma, self.dataPresent = see_data.experimental_arrays(self.detDictList)
        b = np.array([detDict['impact_param_vertical'] for detDict in self.detDictList])[self.dataPresent] / 1e3
        self.order = np.argsort(b)
        self.impactParams, self.expData, self.expSigma = b[self.order], expData[self.order], expSigma[self.order]

        if axes is None:
            self.fig = plt.figure(**(figureArgs or {'figsize': (17, 10), 'layout': 'constrained'}))
            self.axSee = self.fig.add_subplot(2, 1, 1)
            self.axDens = self.fig.add_subplot(2, 1, 2)
        else:
            self.axDens, self.axSee = axes
            self.fig = self.axDens.figure

        self.xLim = 1.1 * np.max(np.abs(self.impactParams))
        self.simTimes = []          # [s] simulated times drawn

    def add_simulation(self, simName, simulation_directory, t, color, label=None, linestyle='solid'):
        """
        Draw a simulation at the timestep closest to t [s]. label is that of the SEE curve; a function is called with the time drawn [s].

        Returns the simulation (mo.load_simulation()).
        """

        sim = mo.load_simulation(simName, simulation_directory)
        k = np.argmin(np.abs(sim['t'] - t))
        if np.abs(sim['t'][k] - t) > 0.1e-3:
            print(f'{mo.scan_name(simulation_directory)}/{simName}: requested simulation time {t*1e3:.2f} ms, using the closest one, '
                  f"{sim['t'][k]*1e3:.2f} ms (the simulation runs to {sim['t'][-1]*1e3:.2f} ms)")

        # The same interpolation as the synthetic diagnostic integrates through
        r = np.linspace(0, 1.05 * sim['a_edge'], 500)
        dens = mo.density_interpolator(sim)(r, np.zeros_like(r))[:, k]

        # [time x detector]
        synthetic, _ = mo.synthetic_see_signal(simName, self.detDictList, simulation_directory=simulation_directory)

        style = {'color': color, 'linestyle': linestyle, 'linewidth': 3}
        self.axDens.plot(r, dens, **style)
        self.axDens.plot(-r, dens, **style)
        self.axSee.plot(self.impactParams, synthetic[k, self.dataPresent][self.order],
                        label=label(sim['t'][k]) if callable(label) else label, **style)

        self.xLim = max(self.xLim, 1.1 * sim['a_edge'])
        self.simTimes.append(sim['t'][k])

        return sim

    def add_measurement(self, t):
        """Draw the measured signal at the time closest to t [s], with 1 sigma (thick) and 3 sigma (thin) error bars."""

        k = np.argmin(np.abs(self.expTime - t))
        plotting.plot_measured_points(self.axSee, self.impactParams, self.expData[:, k], self.expSigma[:, k], 3 * self.expSigma[:, k],
                                      label=f'SEE Array {self.expTime[k]*1e3:.2f}ms')

    def finish(self):
        """Axis labels and limits, the same x axis in both panels, and the shot number."""

        self.axDens.set_ylabel(r'n$_i$ [m$^{-3}$]')
        self.axDens.set_ylim(0, None)
        self.axDens.set_xlim(-self.xLim, self.xLim)
        self.axDens.set_xlabel('Radius [m]')

        self.axSee.set_ylabel(r'$\int n_i \cdot dl$ [m$^{-2}$]')
        self.axSee.set_ylim(0, None)
        self.axSee.set_xticks([])
        self.axSee.set_xlim(-self.xLim, self.xLim)
        self.axSee.set_title(f'Shot #{self.shotnum}', loc='right')

    def density_text(self, mainVesselDens, gasBoxDens, extra='', **textArgs):
        """Write the neutral densities at the walls [m^-3] in the density panel, followed by extra."""

        self.axDens.text(0.98, 0.05,
                         f'Gas Box '+r'$n_n$'+f': {cvd.density_label(gasBoxDens)}\n'
                         f'Main Vessel '+r'$n_n$'+f': {cvd.density_label(mainVesselDens)}' + extra,
                         transform=self.axDens.transAxes, ha='right', va='bottom',
                         bbox=dict(boxstyle='round', facecolor='white', alpha=0.8), **textArgs)

    def time_legend(self, titleExtra='', **legendArgs):
        """Legend of the SEE panel, titled with the simulated time (the range, if the closest timesteps differ)."""

        tMin, tMax = f'{min(self.simTimes)*1e3:.2f}', f'{max(self.simTimes)*1e3:.2f}'
        title = f'Simulation {tMin}ms' if tMin == tMax else f'Simulation {tMin}-{tMax}ms'
        self.axSee.legend(title=title + titleExtra, fontsize='small', title_fontsize='small', **legendArgs)

    def save(self, stem, timeToPlotSim, timeToPlotExp):
        """Save as f'{shotnum}_{stem}_radial_and_synthetic_sim{t_sim}ms_exp{t_exp}ms{drop_suffix(detectorsToDrop)}.png'."""

        plotting.save_figure(self.fig, f'{self.shotnum}_{stem}_radial_and_synthetic_sim{timeToPlotSim*1e3:.2f}ms'
                                       f'_exp{timeToPlotExp*1e3:.2f}ms{cvd.drop_suffix(self.detectorsToDrop)}.png', dpi=600)
