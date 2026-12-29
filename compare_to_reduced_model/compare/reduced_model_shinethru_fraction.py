"""
This script compares the NBI shine-through fraction measured by the SEE detectors with the fraction predicted
from the profiles of a reduced mirror model simulation.

The other comparison scripts work in line-integrated density: the measured shine-through fraction is turned into
int n dl with a lookup table, and compared with int n dl of the simulation. That table assumes one stopping cross
section for every chord. Here the comparison is made on the shine-through fraction itself, and the simulation's
fraction is calculated from its own profiles, so the stopping can depend on where the chord goes.

The forward model is in helpers/shinethru_model.py (atomic data and energy components: helpers/beam_stopping.py), the measured fraction
and its corrections in experiment/see_data.py.
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from helpers import paths, beam_stopping as bs, model_output as mo, plotting, shinethru_model as stm
import cql3d_vs_data as cvd
from experiment import see_data


def plot_shinethru_fraction(simulationName, shotnum, timeToPlotSim, timeToPlotExp, simulation_directory=None,
                            cases=None, detectorsToDrop=None, refShotnum=None, subtractOffset=True,
                            subtractBackground=True, backgroundDetectors='in_vessel', showUncorrected=True,
                            measuredData=None, seeYield=bs.defaultSeeYield, showPlot=True, saveplot=False):
    """
    Plot the measured and predicted shine-through fraction of each SEE detector, and the simulated radial profiles
    of the density, electron temperature and Z_eff they come from.

    Parameters
    ----------
    simulationName : str
        Name of the simulation.
    shotnum : int
        Shot number.
    timeToPlotSim : float
        Simulation time. [s]
    timeToPlotExp : float
        Experimental time. [s]
    simulation_directory : str
        Scan directory the simulation is in. Default is None, which is model_output.simulationScanDir.
    cases : list of dict
        Predictions to compare. Each dict has
            'label'          : legend label.
            'stopping'       : 'plasma', 'analytic' or 'table' (see attenuation_coefficient()).
            'zeff'           : Z_eff, see zeff_function().
            'beamComponents' : follow the full, 1/2 and 1/3 energy components (True, the default) or the full energy
                               alone (False). Always False for stopping='table', as in the lookup table.
        Default is None, which is default_cases().
    detectorsToDrop : list of int
        Indices of the detectors with bad data. Default is None, which is see_data.defaultDetectorsToDrop.
    refShotnum : int
        Reference shot. Default is None, which uses the one stored in MDSplus.
    subtractOffset, subtractBackground, backgroundDetectors :
        Corrections to the measured signals, see load_measured_fraction(). Default is both corrections, with the
        background removed from the in-vessel detectors.
    showUncorrected : bool
        Also plot the measured fraction without the corrections (as experimental_data.py calculates it), in grey.
        Default is True.
    measuredData : dict
        Measured fraction to compare with, from measured_at_time() or average_measured_at_time(). Default is None,
        which calculates it for shotnum (and then shotnum, refShotnum and the corrections are used; otherwise they are
        ignored).
    seeYield : str
        SEE yield per atom for the weights of the energy components, see beam_component_weights(). Default is
        defaultSeeYield ('molybdenum').
    showPlot : bool
        Show the plot. Default is True.
    saveplot : bool
        Save the plot in paths.plotDir as
        <shotnum>_<scan>_<simulationName>_shinethru_fraction_sim<t>ms_exp<t>ms<drop suffix>.png
        Default is False.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    results : dict
        'impactParams' [m], 'measured', 'measuredSigma', 'measuredUncorrected', 'backgroundRatio' (background / signal
        at tExp, offset removed; 0 where no background was removed), 'predicted' (one array per case, same order as
        cases),
        'lineDensity' [m^-2], 'beamVoltage' [V], 'componentEnergies' [eV], 'componentWeights', 'seeYield',
        'tSim' [s], 'tExp' [s], 'cases'.
        The detectors are those with data, sorted by impact parameter.
    """

    if detectorsToDrop is None:
        detectorsToDrop = see_data.defaultDetectorsToDrop

    #### Experiment

    if measuredData is None:
        measuredData = see_data.measured_at_time(shotnum, timeToPlotExp, detectorsToDrop=detectorsToDrop, refShotnum=refShotnum,
                                        subtractOffset=subtractOffset, subtractBackground=subtractBackground,
                                        backgroundDetectors=backgroundDetectors)

    md = measuredData
    impactParams = md['impactParams']
    measured = md['measured']
    measuredUncorrected = md['measuredUncorrected']
    backgroundRatio = md['backgroundRatio']
    tExp = md['tExp']
    beamVoltage = md['beamVoltage']
    corrected = md['corrected']

    beamMass = bs.beamMasses.get(md['gasType'], 1.0)
    gasType = md['gasType'] if md['gasType'] in bs.lookupTableFiles else 'Hydrogen'
    tableCrossSection = bs.lookup_table_cross_section(beamVoltage, gasType)
    components = bs.beam_component_weights(beamVoltage, gasType, seeYield=seeYield)

    if beamVoltage < see_data.minBeamVoltage:
        print(f'Warning: the beam voltage at {tExp*1e3:.2f} ms is {beamVoltage/1e3:.1f} kV, so there is no beam')

    #### Simulation

    sim = stm.load_plasma_profiles(simulationName, simulation_directory)
    simIdx = np.argmin(np.abs(sim['t'] - timeToPlotSim))
    tSim = sim['t'][simIdx]

    if np.abs(tSim - timeToPlotSim) > 0.1e-3:
        print(f'Requested simulation time {timeToPlotSim*1e3:.2f} ms, using the closest one, {tSim*1e3:.2f} ms')

    if cases is None:
        cases = stm.default_cases(sim)

    # Line-of-sight geometry of the measured detectors (the same in every shot)
    geometry = mo.load_detector_dictionary()
    detWithData = [geometry[i] for i in md['detectors']]

    predicted = []
    lineDensity = None
    for case in cases:
        stopping = case.get('stopping', 'plasma')
        useComponents = case.get('beamComponents', True) and stopping != 'table'
        frac, lineDensity = stm.predicted_fraction(sim, simIdx, detWithData, beamVoltage, beamMass,
                                               zeff=case.get('zeff'), stopping=stopping,
                                               tableCrossSection=tableCrossSection,
                                               components=components if useComponents else None)
        predicted.append(frac)


    #### Midplane profiles of each case

    radialGrid = np.linspace(0, 1.05 * sim['a_edge'], 400)
    neMid = mo.density_interpolator(sim)(radialGrid, np.zeros_like(radialGrid))[:, simIdx]
    TeMid = np.interp(radialGrid, sim['R'], sim['Te'][simIdx])

    profiles = []
    for case in cases:
        zeffMid = stm.zeff_function(case.get('zeff'), sim, simIdx)(radialGrid)
        if case.get('stopping', 'plasma') == 'table':
            zeffMid = np.ones_like(radialGrid)
        comp = bs.carbon_composition(neMid, TeMid, zeffMid)
        profiles.append(comp)

        # Where the requested Z_eff cannot be reached with coronal carbon
        short = (neMid > 0) & (comp['zeff'] < 0.99 * zeffMid)
        if np.any(short):
            print(f"{case['label']}: Z_eff is capped below the requested value for "
                  f"{radialGrid[short].min():.3f} < R < {radialGrid[short].max():.3f} m (carbon too weakly ionized)")

    showZeff = any(np.any(np.abs(comp['zeff'][neMid > 0] - 1) > 1e-6) for comp in profiles)

    #### Plot

    fig, axs = plt.subplots(2, 2, figsize=(22, 14), tight_layout=True)
    axFrac, axTe = axs[0]
    axDens, axZeff = axs[1]

    xLim = 1.1 * max(np.max(np.abs(impactParams)), sim['a_edge'])

    if corrected and showUncorrected:
        axFrac.plot(impactParams, measuredUncorrected, color='grey', linewidth=2, linestyle='dotted', marker='o',
                    ms=10, markerfacecolor='none', label='SEE Array, uncorrected')

    # Measured, with the thick and thin error bars of measuredData (1 and 3 sigma for one shot)
    plotting.plot_measured_fraction(axFrac, md)

    for i, case in enumerate(cases):
        axFrac.plot(impactParams, predicted[i], color=f'C{i}', linewidth=3, marker='s', ms=8, label=case['label'])

    axFrac.set_ylabel('Shine-thru fraction')
    axFrac.set_ylim(0, 1.05)
    axFrac.set_xlim(-xLim, xLim)
    axFrac.set_xticks([])
    axFrac.set_title(f"{md['title']}, {md['gasType']} beam {beamVoltage/1e3:.1f}kV", loc='right')
    axFrac.legend(loc='upper center', fontsize=12)

    # Density, both sides of the axis to line up with the impact parameters
    axDens.plot(radialGrid, neMid, color='k', linewidth=3, label=r'n$_e$ (simulation)')
    axDens.plot(-radialGrid, neMid, color='k', linewidth=3)
    for i, (case, comp) in enumerate(zip(cases, profiles)):
        if np.any(comp['nC'] > 0):
            axDens.plot(radialGrid, comp['nD'], color=f'C{i}', linewidth=3, linestyle='dashed',
                        label=r'n$_D$, ' + case['label'])
            axDens.plot(-radialGrid, comp['nD'], color=f'C{i}', linewidth=3, linestyle='dashed')

    axDens.set_ylabel(r'Density [m$^{-3}$]')
    axDens.set_xlabel('Radius / impact parameter [m]')
    axDens.set_xlim(-xLim, xLim)
    axDens.set_ylim(0, None)
    axDens.set_title(f'{simulationName}, {tSim*1e3:.2f}ms', loc='right')

    # Limiter flux surface at the midplane
    for ax in (axFrac, axDens):
        plotting.plot_limiter_radius(ax, sim['a0'], linewidth=2)
    axDens.plot([], [], color='grey', linestyle='dashed', linewidth=2, label=f"Limiter surface, $a_0$ = {sim['a0']:.3f}m")
    axDens.legend(loc='upper left', fontsize=14)

    # Electron temperature
    inPlasma = neMid > 0
    axTe.plot(radialGrid[inPlasma], TeMid[inPlasma], color='k', linewidth=3)
    axTe.axvline(sim['a0'], color='grey', linestyle='dashed', linewidth=2)
    axTe.set_ylabel(r'T$_e$ [eV]')
    axTe.set_xlim(0, 1.05 * sim['a_edge'])
    axTe.set_ylim(0, None)
    axTe.set_xticks([])

    # Z_eff, and the mean charge of the coronal carbon
    if showZeff:
        for i, (case, comp) in enumerate(zip(cases, profiles)):
            # The lookup table has no Z_eff
            if case.get('stopping', 'plasma') == 'table':
                continue
            axZeff.plot(radialGrid[inPlasma], comp['zeff'][inPlasma], color=f'C{i}', linewidth=3, label=case['label'])
        axZeff.plot(radialGrid[inPlasma], profiles[0]['meanZ'][inPlasma], color='grey', linewidth=3, linestyle='dotted',
                    label=r'Mean charge of coronal C, $\langle Z \rangle$')
        axZeff.axvline(sim['a0'], color='grey', linestyle='dashed', linewidth=2)
        axZeff.set_ylabel(r'Z$_{eff}$, $\langle Z \rangle$')
        axZeff.set_xlabel('Midplane radius [m]')
        axZeff.set_xlim(0, 1.05 * sim['a_edge'])
        axZeff.set_ylim(0, None)
        axZeff.legend(loc='lower left', fontsize=14)
    else:
        axZeff.set_visible(False)
        axTe.set_xticks(axZeff.get_xticks())
        axTe.set_xlabel('Midplane radius [m]')

    results = {'impactParams': impactParams, 'measured': measured, 'measuredSigma': md['sigmaThick'],
               'measuredSigmaThin': md['sigmaThin'], 'detectors': md['detectors'],
               'measuredUncorrected': measuredUncorrected, 'backgroundRatio': backgroundRatio,
               'predicted': predicted, 'lineDensity': lineDensity, 'beamVoltage': beamVoltage,
               'componentEnergies': components[0], 'componentWeights': components[1], 'seeYield': seeYield,
               'tableCrossSection': tableCrossSection, 'tSim': tSim, 'tExp': tExp, 'cases': cases}

    print_comparison(results)

    if saveplot:
        saveName = (f"{md['saveStem']}_{mo.scan_name(simulation_directory)}_{simulationName}_shinethru_fraction"
                    f'_sim{tSim*1e3:.2f}ms_exp{tExp*1e3:.2f}ms{cvd.drop_suffix(detectorsToDrop)}.png')
        plotting.save_figure(fig, saveName, dpi=300)

    if showPlot:
        plt.show()

    return fig, results


def print_comparison(results):
    """
    Print the measured and predicted shine-through fraction of each detector.
    """

    print(f"\nBeam {results['beamVoltage']/1e3:.2f}kV, lookup table sigma = {results['tableCrossSection']:.3e} m^2")
    print(f"Energy components (SEE yield ~ {results['seeYield']}): "
          + ', '.join(f'{E/1e3:.2f}keV w={w:.3f}' for E, w in zip(results['componentEnergies'],
                                                                   results['componentWeights'])))
    header = (f"{'b [m]':>8} {'uncorr.':>8} {'B/S':>6} {'measured':>13} "
              + ' '.join(f'{"case " + str(i):>8}' for i in range(len(results['cases']))))
    print(header)
    for j in range(len(results['impactParams'])):
        row = (f"{results['impactParams'][j]:8.3f} {results['measuredUncorrected'][j]:8.3f} "
               f"{results['backgroundRatio'][j]:6.3f} {results['measured'][j]:6.3f}+-{results['measuredSigma'][j]:5.3f} ")
        row += ' '.join(f'{frac[j]:8.3f}' for frac in results['predicted'])
        print(row)
    for i, case in enumerate(results['cases']):
        print(f"case {i}: {case['label']}")


if __name__ == "__main__":

    plt.rcParams.update({'font.size': 20})

    shotnum = 260709060
    detectorsToDrop = [9, 13, 15]

    # The simulation compared against throughout (= impurity_check/reference; base of drr_ie_profile_scan). The best
    # match of coarse_dens_scan in shine-through fraction (reduced_model_vs_data.py, step 4) is
    # coarse_dens_scan/mainVessel_2e18_gasBox_1e15 at 0.8 ms
    simulation_directory = paths.scan_dir('radial_transport_scan_drr_none')
    simName = 'Drr_ie_coeff_100'

    timeToPlotSim = 0.6e-3
    timeToPlotExp = 6.45e-3

    # The default cases (lookup table; ADAS with Z_eff = 1, full energy alone and all three energy components; ADAS
    # with the simulation's Z_eff), plus carbon concentrated at the edge: Z_eff rising from 1.5 at r = 0.10 m to 3.9
    # at the limiter surface, close to the most coronal C4+ can give (Z_eff = 4)
    sim = stm.load_plasma_profiles(simName, simulation_directory)
    cases = stm.default_cases(sim) + [{'label': r'ADAS, Z$_{eff}$ 1.5 $\rightarrow$ 3.9 at the edge (C), E, E/2, E/3',
                                   'stopping': 'plasma',
                                   'zeff': stm.edge_zeff_profile(1.5, 3.9, 0.10, sim['a0'])}]

    plot_shinethru_fraction(simName, shotnum, timeToPlotSim, timeToPlotExp,
                            simulation_directory=simulation_directory, cases=cases,
                            detectorsToDrop=detectorsToDrop, saveplot=True)

    measuredMean = see_data.mean_27_shots()
    see_data.print_average(measuredMean)

    plot_shinethru_fraction(simName, None, timeToPlotSim, timeToPlotExp,
                            simulation_directory=simulation_directory, cases=cases,
                            detectorsToDrop=detectorsToDrop, measuredData=measuredMean, saveplot=True)
