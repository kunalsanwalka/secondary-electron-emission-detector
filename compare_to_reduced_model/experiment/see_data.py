"""
The SEE array: the measured shine-through fraction of the beam (one shot, or the mean of several), and the line-integrated density made
from it by compare_to_simulation/experimental_data.py.

Measured shine-through fraction
-------------------------------
The fraction is calculated as in compare_to_simulation/experimental_data.py, from the raw SEE signals saved in
/home/sanwalka/shinethru/data/<shotnum>.pkl: the reference shot signal is scaled by the ratio of the NBI currents,
f = signal / scaled reference, clipped to 1, and set to 1 when the beam voltage is below 5 kV. The beam voltage and
currents are read from MDSplus.

Two corrections are made to the signals by default (load_measured_fraction()):
    - Offset: the pre-shot offset of each shot's signal is removed. experimental_data.py does not do this; on the
      in-vessel detectors the offset is ~5% of the flat-top signal.
    - Background: a signal that is not the transmitted beam (e.g. charge-exchange neutrals from the fast ions) is
      estimated from what is left in the plasma shot right after the beam turns off, beyond the current-scaled
      reference (estimate_background()), and removed from the plasma shot's signal during the whole beam. By
      default only on the in-vessel detectors (on the beam dump it is <1%). It is a lower bound, since the
      background has started to decay when it is measured.

The data is made up-down symmetric with the same function as the line-integrated density
(cql3d_vs_data.symmetrize_experimental_data()). It is the attenuation A = -ln f that is symmetrized, since that is
the quantity that is linear in the density. Its uncertainty is the ECH-only light term of experimental_data.py:
9% of A on the in-vessel detectors and 0.1% on the beam dump detectors, plus the uncertainty of the background where
it is removed. The cross section uncertainty (5%) is a property of the prediction, not the measurement, so it is not
included.
"""

import hashlib
import inspect
import json
import os
import pickle
import subprocess
import sys

import MDSplus as mds
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from helpers import paths, model_output as mo
import cql3d_vs_data as cvd

# The 27 plasma shots of 2026-07-09 (references 059, 069, 079), the time they are compared at [s], and the detectors with bad data
shotList27 = (list(range(260709060, 260709069)) + list(range(260709070, 260709079))
              + list(range(260709080, 260709089)))
expTime27 = 6.45e-3
detectorsToDrop27 = [9, 13, 15]

# multi-shot means of the measured fraction, see average_measured_at_time()
measuredMeanDir = paths.dataDir + 'see_mean'

# Below this beam voltage there is no beam, and the shine-through fraction is set to 1 [V]
minBeamVoltage = 5e3

# Detectors with |impact parameter| above this are in the vessel, the others are on the beam dump [mm]
inVesselImpactParam = 110

# Uncertainty on the attenuation from ECH-only light, as a fraction of it (experimental_data.py)
echErrorInVessel = 0.09
echErrorBeamDump = 0.001

# Pre-shot window for the signal offsets [s]
offsetWindow = (-4e-3, -0.5e-3)

# Window after the beam turns off over which the background is averaged, from the turn-off, and its bin width [s]
backgroundWindow = (0.0, 0.15e-3)
backgroundBinWidth = 25e-6

# Detectors discarded from the analysis when no others are specified, as their index in detDictList
defaultDetectorsToDrop = cvd.defaultDetectorsToDrop


def load_experimental_data(shotnum, detectorsToDrop=None, makeplot=False):
    """
    Load the experimental data for a given shot, with the bad detectors discarded and the data made up-down
    symmetric (see load_experimental_data() in cql3d_vs_data.py).

    If the data has not been calculated yet, experimental_data.py is run from compare_to_simulation/ to
    calculate it.

    Parameters
    ----------
    shotnum : int
        Shot number.
    detectorsToDrop : list of int
        Indices (in detDictList) of the detectors with bad data, which are discarded from the analysis.
        These are 0-indexed, i.e. detector 6 (no signal) is index 5.
        Default is None, which discards defaultDetectorsToDrop (the railed detector, index 15).
    makeplot : bool
        Plot the experimental data.
        Default is False.

    Returns
    -------
    detDictList : list
        List of dictionaries with the detector information and the line-integrated density. [m^-2]
    """

    if detectorsToDrop is None:
        detectorsToDrop = defaultDetectorsToDrop

    # cql3d_vs_data runs experimental_data.py relative to the working directory, so it is run from its own
    # directory here instead
    if not os.path.isfile(f'{paths.dataDir}{shotnum}.pkl'):

        print(f'Experimental data for shot {shotnum} was not calculated. Computing now.')

        subprocess.run([sys.executable, 'experimental_data.py', '-s', f'{shotnum}'],
                       cwd=paths.compareToSimulationDir, check=True)

    return cvd.load_experimental_data(shotnum, makeplot=makeplot, detectorsToDrop=detectorsToDrop)


def experimental_arrays(detDictList, expTMin=None, expTMax=None):
    """
    Put the experimental data on a common timebase.

    The timebase is that of the detector whose data ends first, so that no detector is extrapolated past the
    end of its data.

    Parameters
    ----------
    detDictList : list
        List of detector dictionaries from load_experimental_data().
    expTMin : float
        Start of the experimental time window. [s]
        Default is None, which keeps the data from the start of the shot.
    expTMax : float
        End of the experimental time window. [s]
        Default is None, which keeps the data to the end of the shot.

    Returns
    -------
    expTimeArr : np.array
        1D array of the experimental times. [s]
    expDataArr : np.array
        2D array of the line-integrated density of the detectors with data [detector x time]. [m^-2]
        The detectors are in the same order as detDictList.
    expDataSigmaArr : np.array
        2D array of the uncertainty on expDataArr. [m^-2]
    dataPresent : np.array
        1D boolean array over detDictList of the detectors that have data.
    """

    dataPresent = np.array([detDict['line_integrated_density'] is not None for detDict in detDictList])

    timeList = [detDictList[i]['time_arr_slow'] for i in np.nonzero(dataPresent)[0]]
    dataList = [detDictList[i]['line_integrated_density'] for i in np.nonzero(dataPresent)[0]]
    sigmaList = [detDictList[i]['line_integrated_density_sigma'] for i in np.nonzero(dataPresent)[0]]

    # Timebase of the detector whose data ends first
    expTimeArr = np.asarray(timeList[int(np.argmin([timeArr[-1] for timeArr in timeList]))])

    # Only keep the requested window
    inWindow = np.ones(len(expTimeArr), dtype=bool)
    if expTMin is not None:
        inWindow &= expTimeArr >= expTMin
    if expTMax is not None:
        inWindow &= expTimeArr <= expTMax
    expTimeArr = expTimeArr[inWindow]

    expDataArr = np.array([np.interp(expTimeArr, t, d) for t, d in zip(timeList, dataList)])
    expDataSigmaArr = np.array([np.interp(expTimeArr, t, s) for t, s in zip(timeList, sigmaList)])

    return expTimeArr, expDataArr, expDataSigmaArr, dataPresent


def load_nbi_data(shotnum, refShotnum=None):
    """
    NBI voltage and currents of the plasma and reference shots from MDSplus.

    Parameters
    ----------
    shotnum : int
        Plasma shot.
    refShotnum : int
        Reference (no plasma) shot.
        Default is None, which uses diag.shinethru.ref_shotnum of the plasma shot.

    Returns
    -------
    nbi : dict
        'refShotnum', 'gasType', 'time' [s], 'voltage' [V], 'current' [A], 'refTime' [s], 'refCurrent' [A]
    """

    tree = mds.Tree('wham', shotnum)

    if refShotnum is None:
        refShotnum = int(tree.getNode('diag.shinethru.ref_shotnum').data())

    try:
        gasType = str(tree.getNode('nbi.gas_type').data())
    except Exception:
        print('Could not read nbi.gas_type, assuming Hydrogen (as experimental_data.py does)')
        gasType = 'Hydrogen'

    voltageNode = tree.getNode('nbi.v_beam')
    currentNode = tree.getNode('nbi.i_beam')

    nbi = {'refShotnum': refShotnum,
           'gasType': gasType,
           'time': voltageNode.dim_of().data(),
           'voltage': voltageNode.getData().data(),
           'currentTime': currentNode.dim_of().data(),
           'current': currentNode.getData().data()}
    tree.close()

    refTree = mds.Tree('wham', refShotnum)
    refCurrentNode = refTree.getNode('nbi.i_beam')
    nbi['refTime'] = refCurrentNode.dim_of().data()
    nbi['refCurrent'] = refCurrentNode.getData().data()
    refTree.close()

    return nbi


def signal_offset(detDict, key='raw_signal', window=offsetWindow):
    """
    Pre-shot offset of a detector signal: the mean of the full-rate signal over window, before the beam. [A]

    The 10 kHz signals of experimental_data.py are not corrected for it (their pre-shot values are clipped at 1e-6),
    so it is taken from the full-rate signal.

    Parameters
    ----------
    detDict : dict
        Detector dictionary from the shot's pickle.
    key : str
        'raw_signal' (plasma shot) or 'ref_raw_signal' (reference shot).
    window : tuple of float
        Pre-shot window. [s]
    """

    timeArr = detDict['time_arr']
    inWindow = (timeArr >= window[0]) & (timeArr < window[1])

    return float(np.mean(detDict[key][inWindow]))


def bin_average(timeArr, signal, edges):
    """
    Average of signal in each bin between edges.
    """

    idx = np.digitize(timeArr, edges) - 1
    good = (idx >= 0) & (idx < len(edges) - 1)
    total = np.bincount(idx[good], weights=signal[good], minlength=len(edges) - 1)
    count = np.bincount(idx[good], minlength=len(edges) - 1)

    with np.errstate(invalid='ignore'):
        return total / count


def beam_turn_off_time(nbi):
    """
    End of the beam: the last time the beam voltage of the plasma shot is above minBeamVoltage. [s]
    """

    return float(nbi['time'][nbi['voltage'] > minBeamVoltage][-1])


def estimate_background(detDict, nbi, window=backgroundWindow, binWidth=backgroundBinWidth):
    """
    Estimate the part of a detector's plasma-shot signal that is not the transmitted beam (e.g. charge-exchange
    neutrals from the fast ions), from the signal left right after the beam turns off.

    After turn-off the beam's own tail is removed with the reference shot scaled by the ratio of the beam currents,
    and what is left is the background:

        B = < (S_plasma - offset) - (S_ref - offset_ref) I_plasma / I_ref >,  averaged over window after turn-off.

    B is taken to be the background during the beam as well. The background decays once the beam is off (~0.4 ms
    for 260709060), so this is a lower bound on it. The plasma attenuates the low-energy beam tail more than the
    flat-top beam, so the reference over-subtracts the tail, which also makes it a lower bound.

    Parameters
    ----------
    detDict : dict
        Detector dictionary from the shot's pickle (needs the full-rate 'raw_signal' and 'ref_raw_signal').
    nbi : dict
        NBI data from load_nbi_data().
    window : tuple of float
        Averaging window, from the beam turn-off. [s]
    binWidth : float
        Bin width of the averaging; the uncertainty is the standard error of the bins. [s]

    Returns
    -------
    background : float
        Background signal. [A]
    backgroundSigma : float
        Its uncertainty (standard error over the bins). [A]
    """

    tOff = beam_turn_off_time(nbi)
    edges = np.arange(tOff + window[0], tOff + window[1] + binWidth / 2, binWidth)

    timeArr = detDict['time_arr']
    plasmaSignal = detDict['raw_signal'] - signal_offset(detDict, 'raw_signal')
    refSignal = detDict['ref_raw_signal'] - signal_offset(detDict, 'ref_raw_signal')

    current = bin_average(nbi['currentTime'], nbi['current'], edges)
    refCurrent = bin_average(nbi['refTime'], nbi['refCurrent'], edges)

    excess = bin_average(timeArr, plasmaSignal, edges) - bin_average(timeArr, refSignal, edges) * current / refCurrent
    excess = excess[np.isfinite(excess)]

    return float(np.mean(excess)), float(np.std(excess, ddof=1) / np.sqrt(len(excess)))


def shinethru_fraction(detDict, nbi, subtractOffset=True, background=0.0):
    """
    Measured shine-through fraction of one detector.

    It is calculated as in compute_single_detector_see_density() of experimental_data.py (reference scaled by the
    ratio of the beam currents, clipped to 1, set to 1 without beam), with two optional corrections to the signals:
    the pre-shot offsets of both shots are removed, and a background is removed from the plasma shot's signal.

    Parameters
    ----------
    detDict : dict
        Detector dictionary from the shot's pickle.
    nbi : dict
        NBI data from load_nbi_data().
    subtractOffset : bool
        Remove the pre-shot offsets (signal_offset()) of both shots. Default is True.
        False reproduces experimental_data.py.
    background : float
        Background removed from the plasma shot's signal, see estimate_background(). [A] Default is 0.

    Returns
    -------
    fraction : np.array
        Shine-through fraction on the detector's slow timebase (time_arr_slow). None if it has no signal.
    signal : np.array
        The corrected plasma-shot signal it is calculated from. [A]
    """

    if detDict['raw_node'] == 'nc':
        return None, None

    signal = np.array(detDict['raw_signal_slow'], dtype=float)
    refSignal = np.array(detDict['ref_raw_signal_slow'], dtype=float)
    timeArr = detDict['time_arr_slow']

    if subtractOffset:
        signal -= signal_offset(detDict, 'raw_signal')
        refSignal -= signal_offset(detDict, 'ref_raw_signal')

    signal -= background

    voltage = np.interp(timeArr, nbi['time'], nbi['voltage'])
    current = np.interp(timeArr, nbi['currentTime'], nbi['current'])
    refCurrent = np.interp(timeArr, nbi['refTime'], nbi['refCurrent'])

    # Scale the reference signal by the ratio of the NBI currents
    with np.errstate(divide='ignore', invalid='ignore'):
        refSignal *= current / refCurrent

    signal[signal <= 0] = 1e-6
    refSignal[~(refSignal > 0)] = 1e-6

    fraction = np.abs(signal / refSignal)
    fraction[fraction >= 1] = 1
    fraction[voltage < minBeamVoltage] = 1

    return fraction, signal


def load_measured_fraction(shotnum, detectorsToDrop=None, refShotnum=None, symmetrize=True, subtractOffset=True,
                           subtractBackground=True, backgroundDetectors='in_vessel', backgroundWindow=backgroundWindow,
                           nbi=None):
    """
    Measured shine-through fraction of every detector, with the bad detectors discarded and the data made up-down
    symmetric.

    The returned detector dictionaries hold the attenuation A = -ln f under 'line_integrated_density' (and its
    uncertainty under 'line_integrated_density_sigma'), so that the functions written for the line-integrated
    density (cvd.symmetrize_experimental_data(), experimental_arrays()) work on it unchanged. The unsymmetrized
    fraction is kept under 'shinethru_fraction', and the background under 'background' and 'background_sigma' [A]
    (with 'background_subtracted' saying whether it was removed).

    The uncertainty on A is the ECH-only light term of experimental_data.py (9% of A in the vessel, 0.1% on the
    beam dump) and, where a background is removed, its uncertainty, in quadrature.

    Parameters
    ----------
    shotnum : int
        Shot number.
    detectorsToDrop : list of int
        Indices (in detDictList) of the detectors with bad data.
        Default is None, which discards defaultDetectorsToDrop.
    refShotnum : int
        Reference shot. Default is None, which uses the one stored in MDSplus for this shot.
    symmetrize : bool
        Make the attenuation up-down symmetric. Default is True.
    subtractOffset : bool
        Remove the pre-shot signal offsets. Default is True.
    subtractBackground : bool
        Remove the background estimated after the beam turns off (estimate_background()). Default is True.
    backgroundDetectors : str
        Which detectors the background is removed from: 'in_vessel' or 'all'. Default is 'in_vessel'.
        It is estimated (and stored) for every detector either way.
    backgroundWindow : tuple of float
        Averaging window of the background, from the beam turn-off. [s]
    nbi : dict
        NBI data from load_nbi_data(), so it is not read again. Default is None, which reads it.

    Returns
    -------
    detDictList : list
        Detector dictionaries (copies of the ones in the pickle).
    nbi : dict
        NBI data from load_nbi_data(), with the beam turn-off time under 'tOff'. [s]
    """

    if detectorsToDrop is None:
        detectorsToDrop = defaultDetectorsToDrop

    if backgroundDetectors not in ('in_vessel', 'all'):
        raise ValueError(f"backgroundDetectors must be 'in_vessel' or 'all', not {backgroundDetectors}")

    pickleFile = f'{paths.dataDir}{shotnum}.pkl'
    if not os.path.isfile(pickleFile):
        # Runs experimental_data.py, which saves the raw signals
        load_experimental_data(shotnum, detectorsToDrop=detectorsToDrop)

    with open(pickleFile, 'rb') as f:
        detDictList = [dict(detDict) for detDict in pickle.load(f)]

    if nbi is None:
        nbi = load_nbi_data(shotnum, refShotnum)
    nbi['tOff'] = beam_turn_off_time(nbi)

    for i, detDict in enumerate(detDictList):

        inVessel = np.abs(detDict['beam_pos'][1]) > inVesselImpactParam

        background, backgroundSigma = 0.0, 0.0
        if detDict['raw_node'] != 'nc':
            background, backgroundSigma = estimate_background(detDict, nbi, window=backgroundWindow)
        detDict['background'] = background
        detDict['background_sigma'] = backgroundSigma

        applyBackground = subtractBackground and (inVessel or backgroundDetectors == 'all')
        detDict['background_subtracted'] = applyBackground

        fraction, signal = shinethru_fraction(detDict, nbi, subtractOffset=subtractOffset,
                                              background=background if applyBackground else 0.0)
        detDict['shinethru_fraction'] = fraction

        if fraction is None or i in detectorsToDrop:
            detDict['line_integrated_density'] = None
            detDict['line_integrated_density_sigma'] = None
            continue

        attenuation = -np.log(fraction)
        sigma = (echErrorInVessel if inVessel else echErrorBeamDump) * attenuation
        if applyBackground:
            # Only where there is beam (elsewhere the signal is clipped and f = 1)
            backgroundTerm = np.where(fraction < 1, backgroundSigma / signal, 0.0)
            sigma = np.sqrt(sigma**2 + backgroundTerm**2)

        detDict['line_integrated_density'] = attenuation
        detDict['line_integrated_density_sigma'] = sigma

    for i in detectorsToDrop:
        print(f"Discarding detector index {i} ({detDictList[i]['impact_param_vertical']/10:.2f} cm)")

    if symmetrize:
        detDictList = cvd.symmetrize_experimental_data(detDictList)

    return detDictList, nbi


def measured_at_time(shotnum, timeToPlotExp, detectorsToDrop=None, refShotnum=None, subtractOffset=True,
                     subtractBackground=True, backgroundDetectors='in_vessel', nbi=None):
    """
    Measured (symmetrized) shine-through fraction of one shot at one time, with and without the corrections.

    Parameters
    ----------
    shotnum : int
        Shot number.
    timeToPlotExp : float
        Experimental time; the closest one is used. [s]
    detectorsToDrop, refShotnum, subtractOffset, subtractBackground, backgroundDetectors, nbi :
        See load_measured_fraction().

    Returns
    -------
    measuredData : dict, the detectors with data sorted by impact parameter
        'detectors'           : detector indices (in detDictList).
        'impactParams'        : impact parameters. [m]
        'measured'            : shine-through fraction (with the corrections asked for).
        'sigmaThick'          : its 1 sigma uncertainty.
        'sigmaThin'           : 3 sigma.
        'measuredUncorrected' : without the corrections (as experimental_data.py).
        'backgroundRatio'     : background / offset-corrected signal at tExp (0 where none was removed).
        'tExp' [s], 'beamVoltage' [V], 'gasType', 'corrected', 'title', 'label', 'saveStem'
    """

    if detectorsToDrop is None:
        detectorsToDrop = defaultDetectorsToDrop

    detDictList, nbi = load_measured_fraction(shotnum, detectorsToDrop=detectorsToDrop, refShotnum=refShotnum,
                                              subtractOffset=subtractOffset, subtractBackground=subtractBackground,
                                              backgroundDetectors=backgroundDetectors, nbi=nbi)

    # Attenuation [detector x expTime], only the detectors with data
    expTimeArr, expAttenuation, expAttenuationSigma, dataPresent = experimental_arrays(detDictList)
    expIdx = np.argmin(np.abs(expTimeArr - timeToPlotExp))
    tExp = expTimeArr[expIdx]

    measured = np.exp(-expAttenuation[:, expIdx])
    measuredSigma = measured * expAttenuationSigma[:, expIdx]

    # The same without the corrections, as experimental_data.py calculates it
    corrected = subtractOffset or subtractBackground
    uncorrectedList, _ = load_measured_fraction(shotnum, detectorsToDrop=detectorsToDrop, subtractOffset=False,
                                                subtractBackground=False, nbi=nbi)
    _, uncorrectedAttenuation, _, _ = experimental_arrays(uncorrectedList)
    measuredUncorrected = np.exp(-uncorrectedAttenuation[:, expIdx])

    detectors = np.nonzero(dataPresent)[0]

    # Background removed, as a fraction of the (offset-corrected) plasma signal at tExp
    backgroundRatio = np.zeros(len(detectors))
    for k, i in enumerate(detectors):
        detDict = detDictList[i]
        if detDict['background_subtracted']:
            signal = (np.interp(tExp, detDict['time_arr_slow'], detDict['raw_signal_slow'])
                      - signal_offset(detDict, 'raw_signal'))
            backgroundRatio[k] = detDict['background'] / signal

    impactParams = np.array([detDictList[i]['impact_param_vertical'] for i in detectors]) / 1e3
    order = np.argsort(impactParams)

    correctionText = ', '.join(name for name, on in (('offset', subtractOffset),
                                                     ('background', subtractBackground)) if on)

    return {'detectors': detectors[order],
            'impactParams': impactParams[order],
            'measured': measured[order],
            'sigmaThick': measuredSigma[order],
            'sigmaThin': 3 * measuredSigma[order],
            'measuredUncorrected': measuredUncorrected[order],
            'backgroundRatio': backgroundRatio[order],
            'tExp': tExp,
            'beamVoltage': float(np.interp(tExp, nbi['time'], nbi['voltage'])),
            'gasType': nbi['gasType'],
            'corrected': corrected,
            'title': f'Shot #{shotnum}',
            'label': f'SEE Array {tExp*1e3:.2f}ms' + (f' ({correctionText} removed)' if corrected else ''),
            'saveStem': f'{shotnum}'}


def background_is_bad(shotnum, detectors, nbi=None, badBackgroundSigma=2.0):
    """
    Flag detectors whose estimated background is negative by more than badBackgroundSigma times its uncertainty.
    A background below zero is unphysical, so the detector's signal is not trustworthy in that shot.

    Returns
    -------
    bad : dict
        detector index -> (bad, background [A], its uncertainty [A])
    """

    if nbi is None:
        nbi = load_nbi_data(shotnum)

    with open(f'{paths.dataDir}{shotnum}.pkl', 'rb') as f:
        detDictList = pickle.load(f)

    bad = {}
    for i in detectors:
        background, sigma = estimate_background(detDictList[i], nbi)
        bad[i] = (background < -badBackgroundSigma * sigma, background, sigma)

    return bad


def raw_fractions_at_time(shotnum, timeToPlotExp, nbi=None):
    """
    Uncorrected, unsymmetrized shine-through fraction of every detector of a shot at one time (as
    experimental_data.py calculates it). Used to find dead or failing channels.

    Returns
    -------
    fractions : dict
        detector index -> fraction (detectors without a signal are left out)
    """

    if nbi is None:
        nbi = load_nbi_data(shotnum)

    with open(f'{paths.dataDir}{shotnum}.pkl', 'rb') as f:
        detDictList = pickle.load(f)

    fractions = {}
    for i, detDict in enumerate(detDictList):
        fraction, _ = shinethru_fraction(detDict, nbi, subtractOffset=False)
        if fraction is not None:
            fractions[i] = float(np.interp(timeToPlotExp, detDict['time_arr_slow'], fraction))

    return fractions


def average_measured_at_time(shotList, timeToPlotExp, detectorsToDrop=None, recompute=False, **settings):
    """
    compute_average_measured_at_time(), read from data/see_mean/*.npz if it has been calculated before.

    The file holds the settings it was made with and is only used if they are the same. It does not know about changes
    to the analysis code, the calibration or the raw data: after one of those, use recompute=True or delete the file.

    Parameters
    ----------
    shotList, timeToPlotExp, detectorsToDrop, **settings :
        See compute_average_measured_at_time().
    recompute : bool
        True calculates the mean again and replaces the file. Default is False.

    Returns
    -------
    measuredData : dict
        See compute_average_measured_at_time().
    """

    defaults = {name: par.default for name, par in inspect.signature(compute_average_measured_at_time).parameters.items()
                if par.default is not inspect.Parameter.empty}
    if set(settings) - set(defaults):
        raise TypeError(f'unknown settings {sorted(set(settings) - set(defaults))}')
    allSettings = {**defaults, **settings, 'shotList': [int(shot) for shot in shotList], 'timeToPlotExp': float(timeToPlotExp),
                   'detectorsToDrop': [int(i) for i in (defaultDetectorsToDrop if detectorsToDrop is None else detectorsToDrop)]}
    settingsText = json.dumps(allSettings, sort_keys=True)
    path = os.path.join(measuredMeanDir, f'{min(shotList)}-{max(shotList)}_mean{len(shotList)}_{timeToPlotExp * 1e3:.2f}ms_'
                                         f'{hashlib.md5(settingsText.encode()).hexdigest()[:8]}.npz')

    if os.path.exists(path) and not recompute:
        with np.load(path) as f:
            if str(f['settings']) == settingsText:
                print('Measured SEE mean read from', path)
                return unpack_measured_mean(f)

    measuredData = compute_average_measured_at_time(shotList, timeToPlotExp, detectorsToDrop=detectorsToDrop, **settings)
    os.makedirs(measuredMeanDir, exist_ok=True)
    partial = f'{path[:-4]}.{os.getpid()}.tmp.npz'          # renamed when complete, so that no other script reads half a file
    np.savez_compressed(partial, settings=settingsText, **pack_measured_mean(measuredData))
    os.replace(partial, path)
    print('Measured SEE mean saved to', path)
    return measuredData


def mean_27_shots():
    """The SEE measurement that the simulations are compared with: average_measured_at_time() of shotList27 at expTime27."""

    return average_measured_at_time(shotList27, expTime27, detectorsToDrop=detectorsToDrop27,
                                    checkDetectors=(16, 17, 18, 19, 20))     # every in-vessel detector, for a negative background


def pack_measured_mean(measuredData):
    """The dict of compute_average_measured_at_time() as plain arrays: 'measured', ..., '260709060/measured', ...; the
    dicts of bad detectors as JSON text."""

    arrays = {name: value for name, value in measuredData.items() if name not in ('perShot', 'badShots', 'badReason', 'dropAll')}
    for shotnum, data in measuredData['perShot'].items():
        arrays.update({f'{shotnum}/{name}': value for name, value in data.items()})
    arrays['bad'] = json.dumps({'badShots': [[int(i), [int(x) for x in shots]] for i, shots in measuredData['badShots'].items()],
                                'badReason': [[int(x), int(i), why] for (x, i), why in measuredData['badReason'].items()],
                                'dropAll': [int(i) for i in measuredData['dropAll']]})
    for name, value in arrays.items():
        if np.asarray(value).dtype == object:
            raise TypeError(f'{name} = {value!r} can not be saved in an .npz')
    return arrays


def unpack_measured_mean(f):
    """The reverse of pack_measured_mean(), from an open .npz."""

    measuredData, perShot = {}, {}
    for name in f.files:
        if name in ('settings', 'bad'):
            continue
        value = f[name] if f[name].ndim else f[name].item()
        shot, _, key = name.rpartition('/')
        if shot:
            perShot.setdefault(int(shot), {})[key] = value
        else:
            measuredData[name] = value
    bad = json.loads(str(f['bad']))
    return {**measuredData, 'perShot': perShot, 'badShots': {i: shots for i, shots in bad['badShots']},
            'badReason': {(shot, i): why for shot, i, why in bad['badReason']}, 'dropAll': bad['dropAll']}


def compute_average_measured_at_time(shotList, timeToPlotExp, detectorsToDrop=None, checkDetectors=(18,),
                             badBackgroundSigma=2.0, outlierTolerance=0.25, subtractOffset=True,
                             subtractBackground=True, backgroundDetectors='in_vessel'):
    """
    Measured shine-through fraction averaged over several shots, at one time.

    Each shot is corrected and symmetrized on its own (measured_at_time()), and the fraction of each detector is then
    averaged over the shots that have it.

    Before that, every detector is tested in every shot. It is bad in a shot if
        - its uncorrected, unsymmetrized fraction at timeToPlotExp is more than outlierTolerance (relative) away from
          its median over all the shots (a dead or failing channel), or
        - it is in checkDetectors and its background is unphysical (background_is_bad()).
    A detector that is bad in more than half of the shots is discarded from all of them; otherwise it is discarded
    only from the shots where it is bad. The tests are made before the symmetrization, so that a bad detector does
    not corrupt its partner on the other side.

    Parameters
    ----------
    shotList : list of int
        Shots to average. Each uses the reference shot stored for it in MDSplus.
    timeToPlotExp : float
        Experimental time. [s]
    detectorsToDrop : list of int
        Detectors discarded from every shot. Default is None, which is defaultDetectorsToDrop.
    checkDetectors : tuple of int
        Detectors whose background is checked in every shot. Default is (18,).
    badBackgroundSigma : float
        See background_is_bad(). Default is 2.
    outlierTolerance : float
        Largest relative distance of a detector's fraction from its median over the shots. Default is 0.25 (the shots
        of 2026-07-09 vary by about 7%).
    subtractOffset, subtractBackground, backgroundDetectors :
        See load_measured_fraction().

    Returns
    -------
    measuredData : dict
        As measured_at_time(), with the mean over the shots, 'sigmaThick' the standard error of the mean and
        'sigmaThin' the shot-to-shot standard deviation, plus
        'nShots'    : number of shots behind each detector,
        'perShot'   : dict shot -> measured_at_time() result,
        'badShots'  : dict detector -> list of the shots where it was bad,
        'badReason' : dict (shot, detector) -> 'outlier' or 'background',
        'dropAll'   : list of the detectors discarded from every shot.
    """

    if detectorsToDrop is None:
        detectorsToDrop = defaultDetectorsToDrop

    nbiDict = {shotnum: load_nbi_data(shotnum) for shotnum in shotList}

    #### Which shots each detector is bad in

    rawFractions = {shotnum: raw_fractions_at_time(shotnum, timeToPlotExp, nbi=nbiDict[shotnum]) for shotnum in shotList}
    allDetectors = sorted(set().union(*(set(f) for f in rawFractions.values())) - set(detectorsToDrop))

    badShots = {i: [] for i in allDetectors}
    badReason = {}

    for i in allDetectors:
        median = np.median([f[i] for f in rawFractions.values() if i in f])
        for shotnum in shotList:
            if i in rawFractions[shotnum] and abs(rawFractions[shotnum][i] / median - 1) > outlierTolerance:
                badShots[i].append(shotnum)
                badReason[(shotnum, i)] = 'outlier'

    for shotnum in shotList:
        bad = background_is_bad(shotnum, [i for i in checkDetectors if i in allDetectors], nbi=nbiDict[shotnum],
                                badBackgroundSigma=badBackgroundSigma)
        for i, (isBad, background, sigma) in bad.items():
            if isBad and shotnum not in badShots[i]:
                badShots[i].append(shotnum)
                badReason[(shotnum, i)] = 'background'

    dropAll = [i for i in allDetectors if len(badShots[i]) > len(shotList) / 2]
    for i in allDetectors:
        if badShots[i]:
            action = 'discarded from every shot' if i in dropAll else 'discarded from those shots only'
            print(f'Detector {i}: bad in {len(badShots[i])} of {len(shotList)} shots, {action}')

    #### Each shot

    perShot = {}
    for shotnum in shotList:
        drop = list(detectorsToDrop) + dropAll + [i for i in allDetectors
                                                  if i not in dropAll and shotnum in badShots[i]]
        perShot[shotnum] = measured_at_time(shotnum, timeToPlotExp, detectorsToDrop=drop,
                                            subtractOffset=subtractOffset, subtractBackground=subtractBackground,
                                            backgroundDetectors=backgroundDetectors, nbi=nbiDict[shotnum])

    #### Average each detector over the shots that have it

    detectors = sorted(set(np.concatenate([d['detectors'] for d in perShot.values()])))
    geometry = mo.load_detector_dictionary()
    impactParams = np.array([geometry[i]['impact_param_vertical'] for i in detectors]) / 1e3
    order = np.argsort(impactParams)
    detectors = np.array(detectors)[order]
    impactParams = impactParams[order]

    def collect(key):
        values = [[] for _ in detectors]
        for d in perShot.values():
            for k, i in enumerate(detectors):
                where = np.nonzero(d['detectors'] == i)[0]
                if len(where):
                    values[k].append(d[key][where[0]])
        return values

    measuredValues = collect('measured')
    nShots = np.array([len(v) for v in measuredValues])
    mean = np.array([np.mean(v) for v in measuredValues])
    std = np.array([np.std(v, ddof=1) if len(v) > 1 else 0.0 for v in measuredValues])

    corrected = subtractOffset or subtractBackground
    correctionText = ', '.join(name for name, on in (('offset', subtractOffset),
                                                     ('background', subtractBackground)) if on)
    tExp = np.mean([d['tExp'] for d in perShot.values()])

    return {'detectors': detectors,
            'impactParams': impactParams,
            'measured': mean,
            'sigmaThick': std / np.sqrt(nShots),
            'sigmaThin': std,
            'measuredUncorrected': np.array([np.mean(v) for v in collect('measuredUncorrected')]),
            'backgroundRatio': np.array([np.mean(v) for v in collect('backgroundRatio')]),
            'tExp': tExp,
            'beamVoltage': float(np.mean([d['beamVoltage'] for d in perShot.values()])),
            'gasType': perShot[shotList[0]]['gasType'],
            'corrected': corrected,
            'title': f'Mean of {len(shotList)} shots',
            'label': (f'SEE Array {tExp*1e3:.2f}ms, mean of {len(shotList)} shots'
                      + (f' ({correctionText} removed)' if corrected else '')
                      + '\nthick: standard error, thin: shot-to-shot std'),
            'saveStem': f'{min(shotList)}-{max(shotList)}_mean{len(shotList)}',
            'nShots': nShots,
            'perShot': perShot,
            'badShots': {i: shots for i, shots in badShots.items() if shots},
            'badReason': badReason,
            'dropAll': dropAll}


def print_average(measuredData):
    """
    Print the multi-shot mean of each detector from average_measured_at_time(): the number of shots, the mean
    corrected and uncorrected fractions, the shot-to-shot spread and the mean background ratio.
    """

    md = measuredData
    print(f"\n{'det':>4} {'b [m]':>7} {'shots':>6} {'uncorr.':>8} {'mean':>7} {'std':>6} {'sem':>6} {'B/S':>6}")
    for k, i in enumerate(md['detectors']):
        print(f"{i:>4} {md['impactParams'][k]:7.3f} {md['nShots'][k]:>6} {md['measuredUncorrected'][k]:8.3f} "
              f"{md['measured'][k]:7.3f} {md['sigmaThin'][k]:6.3f} {md['sigmaThick'][k]:6.3f} "
              f"{md['backgroundRatio'][k]:6.3f}")
    for i, shots in md['badShots'].items():
        reasons = sorted(set(md['badReason'][(shot, i)] for shot in shots))
        print(f"Detector {i} bad in {len(shots)} shots ({', '.join(reasons)}): {shots}")
