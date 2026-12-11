"""
This script calculates the line-integrated density for the SEE detectors from a synthetic diagnostic implemented on a CQL3D output file.
"""

import os
import sys
import pickle
import subprocess
import scipy as sc
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.colors as colors
import matplotlib.tri as mtri
from scipy.interpolate import NearestNDInterpolator
import comparison_metrics as cm

# Use TkAgg backend for interactive plotting
plt.switch_backend('TkAgg')

# Make the font size larger
plt.rcParams.update({'font.size': 18})

# Global variable to store the simulation scan directory
simulationScanDir = '/mnt/n/whamdata/sanwalka/ips_runs/findGasBoxDensity/withRadialDiff/'
# simulationScanDir = '/mnt/n/whamdata/sanwalka/ips_runs/findGasBoxDensity/'

# Upper limit on the CQL3D ion density [m^-3]
# A few time slices have unphysical spikes (up to ~1e299 m^-3) at a handful of mesh points,
# far above the ~2e20 m^-3 peak of the densest simulations.
maxIonDensity = 1e21

# Detectors discarded from the analysis when no others are specified, as their index in detDictList.
# Index 15 (-13.68 cm, the most negative impact parameter) is railed/broken on every shot.
defaultDetectorsToDrop = [15]

def species_labels(filename):
    """
    This function generates an array with the labels for each 'general' species
    That is, a species whos distribution function has been explicitly 
    calculated by CQL3D.

    Parameters
    ----------
    filename : string
        Location of the CQL3D output file.

    Returns
    -------
    speciesLabels : array
        Labels of all the general species.
    """
    
    # Open the dataset
    ds = xr.open_dataset(filename,
                         decode_timedelta=False)
    
    # =========================================================================
    # Get the raw data
    # =========================================================================
    
    # Name of each species and specification (general, maxwellian etc.)
    kspeci = np.array(ds['kspeci'].values).astype('U')
    # Remove all trailing whitespace
    kspeci = np.char.rstrip(kspeci)
    
    # =========================================================================
    # Generate the species labels
    # =========================================================================
    
    # Array to store species labels
    speciesLabels=[]
    
    # Get a slice of kspeci which just has the label and type
    kspeciSlice = kspeci
    # Append correct names to the labelling array
    for i in range(len(kspeciSlice)):

        if kspeciSlice[i,1] == 'general':
            
            # Label in CQL3D
            cqlLabel = kspeciSlice[i,0]
            
            # Come up with a nicer label
            niceLabel = ''
            if cqlLabel=='d' or cqlLabel=='D' or cqlLabel=='Deuterium' or cqlLabel=='deuterium':
                niceLabel='D'
            elif cqlLabel=='t' or cqlLabel=='T' or cqlLabel=='Tritium' or cqlLabel=='tritium':
                niceLabel='T'
            elif cqlLabel=='e' or cqlLabel=='E' or cqlLabel=='Electron' or cqlLabel=='electron':
                niceLabel='e'
                
            #Add it to the array
            speciesLabels.append(niceLabel)
    
    return speciesLabels

def ion_dens(filename, makeplot=False):
    """
    This function loads the (r,z) ion density profile from a given cql3d+kn1d .nc file.

    Parameters
    ----------
    filename : str
        Location of the CQL3D output file.
    makeplot : bool, optional
        Whether to plot the density profile. 
        The default is False.

    Returns
    -------
    dens : np.array
        3D array of the ion density profile [Time x R x Z] [m^-3]
    solrz : np.array
        2D array of the r values [m]
    solzz : np.array
        2D array of the z values [m]
    time : np.array
        1D array of the time values [s]
    """

    # Open the file
    ds = xr.open_dataset(filename,
                         decode_timedelta=False)
    
    # Density [Time x R x Z x Species]
    dens = ds['densz1'].values
    # [cm^-3] to [m^-3]
    dens *= 1e6

    # 1st one is ions, the 2nd is electrons.
    dens = dens[:, :, :, 0]

    # Clip the unphysical density spikes
    dens = np.clip(dens, a_min=None, a_max=maxIonDensity)

    # Major radius of z points (=r)
    # [cm] to [m]
    solrz = ds['solrz'].values * 1e-2
    
    # Height of z points (=z)
    # [cm] to [m]
    solzz = ds['solzz'].values * 1e-2

    # Time array
    time = ds['time'].values

    if makeplot:

        import matplotlib.animation as animation

        fig = plt.figure(figsize=(12, 8), tight_layout=True)
        ax = fig.add_subplot(111)

        # Fix the color levels across all timesteps so the colorbar is consistent
        levels = np.linspace(np.min(dens), np.max(dens), 100)

        pltObj = ax.contourf(solzz, solrz, dens[0], levels=levels, cmap='inferno')

        cbar = fig.colorbar(pltObj)
        cbar.set_label(r'Density [m$^{-3}$]')

        ax.set_xlabel('Z [m]')
        ax.set_ylabel('R [m]')
        title = ax.set_title(f'Time = {time[0]*1e3:.4g} ms')

        def update(frame):
            ax.clear()
            ax.contourf(solzz, solrz, dens[frame], levels=levels, cmap='inferno')
            ax.set_xlabel('Z [m]')
            ax.set_ylabel('R [m]')
            ax.set_title(f'Time = {time[frame]*1e3:.4g} ms')

        anim = animation.FuncAnimation(fig, update, frames=dens.shape[0],
                                        interval=200, blit=False)

        plt.show()

    return dens, solrz, solzz, time

def load_cql3d_f(filenameCQL3D, gridsize=100, eCutoff = 25e3, eNBI=22e3, makeplot=False, logplot=True, saveplot=False):
    """
    This function loads the distribution functions calculated at the midplane from a CQL3D output file.

    Parameters
    ----------
    filenameCQL3D : str
        filename for the CQL3D simuation output file
    gridsize: int
        Size of the velocity grid.
        The shape of f is gridsize x 2*gridsize since v_par is already calculated for both positive and negative values.
        The default is 100.
    eCutoff : float
        Energy (in eV) above with the distribution function is thrown away.
        This is done to redice the size of f for later 4D integrations.
        Default is 25keV.
    eNBI : float
        Full energy (in eV) of the NBI in the simulation.
        Used to normalize the axes of the plots (v_0 and E_0).
        Default is 22keV.
    makeplot : bool, False
        Make a plot of the data.
        Only the innermost distribution function is plotted as a test case.
    logplot : bool, True
        True : Contours of the distribution function plot are in log scale
        False: Contours are linear scale
    saveplot : bool, False
        Save the plot of the distribution function in /home/sanwalka/shinethru/plots/.
        The filename is built from the simulation name and timestep in filenameCQL3D.

    Returns
    -------
    Y : np.array
        Velocity array.
        To get the 1D array, use Y[0,:].
        Units - m/s
    X : np.array
        Normalized pitch angle array.
        To get the 1D array, use X[:,0].
        Units - normalized. 0 = v_perp ; 1 = v_par
    rArr : np.array
        Radial positions where the distribution function is computed.
        Units : m
    f : np.array
        Density normalized distribution function.
        1st index - radial position
        2nd index - pitch angle
        3rd index - velocity
    """

    # Open the file
    ds = xr.open_dataset(filenameCQL3D,
                         decode_timedelta=False)

    # Distribution function [Gen. species dim x R x xdim x ydim]
    f = ds['f'].values

    # 1st set is ions. 2nd set is electrons
    f = f[0]

    # r-values at the midplane
    # [cm] to [m]
    solrz = ds['solrz'].values * 1e-2
    rArr = solrz[:, 0]

    # Pitch angle array (goes uniformly from 0 to pi). The grid varies
    # slightly per flux surface (row) - both endpoints are always exactly 0
    # and pi, but the interior spacing differs by up to a few percent
    # between the innermost and outermost surfaces in practice - so this
    # keeps the full per-surface grid rather than collapsing to row 0 and
    # reusing it for every surface, which would mislabel each surface's f
    # by that same few percent in xsi.
    yAll = ds['y'].values
    # Flip ordering (per row) to match output convention from egedal_f_obj
    yAll = yAll[:, ::-1]
    f = f[:, :, ::-1]
    # Go from cql3d convention of [0, pi] to egedal_f convention [-1, 1]
    xsiAll = np.cos(yAll)
    
    # Normalized momentum-per-mass array
    x = ds['x'].values
    
    # Velocity normalization factor
    vnorm = ds['vnorm'].values

    # Velocity array in m/s
    vel = vnorm * x / 100

    # Transpose f to match indexing convention from egedal_f_obj
    # np.ascontiguousarray makes operations on f faster later
    f = np.ascontiguousarray(f.transpose(0, 2, 1))

    # Cleanup the data
    f = np.nan_to_num(f, nan=0.0, posinf=0.0, neginf=0.0)
    f[f<=0] = 1e-5

    # Resize f and vel, xsi to be gridsize x 2*gridsize
    # We do this by simply throwing away the high energy tail where there are basically no particles.
    oldShape = f.shape
    newShape = (oldShape[0], 2*gridsize, gridsize)

    # print(f'old f.shape = {f.shape}')
    # print(f'old xsi.shape = {xsi.shape}')
    # print(f'old vel.shape = {vel.shape}')

    vCutoff = np.sqrt(2*eCutoff*sc.constants.e / (2*sc.constants.m_p)) * 1.1
    newVel = np.linspace(vel.min(), vCutoff, gridsize)

    # Endpoints of xsiAll are exactly +/-1 for every flux surface (y always
    # runs from 0 to pi), so a single shared target grid is safe even
    # though the source grid it's interpolated from is per-surface below.
    newXsi = np.linspace(-1, 1, 2*gridsize)
    newGrid = np.stack(np.meshgrid(newXsi, newVel, indexing='ij'), axis=-1)

    newF = np.empty(newShape)

    for i in range(oldShape[0]):

        interp = sc.interpolate.RegularGridInterpolator((xsiAll[i], vel), f[i],
                                                        bounds_error=False,
                                                        fill_value=0)
        newF[i] = interp(newGrid)

    f = np.copy(newF)
    xsi = np.copy(newXsi)
    vel = np.copy(newVel)

    # print(f'new f.shape = {f.shape}')
    # print(f'new xsi.shape = {xsi.shape}')
    # print(f'new vel.shape = {vel.shape}')

    # Generate 2D arrays from the 1D arrays
    Y, X = np.meshgrid(vel, xsi)

    #### Normalize to the density from the CQL3D output itself

    # Load the radial density profile from the CQL3D output [Time x R x Z x Species]
    dens = ds['densz1'].values
    # [cm^-3] to [m^-3]
    dens *= 1e6
    # 1st one is ions, the 2nd is electrons.
    dens = dens[:, :, :, 0]
    # Pick the last timestep
    dens = dens[-1, :, :]
    # Get the radial profile at the midplane (z=0)
    dens = dens[:, 0]

    # Calculate the integral from f(v,xsi) to get the density profile
    densProfile = np.zeros(len(rArr))
    for i in range(len(rArr)):

        integrand = 2 * np.pi * f[i] * (Y**2) # spherical coordinates jacobian
        densProfile[i] = np.trapezoid(np.trapezoid(integrand, xsi, axis=0), vel, axis=0)

    # Normalize f with the density from the CQL3D output
    f *= (dens / densProfile)[:, np.newaxis, np.newaxis]

    if makeplot:

        # Convert the velocity grids to vPar and vPerp for plotting
        vPar = Y * X
        vPerp = Y * np.sqrt(1-X**2)

        # Left - f(v_par, v_perp). Right - pitch-angle integrated speed distribution
        # Small figure so the fonts are larger relative to the plot
        fig, (ax, ax2) = plt.subplots(1, 2, figsize=(14, 6), tight_layout=True)
        
        # Normalize first, then clip to log-safe minimum BEFORE passing to contourf
        f_norm = f / np.max(f)
        # Plot the innermost distribution function for reference
        f_norm = f_norm[0]

        # Convert the NBI full energy to velocity (v_0) to normalize the axes
        vNBI = np.sqrt(2*eNBI*sc.constants.e / (2*sc.constants.m_p))

        if logplot:
            vmin_log = 1e-6
            f_norm = np.clip(f_norm, a_min=vmin_log, a_max=1)  # kill exact zeros
            
            levels = np.logspace(np.log10(vmin_log), 0, 100)   # log-spaced levels
            
            pltObj = ax.contourf(vPar/vNBI, vPerp/vNBI, f_norm,
                                norm=colors.LogNorm(vmin=vmin_log, vmax=1),
                                levels=levels,
                                extend='neither')
            
            cbar = fig.colorbar(pltObj, ax=ax)
            cbar.set_label(r'f/f$_{max}$')
            cbar.set_ticks([1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1e0])
            cbar.set_ticklabels([r'$10^{-6}$', r'$10^{-5}$', r'$10^{-4}$', r'$10^{-3}$', r'$10^{-2}$', r'$10^{-1}$', r'$10^{0}$'])

        else:
            f_norm = np.clip(f_norm, a_min=0, a_max=1)

            levels = np.linspace(0, 1, 100)

            pltObj = ax.contourf(vPar/vNBI, vPerp/vNBI, f_norm,
                                 levels=levels,
                                 extend='neither')

            cbar = fig.colorbar(pltObj, ax=ax)
            cbar.set_label(r'Normalized f$(v_{||}, v_{\perp})$')
            cbar.set_ticks([0, 0.5, 1])

        # f is symmetric about v_par = 0, so only show v_par >= 0
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xticks([0, 0.5, 1], labels=['0', '0.5', '1'])
        ax.set_yticks([0, 0.5, 1], labels=['0', '0.5', '1'])
        ax.set_aspect('equal')
        ax.set_xlabel(r'$v_{||}/v_0$')
        ax.set_ylabel(r'$v_{\perp}/v_0$')
        ax.set_title(r'$f_{z=0}(v_{||}, v_{\perp})$')

        # Neutral densities of the simulation (parsed from the simulation name in the file path)
        mainVesselDens, gasBoxDens = parse_simulation_name(filenameCQL3D)
        if mainVesselDens is not None:
            ax.text(0.03, 0.97,
                    f'Main Vessel: {density_label(mainVesselDens)}\nGas Box: {density_label(gasBoxDens)}',
                    transform=ax.transAxes, ha='left', va='top', fontsize=16,
                    bbox=dict(boxstyle='round', facecolor='white', alpha=1))

        # Integrate the innermost distribution function over pitch angle to get the energy distribution
        # dN/dE = (dN/dv) / (m*v) = (1/m) int 2*pi*v f(v, xsi) dxsi
        # The normalization removes the constant 1/m
        velArr = Y[0, :]
        mIon = 2 * sc.constants.m_p
        energyArr = 0.5 * mIon * velArr**2 / sc.constants.e # [eV]
        energyDist = np.trapezoid(2 * np.pi * f[0] * Y, xsi, axis=0)
        energyDist /= np.max(energyDist)

        ax2.plot(energyArr/eNBI, energyDist, linewidth=2)
        ax2.set_yscale('log')
        # Keep the y-limits set by the data so the Maxwellian tail does not stretch the axis
        yLim = ax2.get_ylim()

        # Fit a Maxwellian to the cold component, dN/dE = A * sqrt(E) * exp(-E/T)
        # Taking the log makes this linear in (log A, 1/T)- log(dN/dE) - 0.5*log(E) = log(A) - E/T
        # The fit uses the points from E=0 up to where dN/dE falls below 10% of its peak (past the peak),
        # where the beam ions are a negligible fraction of the distribution
        iPeak = np.argmax(energyDist)
        iEnd = iPeak + np.argmax(energyDist[iPeak:] < 0.1)
        fitIdx = np.arange(1, iEnd) # Skip E=0, where log(E) is undefined
        fitMatrix = np.vstack([np.ones(len(fitIdx)), energyArr[fitIdx]]).T
        fitCoeffs = np.linalg.lstsq(fitMatrix,
                                    np.log(energyDist[fitIdx]) - 0.5*np.log(energyArr[fitIdx]),
                                    rcond=None)[0]
        tCold = -1 / fitCoeffs[1] # [eV]
        maxwellianDist = np.exp(fitCoeffs[0]) * np.sqrt(energyArr) * np.exp(-energyArr/tCold)

        tColdLabel = f'{tCold:.0f} eV' if tCold < 1e3 else f'{tCold*1e-3:.3g} keV'
        ax2.plot(energyArr/eNBI, maxwellianDist, color='red', linestyle='dashed', linewidth=2,
                 label=rf'Maxwellian, $T$ = {tColdLabel}')
        ax2.set_ylim(yLim)

        # Full, 1/2 and 1/3 energy components of the NBI
        for eComp, compColor, compLabel in zip([1, 1/2, 1/3],
                                               ['0', '0.4', '0.65'],
                                               [rf'$E_0$ = {eNBI*1e-3:.3g} keV', r'$E_0/2$', r'$E_0/3$']):
            ax2.axvline(eComp, color=compColor, linestyle='dashed', linewidth=2, label=compLabel)

        # Log x-axis so the cold component is resolved. Start at the first non-zero energy
        ax2.set_xscale('log')
        ax2.set_xlim(energyArr[1]/eNBI, energyArr.max()/eNBI)
        ax2.set_box_aspect(1)
        ax2.set_xlabel(r'$E/E_0$')
        ax2.set_ylabel('Normalized Count')
        ax2.set_title(r'$dN/dE$')
        ax2.legend(fontsize=14, loc='lower left', framealpha=1)

        if saveplot:

            # The CQL3D files are stored under-
            # [SIMULATION DIR.]/simulation_results/[TIME]/components/fp__cql3dm_4/WHAM.nc
            # Use the simulation name and timestep to label the plot
            pathParts = os.path.normpath(filenameCQL3D).split(os.sep)
            if 'simulation_results' in pathParts:
                idx = pathParts.index('simulation_results')
                fileLabel = f'{pathParts[idx-1]}_t{pathParts[idx+1]}'
            else:
                fileLabel = os.path.splitext(os.path.basename(filenameCQL3D))[0]

            # Make a directory to store plots if it does not already exist
            saveDir = '/home/sanwalka/shinethru/plots'
            os.makedirs(saveDir, exist_ok=True)

            scaleLabel = 'log' if logplot else 'linear'
            plt.savefig(saveDir + f'/{fileLabel}_midplane_f_innermost_{scaleLabel}.png', dpi=300, bbox_inches='tight')

        plt.show()

    return Y, X, rArr, f

def generate_single_interpolation(plasmaDens, solrz, solzz, makeplot=False):
    """
    This function loads the density profile from a given .nc file and creates an interpolation function.

    Parameters
    ----------
    plasmaDens : np.array
        2D density profile
    solrz : np.array
        r-values
    solzz : np.array
        z-values
    makeplot : bool, optional
        Whether to plot the density profile. The default is False.
    
    Returns
    -------
    interpFunc : function
        An interpolation function that takes in (r, z) coordinates (in m) and returns the density at that point. [m^-3]    
    """

    # Extend the data to +-z
    solrz_full = np.concatenate((solrz[:, :0:-1], solrz), axis=1)
    solzz_full = np.concatenate((-solzz[:, :0:-1], solzz), axis=1)
    plasmaDens_full = np.concatenate((plasmaDens[:, :0:-1], plasmaDens), axis=1)

    nr, nz = solrz_full.shape

    def grid_triangles(nr, nz):
        ir, iz = np.meshgrid(np.arange(nr - 1), np.arange(nz - 1), indexing='ij')
        i0 = (ir * nz + iz).ravel()
        i1 = i0 + 1
        i2 = i0 + nz
        i3 = i2 + 1
        return np.concatenate((np.column_stack((i0, i1, i2)),
                                np.column_stack((i1, i3, i2))))

    rVals = solrz_full.ravel()
    zVals = solzz_full.ravel()
    densVals = plasmaDens_full.ravel()

    triangles = grid_triangles(nr, nz)

    triangulation = mtri.Triangulation(zVals, rVals, triangles)
    triInterp = mtri.LinearTriInterpolator(triangulation, densVals)

    # The SOL flux-surface mesh doesn't extend to the magnetic axis, so
    # small-r queries near the axis fall outside every triangle even though
    # they are physically "inside" the plasma. Flux surfaces are nested, so
    # whichever radial row has the smaller mean r is the innermost boundary
    # of the mesh at every z; use it to tell that near-axis hole apart from
    # points that are genuinely outside the mesh (e.g. beyond the outer
    # wall), where returning 0 is correct.
    innerRow = 0 if np.mean(solrz_full[0, :]) < np.mean(solrz_full[-1, :]) else -1
    sortIdx = np.argsort(solzz_full[innerRow, :])
    zBoundary = solzz_full[innerRow, :][sortIdx]
    rBoundary = solrz_full[innerRow, :][sortIdx]

    nearestInterp = NearestNDInterpolator(np.column_stack((rVals, zVals)), densVals)

    def interpFunc(points):
        points = np.atleast_2d(points)
        rQ = points[:, 0]
        zQ = points[:, 1]

        densQ = triInterp(zQ, rQ)
        invalid = np.ma.getmaskarray(densQ)
        densQ = np.ma.filled(densQ, 0.0)

        if np.any(invalid):

            # Of the invalid points, find the ones inside the near-axis hole
            # (r below the innermost meshed flux surface at that z) and fill
            # them in with the nearest available data instead of 0.
            rInnerBoundary = np.interp(zQ[invalid], zBoundary, rBoundary)
            insideHole = invalid.copy()
            insideHole[invalid] = rQ[invalid] < rInnerBoundary

            if np.any(insideHole):
                densQ[insideHole] = nearestInterp(rQ[insideHole], zQ[insideHole])

        return densQ

    if makeplot == True:

        # Plot the density profile
        fig = plt.figure(figsize=(12, 8), tight_layout=True)
        ax = fig.add_subplot(111)

        rArr = np.linspace(0, 0.5, 100)
        zArr = np.linspace(-1.5, 1.5, 100)
        R, Z = np.meshgrid(rArr, zArr)

        points = np.array([R.flatten(), Z.flatten()]).T
        densityArr = interpFunc(points).reshape(R.shape)

        pltObj = ax.contourf(Z, R, densityArr, levels=100, cmap='inferno')

        cbar = fig.colorbar(pltObj)
        cbar.set_label(r'Density [m$^{-3}$]')

        ax.set_xlabel('Z [m]')
        ax.set_ylabel('R [m]')

        plt.show()

    return interpFunc

def generate_interpolation_functions(filename, makeplot=False):

    # Load the data
    dens, solrz, solzz, time = ion_dens(filename)

    interpFuncList = []

    # Go over each timestep and generate an interpolation function
    for i in range(len(time)):

        interpFuncList.append(generate_single_interpolation(dens[i], solrz, solzz))

    if makeplot:

        import matplotlib.animation as animation

        fig = plt.figure(figsize=(12, 8), tight_layout=True)
        ax = fig.add_subplot(111)

        # Fix the color levels across all timesteps so the colorbar is consistent
        levels = np.linspace(np.min(dens), np.max(dens), 100)

        rArr = np.linspace(0, 0.5, 100)
        zArr = np.linspace(-1.5, 1.5, 100)
        R, Z = np.meshgrid(rArr, zArr)

        points = np.array([R.flatten(), Z.flatten()]).T
        densityArr = interpFuncList[0](points).reshape(R.shape)

        pltObj = ax.contourf(Z, R, densityArr, levels=100, cmap='inferno')

        cbar = fig.colorbar(pltObj)
        cbar.set_label(r'Density [m$^{-3}$]')

        ax.set_xlabel('Z [m]')
        ax.set_ylabel('R [m]')
        title = ax.set_title(f'Time = {time[0]*1e3:.4g} ms')

        def update(frame):

            ax.clear()
            
            densityArr = interpFuncList[frame](points).reshape(R.shape)
            ax.contourf(Z, R, densityArr, levels=100, cmap='inferno')
            
            ax.set_xlabel('Z [m]')
            ax.set_ylabel('R [m]')
            ax.set_title(f'Time = {time[frame]*1e3:.4g} ms')

        anim = animation.FuncAnimation(fig, update, frames=dens.shape[0],
                                        interval=200, blit=False)

        plt.show()

    return interpFuncList, time, dens, solrz, solzz

def generate_filename_list(simulationDir):

    # For each simulation, the data is stored under-
    # [SIMULATION DIR.]/simulation_results/[TIMES]/components/fp__cql3dm_4/WHAM.nc
    # Here, the times go from 1.000 to X.000 where X is the final timestep. This changes by simulation.

    simulationDir += 'simulation_results/'

    # Find all the directories
    directories = [
        d for d in os.listdir(simulationDir) if os.path.isdir(os.path.join(simulationDir, d))
    ]
    directories.remove('plasma_state')

    # Sort the directory names by time
    simTimes = np.array(directories)
    simTimesFloat = np.array(directories, dtype=float)
    sortIdx = simTimesFloat.argsort()
    simTimes = simTimes[sortIdx]
    simTimesFloat = simTimesFloat[sortIdx]

    filenameList = []
    for i in range(len(simTimes)):

        filenameCurr = simulationDir+simTimes[i]+'/components/fp__cql3dm_4/WHAM.nc'
        filenameList.append(filenameCurr)

    return filenameList

def find_simulation_names():
    """
    Find the names of all the simulations in simulationScanDir.

    Only directories containing a 'simulation_results' sub-directory are
    counted as simulations. This skips other directories in the scan directory
    (such as 'plots', which is created by plot_simulation_scan_panel).

    Returns
    -------
    simNameList : list of str
        Names of all the simulations.
    """

    simNameList = [
        d for d in sorted(os.listdir(simulationScanDir))
        if os.path.isdir(os.path.join(simulationScanDir, d, 'simulation_results'))
    ]

    return simNameList

def find_valid_time_slices(times):
    """
    Find the time slices to keep, dropping the CQL3D restart slices.

    Each CQL3D output file starts with a restart slice at the same time as the last slice of
    the previous output file. The restart slice sometimes contains garbage (up to ~1e299 m^-3),
    so only the first slice at each time is kept.

    Parameters
    ----------
    times : np.array
        Time array, which may have repeated values. [s]

    Returns
    -------
    keep : np.array
        Boolean mask of the time slices to keep.
    """

    return np.concatenate(([True], np.diff(times) > 0))

def generate_times_and_functions(simulationName, makeplot=False, saveplot=False):
    """
    Generate interpolation functions for the plasma density for every timestep of the simulation.

    Parameters
    ----------
    simulationName : str
        Name of the simulation (same value passed to generate_times_and_functions).
    makeplot : bool
        Make a 2D animation of the density profile.
        Default is False.
    saveplot : bool
        Save the animation as an .mp4 file.
        The animation is stored in- simulationScanDir + f'/{simulationName}/plots'

    Returns
    -------
    interpFuncs : list of functions
        Interpolation functions, one per timestep, parallel to `times`.
    times : np.array
        Time array [s].
    """

    # All simulations are stored in the same directory
    simulationDir = simulationScanDir + simulationName + '/'

    # Try to load the data if it has already been stored
    try:

        print('Trying to load the saved 2D density profile data')

        with open(simulationDir + 'density_interp_data.pkl', 'rb') as loadFile:
            saveData = pickle.load(loadFile)

            # Clip the unphysical density spikes (older saved data is not clipped)
            savedDens = np.clip(saveData['dens'], a_min=None, a_max=maxIonDensity)

            interpFuncs = [generate_single_interpolation(dens, saveData['solrz'], saveData['solzz']) for dens in savedDens]

            times = saveData['times']
    
    except:

        print('No saved 2D density profile data, loading it from the .nc files')

        # Generate a list of the directories that store the data
        filenameList = generate_filename_list(simulationDir)

        # Go over each filename and generate the interpolation functions and get the time array
        interpFuncs = []
        densList = []
        solrz = None
        solzz = None
        times = np.array([])

        endTime = 0

        for i in range(len(filenameList)):

            print(f'Loading {i+1} of {len(filenameList)}')

            try:

                currFuncs, currTimes, currDens, solrz, solzz = generate_interpolation_functions(filenameList[i])
                interpFuncs.extend(currFuncs)

                densList.append(currDens)

                times = np.concatenate([times, currTimes+endTime])
                endTime = times[-1]

            except:

                print(f'Error when loading data from the following directory- \n {filenameList[i]}')
                continue

        # Save the times and the data needed to rebuild the interpolation functions.
        saveData = {
            'dens': np.concatenate(densList, axis=0),
            'solrz': solrz,
            'solzz': solzz,
            'times': times,
        }

        savePath = simulationDir + 'density_interp_data.pkl'
        with open(savePath, 'wb') as saveFile:
            pickle.dump(saveData, saveFile)

        print(f'Saved interpolation data to- \n {savePath}')

    # Drop the CQL3D restart slices
    keep = find_valid_time_slices(times)
    interpFuncs = [interpFuncs[i] for i in np.where(keep)[0]]
    times = times[keep]

    if makeplot:

        # Load the saved data
        with open(simulationDir + 'density_interp_data.pkl', 'rb') as loadFile:
            saveData = pickle.load(loadFile)

            solrz = saveData['solrz']
            solzz = saveData['solzz']
            times = saveData['times']

            # [Time x r x z]
            dens = saveData['dens']

        # Drop the CQL3D restart slices and clip the unphysical density spikes
        keep = find_valid_time_slices(times)
        times = times[keep]
        dens = np.clip(dens[keep], a_min=0, a_max=maxIonDensity)

        import matplotlib.animation as animation

        fig = plt.figure(figsize=(12, 8), tight_layout=True)
        fig.suptitle(simulationName)
        ax = fig.add_subplot(111)

        # Fix the color levels across all timesteps so the colorbar is consistent
        levels = np.linspace(np.min(dens), np.max(dens), 100)

        pltObj = ax.contourf(solzz, solrz, dens[0], levels=levels, cmap='inferno')

        cbar = fig.colorbar(pltObj)
        cbar.set_label(r'Density [m$^{-3}$]')

        ax.set_xlim(0, 0.8)
        ax.set_aspect('equal')

        ax.set_xlabel('Z [m]')
        ax.set_ylabel('R [m]')
        ax.set_title(f'Time = {times[0]*1e3:.4g} ms')

        def update(frame):
            ax.clear()

            ax.contourf(solzz, solrz, dens[frame], levels=levels, cmap='inferno')
            
            ax.set_xlim(0, 0.8)
            ax.set_aspect('equal')

            ax.set_xlabel('Z [m]')
            ax.set_ylabel('R [m]')
            ax.set_title(f'Time = {times[frame]*1e3:.4g} ms')

        anim = animation.FuncAnimation(fig, update, frames=dens.shape[0],
                                        interval=50, blit=False)
        
        # Make a directory to store plots if it does not already exist
        saveDir = simulationDir + 'plots'
        os.makedirs(saveDir, exist_ok=True)

        # Save the animation as an .mp4
        if saveplot:
            anim.save(saveDir+'/density_animation.mp4', writer='ffmpeg', fps=20, dpi=150)
        
        plt.show()

    return interpFuncs, times

def load_detector_dictionary(pickleFilePath):

    with open(pickleFilePath, 'rb') as pickleFile:
        detDictList = pickle.load(pickleFile)

    return detDictList

def single_detector_see_density(detDict, interpFunc, makeplot=False):
    """
    This function calculates the line-integrated density at the detector.
    
    Parameters
    ----------
    detDict : dict
        A dictionary containing the information about the SEE detector, including its line of sight points.
    interpFunc : function
        An interpolation function that takes in (r, z) coordinates (in m) and returns the density at that point. [m^-3]
    makeplot : bool, optional
        Whether to plot the density profile and line of sight. The default is False.

    Returns
    -------
    predictedSeeDensity : float
        Line integrated density along the line-of-sight of the given detector.
    """

    # Get the line of sight points for the detector
    losPoints = detDict['los_rz'] / 1e3 # Convert from mm to m

    # Spacing between points along the line of sight
    point1 = losPoints[:, 0]
    point2 = losPoints[:, 1]
    spacing = np.sqrt((point2[0] - point1[0])**2 + (point2[1] - point1[1])**2)

    # Get the density at each point along the line of sight
    # Define the points in the way that the interpolation function expects (r, z)
    points = np.array([losPoints[0, :], losPoints[1, :]]).T
    densityAlongLos = interpFunc(points)

    # Integrate the line-integrated density along the line of sight to get the predicted SEE density at the detector
    predictedSeeDensity = np.trapezoid(densityAlongLos, dx=spacing)

    return predictedSeeDensity

def synthetic_see_detector(detDictList, interpFunc, makeplot=False):
    """
    Calculate the line-integrated density along the line-of-sight for each detector.

    Parameters
    ----------
    detDictList : list
        List of dictionaries defining the detector parameters.
    interpFunc : function
        An interpolation function that takes in (r, z) coordinates (in m) and returns the density at that point. [m^-3]
    makeplot : bool
        Plot the line-integrated density profile measured by the SEE detectors.

    Returns
    -------
    lineIntegratedDensArr : np.array
        Line-integrated plasma density for each detector [m^-2]
    """

    # Array to store the line-integrated densities
    lineIntegratedDensArr = np.zeros(shape=(len(detDictList)))

    # Go over each detector in the list and calculate the predicted SEE density at each detector
    for i in range(len(detDictList)):
        lineIntegratedDensArr[i] = single_detector_see_density(detDictList[i], interpFunc)

    if makeplot == True:

        # Plot the predicted line integrated density at each detector
        fig = plt.figure(figsize=(12, 8), tight_layout=True)
        ax = fig.add_subplot(111)

        impactParams = [detDict['impact_param_vertical'] for detDict in detDictList]

        ax.scatter(impactParams, lineIntegratedDensArr, c='red', s=200)

        ax.set_ylabel(r'Predicted SEE density [m$^{-2}$]')
        ax.set_xlabel('Impact parameter [mm]')

        plt.show()

    return lineIntegratedDensArr

def time_dependent_see_detector(simulationName, detDictList, makeplot=False, timeDelta=1e-3):
    """
    Run a full synthetic SEE diagnostic on the simulation.

    Parameters
    ----------
    simulationName : str
        Name of the simulation
    detDistList : list
        List of dictionaries with the detector parameters
    makeplot : bool
        Plot the synthetic diagnostic data
    timeDelta : float
        TIme interval between plots of the radial profiles. [s]

    Returns
    -------
    detDictList : list
        List of dictionaries with the synthetic simulation data added to it.
        This function adds the following keys to each dictionary
        ['simulated_signal'] = Calculated line-integrated density associated with the given detector [m^-2]
        ['simulated_signal_time'] = Corresponding time array [s]
    """

    # All simulations are stored in the same directory
    simulationDir = simulationScanDir + simulationName + '/'

    # Load the saved data if it already exists
    try:

        print(f'Trying to load the synthetic detector data for {simulationName}')

        dataObj = np.load(simulationDir + 'synthetic_detector_data.npz')

        syntheticSignal = dataObj['syntheticSignal']
        times = dataObj['times']

    except:

        print('No saved synthetic detector data present, generating it.')

        # Load all the interpolation functions
        interpFuncs, times = generate_times_and_functions(simulationName)

        # Array to store the time dependent SEE signals
        # [Time x Detector Number]
        syntheticSignal = np.zeros(shape=(len(times), len(detDictList)))

        for i in range(len(times)):

            # print(f'Calculating the signal for {times[i]*1e3:.2f}ms')
            syntheticSignal[i] = synthetic_see_detector(detDictList, interpFuncs[i])

        #### Save the data

        np.savez(simulationDir + 'synthetic_detector_data.npz',
                 syntheticSignal = syntheticSignal,
                 times = times)

    # Drop the CQL3D restart slices (older saved data still contains them)
    keep = find_valid_time_slices(times)
    syntheticSignal = syntheticSignal[keep]
    times = times[keep]

    # Put the data into the dictionaries
    for i in range(len(detDictList)):

        detDictList[i]['simulated_signal'] = syntheticSignal[:, i]
        detDictList[i]['simulated_signal_time'] = times

    if makeplot:

        impactParams = np.array([detDict['impact_param_vertical'] for detDict in detDictList])
        sortIdx = np.argsort(impactParams)
        impactParams = impactParams[sortIdx]

        xLim = np.abs(impactParams).max()

        # Color each time point on a colormap
        cmap = plt.get_cmap('viridis', len(times)).colors

        fig = plt.figure(figsize=(10, 10), tight_layout=True)
        fig.suptitle(simulationName)

        # Synthetic detector
        ax1 = fig.add_subplot(211)

        currTime = 0
        for i in range(len(times)):

            # Only plot every timeDelta
            if times[i] - currTime <= timeDelta:
                continue

            currTime = times[i]
            
            ax1.scatter(impactParams, syntheticSignal[i][sortIdx], 
                        color = cmap[i],
                        s = 200)
            
            ax1.plot(impactParams, syntheticSignal[i][sortIdx], 
                     color = cmap[i],
                     linewidth = 2,
                     label = f'{times[i]*1e3:.2f}')
            
        ax1.legend(title='Times [ms]', ncols=2)

        ax1.set_ylabel(r'Predicted SEE density [m$^{-2}$]')
        ax1.set_xlabel('Vertical Impact Parameter [mm]')

        ax1.set_xlim(-xLim, xLim)
        ax1.set_ylim(0, None)

        # Radial density profile
        ax2 = fig.add_subplot(212)

        # Load the density profile data itself
        interpFuncs, _ = generate_times_and_functions(simulationName)

        radialValues = np.linspace(-xLim/1e3, xLim/1e3, 100)
        zValues = np.zeros_like(radialValues)
        points = np.array([np.abs(radialValues), zValues]).T

        currTime = 0
        for i in range(len(times)):

            # Only plot every 0.25ms
            if times[i] - currTime <= timeDelta:
                continue

            currTime = times[i]

            radialDensity = interpFuncs[i](points)

            ax2.plot(radialValues*1e3, radialDensity,
                     linewidth = 2,
                     color = cmap[i])
            
        ax2.set_xlabel('Vertical Impact Parameter [mm]')
        ax2.set_ylabel(r'Radial Density Profile [m$^{-3}$]')

        ax2.set_xlim(-xLim, xLim)
        ax2.set_ylim(0, None)

        plt.show()
            
    return detDictList

def axuv_window_mask(dataObj, expTime, axuvTMin, axuvTMax):
    """
    Find the experimental times of saved data that lie in the requested AXUV time window.

    The data is saved with the window it was built with, so a narrower window can be cut out
    of it rather than regenerated. Every comparison metric reduces over the detectors only, so
    the values at the times that are kept do not depend on the window.

    Parameters
    ----------
    dataObj : NpzFile
        The saved data. Holds 'axuvTMin' and 'axuvTMax' (NaN for no limit), apart from files
        saved before these were recorded.
    expTime : np.array
        1D array of the experimental times of the saved data. [s]
    axuvTMin : float
        Start of the requested window. [s]
        None for no limit.
    axuvTMax : float
        End of the requested window. [s]
        None for no limit.

    Returns
    -------
    keep : np.array
        1D boolean array of the times in expTime that are in the requested window.

    Raises
    ------
    Exception
        If the saved data does not cover the requested window, so that it is regenerated.
    """

    if 'axuvTMin' in dataObj:
        savedTMin = float(dataObj['axuvTMin'])
        savedTMax = float(dataObj['axuvTMax'])
    else:
        # Older files do not record the window, so it is taken from the times. These are the
        # centers of the bins the AXUV data was averaged down into, so are allowed to sit up
        # to one sample inside the window they were built with.
        dt = np.median(np.diff(expTime))
        savedTMin = expTime.min() - dt
        savedTMax = expTime.max() + dt

    # No limit is stored as NaN and passed in as None
    savedTMin = -np.inf if np.isnan(savedTMin) else savedTMin
    savedTMax = np.inf if np.isnan(savedTMax) else savedTMax
    tMin = -np.inf if axuvTMin is None else axuvTMin
    tMax = np.inf if axuvTMax is None else axuvTMax

    if tMin < savedTMin or tMax > savedTMax:
        raise Exception(f'The saved data covers {savedTMin} s to {savedTMax} s, which does not '
                        f'cover the requested window of {tMin} s to {tMax} s')

    return (expTime >= tMin) & (expTime <= tMax)

def time_dependent_see_detector_extended(simulationName, shotnum, detDictList, diodeArrayNum=1,
                                         rateKHz=10.0, tanhSteepness=4.0,
                                         axuvTMin=None, axuvTMax=None, redoAnalysis=False):
    """
    Run the synthetic SEE diagnostic on the simulation extended out to the AXUV plasma radius.

    This is the same diagnostic as time_dependent_see_detector(), but run on the density profile
    built by extend_2d_density_all_times() in extend_cql3d_with_axuv.py, which adds a tanh
    fall-off from the edge of the CQL3D grid out to the plasma radius measured by AXUV. That
    extension depends on the experimental time through the AXUV plasma radius, so the signal now
    depends on both the simulated and the experimental time rather than on the simulated time
    alone.

    The signals are saved to (and loaded from)-
    simulationScanDir + f'{simulationName}/synthetic_detector_data_{shotnum}_extension.npz'
    which is kept separate from the synthetic_detector_data.npz of the unextended simulation.

    Parameters
    ----------
    simulationName : str
        Name of the simulation.
    shotnum : int
        Shot number the AXUV plasma radius is taken from.
    detDictList : list
        List of dictionaries with the detector parameters.
    diodeArrayNum : int
        The diode array the AXUV plasma radius is taken from, i.e. 1 for DIODEARRAY1.
        Default is 1.
    rateKHz : float
        Rate the native AXUV data is averaged down to. [kHz]
        This sets the experimental timebase of the result.
        Default is 10.
    tanhSteepness : float
        Steepness of the tanh fall-off of the extension.
        Default is 4.
    axuvTMin : float
        Start of the experimental time window the AXUV data is trimmed to. [s]
        Default is None, which keeps the data from the start of the shot.
    axuvTMax : float
        End of the experimental time window the AXUV data is trimmed to. [s]
        Default is None, which keeps the data to the end of the shot.
    redoAnalysis : bool
        Force the signals to be recomputed instead of loading the saved ones.
        Default is False.

    Returns
    -------
    syntheticSignal : np.array
        3D array [simTime x expTime x detector] of the line-integrated density. [m^-2]
        The detectors are in the same order as detDictList.
    simTime : np.array
        1D array of the simulation times. [s]
    expTime : np.array
        1D array of the experimental times of the AXUV plasma radius. [s]
    """

    # All simulations are stored in the same directory
    simulationDir = simulationScanDir + simulationName + '/'

    # Kept separate from the unextended synthetic_detector_data.npz
    savePath = simulationDir + f'synthetic_detector_data_{shotnum}_extension.npz'

    # Load the saved data if it already exists
    try:

        if redoAnalysis:
            raise Exception('Forcing redo of the extended synthetic detector data')

        print(f'Trying to load the extended synthetic detector data for {simulationName}')

        dataObj = np.load(savePath)

        simTime = dataObj['simTime']
        expTime = dataObj['expTime']

        # Cut the requested window out of the saved one
        keep = axuv_window_mask(dataObj, expTime, axuvTMin, axuvTMax)

        syntheticSignal = dataObj['syntheticSignal'][:, keep]
        expTime = expTime[keep]

        return syntheticSignal, simTime, expTime

    except Exception as e:

        print(e)
        print('No saved extended synthetic detector data present, generating it.')

    # Imported here rather than at the top of the file because extend_cql3d_with_axuv imports
    # from this module, so importing it at the top would be a circular import
    import cql3d_radial_profiles
    import extend_cql3d_with_axuv as eca

    # Both of those modules keep their own copy of the scan directory, so point them at the
    # one being used here
    eca.simulationScanDir = simulationScanDir
    cql3d_radial_profiles.simulationScanDir = simulationScanDir

    # Everything the extension needs that does not depend on the simulated time. This is what
    # extend_2d_density_all_times() assembles its density profile out of, and it is used here
    # directly so that the full [simTime x expTime x R x Z] profile (which runs to hundreds of
    # MB) does not have to be held in memory just to be line-integrated.
    # The AXUV data is checked for explicitly rather than by catching a FileNotFoundError from
    # build_density_extension(), as that is also raised for a missing simulation file (e.g. a
    # misspelt simulation name), which would then rerun the AXUV script on every call
    if len(eca.axuv_data_files(shotnum, diodeArrayNum)) == 0:

        print(f'No AXUV data present for shot {shotnum}, generating it.')

        # The AXUV script saves its results to the data directory that
        # build_density_extension() loads from
        axuvScriptDir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'axuv_scripts')
        subprocess.run([sys.executable, 'axuv_data_output.py', '-s', f'{shotnum}'],
                       cwd=axuvScriptDir, check=True)

    # redoAnalysis is passed on so that forcing a redo here also rebuilds the cached
    # extension, rather than recomputing the signals from a stale one
    extData = eca.build_density_extension(simulationName, shotnum, diodeArrayNum,
                                          rateKHz=rateKHz, tanhSteepness=tanhSteepness,
                                          tMin=axuvTMin, tMax=axuvTMax,
                                          redoAnalysis=redoAnalysis)

    simTime = extData['times']
    expTime = extData['axuvTimes']
    densSim = extData['densSim']
    solrz = extData['solrz']
    solzz = extData['solzz']
    shapeExt = extData['shapeExt']
    rExtMapped = extData['rExtMapped']
    zGrid = extData['zGrid']

    numRSim = solrz.shape[0]
    numRExt = rExtMapped.shape[0]

    # The mesh the extended profile lives on, i.e. the simulation grid with the flux surfaces
    # of the extension stacked onto the outside of it
    solrzExt = np.concatenate([solrz, rExtMapped], axis=0)
    solzzExt = np.concatenate([solzz, np.tile(zGrid, (numRExt, 1))], axis=0)

    # The line integral and the interpolation onto the lines of sight are both linear in the
    # density at the mesh points, and the mesh is the same at every pair of times. The extended
    # profile is the simulated density (0 on the extension surfaces) plus the extension (0 on
    # the simulated surfaces), and the extension is the same shape at every simulated time
    # scaled by the density at the edge of the simulation grid. The signal is therefore
    #
    #   signal[simTime, expTime] = simSignal[simTime] + edgeDensity[simTime]*extSignal[expTime]
    #
    # which needs one line integration per simulated time and one per experimental time rather
    # than one per pair of them.

    # Signal of the simulated density alone
    simSignal = np.zeros(shape=(len(simTime), len(detDictList)))
    densField = np.zeros(solrzExt.shape)
    for i in range(len(simTime)):

        if i % 50 == 0:
            print(f'Line integrating simulated timestep {i+1} of {len(simTime)}')

        densField[:numRSim] = densSim[i]

        interpFunc = generate_single_interpolation(densField, solrzExt, solzzExt)
        simSignal[i] = synthetic_see_detector(detDictList, interpFunc)

    # Signal of the extension alone, with an edge density of 1. The density is constant along
    # each flux surface of the extension, so the shape is just repeated along z.
    extSignal = np.zeros(shape=(len(expTime), len(detDictList)))
    densField = np.zeros(solrzExt.shape)
    for i in range(len(expTime)):

        if i % 50 == 0:
            print(f'Line integrating experimental timestep {i+1} of {len(expTime)}')

        densField[numRSim:] = shapeExt[i][:, np.newaxis]

        interpFunc = generate_single_interpolation(densField, solrzExt, solzzExt)
        extSignal[i] = synthetic_see_detector(detDictList, interpFunc)

    # Midplane density at the edge of the simulation grid, which the extension is scaled by
    edgeDensity = densSim[:, -1, 0]

    # [simTime x expTime x detector]
    syntheticSignal = (simSignal[:, np.newaxis, :]
                       + edgeDensity[:, np.newaxis, np.newaxis] * extSignal[np.newaxis, :, :])

    #### Save the data

    # The window is saved so that a narrower one can be cut out of this data later. No limit
    # is saved as NaN.
    np.savez(savePath,
             syntheticSignal = syntheticSignal,
             simTime = simTime,
             expTime = expTime,
             axuvTMin = np.nan if axuvTMin is None else axuvTMin,
             axuvTMax = np.nan if axuvTMax is None else axuvTMax)

    print(f'Saved the extended synthetic detector data to- \n {savePath}')

    return syntheticSignal, simTime, expTime

def drop_suffix(detectorsToDrop):
    """
    Filename suffix that records which detectors were discarded from the analysis.

    Parameters
    ----------
    detectorsToDrop : list of int
        Indices (in detDictList) of the discarded detectors.

    Returns
    -------
    suffix : str
        e.g. '_drop9-13-15', or '_dropnone' if no detectors were discarded.
    """

    if len(detectorsToDrop) == 0:
        return '_dropnone'

    return '_drop' + '-'.join(str(i) for i in sorted(set(detectorsToDrop)))

def comparison_filename(simulationName, shotnum, metricName, detectorsToDrop):
    """
    Path the comparison between a shot and a simulation is saved to.

    Parameters
    ----------
    simulationName : str
        Name of the simulation.
    shotnum : int
        Shot number the simulation was compared against.
    metricName : str
        Name of the comparison metric, from cm.metric_name().
    detectorsToDrop : list of int
        Indices (in detDictList) of the detectors discarded from the comparison.

    Returns
    -------
    filename : str
        Path of the saved comparison.
    """

    # The '_extension' suffix keeps these separate from the comparisons made against the
    # unextended simulation, which are on a different experimental timebase. The discarded
    # detectors are in the name so that comparisons made with different ones do not overwrite
    # each other.
    return (simulationScanDir + simulationName
            + f'/shot_comparison/{shotnum}_{metricName}_extension{drop_suffix(detectorsToDrop)}.npz')

def _branch_interpolate(srcRadii, srcDens, srcSigma, targetRadii, radiusTol=0.0):
    """
    Linearly interpolate one branch (upper or lower) of the detector array onto a set of target radii.

    The interpolation is done in radius (|impact parameter|) only, so the weights are the same at every
    timestep and the whole 2D [detector x time] array can be interpolated in one shot.

    Parameters
    ----------
    srcRadii : np.array
        Absolute impact parameters of the detectors on this branch. [m]
    srcDens : np.array
        Line-integrated density of the detectors on this branch. [detector x time] [m^-2]
    srcSigma : np.array
        Uncertainty on the line-integrated density of the detectors on this branch. [detector x time] [m^-2]
    targetRadii : np.array
        Absolute impact parameters at which we want the branch evaluated. [m]
    radiusTol : float
        Distance by which a target radius is allowed to sit outside the branch and still count as covered. [m]
        The branch is held flat over that distance. It is there to catch detectors whose partner on the
        opposite branch is nominally at the same radius but is a fraction of a mm away.
        Default is 0.0.

    Returns
    -------
    densInterp : np.array
        Branch line-integrated density evaluated at targetRadii. [target x time] [m^-2]
    sigmaInterp : np.array
        Branch uncertainty evaluated at targetRadii. [target x time] [m^-2]
    inRange : np.array
        Boolean array flagging the target radii that lie inside the radial coverage of this branch.
        Values outside the coverage are clamped to the edge of the branch and should not be trusted.
    """

    nTime = srcDens.shape[1]

    # A single detector cannot define a profile, so nothing on this branch is usable
    if len(srcRadii) < 2:
        return (np.zeros(shape=(len(targetRadii), nTime)),
                np.zeros(shape=(len(targetRadii), nTime)),
                np.zeros(len(targetRadii), dtype=bool))

    # Sort the branch by radius
    sortIdx = np.argsort(srcRadii)
    srcRadii = srcRadii[sortIdx]
    srcDens = srcDens[sortIdx]
    srcSigma = srcSigma[sortIdx]

    # Bracketing detectors for each target radius
    hiIdx = np.clip(np.searchsorted(srcRadii, targetRadii), 1, len(srcRadii) - 1)
    loIdx = hiIdx - 1

    # Linear interpolation weight of the outer bracketing detector
    weight = (targetRadii - srcRadii[loIdx]) / (srcRadii[hiIdx] - srcRadii[loIdx])
    weight = np.clip(weight, 0, 1)[:, np.newaxis]

    densInterp = (1 - weight) * srcDens[loIdx] + weight * srcDens[hiIdx]

    # Uncertainties of the two bracketing detectors are independent, so they add in quadrature
    sigmaInterp = np.sqrt(((1 - weight) * srcSigma[loIdx])**2 + (weight * srcSigma[hiIdx])**2)

    # Flag the target radii the branch actually covers
    inRange = (targetRadii >= srcRadii[0] - radiusTol) & (targetRadii <= srcRadii[-1] + radiusTol)

    return densInterp, sigmaInterp, inRange

def symmetrize_experimental_data(detDictList, nInnerSkip=4, radiusTol=2e-3):
    """
    Force the experimental line-integrated density to be up-down symmetric.

    The synthetic diagnostic is built on a purely radial CQL3D profile, so it cannot reproduce any
    up-down asymmetry in the data. This function removes that asymmetry from the measurement.

    The detectors are not placed symmetrically about the midplane, so a detector above the midplane
    generally has no partner at the same |impact parameter| below it. Instead of pairing detectors up,
    the upper and lower halves of the array are each treated as a profile in radius (|impact parameter|),
    and the symmetric profile is the average of the two branches interpolated onto a common radius. Each
    detector then takes the value of that symmetric profile at its own radius. The branch interpolation
    only uses radius, so the weights are time independent and the averaging is done for every timestep in
    one vectorised operation.

    Detectors with no data (including the ones discarded by load_experimental_data()) take no part in the
    symmetrization. Detectors are left untouched (and are excluded from the branch interpolation) when:
        - They are one of the nInnerSkip innermost detectors. Their up-down asymmetry comes from the
          viewing geometry, not from the plasma, so symmetrizing them would be wrong.
        - Their radius is outside the radial coverage of the opposite branch, so there is nothing to
          average against.
        - They are outside the time window covered by every detector in the symmetrization set.

    The raw data is kept under 'line_integrated_density_raw' and 'line_integrated_density_sigma_raw', and
    the part of the signal removed by the symmetrization (raw - symmetrized) is stored under
    'line_integrated_density_symmetrization_residual'.

    Parameters
    ----------
    detDictList : list
        List of detector dictionaries, as loaded from the cached experimental data.
    nInnerSkip : int
        Number of innermost detectors (smallest |impact parameter|) left unsymmetrized.
        Default is 4.
    radiusTol : float
        Distance by which a detector is allowed to sit outside the radial coverage of the opposite branch
        and still be symmetrized. [m]
        The opposite branch is held flat over that distance. The detectors are not mirror images of each
        other, so a pair that is meant to be at the same radius can be a fraction of a mm apart. Without
        this the outer detector of such a pair would be dropped.
        Default is 2e-3, which is well below the ~10 mm detector spacing.

    Returns
    -------
    detDictList : list
        The same list, with the symmetrized line-integrated density in 'line_integrated_density'.
    """

    # Detectors that actually have data
    validIdxList = [i for i in range(len(detDictList)) if detDictList[i]['line_integrated_density'] is not None]

    # Keep a copy of the raw data on every detector and default to 'not symmetrized'
    for detDict in detDictList:

        if detDict['line_integrated_density'] is None:
            detDict['line_integrated_density_raw'] = None
            detDict['line_integrated_density_sigma_raw'] = None
            detDict['line_integrated_density_symmetrization_residual'] = None
            detDict['symmetrized'] = False
            continue

        detDict['line_integrated_density'] = np.asarray(detDict['line_integrated_density'], dtype=float)
        detDict['line_integrated_density_sigma'] = np.asarray(detDict['line_integrated_density_sigma'], dtype=float)

        detDict['line_integrated_density_raw'] = detDict['line_integrated_density'].copy()
        detDict['line_integrated_density_sigma_raw'] = detDict['line_integrated_density_sigma'].copy()
        detDict['line_integrated_density_symmetrization_residual'] = np.zeros_like(detDict['line_integrated_density'])
        detDict['symmetrized'] = False

    if len(validIdxList) == 0:
        print('No experimental data to symmetrize')
        return detDictList

    # Detector impact parameters [m]
    impactParams = np.array([detDictList[i]['impact_param_vertical'] / 1e3 for i in validIdxList])

    # Detectors excluded from the symmetrization
    excludedIdxList = set()

    # The innermost detectors are asymmetric because of the geometry, not the plasma
    innerOrder = np.argsort(np.abs(impactParams))
    for k in range(min(nInnerSkip, len(innerOrder))):
        excludedIdxList.add(validIdxList[innerOrder[k]])

    # Detectors we are going to symmetrize
    symIdxList = [i for i in validIdxList if i not in excludedIdxList]

    if len(symIdxList) < 2:
        print('Not enough detectors left to symmetrize the experimental data')
        return detDictList

    symImpactParams = np.array([detDictList[i]['impact_param_vertical'] / 1e3 for i in symIdxList])

    #### Put the detectors we are symmetrizing on a common time axis

    timeArrList = [np.asarray(detDictList[i]['time_arr_slow']) for i in symIdxList]

    # Time window covered by every detector in the symmetrization set
    tStart = max([timeArr[0] for timeArr in timeArrList])
    tStop = min([timeArr[-1] for timeArr in timeArrList])

    if tStop <= tStart:
        print('Detector time axes do not overlap. Skipping the symmetrization.')
        return detDictList

    # Use the best resolved detector inside that window as the common time axis
    windowList = [timeArr[(timeArr >= tStart) & (timeArr <= tStop)] for timeArr in timeArrList]
    commonTimeArr = windowList[int(np.argmax([len(window) for window in windowList]))]

    densArr2D = np.zeros(shape=(len(symIdxList), len(commonTimeArr)))
    sigmaArr2D = np.zeros(shape=(len(symIdxList), len(commonTimeArr)))
    for k in range(len(symIdxList)):

        densArr2D[k] = np.interp(commonTimeArr, timeArrList[k], detDictList[symIdxList[k]]['line_integrated_density_raw'])
        sigmaArr2D[k] = np.interp(commonTimeArr, timeArrList[k], detDictList[symIdxList[k]]['line_integrated_density_sigma_raw'])

    #### Average the two branches of the array in |impact parameter|

    radii = np.abs(symImpactParams)

    upperMask = symImpactParams > 0
    lowerMask = symImpactParams < 0

    upperDens, upperSigma, upperInRange = _branch_interpolate(radii[upperMask], densArr2D[upperMask], sigmaArr2D[upperMask], radii, radiusTol=radiusTol)
    lowerDens, lowerSigma, lowerInRange = _branch_interpolate(radii[lowerMask], densArr2D[lowerMask], sigmaArr2D[lowerMask], radii, radiusTol=radiusTol)

    # A detector can only be symmetrized where both branches have coverage
    bothInRange = upperInRange & lowerInRange

    symDensArr2D = np.where(bothInRange[:, np.newaxis], 0.5 * (upperDens + lowerDens), densArr2D)

    # The two branches are independent measurements, so their uncertainties add in quadrature
    symSigmaArr2D = np.where(bothInRange[:, np.newaxis], 0.5 * np.sqrt(upperSigma**2 + lowerSigma**2), sigmaArr2D)

    #### Put the symmetrized data back on each detector's own time axis

    for k in range(len(symIdxList)):

        if not bothInRange[k]:
            print(f"Detector at {symImpactParams[k]*1e3:.1f} mm has no partner on the opposite branch. Leaving it unsymmetrized.")
            continue

        detDict = detDictList[symIdxList[k]]
        timeArr = timeArrList[k]

        # Outside the common time window there is nothing to average against, so keep the raw data
        inWindow = (timeArr >= commonTimeArr[0]) & (timeArr <= commonTimeArr[-1])

        newDens = detDict['line_integrated_density_raw'].copy()
        newSigma = detDict['line_integrated_density_sigma_raw'].copy()

        newDens[inWindow] = np.interp(timeArr[inWindow], commonTimeArr, symDensArr2D[k])
        newSigma[inWindow] = np.interp(timeArr[inWindow], commonTimeArr, symSigmaArr2D[k])

        detDict['line_integrated_density'] = newDens
        detDict['line_integrated_density_sigma'] = newSigma
        detDict['line_integrated_density_symmetrization_residual'] = detDict['line_integrated_density_raw'] - newDens
        detDict['symmetrized'] = True

    return detDictList

def load_experimental_data(shotnum, makeplot=False, symmetrize=True, nInnerSkip=4, radiusTol=2e-3, detectorsToDrop=None):
    """
    Calculates the experimental data for a given shot number.

    The raw data contains an up-down asymmetry that the synthetic diagnostic cannot reproduce, since it is
    built on a purely radial CQL3D profile. By default the line-integrated density is therefore made
    up-down symmetric before it is returned (see symmetrize_experimental_data). The cached file on disk is
    never modified, only the data held in memory.

    Detectors with bad data are discarded by setting their line-integrated density (and its uncertainty)
    to None, the same as a detector with no signal. This is done before the symmetrization so that a bad
    detector does not corrupt the detectors on the opposite half of the array.

    Parameters
    ----------
    shotnum : int
        Shot number for which we want to calculate the line-integrated plasma density.
    makeplot : bool
        Make a plot of the experimental data
    symmetrize : bool
        Force the line-integrated density to be up-down symmetric.
        Default is True.
    nInnerSkip : int
        Number of innermost detectors left unsymmetrized, since their asymmetry is geometric.
        Default is 4.
    radiusTol : float
        Distance by which a detector is allowed to sit outside the radial coverage of the opposite half of
        the array and still be symmetrized. [m]
        Default is 2e-3.
    detectorsToDrop : list of int
        Indices (in detDictList) of the detectors with bad data, which are discarded from the analysis.
        These are 0-indexed, i.e. detector 6 (no signal) is index 5.
        Default is None, which discards defaultDetectorsToDrop (the railed detector, index 15).

    Returns
    -------
    detDictList : list
        List of dictionaries that contains the detector information AND the experimentally calculated line-integrated plasma density. [m^-2]
    """

    if detectorsToDrop is None:
        detectorsToDrop = defaultDetectorsToDrop

    savename = f'/home/sanwalka/shinethru/data/{shotnum}.pkl'

    # Try to load the data if it already exists
    try:

        print(f'Trying to load the experimental data for shot {shotnum}')

        with open(savename, 'rb') as file:
            detDictList = pickle.load(file)

    except Exception as e:

        print(e)

        print('Experimental data was not calculated. Computing now.')

        # Calculate with plotting
        if makeplot:
            subprocess.run([sys.executable, "experimental_data.py", "-s", f"{shotnum}", "-plot", "True"])

        else:
            subprocess.run([sys.executable, "experimental_data.py", "-s", f"{shotnum}"])

        with open(savename, 'rb') as file:
            detDictList = pickle.load(file)

    # Discard the detectors with bad data
    for i in detectorsToDrop:

        print(f"Discarding detector index {i} ({detDictList[i]['impact_param_vertical']/10:.2f} cm)")

        detDictList[i]['line_integrated_density'] = None
        detDictList[i]['line_integrated_density_sigma'] = None

    # Remove the up-down asymmetry the synthetic diagnostic cannot capture
    if symmetrize:
        detDictList = symmetrize_experimental_data(detDictList, nInnerSkip=nInnerSkip, radiusTol=radiusTol)

    if makeplot:

        # Detector impact parameters [m]
        impactParams = np.zeros(len(detDictList))
        for i in range(len(impactParams)):

            beam_pos = detDictList[i]['impact_param_vertical']
            impactParams[i] = beam_pos / 1e3

        # Get the line integrated densities, the symmetrization residual and the time array for each detector
        densList = []
        densErrList = []
        residualList = []
        timeArr2D = []
        dataPresent = []
        for i in range(len(impactParams)):

            lineIntegratedDens = detDictList[i]['line_integrated_density']

            if lineIntegratedDens is not None:
                densList.append(detDictList[i]['line_integrated_density'])
                densErrList.append(detDictList[i]['line_integrated_density_sigma'])
                residualList.append(detDictList[i].get('line_integrated_density_symmetrization_residual',
                                                       np.zeros_like(lineIntegratedDens)))
                timeArr2D.append(detDictList[i]['time_arr_slow'])
                dataPresent.append(True)
            else:
                dataPresent.append(False)

        # Remove the impact parameter with no data
        impactParams = impactParams[dataPresent]

        # Sort the data based on impactParams
        sortIdx = np.argsort(impactParams)
        impactParams = impactParams[sortIdx]
        timeArr2D = [timeArr2D[i] for i in sortIdx]
        densList = [densList[i] for i in sortIdx]
        densErrList = [densErrList[i] for i in sortIdx]
        residualList = [residualList[i] for i in sortIdx]

        # Put all the data on the same time axis
        minFinalTime = 1e6
        minTimeIdx = 0
        for i in range(len(timeArr2D)):

            finalTime = timeArr2D[i][-1]
            if finalTime <= minFinalTime:
                finalTime = minFinalTime
                minTimeIdx = i

        timeArr = timeArr2D[minTimeIdx]

        densArr2D = np.zeros(shape=(len(densList), len(timeArr)))
        densErrArr2D = np.zeros(shape=(len(densList), len(timeArr)))
        residualArr2D = np.zeros(shape=(len(densList), len(timeArr)))

        for i in range(len(densList)):

            densArr2D[i] = np.interp(timeArr, timeArr2D[i], densList[i])
            densErrArr2D[i] = np.interp(timeArr, timeArr2D[i], densErrList[i])
            residualArr2D[i] = np.interp(timeArr, timeArr2D[i], residualList[i])

        fig = plt.figure(figsize=(12, 12), tight_layout=True)
        axDens = fig.add_subplot(211)
        axRes = fig.add_subplot(212, sharex=axDens)

        fig.suptitle(shotnum)

        timeDelta = 1e-3

        # Color each time point on a colormap
        cmap = plt.get_cmap('viridis', len(timeArr)).colors

        # Plot each timepoint
        currTime = timeArr[0]
        for i in range(len(timeArr)):

            if timeArr[i] - currTime <= timeDelta:
                continue

            currTime = timeArr[i]

            #### Symmetrized line-integrated density
            axDens.errorbar(impactParams*1e2, densArr2D[:, i],
                            yerr = densErrArr2D[:, i],
                            fmt = 'o',
                            ms = 10,
                            color = cmap[i],
                            elinewidth = 5,
                            label = f'{np.round(timeArr[i]*1e3, 1)}')
            axDens.errorbar(impactParams*1e2, densArr2D[:, i],
                            yerr = 3*densErrArr2D[:, i],
                            fmt = 'o',
                            ms = 10,
                            color = cmap[i])
            axDens.plot(impactParams*1e2, densArr2D[:, i],
                        linewidth=2,
                        color=cmap[i])

            #### Residual left behind by the symmetrization
            axRes.plot(impactParams*1e2, residualArr2D[:, i],
                       'o-',
                       ms = 10,
                       linewidth = 2,
                       color = cmap[i])

        axDens.legend(title='Time [ms]', ncols=3)
        axDens.set_ylabel(r'Symmetrized $\int n_p \cdot dl$ [m$^{-2}$]')
        axDens.set_ylim(0, None)

        axRes.axhline(0, color='k', linewidth=1)
        axRes.set_xlabel('Impact Parameter [cm]')
        axRes.set_ylabel(r'Raw $-$ Symmetrized [m$^{-2}$]')

        # Keep the residual centered on zero so the up-down asymmetry is easy to read
        resLim = np.max(np.abs(residualArr2D))*1.1
        if resLim > 0:
            axRes.set_ylim(-resLim, resLim)

        axDens.set_xlim(-np.max(np.abs(impactParams*1e2))*1.1, np.max(np.abs(impactParams*1e2))*1.1)

        plt.show()

    return detDictList

def compare_simulation_and_experiment(simulationName, shotnum, metric=cm.normalized_mean_abs_error, redoAnalysis=False, makeplot=False, saveplot=False, tExpStart=None, tExpStop=None,
                                      diodeArrayNum=1, axuvTMin=None, axuvTMax=None, redoSynthetic=False, detectorsToDrop=None,
                                      annotateRegions=True, steadyStateTol=0.05):
    """
    Compare the plasma density profiles between the CQL3D + KN1D simulation and the experimental result

    The simulation is extended out to the plasma radius measured by AXUV before the synthetic
    diagnostic is run on it (see time_dependent_see_detector_extended()). That extension is only
    defined where AXUV measured a radius, so the comparison is made on the AXUV timebase and the
    experimental data is interpolated onto it.

    Paramters
    ---------
    simulationName : str
        Simulation name we want to compare against.
    shotnum : int
        Shot number we want to compare against.
    metric : function
        Comparison metric from comparison_metrics.py.
        Default is cm.normalized_mean_abs_error.
    redoAnalysis : bool
        Force redo of the comparison even if there is saved data.
        This does not redo the synthetic diagnostic, which is the expensive part and does not
        depend on the metric, so changing metrics does not pay for it again.
        Default is False.
    makeplot : bool
        Plot the comparison.
        Default is False
    saveplot : bool
        Save the plot.
        Default is False
    tExpStart : float
        Start time of the experimental data for plotting. [s]
        Default is None.
    tExpStop : float
        Stop time of the experimental data for plotting. [s]
        Default is None.
    diodeArrayNum : int
        The diode array the AXUV plasma radius of the extension is taken from, i.e. 1 for DIODEARRAY1.
        Default is 1.
    axuvTMin : float
        Start of the experimental time window the AXUV data is trimmed to. [s]
        This sets the start of the experimental timebase of the comparison.
        Default is None, which keeps the data from the start of the shot.
    axuvTMax : float
        End of the experimental time window the AXUV data is trimmed to. [s]
        This sets the end of the experimental timebase of the comparison.
        Default is None, which keeps the data to the end of the shot.
    redoSynthetic : bool
        Force the extended synthetic diagnostic to be recomputed as well. Use this when the
        extension itself changes, e.g. the AXUV data or the shape of the fall-off.
        Default is False.
    detectorsToDrop : list of int
        Indices (in detDictList) of the detectors with bad data, which are left out of the comparison.
        These are 0-indexed, i.e. detector 6 (no signal) is index 5.
        Default is None, which discards defaultDetectorsToDrop (the railed detector, index 15).
    annotateRegions : bool
        With makeplot, also plot the innermost chord vs. time for the simulation and experiment,
        and a copy of the comparison with the transient and steady state regions marked.
        The steady state starts when the innermost chord flat-tops (see steady_state_time()).
        Default is True.
    steadyStateTol : float
        Fractional deviation from the flat-top level of the innermost chord still counted as
        steady state.
        Default is 0.05.

    Returns
    -------
    comparisonArr : np.array
        Comparison between the simulation and experiment.
        [simulation time x experimental time]
    simTimeArr : np.array
        Corresponding simulation time. [s]
    expTimeArr : np.array
        Corresponding experimental time, which is the AXUV timebase. [s]
    """

    # All simulations are stored in the same directory
    simulationDir = simulationScanDir + simulationName + '/'

    # Name of the comparison metric, used to label the saved data and plots
    metricName = cm.metric_name(metric)

    if detectorsToDrop is None:
        detectorsToDrop = defaultDetectorsToDrop

    try:

        if redoAnalysis:
            raise Exception('Forcing redo of the analysis')

        print(f'Trying to load the {metricName} comparison between shot {shotnum} and simulation {simulationName}')

        # Open the comparison file for the given shot
        filename = comparison_filename(simulationName, shotnum, metricName, detectorsToDrop)

        dataObj = np.load(filename)

        simTimeArr = dataObj['simTimeArr']
        expTimeArr = dataObj['expTimeArr']

        # Cut the requested window out of the saved one
        keep = axuv_window_mask(dataObj, expTimeArr, axuvTMin, axuvTMax)

        comparisonArr = dataObj['comparisonArr'][:, keep]
        expTimeArr = expTimeArr[keep]

    except Exception as e:

        print(e)
        print('Comparison data not saved. Generating it.')

        # Load the experimental data, with the bad detectors discarded
        detDictList = load_experimental_data(shotnum, detectorsToDrop=detectorsToDrop)

        # Load the simulation result, extended out to the AXUV plasma radius. The extension
        # changes with the experimental time, so the synthetic signal does too.
        # [simTime x expTime x detector]
        syntheticSignal, simTimeArr, axuvTimeArr = time_dependent_see_detector_extended(
            simulationName, shotnum, detDictList,
            diodeArrayNum = diodeArrayNum,
            axuvTMin = axuvTMin,
            axuvTMax = axuvTMax,
            redoAnalysis = redoSynthetic)

        # Detector impact parameters [m]
        impactParams = np.zeros(len(detDictList))
        for i in range(len(impactParams)):

            beam_pos = detDictList[i]['impact_param_vertical']
            impactParams[i] = beam_pos / 1e3

        #### Put the experimental data into a 2D numpy array

        # Load the experimental data
        expTimeArr = []
        expDataArr = []
        expDataSigmaArr = []
        dataPresent = []
        for i in range(len(impactParams)):

            lineIntegratedDens = detDictList[i]['line_integrated_density']

            if lineIntegratedDens is not None:
                expDataArr.append(detDictList[i]['line_integrated_density'])
                expDataSigmaArr.append(detDictList[i]['line_integrated_density_sigma'])
                expTimeArr.append(detDictList[i]['time_arr_slow'])
                dataPresent.append(True)
            else:
                dataPresent.append(False)

        # The extension is only defined where AXUV measured a plasma radius, so the AXUV
        # timebase is the common time array the experimental data is put onto
        expTimeArrNew = axuvTimeArr

        # np.interp would silently flat-line a detector that does not cover the whole window
        for i in range(len(expTimeArr)):

            if expTimeArr[i].min() > expTimeArrNew.min() or expTimeArr[i].max() < expTimeArrNew.max():
                print(f'Detector {i} does not cover the whole AXUV time window, its data is '
                      'held constant outside the range it does cover')

        # Put all the experimental data on the same timebase
        expDataArrNew = []
        expDataSigmaArrNew = []
        for i in range(len(expDataArr)):

            expDataArrNew.append(np.interp(expTimeArrNew, expTimeArr[i], expDataArr[i]))
            expDataSigmaArrNew.append(np.interp(expTimeArrNew, expTimeArr[i], expDataSigmaArr[i]))

        # Convert to numpy as rename
        expTimeArr = np.array(expTimeArrNew)
        expDataArr = np.array(expDataArrNew)
        expDataSigmaArr = np.array(expDataSigmaArrNew)

        #### Put the simulation data into a 3D numpy array

        # The detector axis is moved to the front so that it lines up with the experimental
        # data and with the detector filtering below
        # [detector x simTime x expTime]
        simDataArr = np.transpose(syntheticSignal, (2, 0, 1))

        # Remove the simulation data from the non-functioning and discarded detectors
        simDataArr = simDataArr[dataPresent]

        # Remove the non-functioning and discarded impact parameters
        impactParams = impactParams[dataPresent]

        # Sort the data based on impactParams
        sortIdx = np.argsort(impactParams)

        impactParams = impactParams[sortIdx]
        simDataArr = simDataArr[sortIdx]
        expDataArr = expDataArr[sortIdx]
        expDataSigmaArr = expDataSigmaArr[sortIdx]

        # Compare every simulation time against every experimental time in one call.
        # The metrics reduce over the first (detector) axis and broadcast over the rest,
        # so the result is [simTime x expTime]. The simulated data already has an experimental
        # time axis because of the extension, so it does not need one adding to it.
        comparisonArr = metric(expDataArr = expDataArr[:, np.newaxis, :],
                               expDataSigmaArr = expDataSigmaArr[:, np.newaxis, :],
                               simDataArr = simDataArr,
                               impactParams = impactParams,
                               expTime = expTimeArr[np.newaxis, :],
                               simTime = simTimeArr[:, np.newaxis])
                
        #### Save the data

        # Make the directory if it does not exist
        os.makedirs(simulationDir + 'shot_comparison', exist_ok=True)

        # Save the data
        filename = comparison_filename(simulationName, shotnum, metricName, detectorsToDrop)

        # The window is saved so that a narrower one can be cut out of this data later. No
        # limit is saved as NaN.
        np.savez(filename,
                 comparisonArr = comparisonArr,
                 simTimeArr = simTimeArr,
                 expTimeArr = expTimeArr,
                 axuvTMin = np.nan if axuvTMin is None else axuvTMin,
                 axuvTMax = np.nan if axuvTMax is None else axuvTMax)
            
    if makeplot:

        # Only look at the data between tExpStart and tExpStop
        if tExpStart != None and tExpStop != None:

            startIdx = np.argmin(np.abs(expTimeArr - tExpStart))
            stopIdx = np.argmin(np.abs(expTimeArr - tExpStop))

            expTimeArr = expTimeArr[startIdx:stopIdx]
            comparisonArr = comparisonArr[:, startIdx:stopIdx]

        saveDir = '/home/sanwalka/shinethru/plots'
        saveStem = saveDir + f'/{shotnum}_vs_{simulationName}_{metricName}_extension{drop_suffix(detectorsToDrop)}'

        if saveplot:
            # Make a directory to store plots if it does not already exist
            os.makedirs(saveDir, exist_ok=True)

        #### Plain comparison

        fig, ax = plot_comparison_contour(comparisonArr, simTimeArr, expTimeArr, simulationName, shotnum)

        if saveplot:
            fig.savefig(saveStem + '.png', dpi=300, bbox_inches='tight')

        if annotateRegions:

            #### Innermost chord vs. time, with the start of the flat-top marked

            ss = steady_state_window(simulationName, shotnum, expTimeArr, simTimeArr,
                                     diodeArrayNum = diodeArrayNum,
                                     axuvTMin = axuvTMin,
                                     axuvTMax = axuvTMax,
                                     detectorsToDrop = detectorsToDrop,
                                     steadyStateTol = steadyStateTol)

            figTrace = plot_innermost_chord_traces(expTimeArr, ss['expSignal'], ss['tExpSteady'],
                                                   simTimeArr, ss['simSignal'], ss['tSimSteady'],
                                                   ss['innerImpactParam'], simulationName, shotnum)

            if saveplot:
                figTrace.savefig(saveDir + f'/{shotnum}_vs_{simulationName}_innermost_chord{drop_suffix(detectorsToDrop)}.png',
                                 dpi=300, bbox_inches='tight')

            #### Comparison with the transient and steady state regions marked

            figRegions, axRegions = plot_comparison_contour(comparisonArr, simTimeArr, expTimeArr, simulationName, shotnum)
            steadyMean = steady_state_average(comparisonArr, simTimeArr, expTimeArr,
                                              ss['tExpSteady'], ss['tSimSteady'], ss['tExpEnd'])
            annotate_steady_state_regions(axRegions, expTimeArr, simTimeArr,
                                          ss['tExpSteady'], ss['tSimSteady'], ss['tExpEnd'],
                                          steadyMean = steadyMean)

            if saveplot:
                figRegions.savefig(saveStem + '_regions.png', dpi=300, bbox_inches='tight')

        plt.show()

    return comparisonArr, simTimeArr, expTimeArr

def plot_comparison_contour(comparisonArr, simTimeArr, expTimeArr, simulationName, shotnum):
    """
    Contour plot of the comparison between a simulation and a shot.

    Parameters
    ----------
    comparisonArr : np.array
        Comparison between the simulation and experiment.
        [simulation time x experimental time]
    simTimeArr : np.array
        Corresponding simulation time. [s]
    expTimeArr : np.array
        Corresponding experimental time. [s]
    simulationName : str
        Name of the simulation, used for the title.
    shotnum : int
        Shot number, used for the title.

    Returns
    -------
    fig : matplotlib.figure.Figure
    ax : matplotlib.axes.Axes
    """

    import matplotlib.ticker as ticker

    # The axes have an equal aspect, so a wide figure only leaves whitespace beside them
    fig = plt.figure(figsize=(8, 6), layout='constrained')
    ax = fig.add_subplot(111)

    X, Y = np.meshgrid(expTimeArr*1e3, simTimeArr*1e3)

    # Define explicit log-spaced levels
    # Ignore any non-finite values (e.g. overflow in the metric)
    finiteArr = comparisonArr[np.isfinite(comparisonArr)]
    vmin = max(1e-5, finiteArr.min())  # Avoid zeros/negatives
    vmax = finiteArr.max()
    logLevels = np.logspace(np.log10(vmin), np.log10(vmax), 100)

    pltObj = ax.contourf(X, Y, comparisonArr,
                        levels = logLevels,
                        locator = ticker.LogLocator(),
                        cmap = 'viridis')

    ax.set_xlabel('Experimental Time [ms]')
    ax.set_ylabel('Simulation Time [ms]')

    ax.set_aspect('equal')

    ax.set_title(comparison_title(simulationName, shotnum))

    cbar = fig.colorbar(pltObj)
    cbar.locator = ticker.LogLocator(base=10.0, numticks=10)
    cbar.update_ticks()
    cbar.set_label("Comparison", rotation=90)

    return fig, ax

def comparison_title(simulationName, shotnum):
    """
    Title of a plot comparing a simulation to a shot.

    The simulation is labelled by its neutral densities, falling back on its name if they
    cannot be parsed out of it.

    Parameters
    ----------
    simulationName : str
        Name of the simulation.
    shotnum : int
        Shot number.

    Returns
    -------
    title : str
    """

    mainVesselDens, gasBoxDens = parse_simulation_name(simulationName)

    if mainVesselDens is not None:
        return (f'{shotnum} vs. \n Main Vessel {density_label(mainVesselDens)}, '
                f'Gas Box {density_label(gasBoxDens)}')

    return f'{shotnum} vs. {simulationName}'

def innermost_chord_traces(simulationName, shotnum, expTimeArr, diodeArrayNum=1, axuvTMin=None, axuvTMax=None,
                           detectorsToDrop=None, expActiveFrac=0.1):
    """
    Experimental and simulated line-integrated density of the innermost working chord vs. time.

    The innermost chord is the one with the smallest |impact parameter| that still has data after
    the bad detectors are discarded.

    The extended synthetic signal depends on both the simulated and the experimental time, through
    the AXUV plasma radius. For the innermost chord that dependence is weak (a few %), so the
    simulated trace is the average over the experimental times in expTimeArr during which the
    experiment is active (see experiment_end_time()).

    Both the experimental data and the extended synthetic signal are loaded from their caches, so
    this is cheap once compare_simulation_and_experiment() has been run.

    Parameters
    ----------
    simulationName : str
        Name of the simulation.
    shotnum : int
        Shot number.
    expTimeArr : np.array
        Experimental times the experimental trace is interpolated onto, and the simulated trace is
        averaged over. [s]
    diodeArrayNum : int
        The diode array the AXUV plasma radius of the extension is taken from.
        Default is 1.
    axuvTMin : float
        Start of the AXUV time window. [s]
        Default is None.
    axuvTMax : float
        End of the AXUV time window. [s]
        Default is None.
    detectorsToDrop : list of int
        Indices (in detDictList) of the discarded detectors.
        Default is None, which discards defaultDetectorsToDrop.
    expActiveFrac : float
        Fraction of its peak the experimental signal has to be above for the experiment to count
        as active (see experiment_end_time()).
        Default is 0.1.

    Returns
    -------
    innerImpactParam : float
        Impact parameter of the innermost working chord. [mm]
    expSignal : np.array
        Experimental line-integrated density on expTimeArr. [m^-2]
    simSignal : np.array
        Simulated line-integrated density on the simulation timebase. [m^-2]
    tExpEnd : float
        Last time in expTimeArr at which the experiment is active. [s]
    """

    if detectorsToDrop is None:
        detectorsToDrop = defaultDetectorsToDrop

    detDictList = load_experimental_data(shotnum, detectorsToDrop=detectorsToDrop)

    # Innermost chord that has data [mm]
    impactParams = np.array([np.abs(detDict['impact_param_vertical']) if detDict['line_integrated_density'] is not None
                             else np.inf for detDict in detDictList])
    innerIdx = np.argmin(impactParams)
    innerDict = detDictList[innerIdx]

    expSignal = np.interp(expTimeArr, innerDict['time_arr_slow'], innerDict['line_integrated_density'])

    tExpEnd = experiment_end_time(expTimeArr, expSignal, frac=expActiveFrac)

    # [simTime x expTime x detector]
    syntheticSignal, _, synthExpTime = time_dependent_see_detector_extended(
        simulationName, shotnum, detDictList,
        diodeArrayNum = diodeArrayNum,
        axuvTMin = axuvTMin,
        axuvTMax = axuvTMax)

    # Average over the experimental times being plotted while the experiment is active. Half a
    # sample of slack is allowed so that floating point differences do not drop the end points.
    dt = np.median(np.diff(synthExpTime)) / 2
    inWindow = (synthExpTime >= expTimeArr.min() - dt) & (synthExpTime <= tExpEnd + dt)
    simSignal = syntheticSignal[:, inWindow, innerIdx].mean(axis=1)

    return innerDict['impact_param_vertical'], expSignal, simSignal, tExpEnd

def experiment_end_time(time, signal, frac=0.1):
    """
    Last time at which the experiment is active.

    When the plasma ends, the innermost chord drops from its flat-top straight to the noise floor
    (~1% of its peak), so the experiment is active up to the last time the signal is above frac
    of its peak. The exact value of frac hardly matters because the drop is so sharp.

    Parameters
    ----------
    time : np.array
        Time array. [s]
    signal : np.array
        Experimental signal of the innermost chord on that time array.
    frac : float
        Fraction of the peak the signal has to be above to count as active.
        Default is 0.1.

    Returns
    -------
    tEnd : float
        Last active time. [s]
    """

    active = np.nonzero(signal >= frac * np.max(signal))[0]

    return time[active[-1]]

def steady_state_window(simulationName, shotnum, expTimeArr, simTimeArr, diodeArrayNum=1, axuvTMin=None, axuvTMax=None,
                        detectorsToDrop=None, steadyStateTol=0.05, verbose=True):
    """
    Find where the simulation and the experiment are each in steady state, using the innermost chord.

    The experiment is only looked at while it is active (up to tExpEnd), so that the time after
    the plasma ends does not count as part of its flat-top.

    Parameters
    ----------
    simulationName : str
        Name of the simulation.
    shotnum : int
        Shot number.
    expTimeArr : np.array
        Experimental times of the comparison. [s]
    simTimeArr : np.array
        Simulation times of the comparison. [s]
    diodeArrayNum, axuvTMin, axuvTMax, detectorsToDrop :
        See compare_simulation_and_experiment().
    steadyStateTol : float
        Fractional deviation from the flat-top level still counted as steady state.
        Default is 0.05.
    verbose : bool
        Print the times found.
        Default is True.

    Returns
    -------
    ss : dict
        'innerImpactParam' : impact parameter of the innermost chord [mm]
        'expSignal'        : experimental trace on expTimeArr [m^-2]
        'simSignal'        : simulated trace on simTimeArr [m^-2]
        'tExpEnd'          : last time the experiment is active [s]
        'tExpSteady'       : start of the experimental steady state [s]
        'tSimSteady'       : start of the simulated steady state [s]
    """

    innerImpactParam, expSignal, simSignal, tExpEnd = innermost_chord_traces(
        simulationName, shotnum, expTimeArr,
        diodeArrayNum = diodeArrayNum,
        axuvTMin = axuvTMin,
        axuvTMax = axuvTMax,
        detectorsToDrop = detectorsToDrop)

    active = expTimeArr <= tExpEnd

    tExpSteady = steady_state_time(expTimeArr[active], expSignal[active], tol=steadyStateTol)
    tSimSteady = steady_state_time(simTimeArr, simSignal, tol=steadyStateTol)

    if verbose:
        print(f'Innermost chord ({innerImpactParam:.2f} mm) reaches steady state at '
              f'{tExpSteady*1e3:.2f} ms in the experiment (active until {tExpEnd*1e3:.2f} ms) '
              f'and {tSimSteady*1e3:.2f} ms in the simulation')

    return {'innerImpactParam': innerImpactParam,
            'expSignal': expSignal,
            'simSignal': simSignal,
            'tExpEnd': tExpEnd,
            'tExpSteady': tExpSteady,
            'tSimSteady': tSimSteady}

def steady_state_average(comparisonArr, simTimeArr, expTimeArr, tExpSteady, tSimSteady, tExpEnd):
    """
    Average of the comparison over the region where both the simulation and experiment are in
    steady state, i.e. simulation time >= tSimSteady and tExpSteady <= experimental time <= tExpEnd.

    Non-finite values (e.g. overflow in the metric) are ignored.

    Parameters
    ----------
    comparisonArr : np.array
        Comparison between the simulation and experiment. [simulation time x experimental time]
    simTimeArr, expTimeArr : np.array
        Corresponding simulation and experimental times. [s]
    tExpSteady, tSimSteady : float
        Start of the experimental and simulated steady state. [s]
    tExpEnd : float
        Last time the experiment is active. [s]

    Returns
    -------
    steadyMean : float
        Average comparison in the steady state region. NaN if the region is empty.
    """

    simIn = simTimeArr >= tSimSteady
    expIn = (expTimeArr >= tExpSteady) & (expTimeArr <= tExpEnd)

    region = comparisonArr[np.ix_(simIn, expIn)]
    region = region[np.isfinite(region)]

    if region.size == 0:
        return np.nan

    return region.mean()

def steady_state_time(time, signal, tol=0.05, tailFraction=0.25):
    """
    Time at which a signal flat-tops.

    The flat-top level is the median of the signal over the last tailFraction of the time window.
    The signal is in steady state from the first time after which it stays within tol of that
    level for the rest of the window, so a noisy flat-top does not reset the clock as long as the
    noise is smaller than tol.

    Parameters
    ----------
    time : np.array
        Time array. [s]
    signal : np.array
        Signal on that time array.
    tol : float
        Fractional deviation from the flat-top level still counted as steady state.
        Default is 0.05.
    tailFraction : float
        Fraction of the window at its end used to estimate the flat-top level.
        Default is 0.25.

    Returns
    -------
    tSteady : float
        Start of the steady state. [s]
        This is time[-1] if the signal never settles.
    """

    tailStart = time[0] + (1 - tailFraction) * (time[-1] - time[0])
    flatTop = np.median(signal[time >= tailStart])

    outside = np.abs(signal - flatTop) > tol * np.abs(flatTop)

    # Always within the band
    if not outside.any():
        return time[0]

    lastOutside = np.nonzero(outside)[0][-1]

    return time[min(lastOutside + 1, len(time) - 1)]

def plot_innermost_chord_traces(expTimeArr, expSignal, tExpSteady, simTimeArr, simSignal, tSimSteady,
                                innerImpactParam, simulationName, shotnum):
    """
    Plot the experimental and simulated innermost chord vs. time, with the start of the steady
    state of each marked by a dashed line.

    Parameters
    ----------
    expTimeArr, simTimeArr : np.array
        Experimental and simulated times. [s]
    expSignal, simSignal : np.array
        Experimental and simulated line-integrated densities. [m^-2]
    tExpSteady, tSimSteady : float
        Start of the steady state of the experiment and simulation. [s]
    innerImpactParam : float
        Impact parameter of the chord. [mm]
    simulationName : str
        Name of the simulation, used for the title.
    shotnum : int
        Shot number, used for the title.

    Returns
    -------
    fig : matplotlib.figure.Figure
    """

    fig = plt.figure(figsize=(10, 6), layout='constrained')
    ax = fig.add_subplot(111)

    simColor = 'tab:blue'
    expColor = 'tab:orange'

    # The dashed lines share the color of their trace, so only the traces go in the legend
    ax.plot(simTimeArr*1e3, simSignal, color=simColor, linewidth=3,
            label=f'Simulation (Steady State = {tSimSteady*1e3:.1f} ms)')
    ax.plot(expTimeArr*1e3, expSignal, color=expColor, linewidth=3,
            label=f'Experiment (Steady State = {tExpSteady*1e3:.1f} ms)')

    ax.axvline(tSimSteady*1e3, color=simColor, linestyle='--', linewidth=2)
    ax.axvline(tExpSteady*1e3, color=expColor, linestyle='--', linewidth=2)

    ax.set_xlabel('Time [ms]')
    ax.set_ylabel(r'$\int n_p \cdot dl$ [m$^{-2}$]')
    ax.set_ylim(0, None)

    ax.text(0.03, 0.95, f'Impact Parameter = {innerImpactParam/10:.2f} cm',
            transform = ax.transAxes,
            ha = 'left',
            va = 'top',
            bbox = dict(boxstyle='round', facecolor='w', edgecolor='0.6'))

    ax.set_title(comparison_title(simulationName, shotnum))
    ax.legend(loc='lower right')

    return fig

def annotate_steady_state_regions(ax, expTimeArr, simTimeArr, tExpSteady, tSimSteady, tExpEnd=None, steadyMean=None):
    """
    Mark the transient and steady state regions on a comparison contour plot.

    The plot is split at the start of the steady state of the experiment (x) and of the
    simulation (y) into four regions. The three where either one is still transient are dimmed
    and outlined, leaving the steady state region, where the comparison is meaningful, as is.
    Any time after the experiment ends is dimmed further and marked as such.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes of the contour plot from plot_comparison_contour().
    expTimeArr, simTimeArr : np.array
        Experimental and simulated times of the plot. [s]
    tExpSteady, tSimSteady : float
        Start of the steady state of the experiment and simulation. [s]
    tExpEnd : float
        Last time the experiment is active. [s]
        Default is None, which is the end of expTimeArr.
    steadyMean : float
        Average comparison in the steady state region, added to its label.
        Default is None, which leaves it off.

    Returns
    -------
    None
    """

    from matplotlib.patches import Rectangle
    import matplotlib.patheffects as pe

    xMin, xMax = expTimeArr.min()*1e3, expTimeArr.max()*1e3
    yMin, yMax = simTimeArr.min()*1e3, simTimeArr.max()*1e3
    xSS, ySS = tExpSteady*1e3, tSimSteady*1e3
    xEnd = xMax if tExpEnd is None else min(tExpEnd*1e3, xMax)

    outlineColor = '#f0134d'

    steadyLabel = 'Steady State\nRegion'
    if steadyMean is not None and np.isfinite(steadyMean):
        steadyLabel += f'\nMean = {steadyMean:.3g}'

    # Time after the experiment ends, dimmed more heavily than the transient regions
    if xEnd < xMax:
        ax.add_patch(Rectangle((xEnd, yMin), xMax - xEnd, yMax - yMin,
                               facecolor = 'k',
                               alpha = 0.7,
                               edgecolor = 'none',
                               zorder = 2))
        ax.text((xEnd + xMax) / 2, (yMin + yMax) / 2, 'Experiment\nEnded',
                color = 'w',
                fontsize = 14,
                ha = 'center',
                va = 'center',
                rotation = 270 if (yMax - yMin) > (xMax - xEnd) else 0,
                zorder = 4,
                path_effects = [pe.withStroke(linewidth=2, foreground='k')])

    # (x0, x1, y0, y1, label, highlighted)
    regions = [(xMin, xSS,  yMin, ySS,  'Transient\nSim. & Exp.', True),
               (xSS,  xEnd, yMin, ySS,  'Transient\nSimulation', True),
               (xMin, xSS,  ySS,  yMax, 'Transient\nExperiment', True),
               (xSS,  xEnd, ySS,  yMax, steadyLabel,             False)]

    for x0, x1, y0, y1, label, highlighted in regions:

        width = x1 - x0
        height = y1 - y0

        # A region is empty if the steady state starts at the edge of the window
        if width <= 0 or height <= 0:
            continue

        if highlighted:

            # Dim the transient region
            ax.add_patch(Rectangle((x0, y0), width, height,
                                   facecolor = 'k',
                                   alpha = 0.45,
                                   edgecolor = 'none',
                                   zorder = 2))

            # Outline it. Not clipped, so the outline is not cut in half along the axes edges.
            ax.add_patch(Rectangle((x0, y0), width, height,
                                   facecolor = 'none',
                                   edgecolor = outlineColor,
                                   linewidth = 3,
                                   zorder = 3,
                                   clip_on = False))

        # Write the label along the long side of the region
        ax.text((x0 + x1) / 2, (y0 + y1) / 2, label,
                color = 'w',
                fontsize = 14,
                ha = 'center',
                va = 'center',
                rotation = 270 if height > width else 0,
                zorder = 4,
                path_effects = [pe.withStroke(linewidth=2, foreground='k')])

    return

def parse_simulation_name(simulationName):
    """
    Extract the main vessel and gas box neutral densities from a simulation name.

    The simulation names follow the format
    nneut_XXX_gb_YYY_NBI_800kW_ECH_0kW_ionDrrOn
    where XXX is the main vessel neutral density and YYY is the gas box neutral
    density.

    Parameters
    ----------
    simulationName : str
        Name of the simulation.

    Returns
    -------
    mainVesselDens : float
        Main vessel neutral density. [m^-3]
        None if the name could not be parsed.
    gasBoxDens : float
        Gas box neutral density. [m^-3]
        None if the name could not be parsed.
    """

    import re

    match = re.search(r'nneut_([0-9.]+e[+-]?[0-9]+)_gb_([0-9.]+e[+-]?[0-9]+)', simulationName)

    if match is None:
        return None, None

    mainVesselDens = float(match.group(1))
    gasBoxDens = float(match.group(2))

    return mainVesselDens, gasBoxDens

def density_label(dens, units=True):
    """
    Make a nice LaTeX label out of a neutral density value.

    Parameters
    ----------
    dens : float
        Neutral density. [m^-3]
    units : bool
        Append the units to the label.
        Default is True.

    Returns
    -------
    label : str
        Label of the density.
    """

    exponent = int(np.floor(np.log10(dens)))
    mantissa = dens / 10**exponent

    # Drop the trailing '.0' for integer mantissas
    if np.isclose(mantissa, round(mantissa)):
        mantissaStr = f'{int(round(mantissa))}'
    else:
        mantissaStr = f'{mantissa:.1f}'

    if units:
        label = rf'${mantissaStr}\times10^{{{exponent}}}\,\mathrm{{m^{{-3}}}}$'
    else:
        label = rf'${mantissaStr}\times10^{{{exponent}}}$'

    return label

def plot_simulation_scan_panel(shotnum, metric=cm.normalized_mean_abs_error, simNameList=None, tExpStart=None, tExpStop=None, vmin=None, vmax=None, saveplot=False,
                               detectorsToDrop=None):
    """
    Make a panel plot of the comparison between the experiment and every
    simulation in the scan.

    The columns are the gas box neutral density and the rows are the main
    vessel neutral density (both increasing). All the sub-plots share the same
    colorbar so that they can be compared directly.

    This function only reads the pre-computed comparison data stored in
    simulationScanDir + '{simulationName}/shot_comparison/{shotnum}_{metricName}_extension.npz'.

    Parameters
    ----------
    shotnum : int
        Shot number the simulations were compared against.
    metric : function
        Comparison metric from comparison_metrics.py that the data was computed with.
        Default is cm.normalized_mean_abs_error.
    simNameList : list of str
        Simulations to include in the plot.
        Default is None, in which case every simulation in simulationScanDir is used.
    tExpStart : float
        Start time of the experimental data for plotting. [s]
        Default is None.
    tExpStop : float
        Stop time of the experimental data for plotting. [s]
        Default is None.
    vmin : float
        Lower limit of the shared colorbar.
        Default is None, in which case it is taken from the data.
    vmax : float
        Upper limit of the shared colorbar.
        Default is None, in which case it is taken from the data.
    saveplot : bool
        Save the plot in /home/sanwalka/shinethru/plots/.
        Default is False.
    detectorsToDrop : list of int
        Indices (in detDictList) of the detectors that were discarded when the comparison data was computed.
        Default is None, which is defaultDetectorsToDrop (the railed detector, index 15).

    Returns
    -------
    None
    """

    import matplotlib.ticker as ticker
    from matplotlib.colors import LogNorm

    if detectorsToDrop is None:
        detectorsToDrop = defaultDetectorsToDrop

    # Find all the simulation names
    if simNameList is None:
        simNameList = find_simulation_names()

    # Name of the comparison metric, used to find the saved data and label the plot
    metricName = cm.metric_name(metric)

    # =========================================================================
    # Load all the pre-computed comparison data
    # =========================================================================

    # Dictionary of the comparison data keyed by (mainVesselDens, gasBoxDens)
    dataDict = {}

    for simulationName in simNameList:

        mainVesselDens, gasBoxDens = parse_simulation_name(simulationName)

        if mainVesselDens is None:
            print(f'Could not parse the neutral densities from {simulationName}. Skipping it.')
            continue

        filename = comparison_filename(simulationName, shotnum, metricName, detectorsToDrop)

        if not os.path.isfile(filename):
            print(f'No comparison data for {simulationName}. Skipping it.')
            continue

        dataObj = np.load(filename)

        comparisonArr = dataObj['comparisonArr']
        simTimeArr = dataObj['simTimeArr']
        expTimeArr = dataObj['expTimeArr']

        # Only look at the data between tExpStart and tExpStop
        if tExpStart != None and tExpStop != None:

            startIdx = np.argmin(np.abs(expTimeArr - tExpStart))
            stopIdx = np.argmin(np.abs(expTimeArr - tExpStop))

            expTimeArr = expTimeArr[startIdx:stopIdx]
            comparisonArr = comparisonArr[:, startIdx:stopIdx]

        dataDict[(mainVesselDens, gasBoxDens)] = (comparisonArr, simTimeArr, expTimeArr, simulationName)

    if len(dataDict) == 0:
        print(f'No pre-computed {metricName} comparison data found for shot {shotnum}.')
        return

    # =========================================================================
    # Set up the grid of the panel plot
    # =========================================================================

    # Unique densities, in increasing order
    mainVesselDensArr = np.array(sorted(set([key[0] for key in dataDict.keys()])))
    gasBoxDensArr = np.array(sorted(set([key[1] for key in dataDict.keys()])))

    nRows = len(mainVesselDensArr)
    nCols = len(gasBoxDensArr)

    # =========================================================================
    # Shared color scale across every sub-plot
    # =========================================================================

    # Ignore any non-finite values (e.g. overflow in the metric) when setting the color scale
    finiteArrs = [arr[np.isfinite(arr)] for arr, _, _, _ in dataDict.values()]

    if vmin is None:
        # Smallest positive value across all the simulations
        vmin = np.min([arr[arr > 0].min() for arr in finiteArrs if np.any(arr > 0)])
        vmin = max(1e-5, vmin)
    if vmax is None:
        vmax = np.max([arr.max() for arr in finiteArrs if arr.size > 0])

    # Common set of log-spaced levels so every panel uses the same colors
    logLevels = np.logspace(np.log10(vmin), np.log10(vmax), 100)
    norm = LogNorm(vmin=vmin, vmax=vmax)

    # =========================================================================
    # Make the plot
    # =========================================================================

    # Smaller fonts since there are a lot of sub-plots
    with plt.rc_context({'font.size': 10}):

        fig, axs = plt.subplots(nRows, nCols,
                                figsize = (4*nCols, 3.2*nRows),
                                squeeze = False,
                                sharex = True)

        pltObj = None

        for i in range(nRows):
            for j in range(nCols):

                ax = axs[i, j]

                key = (mainVesselDensArr[i], gasBoxDensArr[j])

                if key not in dataDict:
                    # No data for this combination of densities
                    ax.set_axis_off()
                    continue

                comparisonArr, simTimeArr, expTimeArr, simulationName = dataDict[key]

                X, Y = np.meshgrid(expTimeArr*1e3, simTimeArr*1e3)

                pltObj = ax.contourf(X, Y, np.clip(comparisonArr, vmin, vmax),
                                     levels = logLevels,
                                     norm = norm,
                                     cmap = 'viridis')

                # Only label the outer axes
                if i == nRows-1:
                    ax.set_xlabel('Experimental Time [ms]')
                if j == 0:
                    ax.set_ylabel('Simulation Time [ms]')

        fig.tight_layout(rect=[0.04, 0, 0.92, 0.97])

        # The grid cell each sub-plot was given by tight_layout(). The sub-plots are resized
        # within their cells below, so everything else is placed relative to the cells.
        cells = [[axs[i, j].get_position() for j in range(nCols)] for i in range(nRows)]

        figWidthIn, figHeightIn = fig.get_size_inches()

        # Every sub-plot uses the same scale [in/ms] on both axes, so that the height of each
        # one shows how long that simulation ran for. The scale is the largest one at which
        # the longest simulation still fits in its cell.
        expSpan = max(np.ptp(expTimeArr) for _, _, expTimeArr, _ in dataDict.values()) * 1e3
        simSpan = max(np.ptp(simTimeArr) for _, simTimeArr, _, _ in dataDict.values()) * 1e3
        scale = min(min(cell.width for row in cells for cell in row) * figWidthIn / expSpan,
                    min(cell.height for row in cells for cell in row) * figHeightIn / simSpan)

        for i in range(nRows):
            for j in range(nCols):

                key = (mainVesselDensArr[i], gasBoxDensArr[j])

                if key not in dataDict:
                    continue

                _, simTimeArr, expTimeArr, _ = dataDict[key]

                axWidth = scale * np.ptp(expTimeArr) * 1e3 / figWidthIn
                axHeight = scale * np.ptp(simTimeArr) * 1e3 / figHeightIn

                # Centered horizontally and sat on the bottom of the cell, so that every
                # simulation starts from the same baseline
                cell = cells[i][j]
                axs[i, j].set_position([cell.x0 + 0.5*(cell.width - axWidth), cell.y0,
                                        axWidth, axHeight])

                axs[i, j].set_xlim(expTimeArr.min()*1e3, expTimeArr.max()*1e3)
                axs[i, j].set_ylim(simTimeArr.min()*1e3, simTimeArr.max()*1e3)

        # Offsets from the grid in points, converted to figure fractions. Figure text is used
        # rather than annotations so that bbox_inches='tight' keeps it in the saved image.
        figWidthPts, figHeightPts = 72 * figWidthIn, 72 * figHeightIn

        # Label the rows and columns with the neutral densities. The units are in the
        # row and column titles, so they are left off the individual labels.
        for j in range(nCols):
            fig.text(0.5*(cells[0][j].x0 + cells[0][j].x1), cells[0][j].y1 + 10/figHeightPts,
                     density_label(gasBoxDensArr[j], units=False),
                     ha = 'center', va = 'bottom', fontsize = 24)
        for i in range(nRows):
            fig.text(cells[i][0].x0 - 60/figWidthPts, 0.5*(cells[i][0].y0 + cells[i][0].y1),
                     density_label(mainVesselDensArr[i], units=False),
                     ha = 'right', va = 'center', fontsize = 24, rotation = 90)

        # The titles are centered on the grid of sub-plots
        topPos = cells[0][0]
        gridCenterX = 0.5 * (topPos.x0 + cells[0][-1].x1)
        gridCenterY = 0.5 * (cells[-1][0].y0 + topPos.y1)

        # Column title, above the column labels
        fig.text(gridCenterX, topPos.y1 + 50/figHeightPts,
                 r'Gas Box Density [$\mathrm{m^{-3}}$]',
                 ha = 'center', va = 'bottom', fontsize = 26)

        # Row title, to the left of the row labels
        fig.text(topPos.x0 - 100/figWidthPts, gridCenterY,
                 r'Main Vessel Density [$\mathrm{m^{-3}}$]',
                 ha = 'right', va = 'center', fontsize = 26, rotation = 90)

        # Figure title, above the column title
        fig.text(gridCenterX, topPos.y1 + 95/figHeightPts,
                 f'{shotnum} vs. Simulations using {metricName}',
                 ha = 'center', va = 'bottom', fontsize = 30)

        # Single shared colorbar for all the sub-plots
        if pltObj is not None:

            cbarAx = fig.add_axes([0.94, 0.1, 0.015, 0.8])

            cbar = fig.colorbar(pltObj, cax=cbarAx)
            cbar.locator = ticker.LogLocator(base=10.0, numticks=10)
            cbar.update_ticks()
            cbar.ax.tick_params(labelsize=20)
            # The metric is named in the figure title
            cbar.set_label('Comparison', rotation=90, fontsize=24)

        if saveplot:

            # Make a directory to store plots if it does not already exist
            saveDir = '/home/sanwalka/shinethru/plots'
            os.makedirs(saveDir, exist_ok=True)

            # The '_extension' suffix keeps this separate from the panel plot of the
            # unextended simulations
            print(f'Saving the panel plot to {saveDir}/{shotnum}_scan_panel_{metricName}_extension{drop_suffix(detectorsToDrop)}.png')
            # The titles sit outside the area tight_layout() arranges, so the saved image is
            # cropped to include them
            plt.savefig(saveDir + f'/{shotnum}_scan_panel_{metricName}_extension{drop_suffix(detectorsToDrop)}.png', dpi=300,
                        bbox_inches='tight')

        plt.show()

    return

def metric_label(metricName):
    """
    LaTeX label of a comparison metric for plot titles.

    Parameters
    ----------
    metricName : str
        Name of the metric, from cm.metric_name().

    Returns
    -------
    label : str
        The LaTeX label if the metric has one, otherwise metricName unchanged.
    """

    labels = {'normalized_mean_abs_error': r'$\mathcal{M}_{\mathrm{NMAE}}$'}

    return labels.get(metricName, metricName)

def plot_steady_state_scan(shotnum, metric=cm.normalized_mean_abs_error, simNameList=None, diodeArrayNum=1, axuvTMin=None, axuvTMax=None,
                           detectorsToDrop=None, steadyStateTol=0.05, saveplot=False):
    """
    Contour plot of the steady state comparison over the whole simulation scan.

    For each simulation the comparison is averaged over the region where both the simulation and
    the experiment are in steady state (see steady_state_window() and steady_state_average()),
    which reduces it to a single number. That number is then plotted against the gas box (x) and
    main vessel (y) neutral densities.

    The comparison is loaded through compare_simulation_and_experiment(), so it is computed if it
    is not already cached.

    Parameters
    ----------
    shotnum : int
        Shot number the simulations are compared against.
    metric : function
        Comparison metric from comparison_metrics.py.
        Default is cm.normalized_mean_abs_error.
    simNameList : list of str
        Simulations to include.
        Default is None, in which case every simulation in simulationScanDir is used.
    diodeArrayNum, axuvTMin, axuvTMax, detectorsToDrop :
        See compare_simulation_and_experiment().
    steadyStateTol : float
        Fractional deviation from the flat-top level of the innermost chord still counted as
        steady state.
        Default is 0.05.
    saveplot : bool
        Save the plot in /home/sanwalka/shinethru/plots/.
        Default is False.

    Returns
    -------
    mainVesselDensArr : np.array
        Main vessel neutral densities of the scan (rows). [m^-3]
    gasBoxDensArr : np.array
        Gas box neutral densities of the scan (columns). [m^-3]
    steadyMeanArr : np.array
        Steady state average comparison [mainVesselDens x gasBoxDens]. NaN where there is no data.
    """

    import matplotlib.ticker as ticker
    from matplotlib.colors import LogNorm

    if detectorsToDrop is None:
        detectorsToDrop = defaultDetectorsToDrop

    if simNameList is None:
        simNameList = find_simulation_names()

    metricName = cm.metric_name(metric)

    #### Steady state average of every simulation

    # Keyed by (mainVesselDens, gasBoxDens)
    steadyMeanDict = {}

    for simulationName in simNameList:

        mainVesselDens, gasBoxDens = parse_simulation_name(simulationName)

        if mainVesselDens is None:
            print(f'Could not parse the neutral densities from {simulationName}. Skipping it.')
            continue

        comparisonArr, simTimeArr, expTimeArr = compare_simulation_and_experiment(
            simulationName, shotnum,
            metric = metric,
            diodeArrayNum = diodeArrayNum,
            axuvTMin = axuvTMin,
            axuvTMax = axuvTMax,
            detectorsToDrop = detectorsToDrop)

        ss = steady_state_window(simulationName, shotnum, expTimeArr, simTimeArr,
                                 diodeArrayNum = diodeArrayNum,
                                 axuvTMin = axuvTMin,
                                 axuvTMax = axuvTMax,
                                 detectorsToDrop = detectorsToDrop,
                                 steadyStateTol = steadyStateTol)

        # A simulation that never flat-tops (e.g. one that stopped early) has no steady state to
        # compare, so it is left out rather than represented by its last time slice
        if ss['tSimSteady'] >= simTimeArr[-1]:
            print(f'{simulationName} (ran to {simTimeArr[-1]*1e3:.2f} ms) never reaches steady state. Leaving it out.')
            steadyMeanDict[(mainVesselDens, gasBoxDens)] = np.nan
            continue

        steadyMeanDict[(mainVesselDens, gasBoxDens)] = steady_state_average(
            comparisonArr, simTimeArr, expTimeArr, ss['tExpSteady'], ss['tSimSteady'], ss['tExpEnd'])

    if len(steadyMeanDict) == 0:
        print(f'No {metricName} comparison data found for shot {shotnum}.')
        return None, None, None

    # Unique densities, in increasing order
    mainVesselDensArr = np.array(sorted(set(key[0] for key in steadyMeanDict)))
    gasBoxDensArr = np.array(sorted(set(key[1] for key in steadyMeanDict)))

    # [mainVesselDens x gasBoxDens]
    steadyMeanArr = np.full((len(mainVesselDensArr), len(gasBoxDensArr)), np.nan)
    for (mainVesselDens, gasBoxDens), value in steadyMeanDict.items():
        steadyMeanArr[np.searchsorted(mainVesselDensArr, mainVesselDens),
                      np.searchsorted(gasBoxDensArr, gasBoxDens)] = value

    #### Make the plot

    # Each simulation is drawn as an equal square, so the squares sit on the index of each
    # density in the scan and the ticks are labelled with the densities themselves
    X, Y = np.meshgrid(np.arange(len(gasBoxDensArr)), np.arange(len(mainVesselDensArr)))

    plotArr = np.ma.masked_invalid(steadyMeanArr)
    plotArr = np.ma.masked_less_equal(plotArr, 0)

    # Square figure, as the axes have an equal aspect and a wide figure leaves the colorbar
    # detached from them
    fig = plt.figure(figsize=(8.5, 8), layout='constrained')
    ax = fig.add_subplot(111)

    # Simulations without a steady state are left as grey squares
    ax.set_facecolor('0.85')

    # The squares are centred on each simulation, so their edges sit half way between them
    xEdges = np.arange(len(gasBoxDensArr) + 1) - 0.5
    yEdges = np.arange(len(mainVesselDensArr) + 1) - 0.5

    # The bottom of the colorbar is taken down to the decade below the data, so that the
    # colorbar always has at least one labelled decade below the best match
    vmin = 10**np.floor(np.log10(plotArr.min()))
    vmax = plotArr.max()

    pltObj = ax.pcolormesh(xEdges, yEdges, plotArr,
                           norm = LogNorm(vmin=vmin, vmax=vmax),
                           cmap = 'viridis',
                           edgecolors = 'w',
                           linewidth = 1)

    ax.set_aspect('equal')

    # Simulations without a steady state
    if plotArr.mask.any():
        ax.scatter(X[plotArr.mask], Y[plotArr.mask], marker='x', color='0.4', s=120, linewidths=2, zorder=3,
                   label='No steady state')

    # Best match. Lower is better for every metric apart from the scale factor, where 1 is.
    if metricName.startswith('best_fit_scale_factor'):
        bestIdx = np.unravel_index(np.ma.argmin(np.abs(np.log(plotArr))), plotArr.shape)
    else:
        bestIdx = np.unravel_index(np.ma.argmin(plotArr), plotArr.shape)

    ax.scatter(X[bestIdx], Y[bestIdx], marker='*', color='r', edgecolor='k', s=500, zorder=4,
               label = (f'Best: Main Vessel {density_label(mainVesselDensArr[bestIdx[0]], units=False)}, '
                        f'Gas Box {density_label(gasBoxDensArr[bestIdx[1]], units=False)}'))

    print(f'Best steady state match for shot {shotnum} ({metricName}): '
          f'main vessel {mainVesselDensArr[bestIdx[0]]:.1e} m^-3, gas box {gasBoxDensArr[bestIdx[1]]:.1e} m^-3, '
          f'value {steadyMeanArr[bestIdx]:.3g}')

    # Rotated so the labels of neighbouring squares do not run into each other
    ax.set_xticks(np.arange(len(gasBoxDensArr)), [density_label(d, units=False) for d in gasBoxDensArr],
                  rotation=45, ha='right', rotation_mode='anchor')
    ax.set_yticks(np.arange(len(mainVesselDensArr)), [density_label(d, units=False) for d in mainVesselDensArr])

    ax.set_xlabel(r'Gas Box Density [$\mathrm{m^{-3}}$]')
    ax.set_ylabel(r'Main Vessel Density [$\mathrm{m^{-3}}$]')
    ax.set_title(f'{shotnum} Steady State vs. Simulations\nusing {metric_label(metricName)}')

    # Below everything else, so it does not run into the x-axis label
    fig.legend(loc='outside lower center', frameon=False)

    # Same log colorbar as compare_simulation_and_experiment(). It is placed against the axes
    # so that it is the same height as the grid of squares.
    cbar = fig.colorbar(pltObj, cax=ax.inset_axes([1.04, 0, 0.05, 1]))
    cbar.locator = ticker.LogLocator(base=10.0, numticks=10)
    cbar.update_ticks()
    cbar.set_label('Steady State Comparison', rotation=90)

    if saveplot:

        saveDir = '/home/sanwalka/shinethru/plots'
        os.makedirs(saveDir, exist_ok=True)

        savePath = saveDir + f'/{shotnum}_scan_steady_state_{metricName}_extension{drop_suffix(detectorsToDrop)}.png'
        print(f'Saving the steady state scan plot to {savePath}')
        fig.savefig(savePath, dpi=300, bbox_inches='tight')

    plt.show()

    return mainVesselDensArr, gasBoxDensArr, steadyMeanArr

def compare_all_simulations(shotnum, metricList=None, makeIndividualPlots=True, makePanelPlot=True, redoAnalysis=False,
                            diodeArrayNum=1, axuvTMin=None, axuvTMax=None, redoSynthetic=False, detectorsToDrop=None,
                            makeSteadyStatePlot=True, steadyStateTol=0.05):
    """
    Compare a given shot against every simulation in the scan directory, using every comparison metric.

    Parameters
    ----------
    shotnum : int
        Shot number we want to compare against.
    metricList : list of functions
        Comparison metrics from comparison_metrics.py.
        Default is None, in which case every metric in cm.METRICS is used.
    makeIndividualPlots : bool
        Make (and save) the individual comparison plot for each simulation and metric.
        Default is True.
    makePanelPlot : bool
        Make the panel plot of the whole scan for each metric once all the data is computed.
        Default is True.
    redoAnalysis : bool
        Force the comparison to be recomputed for every simulation instead of loading the cached .npz files.
        Use this whenever something upstream of the comparison changes, e.g. the experimental data
        processing or a comparison metric, since the cached files are then stale.
        Default is False.
    diodeArrayNum : int
        The diode array the AXUV plasma radius of the extension is taken from, i.e. 1 for DIODEARRAY1.
        Default is 1.
    axuvTMin : float
        Start of the experimental time window the AXUV data is trimmed to. [s]
        Default is None, which keeps the data from the start of the shot.
    axuvTMax : float
        End of the experimental time window the AXUV data is trimmed to. [s]
        Default is None, which keeps the data to the end of the shot.
    redoSynthetic : bool
        Force the extended synthetic diagnostic to be recomputed for every simulation.
        This is only done for the first metric, as the synthetic data does not depend on it.
        Default is False.
    detectorsToDrop : list of int
        Indices (in detDictList) of the detectors with bad data, which are left out of the comparison,
        e.g. [9, 13, 15] for the detectors at -5.24 cm, 0.55 cm and -13.68 cm.
        These are 0-indexed, i.e. detector 6 (no signal) is index 5.
        Default is None, which discards defaultDetectorsToDrop (the railed detector, index 15).
        The comparisons are saved separately for each set of discarded detectors.
    makeSteadyStatePlot : bool
        Also make the contour plot of the steady state average comparison over the scan for each
        metric (see plot_steady_state_scan()).
        Default is True.
    steadyStateTol : float
        Fractional deviation from the flat-top level of the innermost chord still counted as
        steady state.
        Default is 0.05.

    Returns
    -------
    None
    """

    # Use every metric by default
    if metricList is None:
        metricList = cm.METRICS

    # Find all the simulation names
    simNameList = find_simulation_names()

    for metricIdx, metric in enumerate(metricList):

        print(f'Using the comparison metric {cm.metric_name(metric)}')

        # Go over all the simulations and compare vs. experiment
        for i in range(len(simNameList)):

            print(f'Comparing vs. {simNameList[i]}')

            _, _, _ = compare_simulation_and_experiment(simNameList[i], shotnum,
                                                        metric = metric,
                                                        redoAnalysis = redoAnalysis,
                                                        makeplot = makeIndividualPlots,
                                                        saveplot = makeIndividualPlots,
                                                        diodeArrayNum = diodeArrayNum,
                                                        axuvTMin = axuvTMin,
                                                        axuvTMax = axuvTMax,
                                                        # The synthetic data does not depend on
                                                        # the metric, so it is only redone once
                                                        redoSynthetic = redoSynthetic and metricIdx == 0,
                                                        detectorsToDrop = detectorsToDrop,
                                                        steadyStateTol = steadyStateTol)

        # Now that all the data is pre-computed, make the panel plot of the scan
        if makePanelPlot:

            plot_simulation_scan_panel(shotnum, metric=metric, tExpStart=2.3e-3, tExpStop=12.5e-3, simNameList=simNameList, saveplot=True,
                                       detectorsToDrop=detectorsToDrop)

        # Steady state average of each simulation over the scan
        if makeSteadyStatePlot:

            plot_steady_state_scan(shotnum, metric=metric, simNameList=simNameList,
                                   diodeArrayNum = diodeArrayNum,
                                   axuvTMin = axuvTMin,
                                   axuvTMax = axuvTMax,
                                   detectorsToDrop = detectorsToDrop,
                                   steadyStateTol = steadyStateTol,
                                   saveplot = True)

    return

if __name__ == '__main__':

    # Load the SEE detector dictionary
    with open('/home/sanwalka/shinethru/lookup_tables/see_detector_dictionary.pkl', 'rb') as pickleFile:
        detDictList = pickle.load(pickleFile)

    # Simulation directory
    simulationName = 'nneut_2e17_gb_2e17_NBI_800kW_ECH_0kW_ionDrrOn'
    # Shot number
    shotnum = 260426037
    shotnum = 260709060
    # shotnum = 261012050
    detectorsToDrop = [9, 13, 15]  # Discard the detectors at -5.24 cm, 0.55 cm and -13.68 cm
    # detectorsToDrop = []

    # Load the experimental data for a given shot
    # detDictList = load_experimental_data(shotnum, True)

    # Load all the interpolation functions
    # interpFuncs, times = generate_times_and_functions(simulationName, makeplot=True, saveplot=True)

    # Check the synthetic diagnostic at a given timepoint
    # lineIntegratedDensArr = synthetic_see_detector(detDictList, interpFuncs[-1], True)

    # Generate the data for the time dependent synthetic detector
    # detDictList = time_dependent_see_detector(simulationName, detDictList, True)

    # Compare simulation to experiment. The AXUV window sets the experimental timebase of the
    # comparison, as the extension is only defined where AXUV measured a plasma radius.
    comparisonArr, simTimeArr, expTimeArr = compare_simulation_and_experiment(simulationName, shotnum, redoAnalysis=False, makeplot=True, saveplot=True,
                                                                             axuvTMin=3e-3, axuvTMax=8e-3)

    # Plot the midplane distribution function on the innermost flux surface, at the last simulation timestep
    filenameCQL3D = generate_filename_list(simulationScanDir + simulationName + '/')[-1]
    Y, X, rArr, f = load_cql3d_f(filenameCQL3D, makeplot=True)

    # Compare the experiment to all simulations
    # compare_all_simulations(shotnum, 
    #                         metricList=[cm.normalized_mean_abs_error],
    #                         makeIndividualPlots=False, makePanelPlot=True, axuvTMin=3e-3, axuvTMax=12e-3,
    #                         detectorsToDrop=detectorsToDrop, redoSynthetic=False)