# -*- coding: utf-8 -*-
"""
Created on Sun Jan 28 17:16:08 2024

@author: kunal
"""

import sys
sys.path.insert(1,'C:/Users/kunal/OneDrive - UW-Madison/WHAM/Python Scripts/')

import abel
import random
import aurora
import matplotlib
import numpy as np
import scipy.constants as const
import matplotlib.pyplot as plt
import scipy as sc
from astropy.modeling import models, fitting
plt.rcParams.update({'font.size': 32})

# =============================================================================
# Plot Directory
# =============================================================================
plotDest='C:/Users/kunal/OneDrive - UW-Madison/WHAM/Plots/SEE Synthetic Diagnostic/'

# =============================================================================
# Data Directory
# =============================================================================
dataDest='C:/Users/kunal/OneDrive - UW-Madison/WHAM/Data/SEE Synthetic Diagnostic/'

#%% Functions

def sodium_temp_to_pressure(temperature):
    """
    This function returns calculates the vapor pressure of sodium based on the
    temperature. Data from "THERMODYNAMIC AND TRANSPORT PROPERTIES OF SODIUM 
    LIQUID AND VAPOR" published by the Argonne National Laboratory which can be
    found here- https://www.ne.anl.gov/eda/ANL-RE-95-2.pdf
    
    Table 1.2-1

    Parameters
    ----------
    temperature : float
        Temperature in Kelvin

    Returns
    -------
    pressure : float
        Vapor pressure in Pascals.
    """
    
    tempArr=np.arange(400,2501,100) #[K]
    pressureArr=np.array([1.8e-10, 8.99e-8, 5.57e-6, 1.05e-4, 9.41e-4,
                          5.147e-3, 1.995e-2, 6.106e-2, 0.1504, 0.3257,
                          0.6298, 1.113, 1.828, 2.828, 4.161,
                          5.870, 7.991, 10.55, 13.57, 17.06,
                          21.03, 25.47]) #[MPa]
    #Convert to Pa
    pressureArr*=1e6
    
    #Interpolation function
    interp_func=sc.interpolate.interp1d(tempArr,pressureArr)
    
    return interp_func(temperature)

def temp_to_density(temperature,species='Na'):
    """
    This function calculates the density of sodium vapor based on the 
    temperature.

    Parameters
    ----------
    temperature : float
        Temperature in Kelvin.
    species : string
        Species label.

    Returns
    -------
    density : float
        Density in m^{-3}.
    """
    
    if species=='Na':
    
        #Get the vapor pressure
        pressure=sodium_temp_to_pressure(temperature)
        
        #Density via the ideal gas law
        density=pressure/(const.k*temperature)
        
        return density
    
    elif species=='D2':
        
        return 1e20

def f_metal_vapor(E1, a1, a2, a3, a4, a5, a6):
    """
    Sub function defined in the Tabata et. al. paper for H on sodium. 
    Same format used in the code to make comparison with the paper easier.
    """
    
    #Rydberg energy
    Er=25 # [keV]
    
    if a3=='omitted' or a4=='omitted':
        
        return a1 * ((E1/Er)**a2) / (1 + ((E1/a5)**(a2+a6)))
    
    return a1 * ((E1/Er)**a2) / (1 + ((E1/a3)**(a2+a4)) + ((E1/a5)**(a2+a6)))

def f_H1(E1, c1, c2):
    """
    Sub function defined in the Tabata et. al. paper for H on H. 
    Same format used in the code to make comparison with the paper easier.
    """
    
    #Rydberg energy
    Er=1.361e-2 # [keV]
    
    #Cross section normalization
    sig0=1e-16 # [cm^2]
    
    return sig0 * c1 * ((E1/Er)**c2)

def f_H2(E1, c1, c2, c3, c4):
    """
    Sub function defined in the Tabata et. al. paper for H on H. 
    Same format used in the code to make comparison with the paper easier.
    """
    
    return f_H1(E1,c1,c2) / (1 + (E1/c3)**(c2+c4))

def f_H3(E1, c1, c2, c3, c4, c5, c6):
    """
    Sub function defined in the Tabata et. al. paper for H on H. 
    Same format used in the code to make comparison with the paper easier.
    """
    
    return f_H1(E1,c1,c2) / (1 + (E1/c3)**(c2+c4) + (E1/c5)**(c2+c6))

def f_H4(E1, c1, c2, c3, c4, c5, c6, c7, c8):
    """
    Sub function defined in the Tabata et. al. paper for H on H. 
    Same format used in the code to make comparison with the paper easier.
    """
    
    return f_H1(E1,c1,c2) * (1 + (E1/c3)**(c4-c2))/ (1 + (E1/c5)**(c4+c6) + (E1/c7)**(c4+c8))

def f_C1(E, a1, a2, a3, a4, a5, a6, a7, a8, a9):
    """
    Sub function defined in the Suno et. al. paper for H on C. 
    Same format used in the code to make comparison with the paper easier.
    
    E : float
        Center of mass energy of the colliding particles in eV/amu
    """
    
    num = a1 * np.e**(-(a2/E)**a3)
    
    den1 = (E/a4)**a5
    den2 = (E/a6)**a7
    den3 = (E/a8)**a9
    den = 1 + den1 + den2 + den3
    
    return num/den

def f_C2(E, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14):
    """
    Sub function defined in the Suno et. al. paper for H on C. 
    Same format used in the code to make comparison with the paper easier.
    
    E : float
        Center of mass energy of the colliding particles in eV/amu
    """
    
    num = a10 * np.e**(-(a11/E)**a12)
    den = 1 + (E/a13)**a14
    
    term2 = num/den
    term1 = f_C1(E, a1, a2, a3, a4, a5, a6, a7, a8, a9)
    
    return term1 + term2

def f_C3(E, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16):
    """
    Sub function defined in the Suno et. al. paper for H on C. 
    Same format used in the code to make comparison with the paper easier.
    
    E : float
        Center of mass energy of the colliding particles in eV/amu
    """
    
    num = a10 * np.e**(-(a11/E)**a12)
    
    den1 = (E/a13)**a14
    den2 = (E/a15)**a16
    den = 1 + den1 + den2
    
    term2 = num/den
    term1 = f_C1(E, a1, a2, a3, a4, a5, a6, a7, a8, a9)
    
    return term1 + term2

def c6_cx(E):
    """
    This function defines the CX cross section of H on C^{6+}. The reaction being modelled is-
    C^{6+} + H --> C^{5+} + H^+
    
    The paper can be found here- https://doi.org/10.1016/j.adt.2006.01.001
    Paper title-
    Cross section database for carbon atoms and ions: Electron-impact ionization, excitation, and charge exchange in collisions with hydrogen atoms
    Authors-
    Hiroya Suno, Takako Kato
    
    E : float
        Center of mass energy of the colliding particles in eV/amu
        
    Returns the cross section for the given CX reaction in m^2.
    """
    
    a1 = 2.301e2
    a2 = 5.983e3
    a3 = 3.117e-1
    a4 = 1.3e4
    a5 = 6.613e-1
    a6 = 7.299e4
    a7 = 4.895
    a8 = 2.1e4
    a9 = 1.557
    a10 = 3.355e-2
    a11 = 1.8e5
    a12 = -9.768e-2
    a13 = 4.5e3
    a14 = 3.584
    
    return 1e-20*f_C2(E, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14)

def c5_cx(E):
    """
    This function defines the CX cross section of H on C^{5+}. The reaction being modelled is-
    C^{5+} + H --> C^{4+} + H^+
    
    The paper can be found here- https://doi.org/10.1016/j.adt.2006.01.001
    Paper title-
    Cross section database for carbon atoms and ions: Electron-impact ionization, excitation, and charge exchange in collisions with hydrogen atoms
    Authors-
    Hiroya Suno, Takako Kato
    
    E : float
        Center of mass energy of the colliding particles in eV/amu
        
    Returns the cross section for the given CX reaction in m^2.
    """
    
    a1 = 1.397e2
    a2 = 1.897e4
    a3 = 2.697e-1
    a4 = 5.814e4
    a5 = 3.761
    a6 = 3.211e4
    a7 = 1.477
    a8 = 9.75e4
    a9 = 5.583
    a10 = 9.227e2
    a11 = 5.496e2
    a12 = -4.044e-1
    a13 = 7.59e-7
    a14 = 1.755e-1
    
    return 1e-20*f_C2(E, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14)

def c4_cx(E):
    """
    This function defines the CX cross section of H on C^{4+}. The reaction being modelled is-
    C^{4+} + H --> C^{3+} + H^+
    
    The paper can be found here- https://doi.org/10.1016/j.adt.2006.01.001
    Paper title-
    Cross section database for carbon atoms and ions: Electron-impact ionization, excitation, and charge exchange in collisions with hydrogen atoms
    Authors-
    Hiroya Suno, Takako Kato
    
    E : float
        Center of mass energy of the colliding particles in eV/amu
        
    Returns the cross section for the given CX reaction in m^2.
    """
    
    a1 = 9.6e1
    a2 = 3.088e5
    a3 = 1.218e-1
    a4 = 7.784e4
    a5 = 2.059
    a6 = 6.458e4
    a7 = 5.498
    a8 = 9.596e4
    a9 = 1.69
    a10 = 1.27e2
    a11 = 2.08e2
    a12 = -2.589e-1
    a13 = 2.83e2
    a14 = -3.554e-1
    a15 = 7.157e1
    a16 = -1.956
    
    return 1e-20*f_C3(E, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16)

def c3_cx(E):
    """
    This function defines the CX cross section of H on C^{3+}. The reaction being modelled is-
    C^{3+} + H --> C^{2+} + H^+
    
    The paper can be found here- https://doi.org/10.1016/j.adt.2006.01.001
    Paper title-
    Cross section database for carbon atoms and ions: Electron-impact ionization, excitation, and charge exchange in collisions with hydrogen atoms
    Authors-
    Hiroya Suno, Takako Kato
    
    E : float
        Center of mass energy of the colliding particles in eV/amu
        
    Returns the cross section for the given CX reaction in m^2.
    """
    
    a1 = 6.239e1
    a2 = 1.873e4
    a3 = 2.589e-1
    a4 = 5.783e4
    a5 = 4.767
    a6 = 3.026e4
    a7 = 1.492
    a8 = 9.744e4
    a9 = 4.254
    a10 = 3.847e2
    a11 = 1.946e2
    a12 = -1.814e-1
    a13 = 4.743e-3
    a14 = 3.457e-1
    
    return 1e-20*f_C2(E, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14)

def c2_cx(E):
    """
    This function defines the CX cross section of H on C^{2+}. The reaction being modelled is-
    C^{2+} + H --> C^{+} + H^+
    
    The paper can be found here- https://doi.org/10.1016/j.adt.2006.01.001
    Paper title-
    Cross section database for carbon atoms and ions: Electron-impact ionization, excitation, and charge exchange in collisions with hydrogen atoms
    Authors-
    Hiroya Suno, Takako Kato
    
    E : float
        Center of mass energy of the colliding particles in eV/amu
        
    Returns the cross section for the given CX reaction in m^2.
    """
    
    a1 = 3.719e1
    a2 = 1.086e4
    a3 = 3.514e-1
    a4 = 3.785e4
    a5 = 9.584e-1
    a6 = 3.462e4
    a7 = 3.442
    a8 = 4.597e4
    a9 = 8.611e-1
    
    return 1e-20*f_C1(E, a1, a2, a3, a4, a5, a6, a7, a8, a9)

def c1_cx(E):
    """
    This function defines the CX cross section of H on C^{+}. The reaction being modelled is-
    C^{+} + H --> C + H^+
    
    The paper can be found here- https://doi.org/10.1016/j.adt.2006.01.001
    Paper title-
    Cross section database for carbon atoms and ions: Electron-impact ionization, excitation, and charge exchange in collisions with hydrogen atoms
    Authors-
    Hiroya Suno, Takako Kato
    
    E : float
        Center of mass energy of the colliding particles in eV/amu
        
    Returns the cross section for the given CX reaction in m^2.
    """
    
    a1 = 3.016e3
    a2 = 2.941e6
    a3 = 2.283e-1
    a4 = 9.976e3
    a5 = 2.911
    a6 = 2.497e3
    a7 = 1.604
    a8 = 4.969e4
    a9 = 4.98
    
    return 1e-20*f_C1(E, a1, a2, a3, a4, a5, a6, a7, a8, a9)

def rhs(l,n,crossSectionsArr,nBackground):
    """
    This function defines the RHS of the differential equations describing the
    evolution of the fast ion and fast neutral populations in the neutralizer
    of the NBI. These coupled first order ODE's are from Benjamin Hudson's
    thesis (eqn. 4.1).

    Parameters
    ----------
    l : float
        Position along the neutralizer.
    n : np.array
        Current values of the fast ion and fast neutral populations.
        n[0] = fast ions
        n[1] = fast neutrals
        n[2] = fast negative ions
    crossSectionsArr : np.array
        Cross sections for the problem
        crossSectionsArr[0] = sigma1_0
        crossSectionsArr[1] = sigma0_1
        crossSectionsArr[2] = sigma0_n1
        crossSectionsArr[3] = sigma1_n1
        crossSectionsArr[4] = sigman1_0
        crossSectionsArr[5] = sigman1_1
            

    Returns
    -------
    dndl : np.array
        Rate of change of the fast ions and fast neutrals.
        dndl[0] = fast ion change
        dndl[1] = fast neutral change
        dndl[2] = fast negative ion change
    """
    
    #Get the cross sections
    sigma1_0=crossSectionsArr[0]
    sigma0_1=crossSectionsArr[1]
    sigma0_n1=crossSectionsArr[2]
    sigma1_n1=crossSectionsArr[3]
    sigman1_0=crossSectionsArr[4]
    sigman1_1=crossSectionsArr[5]
    
    #Rate of change of fast ions
    dFastIons= nBackground*( -sigma1_0*n[0] +sigma0_1*n[1] -sigma1_n1*n[0] +sigman1_1*n[2])
    
    #Rate of change of fast neutrals
    dFastNeutrals= nBackground*( +sigma1_0*n[0] -sigma0_1*n[1] -sigma0_n1*n[1] +sigman1_0*n[2])
    
    #Rate of chage of fast negative ions
    dFastNegatives= nBackground*( +sigma0_n1*n[1] +sigma1_n1*n[0] -sigman1_0*n[2] -sigman1_1*n[2])
    
    #Construct rate of change array
    dndl=np.array([dFastIons,dFastNeutrals,dFastNegatives])
    
    return dndl

def rhs_plasma(l, n, crossSectionsArr, nBackground):
    """
    This function defines the RHS of the differential equations describing the
    evolution of the fast ion and fast neutral populations in the WHAM plasma.
    These coupled first order ODE's are from Benjamin Hudson's thesis-
    eqn. 4.1.
    
    There are no source terms for the fast neutrals as the probaility of a fast
    ion re-neutralizing with the same pitch angle as the input fast neutral is
    negligible.
    
    This function is used to calculate the predicted shinethru signal for a
    given line integrated plasma density.

    Parameters
    ----------
    l : float
        Position along the neutralizer.
    n : np.array
        Current values of the fast ion and fast neutral populations.
        n[0] = fast ions
        n[1] = fast neutrals
        n[2] = fast negative ions
    crossSectionsArr : np.array
        Cross sections for the problem
        crossSectionsArr[0] = sigma1_0
        crossSectionsArr[1] = sigma0_1
        crossSectionsArr[2] = sigma0_n1
        crossSectionsArr[3] = sigma1_n1
        crossSectionsArr[4] = sigman1_0
        crossSectionsArr[5] = sigman1_1
            

    Returns
    -------
    dndl : np.array
        Rate of change of the fast ions and fast neutrals.
        dndl[0] = fast ion change
        dndl[1] = fast neutral change
        dndl[2] = fast negative ion change
    """
    
    #Get the cross sections
    sigma1_0  = crossSectionsArr[0]
    sigma0_1  = crossSectionsArr[1]
    sigma0_n1 = crossSectionsArr[2]
    sigma1_n1 = crossSectionsArr[3]
    sigman1_0 = crossSectionsArr[4]
    sigman1_1 = crossSectionsArr[5]
    
    #Rate of change of fast ions
    dFastIons = nBackground*( -sigma1_0*n[0] +sigma0_1*n[1] -sigma1_n1*n[0] +sigman1_1*n[2])
    dFastIons = 0
    
    #Rate of change of fast neutrals
    dFastNeutrals = nBackground*(-sigma1_0*n[1])
    # print(dFastNeutrals)
    # print(sigma1_0)
    # print('**************************')
    
    #Rate of chage of fast negative ions
    dFastNegatives = nBackground*( +sigma0_n1*n[1] +sigma1_n1*n[0] -sigman1_0*n[2] -sigman1_1*n[2])
    dFastNegatives = 0
    
    #Construct rate of change array
    dndl = np.array([dFastIons, dFastNeutrals, dFastNegatives])
    
    return dndl

def rhs_power_deposition(l, n, crossSectionsArr, radialPositions, densityProfile):
    
    #Get the cross sections
    sigma1_0  = crossSectionsArr[0]
    sigma0_1  = crossSectionsArr[1]
    sigma0_n1 = crossSectionsArr[2]
    sigma1_n1 = crossSectionsArr[3]
    sigman1_0 = crossSectionsArr[4]
    sigman1_1 = crossSectionsArr[5]
    
    # Index of the current radial position
    indexPos = np.abs(radialPositions - l).argmin()
    
    #Rate of change of fast ions
    dFastIons = 0
    
    #Rate of change of fast neutrals
    dFastNeutrals = densityProfile[indexPos]*(-sigma1_0*n[1])
    
    #Rate of chage of fast negative ions
    dFastNegatives = 0
    
    #Construct rate of change array
    dndl = np.array([dFastIons, dFastNeutrals, dFastNegatives])
    
    return dndl

def ion_to_neutral_cross_section(energy,ionSpecies='D',neutralSpecies='D'):
    """
    This function calculates the CX cross section for a given fast ion species
    and background neutral.
    
    D+ to D0

    Parameters
    ----------
    energy : float
        Energy of the fast ion [eV].
    ionSpecies : string, optional
        Species name of the fast ion. The default is 'D'.
    neutralSpecies : string, optional
        Species name of the background neutral gas. The default is 'D'.

    Returns
    -------
    sigma1_0 : float
        Charge exchange cross section [m^2].
    """
    
    #Define the cross section variable
    sigma1_0=0
    
    if ionSpecies=='D' and neutralSpecies=='D':
        
        # Convert energy to keV/amu
        E=energy/(2*1e3)
        
        # Janev-Smith cross sections are native to aurora
        sigma1_0=aurora.janev_smith_rates.js_sigma_cx_n1_q1(E)
        
    elif ionSpecies=='H' and neutralSpecies=='H':
        
        # Convert energy to keV/amu
        E=energy/(1e3)
        
        # Janev-Smith cross sections are native to aurora
        sigma1_0=aurora.janev_smith_rates.js_sigma_cx_n1_q1(E)
        
        # print(sigma1_0)
        
    elif ionSpecies=='H' and neutralSpecies=='H2':
        
        # Convert energy to keV/amu
        E=energy/1e3
        
        # Coefficients taken from 'ANALYTIC CROSS SECTIONS FOR COLLISIONS OF H+
        # H2+, H3+, H, H2 AND H- WITH HYDROGEN MOLECULES, which can be found
        # here-
        # https://www.sciencedirect.com/science/article/pii/S0092640X00908350
        # Eqn. 6
        
        Eth=2.5e-3
        c1=2.12e2
        c2=1.721
        c3=6.7e-4
        c4=3.239e-1
        c5=4.34e-3
        c6=1.296
        c7=0.142
        c8=9.34
        c9=2.997
        
        E1=E-Eth
        
        sigma1_0=f_H2(E1, c1, c2, c3, c4) + f_H3(E1, c5, c2, c6, c7, c8, c9)
    
    elif ionSpecies=='D' and neutralSpecies=='D2':
        
        # Convert energy to keV/amu
        E=energy/(2*1e3)
        
        # Coefficients taken from 'ANALYTIC CROSS SECTIONS FOR COLLISIONS OF H+
        # H2+, H3+, H, H2 AND H- WITH HYDROGEN MOLECULES, which can be found
        # here-
        # https://www.sciencedirect.com/science/article/pii/S0092640X00908350
        # Eqn. 6
        
        Eth=2.5e-3
        c1=2.12e2
        c2=1.721
        c3=6.7e-4
        c4=3.239e-1
        c5=4.34e-3
        c6=1.296
        c7=0.142
        c8=9.34
        c9=2.997
        
        E1=E-Eth
        
        sigma1_0=f_H2(E1, c1, c2, c3, c4) + f_H3(E1, c5, c2, c6, c7, c8, c9)
        
    elif ionSpecies=='D' and neutralSpecies=='Na':
        
        #Convert energy to keV/amu
        E=energy/(2*1e3)
        
        # Coefficients taken from 'Database for inelastic collisions of sodium 
        # atoms with electrons, protons, and multiply charged ions' which can
        # be found here-
        # https://www.sciencedirect.com/science/article/pii/S0092640X08000405
        # Section 3.3
        # This formula is only valid for E>0.5keV
        
        a1=24.21
        a2=1
        a3=0
        a4=1.68e-3
        a5=5.02
        a6=-18.34
        a7=3.342
        a8=0.798
        a9=8.155e-4
        a10=3.25
        a11=1
        a12=0
        
        sigma1_0=1e-16*a1 * (np.exp(-a2*E)*(a12+np.log(a11+a3*E))/E + a4*np.exp(-a5*E)/(E**a6) + a7*np.exp(-a8/E)/(1+a9*E**a10))
        
    elif ionSpecies=='D' and neutralSpecies=='Li':
        
        
        #Convert energy to keV/amu
        E=energy/(2*1e3)
        
        # Coefficients taken from 'ANALYTIC CROSS SECTIONS FOR CHARGE TRANSFER
        # OF HYDROGEN ATOMS AND IONS COLLIDING WITH METAL VAPORS' which can
        # be found here-
        # https://www.sciencedirect.com/science/article/pii/0168583X88903345
        
        Et=-8.21e-3
        a1=2.88e4
        a2=2
        a3=0.63
        a4=-0.71
        a5=3.72
        a6=2.96
        a7=2.8e-3
        a8=15.6
        
        E1=E-Et
        
        sigma1_0=1e-16 * (f_metal_vapor(E1,a1,a2,a3,a4,a5,a6) + a7*f_metal_vapor(E1/a8,a1,a2,a3,a4,a5,a6))
    
    elif ionSpecies=='H' and neutralSpecies=='C+':
        
        # At this stage, it should be in cm^2
        sigma1_0 = c1_cx(energy) * 1e4
        
    elif ionSpecies=='H' and neutralSpecies=='C2+':
        
        # At this stage, it should be in cm^2
        sigma1_0 = c2_cx(energy) * 1e4
        
    elif ionSpecies=='H' and neutralSpecies=='C3+':
        
        # At this stage, it should be in cm^2
        sigma1_0 = c3_cx(energy) * 1e4
        
    elif ionSpecies=='H' and neutralSpecies=='C4+':
        
        # At this stage, it should be in cm^2
        sigma1_0 = c4_cx(energy) * 1e4
        
    elif ionSpecies=='H' and neutralSpecies=='C5+':
        
        # At this stage, it should be in cm^2
        sigma1_0 = c5_cx(energy) * 1e4
        
    elif ionSpecies=='H' and neutralSpecies=='C6+':
        
        # At this stage, it should be in cm^2
        sigma1_0 = c6_cx(energy) * 1e4
        # print(sigma1_0)
    
    #Convert from cm^2 to m^2
    sigma1_0/=1e4
    
    return sigma1_0

def neutral_to_ion_cross_section(energy,ionSpecies='D',neutralSpecies='D'):
    """
    This function calculates the impact ionization cross section for a given 
    fast ion species and background neutral.
    
    D0 to D+

    Parameters
    ----------
    energy : float
        Energy of the fast ion [eV].
    ionSpecies : string, optional
        Species name of the fast ion. The default is 'D'.
    neutralSpecies : string, optional
        Species name of the background neutral gas. The default is 'D'.

    Returns
    -------
    sigma0_1 : float
        Impact ionization cross section [m^2].
    """
    
    #Define the cross section variable
    sigma0_1=0
    
    if ionSpecies=='D' and neutralSpecies=='D':
        
        #Convert energy to keV/amu
        E=energy/(2*1e3)
        
        # Coefficients taken from 'ATOMIC AND PLASMA-MATERIAL INTERACTION DATA
        # FOR FUSION VOL. 4' which can be found here-
        # https://inis.iaea.org/collection/NCLCollectionStore/_Public/25/024/25024274.pdf
        # Section 2.2.1
        
        a1=12.899
        a2=61.897
        a3=9.2731e+3
        a4=4.9749e-4
        a5=3.989e-2
        a6=-1.59
        a7=3.1834
        a8=-3.7154
        
        sigma0_1=1e-16*a1 * ( (np.exp(-a2/E)*np.log(1+a3*E)/E) + (a4*np.exp(-a5*E)/(E**a6 + a7*E**a8)) )
        
    elif ionSpecies=='H' and neutralSpecies=='H2':
        
        #Convert energy to keV/amu
        E=energy/1e3
        
        # Coefficients taken from 'ANALYTIC CROSS SECTIONS FOR COLLISIONS OF H+
        # H2+, H3+, H, H2 AND H- WITH HYDROGEN MOLECULES, which can be found
        # here-
        # https://www.sciencedirect.com/science/article/pii/S0092640X00908350
        # Eqn. 31
        
        Eth=2.0e-2
        c1=2.53e-4
        c2=1.728
        c3=2.164
        c4=7.74e-1
        c5=1.639
        c6=14.3
        
        E1=E-Eth
        
        sigma0_1= f_H2(E1, c1, c2, c3, c4) + c5*f_H2(E1/c6, c1, c2, c3, c4)
        
    elif ionSpecies=='D' and neutralSpecies=='D2':
        
        #Convert energy to keV/amu
        E=energy/(2*1e3)
        
        # Coefficients taken from 'ANALYTIC CROSS SECTIONS FOR COLLISIONS OF H+
        # H2+, H3+, H, H2 AND H- WITH HYDROGEN MOLECULES, which can be found
        # here-
        # https://www.sciencedirect.com/science/article/pii/S0092640X00908350
        # Eqn. 31
        
        Eth=2.0e-2
        c1=2.53e-4
        c2=1.728
        c3=2.164
        c4=7.74e-1
        c5=1.639
        c6=14.3
        
        E1=E-Eth
        
        sigma0_1= f_H2(E1, c1, c2, c3, c4) + c5*f_H2(E1/c6, c1, c2, c3, c4)
        
    elif ionSpecies=='D' and neutralSpecies=='Na':
        
        #Convert energy to keV/amu
        E=energy/(2*1e3)
        
        # Coefficients taken from 'ANALYTIC CROSS SECTIONS FOR CHARGE TRANSFER
        # OF HYDROGEN ATOMS AND IONS COLLIDING WITH METAL VAPORS' which can
        # be found here-
        # https://www.sciencedirect.com/science/article/pii/0168583X88903345
        
        Et=1.36e-2
        a1=4.4
        a2=1.79
        a3=25.2
        a4=0.3
        a5=200
        a6=1
        a7=1.8e-2
        a8=3.3e-2
        
        E1=E-Et
        
        sigma0_1=1e-16 * (f_metal_vapor(E1,a1,a2,a3,a4,a5,a6) + a7*f_metal_vapor(E1/a8,a1,a2,a3,a4,a5,a6))
        
    elif ionSpecies=='D' and neutralSpecies=='Li':
        
        #Convert energy to keV/amu
        E=energy/(2*1e3)
        
        # Coefficients taken from 'ANALYTIC CROSS SECTIONS FOR CHARGE TRANSFER
        # OF HYDROGEN ATOMS AND IONS COLLIDING WITH METAL VAPORS' which can
        # be found here-
        # https://www.sciencedirect.com/science/article/pii/0168583X88903345
        
        Et=1.36e-2
        a1=5.92
        a2=1.5
        a3=20
        a4=0.295
        a5=60
        a6=1
        
        E1=E-Et
        
        sigma0_1=1e-16 * f_metal_vapor(E1,a1,a2,a3,a4,a5,a6)
        
    #Convert from cm^2 to m^2
    sigma0_1/=1e4
    
    return sigma0_1

def neutral_to_negative_cross_section(energy,ionSpecies='D',neutralSpecies='Na'):
    """
    This function calculates the single electron capture cross section for a
    neutral ion on a background gas.
    
    D0 to D-

    Parameters
    ----------
    energy : float
        Energy of the fast ion [eV].
    ionSpecies : string, optional
        Species name of the fast ion. The default is 'D'.
    neutralSpecies : string, optional
        Species name of the background neutral gas. The default is 'D'.

    Returns
    -------
    sigma0_n1 : float
        Single electron capture cross section [m^2].
    """
    
    #Define the cross section variable
    sigma0_n1=0
    
    if ionSpecies=='H' and neutralSpecies=='H2':
        
        #Convert energy to keV/amu
        E=energy/1e3
        
        # Coefficients taken from 'ANALYTIC CROSS SECTIONS FOR COLLISIONS OF H+
        # H2+, H3+, H, H2 AND H- WITH HYDROGEN MOLECULES, which can be found
        # here-
        # https://www.sciencedirect.com/science/article/pii/S0092640X00908350
        # Eqn. 29
        
        Eth=2.1e-2
        c1=9.73e-3
        c2=2.38
        c3=1.39e-2
        c4=-5.51e-1
        c5=7.7e-2
        c6=2.12
        c7=1.97e-6
        c8=2.051
        c9=5.5
        c10=6.62e-1
        c11=20.2
        c12=3.62
        
        E1=E-Eth
        
        sigma0_n1= f_H3(E1, c1, c2, c3, c4, c5, c6) + f_H3(E1, c7, c8, c9, c10, c11, c12)
    
    elif ionSpecies=='D' and neutralSpecies=='D2':
        
        #Convert energy to keV/amu
        E=energy/(2*1e3)
        
        # Coefficients taken from 'ANALYTIC CROSS SECTIONS FOR COLLISIONS OF H+
        # H2+, H3+, H, H2 AND H- WITH HYDROGEN MOLECULES, which can be found
        # here-
        # https://www.sciencedirect.com/science/article/pii/S0092640X00908350
        # Eqn. 29
        
        Eth=2.1e-2
        c1=9.73e-3
        c2=2.38
        c3=1.39e-2
        c4=-5.51e-1
        c5=7.7e-2
        c6=2.12
        c7=1.97e-6
        c8=2.051
        c9=5.5
        c10=6.62e-1
        c11=20.2
        c12=3.62
        
        E1=E-Eth
        
        sigma0_n1= f_H3(E1, c1, c2, c3, c4, c5, c6) + f_H3(E1, c7, c8, c9, c10, c11, c12)
    
    elif ionSpecies=='D' and neutralSpecies=='Na':
        
        #Convert energy to keV/amu
        E=energy/(2*1e3)
        
        # Coefficients taken from 'ANALYTIC CROSS SECTIONS FOR CHARGE TRANSFER
        # OF HYDROGEN ATOMS AND IONS COLLIDING WITH METAL VAPORS' which can
        # be found here-
        # https://www.sciencedirect.com/science/article/pii/0168583X88903345
        
        Et=4.38e-3
        a1=6.88e5
        a2=4
        a3=0.97
        a4=-7.7e-2
        a5=2.54
        a6=3.4
        a7=8.1e-3
        a8=21
        
        E1=E-Et
        
        sigma0_n1=1e-16 * (f_metal_vapor(E1,a1,a2,a3,a4,a5,a6) + a7*f_metal_vapor(E1/a8,a1,a2,a3,a4,a5,a6))
        
    elif ionSpecies=='D' and neutralSpecies=='Li':
        
        #Convert energy to keV/amu
        E=energy/(2*1e3)
        
        # Coefficients taken from 'ANALYTIC CROSS SECTIONS FOR CHARGE TRANSFER
        # OF HYDROGEN ATOMS AND IONS COLLIDING WITH METAL VAPORS' which can
        # be found here-
        # https://www.sciencedirect.com/science/article/pii/0168583X88903345
        
        Et=4.64e-3
        a1=5.6e4
        a2=3.5
        a3=1
        a4=0.15
        a5=3.08
        a6=3.5
        a7=8e-3
        a8=20
        
        E1=E-Et
        
        sigma0_n1=1e-16 * (f_metal_vapor(E1,a1,a2,a3,a4,a5,a6) + a7*f_metal_vapor(E1/a8,a1,a2,a3,a4,a5,a6))
        
    #Convert from cm^2 to m^2
    sigma0_n1/=1e4
    
    return sigma0_n1

def ion_to_negative_ion_cross_section(energy,ionSpecies='D',neutralSpecies='Na'):
    """
    This function calculates the double electron capture cross section for a
    positive ion on a background gas.
    
    D+ to D-

    Parameters
    ----------
    energy : float
        Energy of the fast ion [eV].
    ionSpecies : string, optional
        Species name of the fast ion. The default is 'D'.
    neutralSpecies : string, optional
        Species name of the background neutral gas. The default is 'D'.

    Returns
    -------
    sigma1_n1 : float
        Double electron capture cross section [m^2].
    """
    
    #Define the cross section variable
    sigma1_n1=0
    
    if ionSpecies=='D' and neutralSpecies=='Na':
        
        #Convert energy to keV/amu
        E=energy/(2*1e3)
        
        # Coefficients taken from 'ANALYTIC CROSS SECTIONS FOR CHARGE TRANSFER
        # OF HYDROGEN ATOMS AND IONS COLLIDING WITH METAL VAPORS' which can
        # be found here-
        # https://www.sciencedirect.com/science/article/pii/0168583X88903345
        
        Et=3.81e-2
        a1=82
        a2=1.45
        a3='omitted'
        a4='omitted'
        a5=4.47
        a6=1.94
        
        E1=E-Et
        
        sigma1_n1=1e-16 * f_metal_vapor(E1,a1,a2,a3,a4,a5,a6)
        
    elif ionSpecies=='D' and neutralSpecies=='Li':
        
        #Convert energy to keV/amu
        E=energy/(2*1e3)
        
        # Coefficients taken from 'ANALYTIC CROSS SECTIONS FOR CHARGE TRANSFER
        # OF HYDROGEN ATOMS AND IONS COLLIDING WITH METAL VAPORS' which can
        # be found here-
        # https://www.sciencedirect.com/science/article/pii/0168583X88903345
        
        Et=6.67e-2
        a1=1.68
        a2=0.83
        a3='omitted'
        a4='omitted'
        a5=8.4
        a6=3.97
        
        E1=E-Et
        
        sigma1_n1=1e-16 * f_metal_vapor(E1,a1,a2,a3,a4,a5,a6)
        
    #Convert from cm^2 to m^2
    sigma1_n1/=1e4
    
    return sigma1_n1

def negative_to_neutral_cross_section(energy,ionSpecies='D',neutralSpecies='Na'):
    """
    This function calculates the single electron capture loss section for a
    negative ion on a background gas.
    
    D- to D0

    Parameters
    ----------
    energy : float
        Energy of the fast ion [eV].
    ionSpecies : string, optional
        Species name of the fast ion. The default is 'D'.
    neutralSpecies : string, optional
        Species name of the background neutral gas. The default is 'D'.

    Returns
    -------
    sigman1_0 : float
        Single electron loss cross section [m^2].
    """
    
    #Define the cross section variable
    sigman1_0=0
    
    if ionSpecies=='H' and neutralSpecies=='H2':
        
        #Convert energy to keV/amu
        E=energy/1e3
        
        # Coefficients taken from 'ANALYTIC CROSS SECTIONS FOR COLLISIONS OF H+
        # H2+, H3+, H, H2 AND H- WITH HYDROGEN MOLECULES, which can be found
        # here-
        # https://www.sciencedirect.com/science/article/pii/S0092640X00908350
        # Eqn. 47
        
        Eth=2.25e-3
        c1=4.19e-2
        c2=1.89
        c3=0.178
        c4=-0.23
        c5=1.04
        c6=0.87
        c7=16.5
        c8=1.088
        c9=5.33e-3
        c10=0.166
        
        E1=E-Eth
        
        sigman1_0= f_H3(E1, c1, c2, c3, c4, c5, c6) + f_H2(E1, c7, c8, c9, c10)
    
    elif ionSpecies=='D' and neutralSpecies=='D2':
        
        #Convert energy to keV/amu
        E=energy/(2*1e3)
        
        # Coefficients taken from 'ANALYTIC CROSS SECTIONS FOR COLLISIONS OF H+
        # H2+, H3+, H, H2 AND H- WITH HYDROGEN MOLECULES, which can be found
        # here-
        # https://www.sciencedirect.com/science/article/pii/S0092640X00908350
        # Eqn. 47
        
        Eth=2.25e-3
        c1=4.19e-2
        c2=1.89
        c3=0.178
        c4=-0.23
        c5=1.04
        c6=0.87
        c7=16.5
        c8=1.088
        c9=5.33e-3
        c10=0.166
        
        E1=E-Eth
        
        sigman1_0= f_H3(E1, c1, c2, c3, c4, c5, c6) + f_H2(E1, c7, c8, c9, c10)
    
    elif ionSpecies=='D' and neutralSpecies=='Na':
        
        #Convert energy to keV/amu
        E=energy/(2*1e3)
        
        # Coefficients taken from 'ANALYTIC CROSS SECTIONS FOR CHARGE TRANSFER
        # OF HYDROGEN ATOMS AND IONS COLLIDING WITH METAL VAPORS' which can
        # be found here-
        # https://www.sciencedirect.com/science/article/pii/0168583X88903345
        
        Et=3.5e-4
        a1=4.56e4
        a2=1.4
        a3=0.23
        a4=0.298
        a5=1.5e2
        a6=1
        
        E1=E-Et
        
        sigman1_0=1e-16 * f_metal_vapor(E1,a1,a2,a3,a4,a5,a6)
        
    elif ionSpecies=='D' and neutralSpecies=='Li':
        
        #Convert energy to keV/amu
        E=energy/(2*1e3)
        
        # Coefficients taken from 'ANALYTIC CROSS SECTIONS FOR CHARGE TRANSFER
        # OF HYDROGEN ATOMS AND IONS COLLIDING WITH METAL VAPORS' which can
        # be found here-
        # https://www.sciencedirect.com/science/article/pii/0168583X88903345
        
        Et=1.7e-4
        a1=8.86e3
        a2=1
        a3=0.23
        a4=0.357
        a5=100
        a6=1
        
        E1=E-Et
        
        sigman1_0=1e-16 * f_metal_vapor(E1,a1,a2,a3,a4,a5,a6)
        
    #Convert from cm^2 to m^2
    sigman1_0/=1e4
        
    return sigman1_0

def negative_to_ion_cross_section(energy,ionSpecies='D',neutralSpecies='Na'):
    """
    This function calculates the double electron capture loss section for a
    negative ion on a background gas.
    
    D- to D+

    Parameters
    ----------
    energy : float
        Energy of the fast ion [eV].
    ionSpecies : string, optional
        Species name of the fast ion. The default is 'D'.
    neutralSpecies : string, optional
        Species name of the background neutral gas. The default is 'D'.

    Returns
    -------
    sigman1_1 : float
        Double electron loss cross section [m^2].
    """
    
    #Define the cross section variable
    sigman1_1=0
    
    if ionSpecies=='H' and neutralSpecies=='H2':
        
        #Convert energy to keV/amu
        E=energy/1e3
        
        # Coefficients taken from 'ANALYTIC CROSS SECTIONS FOR COLLISIONS OF H+
        # H2+, H3+, H, H2 AND H- WITH HYDROGEN MOLECULES, which can be found
        # here-
        # https://www.sciencedirect.com/science/article/pii/S0092640X00908350
        # Eqn. 49
        
        Eth=0
        c1=1.75e-8
        c2=3.88
        c3=0.906
        c4=-0.274
        c5=3.19
        c6=1.19
        
        E1=E-Eth
        
        sigman1_1= f_H3(E1, c1, c2, c3, c4, c5, c6)
    
    elif ionSpecies=='D' and neutralSpecies=='D2':
        
        #Convert energy to keV/amu
        E=energy/(2*1e3)
        
        # Coefficients taken from 'ANALYTIC CROSS SECTIONS FOR COLLISIONS OF H+
        # H2+, H3+, H, H2 AND H- WITH HYDROGEN MOLECULES, which can be found
        # here-
        # https://www.sciencedirect.com/science/article/pii/S0092640X00908350
        # Eqn. 49
        
        Eth=0
        c1=1.75e-8
        c2=3.88
        c3=0.906
        c4=-0.274
        c5=3.19
        c6=1.19
        
        E1=E-Eth
        
        sigman1_1= f_H3(E1, c1, c2, c3, c4, c5, c6)
        
    elif ionSpecies=='D' and neutralSpecies=='Na':
        
        #Convert energy to keV/amu
        E=energy/(2*1e3)
        
        # Coefficients taken from 'ANALYTIC CROSS SECTIONS FOR CHARGE TRANSFER
        # OF HYDROGEN ATOMS AND IONS COLLIDING WITH METAL VAPORS' which can
        # be found here-
        # https://www.sciencedirect.com/science/article/pii/0168583X88903345
        
        Et=1.4e-2
        a1=1.07
        a2=2
        a3=23
        a4=0.154
        a5=200
        a6=1
        
        E1=E-Et
        
        sigman1_1=1e-16 * f_metal_vapor(E1,a1,a2,a3,a4,a5,a6)
        
    elif ionSpecies=='D' and neutralSpecies=='Li':
        
        #Convert energy to keV/amu
        E=energy/(2*1e3)
        
        # Coefficients taken from 'ANALYTIC CROSS SECTIONS FOR CHARGE TRANSFER
        # OF HYDROGEN ATOMS AND IONS COLLIDING WITH METAL VAPORS' which can
        # be found here-
        # https://www.sciencedirect.com/science/article/pii/0168583X88903345
        
        Et=1.4e-2
        a1=1.43
        a2=2
        a3=23
        a4=0.638
        a5=200
        a6=1
        
        E1=E-Et
        
        sigman1_1=1e-16 * f_metal_vapor(E1,a1,a2,a3,a4,a5,a6)
        
    #Convert from cm^2 to m^2
    sigman1_1/=1e4
    
    return sigman1_1

def neutral_shine_thru(beamEnergy, lineIntegratedDens, makeplot=False, ionSpecies='D', species='D2'):
    """
    This function calculates the shine-thru fraction of a neutal beam with a
    given beam energy and line integrated plasma density

    Parameters
    ----------
    beamEnergy : float
        Neutral beam energy [eV].
    lineIntegratedDens : float
        Line integrated density [m^-2].
    ionSpecies : string
        Isotope of the NBI neutral species. Called ionSpecies for consistency with older code
    species : string
        Isotope species of the plasma. Use D2/H2 for consistency in naming with older code.

    Returns
    -------
    float
        Neutral beam shine-thru fraction.
    """
    
    # =============================================================================
    # Initial Condtions
    # =============================================================================

    #Beam Current [A]
    beamCurr=40
    #Beam Radius [m]
    beamRad=0.1

    #Ion species
    # ionSpecies='D'

    #Neutral species
    # species='D2'

    #Cross sections
    sigma1_0  = ion_to_neutral_cross_section(beamEnergy, ionSpecies=ionSpecies, neutralSpecies=species)
    # print('***********************************************')
    # print(sigma1_0)
    # print(species)
    # print('***********************************************')
    sigma0_1  = neutral_to_ion_cross_section(beamEnergy, ionSpecies=ionSpecies, neutralSpecies=species)
    sigma0_n1 = neutral_to_negative_cross_section(beamEnergy, ionSpecies=ionSpecies, neutralSpecies=species)
    sigma1_n1 = ion_to_negative_ion_cross_section(beamEnergy, ionSpecies=ionSpecies, neutralSpecies=species)
    sigman1_0 = negative_to_neutral_cross_section(beamEnergy, ionSpecies=ionSpecies, neutralSpecies=species)
    sigman1_1 = negative_to_ion_cross_section(beamEnergy, ionSpecies=ionSpecies, neutralSpecies=species)
    crossSectionArray = np.array([sigma1_0,
                                  sigma0_1,
                                  sigma0_n1,
                                  sigma1_n1,
                                  sigman1_0,
                                  sigman1_1])

    #Initial fast ion density based on current and cross section
    nFastIonInit = (beamCurr/const.e) * (1/(np.pi*beamRad**2)) * np.sqrt(2*const.m_p/(2*const.e*beamEnergy))
    #Shape of array-
    #nInit[0] = D+ density
    #nInit[1] = D0 density
    #nInit[2] = D- density
    nInit=np.array([0, nFastIonInit, 0])

    #Array over which to evaluate the answer
    evalPos=np.linspace(0,1,25)

    # Line integrated density [m^-2]
    nBackground=lineIntegratedDens

    # =============================================================================
    # Solve the equations
    # =============================================================================

    #Solve the differential equations
    soln = sc.integrate.solve_ivp(fun=rhs_plasma,   #RHS of the coupled ODE's
                     t_span=(0,evalPos[-1]),        #Start and end position of the neutralizer
                     y0=nInit,                      #Initial conditions
                     t_eval=evalPos,                #Positions at which to save the solutions
                     args=(crossSectionArray, nBackground,))     #Cross sections for the various processes

    #Normalize with respect to the initial fast ion density
    solnArr = soln.y/nFastIonInit
    
    if makeplot == True:
        
        # Evaluate on a finer grid to get a better looking plot
        evalPos = np.linspace(0,1,200)
        
        # =====================================================================
        # Solve the equations
        # =====================================================================

        #Solve the differential equations
        soln = sc.integrate.solve_ivp(fun=rhs_plasma,                       #RHS of the coupled ODE's
                         t_span=(0,evalPos[-1]),        #Start and end position of the neutralizer
                         y0=nInit,                      #Initial conditions
                         t_eval=evalPos,                #Positions at which to save the solutions
                         args=(crossSectionArray,nBackground,))     #Cross sections for the various processes

        #Normalize with respect to the initial fast ion density
        solnArr = soln.y/nFastIonInit
        
        fig = plt.figure(figsize=(12, 8), constrained_layout=True)
        ax = fig.add_subplot(111)
        
        ax.plot(evalPos,solnArr[0],linewidth=5,label=r'$D_{+}$')
        ax.plot(evalPos,solnArr[1],linewidth=5,label=r'$D_{0}$')
        ax.plot(evalPos,solnArr[2],linewidth=5,label=r'$D_{-}$')

        ax.set_xlabel('Position along neutralizer [m]')
        ax.set_ylabel(r'Population fraction')
        ax.set_title(r'E$_{beam}$= '+str(beamEnergy/1e3)+r'keV; $\int n \cdot dl$= '+str(lineIntegratedDens))
        ax.text(0.0,0.2, 'Shine-Thru %= '+str(np.round(solnArr[1,-1],2)), bbox=dict(boxstyle='round', facecolor='white', alpha=0.5))
        ax.legend(loc=(1.01,0.65))
        
        plt.show()
        
        return solnArr[1, -1]
    
    return solnArr[1, -1]

def power_deposition_profile_chord(beamEnergy, densityProfile, radialPositions,
                                   plasmaLim=0.2, beamPower=1e6, ionSpecies='D', species='D2', makeplot=False):
    """
    This function calculates how much beam power is deposited as a function of
    position along the plasma. This function is a helper function for
    power_deposition_profile.

    Parameters
    ----------
    beamEnergy : float
        Energy of the neutral beam [eV].
    densityProfile : np.array
        Radial density profile of the plasma [m^{-3}].
    radialPositions : np.array
        Radial positions along which we want to calculate the power deposition
        profile [m].
    plasmaLim: float, optional
        Radial size of the plasma [m]. If plasmaLim is smaller than 
        max(radialPositions), then plasmaLim is reset to max(radialPositions).
        Useful when making plots in normalized flux coordinates.
        The default is 0.2m
    beamPower: float, optional
        Input beam power [W].
        The default of 1e6
    ionSpecies : str, optional
        Species of the neutral beam. The default is 'D'.
    species : str, optional
        Species of the plasma. The default is 'D2'.
    makeplot : boolean, optional
        Make a plot of the data. The default is False.

    Returns
    -------
    radialPositions : np.array
        Radial positions along which the power deposition profile is 
        calculated [m].
    beamPower1D : np.array
        Beam power as it travels through the plasma [W].
    normFluxCoords: np.array
        Normalized flux coordinates for plotting the data in flux coordinates.
        The normalization is set by plasmaLim.
    radialdepositionProfile : np.array
        Radial power deposition profile. This can be plotted against radial
        positions or normFluxCoords.
    """
    
    if plasmaLim < np.max(radialPositions):
        plasmaLim = np.max(radialPositions)
    
    # =============================================================================
    # Initial Condtions
    # =============================================================================

    #Beam Current [A]
    beamCurr=40
    #Beam Radius [m]
    beamRad=0.1

    #Cross sections
    sigma1_0  = ion_to_neutral_cross_section(beamEnergy, ionSpecies=ionSpecies, neutralSpecies=species)
    sigma0_1  = neutral_to_ion_cross_section(beamEnergy, ionSpecies=ionSpecies, neutralSpecies=species)
    sigma0_n1 = neutral_to_negative_cross_section(beamEnergy, ionSpecies=ionSpecies, neutralSpecies=species)
    sigma1_n1 = ion_to_negative_ion_cross_section(beamEnergy, ionSpecies=ionSpecies, neutralSpecies=species)
    sigman1_0 = negative_to_neutral_cross_section(beamEnergy, ionSpecies=ionSpecies, neutralSpecies=species)
    sigman1_1 = negative_to_ion_cross_section(beamEnergy, ionSpecies=ionSpecies, neutralSpecies=species)
    crossSectionArray = np.array([sigma1_0,
                                  sigma0_1,
                                  sigma0_n1,
                                  sigma1_n1,
                                  sigman1_0,
                                  sigman1_1])

    #Initial fast ion density based on current and cross section
    nFastIonInit = (beamCurr/const.e) * (1/(np.pi*beamRad**2)) * np.sqrt(2*const.m_p/(2*const.e*beamEnergy))
    #Shape of array-
    #nInit[0] = D+ density
    #nInit[1] = D0 density
    #nInit[2] = D- density
    nInit = np.array([0, nFastIonInit, 0])

    #Array over which to evaluate the answer
    evalPos = radialPositions
    
    # =============================================================================
    # Solve the equations
    # =============================================================================

    #Solve the differential equations
    soln = sc.integrate.solve_ivp(fun=rhs_power_deposition,                  # RHS of the coupled ODE's
                                  t_span=(np.min(evalPos),np.max(evalPos)),  # Start and end position of the plasma
                                  y0=nInit,                                  # Initial conditions
                                  t_eval=evalPos,                            # Positions at which to save the solutions
                                  args=(crossSectionArray, 
                                        radialPositions, 
                                        densityProfile,))

    #Normalize with respect to the initial fast ion density
    solnArr = soln.y/nFastIonInit
    
    # Get the neutral beam power as a function of radius
    beamPower1D = solnArr[1]
    # Rescale
    beamPower1D *= beamPower
    
    # Define the deposited power as the change in power/unit length
    depositionProfile = np.abs(np.gradient(beamPower1D, radialPositions))
    
    # Calculate the radial power deposition profile vs. flux coordinates
    radialPositionsPositive = radialPositions[radialPositions >= 0]  
    
    # Create an interpolation function for the data
    interpFunc = sc.interpolate.CubicSpline(radialPositions, depositionProfile)
    
    # Get the total power at a given radial positions
    radialdepositionProfile = np.array([interpFunc(xi) + interpFunc(-xi) for xi in radialPositionsPositive])
    
    # Normalized flux coordinates
    fluxCoordinates = radialPositions[radialPositions >= 0] ** 2
    normFluxCoords = fluxCoordinates / (plasmaLim**2)
    
    if makeplot == True:
        
        fig = plt.figure(figsize=(20, 16), tight_layout='True')
        
        ax = fig.add_subplot(221)
        ax.plot(radialPositions, densityProfile, linewidth=5)
        ax.set_ylabel(r'Plasma Density [m$^{-3}$]')
        ax.set_xlabel('Radial Position [m]')
        ax.set_ylim(0, None)

        ax = fig.add_subplot(222)
        ax.plot(radialPositions, beamPower1D/1e6, linewidth=5)
        ax.set_ylabel(r'Beam power [MW]')
        ax.set_xlabel('Radial Position [m]')
        ax.set_ylim(0, None)
        
        ax = fig.add_subplot(223)
        ax.plot(radialPositions, depositionProfile/1e6, linewidth=5)
        ax.set_xlabel('Radial Position [m]')
        ax.set_ylabel('Deposition profile [MW/m]')
        ax.set_ylim(0, None)
        
        ax = fig.add_subplot(224)
        ax.plot(normFluxCoords, radialdepositionProfile/1e6, linewidth=5)
        ax.set_ylabel('Deposition profile [MW/m]')
        ax.set_xlabel(r'$\Psi / \Psi_0$')
        ax.set_ylim(0, None)
        
        plt.show()
    
    return radialPositions, beamPower1D, normFluxCoords, radialdepositionProfile

def power_deposition_profile(beamEnergy, beamWidth, densityProfile, radialPositions,
                             plasmaLim=0.2, beamPower=1e6, ionSpecies='D', species='D2', makeplot=False):
    """
    This function calculates the power deposition profile in 2D of fast ions
    created via NBI.

    Parameters
    ----------
    beamEnergy : float
        Energy of the neutral beam [eV].
    beamWidth: float
        Gaussian width of the neutral beam [m].
    densityProfile : np.array
        Radial density profile of the plasma [m^{-3}].
    radialPositions : np.array
        Radial positions along which we want to calculate the power deposition
        profile [m].
    plasmaLim: float, optional
        Radial size of the plasma [m]. If plasmaLim is smaller than 
        max(radialPositions), then plasmaLim is reset to max(radialPositions).
        Useful when making plots in normalized flux coordinates.
        The default is 0.2m
    beamPower: float, optional
        Input beam power [W].
        The default of 1e6
    ionSpecies : str, optional
        Species of the neutral beam. The default is 'D'.
    species : str, optional
        Species of the plasma. The default is 'D2'.
    makeplot : boolean, optional
        Make a plot of the data. The default is False.

    Returns
    -------
    radialPositions : np.array
        Radial positions along which the power deposition profile is 
        calculated [m].
    depositionProfile2D : np.array
        Deposition profile of the beam power as it travels through the plasma.
        [W/m^2].
    normFluxCoords: np.array
        Normalized flux coordinates for plotting the data in flux coordinates.
        The normalization is set by plasmaLim.
    radialdepositionProfile : np.array
        Radial power deposition profile. This can be plotted against radial
        positions or normFluxCoords.
    """
    
    if plasmaLim < np.max(radialPositions):
        plasmaLim = np.max(radialPositions)
    
    # Interpolate the 1D radial density profile onto a 2D mesh
    xArr = np.linspace(np.min(radialPositions), np.max(radialPositions), len(radialPositions))
    yArr = np.linspace(np.min(radialPositions), np.max(radialPositions), len(radialPositions))
    XARR, YARR = np.meshgrid(xArr, yArr)
    RARR = np.sqrt(XARR**2 + YARR**2)
    PHIARR = np.arctan2(YARR, XARR) # goes from -pi to pi
    
    # 1D phi array for parsing through the data
    phiArr = np.linspace(-np.pi*0.99, np.pi*0.99, len(radialPositions))
    
    # Interpolation function for the density data
    radialProfileFunc = sc.interpolate.CubicSpline(radialPositions, densityProfile)
    
    densityProfile2D = radialProfileFunc(RARR)
    # Remove any values <0
    densityProfile2D[densityProfile2D<0] = 0
    
    # Calculate the power deposition profile at each y-position
    beamPower2D = np.zeros_like(RARR)
    for i in range(len(XARR)):
        
        _, beamPower2D[i], _, _ = power_deposition_profile_chord(beamEnergy, densityProfile2D[i], XARR[i], plasmaLim=plasmaLim, beamPower=1)
        
        # Correct for the gaussian beam effect
        beamPower2D[i] *= np.exp(-(yArr[i]**2 / (2*beamWidth**2)))
    
    # Scale the beam power
    beamPower2D *= beamPower/(beamWidth*np.sqrt(2*np.pi))
    
    # Calculate the deposition profile
    depositionProfile2D = np.abs(np.gradient(beamPower2D, radialPositions, axis=1))
    
    # Make an interpolation function for the deposition profile
    interpFunc = sc.interpolate.LinearNDInterpolator(list(zip(RARR.flatten(), PHIARR.flatten())), depositionProfile2D.flatten())
    
    # Normalized flux coordinates
    radialPositionsPositive = radialPositions[radialPositions >= 0]
    fluxCoordinates = radialPositionsPositive ** 2
    normFluxCoords = fluxCoordinates / (plasmaLim**2)
    
    # Get the radial deposition profile
    radialDepositionProfile = np.zeros_like(radialPositionsPositive)
    for i in range(len(radialPositionsPositive)):
        
        tempArr = np.zeros_like(phiArr)
        for j in range(len(phiArr)):
            
            # Add the data from the point to radialDepositionProfile
            if np.isnan(float(interpFunc(radialPositionsPositive[i], phiArr[j]))):
                continue
            else:
                tempArr[j] = float(interpFunc(radialPositionsPositive[i], phiArr[j]))
                
        # Account for the jacobian in polar coordinates
        radialDepositionProfile[i] = 2 * np.pi * radialPositionsPositive[i] * np.average(tempArr)
                
    if makeplot == True:
        
        fig = plt.figure(figsize=(20, 16), tight_layout='True')
        
        ax1 = fig.add_subplot(221)
        pltObj1 = ax1.contourf(XARR, YARR, densityProfile2D, levels=100)
        ax1.set_title(r'Plasma Density [m$^{-3}$]', y=1.1)
        cbar1 = fig.colorbar(pltObj1, ticks=np.linspace(0, np.max(densityProfile2D), 5))
        ax1.set_xlabel('X [m]')
        ax1.set_ylabel('Y [m]')
        
        ax2 = fig.add_subplot(222)
        pltObj2 = ax2.contourf(XARR, YARR, beamPower2D/1e6, levels=100)
        ax2.set_title(r'Beam Power Density [MW/m]', y=1.1)
        cbar2 = fig.colorbar(pltObj2, ticks=np.round(np.linspace(0, np.max(beamPower2D)/1e6, 5)))
        ax2.set_xlabel('X [m]')
        ax2.set_ylabel('Y [m]')
        
        ax3 = fig.add_subplot(223)
        pltObj3 = ax3.contourf(XARR, YARR, depositionProfile2D/1e6, levels=100)
        ax3.set_title(r'Deposition Profile [MW/m$^2$]', y=1.1)
        ax3.set_xlabel('X [m]')
        ax3.set_ylabel('Y [m]')
        cbar3 = fig.colorbar(pltObj3, ticks=np.round(np.linspace(0, np.max(depositionProfile2D)/1e6, 5)))
        
        ax4 = fig.add_subplot(224)
        ax4.plot(normFluxCoords, radialDepositionProfile/1e6, linewidth=5)
        ax4.set_ylabel('Deposition Profile [MW/m]')
        ax4.set_xlabel(r'$\Psi / \Psi_0$')
        
        plt.show()
    
    return radialPositions, depositionProfile2D, normFluxCoords, radialDepositionProfile

def power_deposition_profile_gyrocenter(beamEnergy, beamWidth, densityProfile, radialPositions,
                                        fieldStrength=0.3, plasmaLim=0.2, beamPower=1e6, ionSpecies='D', species='D2', makeplot=False):
    
    # Get the 2D deposition profile map
    radialPositions, depositionProfile2D, normFluxCoords, radialDepositionProfile = power_deposition_profile(beamEnergy, beamWidth, densityProfile, radialPositions, plasmaLim=plasmaLim, beamPower=beamPower, ionSpecies=ionSpecies, species=species)
    
    # 2D array for the coordinates of depositionProfile2D
    xArr = np.linspace(np.min(radialPositions), np.max(radialPositions), len(radialPositions))
    yArr = np.linspace(np.min(radialPositions), np.max(radialPositions), len(radialPositions))
    XARR, YARR = np.meshgrid(xArr, yArr)
    RARR = np.sqrt(XARR**2 + YARR**2)
    PHIARR = np.arctan2(YARR, XARR) # goes from -pi to pi
    
    # Calculate the larmor radius
    larmorRad = 0
    if ionSpecies == 'D':
        larmorRad = np.sqrt(4 * const.u * beamEnergy * 0.5 / const.e) / fieldStrength
    if ionSpecies == 'H':
        larmorRad = np.sqrt(2 * const.u * beamEnergy * 0.5 / const.e) / fieldStrength
        
    # Shift the y-axis up by the larmor radius
    YARRnew = YARR + larmorRad
    
    # Make new r and phi arrays
    RARRnew = np.sqrt(XARR**2 + YARRnew**2)
    PHIARRnew = np.arctan2(YARRnew, XARR) # goes from -pi to pi    
    
    # 1D phi array for parsing through the data
    phiArr = np.linspace(-np.pi*0.99, np.pi*0.99, len(radialPositions))
    
    # Make an interpolation function for the deposition profile
    interpFunc = sc.interpolate.LinearNDInterpolator(list(zip(RARRnew.flatten(), PHIARRnew.flatten())), depositionProfile2D.flatten())
    
    # Normalized flux coordinates
    radialPositionsPositive = radialPositions[radialPositions >= 0]
    fluxCoordinates = radialPositionsPositive ** 2
    normFluxCoords = fluxCoordinates / (plasmaLim**2)
    
    # Get the new radial deposition profile
    radialDepositionProfileNew = np.zeros_like(radialPositionsPositive)
    for i in range(len(radialPositionsPositive)):
        
        tempArr = np.zeros_like(phiArr)
        for j in range(len(phiArr)):
            
            # Add the data from the point to radialDepositionProfileNew
            if np.isnan(float(interpFunc(radialPositionsPositive[i], phiArr[j]))):
                continue
            else:
                tempArr[j] = float(interpFunc(radialPositionsPositive[i], phiArr[j]))
                
        # Account for the jacobian in polar coordinates
        radialDepositionProfileNew[i] = 2 * np.pi * radialPositionsPositive[i] * np.average(tempArr)
    
    if makeplot == True:
        
        # Plot the old and new deposition profiles
        fig = plt.figure(figsize=(20, 16), tight_layout='True')
           
        ax1 = fig.add_subplot(221)
        pltObj1 = ax1.contourf(XARR, YARR, depositionProfile2D/1e6, levels=100)
        ax1.set_title(r'Deposition Profile Old [MW/m$^2$]', y=1.1)
        ax1.set_xlabel('X [m]')
        ax1.set_ylabel('Y [m]')
        ax1.set_xlim(-0.2, 0.2)
        ax1.set_ylim(-0.2, 0.2)
        cbar1 = fig.colorbar(pltObj1, ticks=np.round(np.linspace(0, np.max(depositionProfile2D)/1e6, 5)))
        
        ax2 = fig.add_subplot(222)
        pltObj2 = ax2.contourf(XARR, YARRnew, depositionProfile2D/1e6, levels=100)
        ax2.set_title(r'Deposition Profile New [MW/m$^2$]', y=1.1)
        ax2.set_xlabel('X [m]')
        ax2.set_ylabel('Y [m]')
        ax2.set_xlim(-0.2, 0.2)
        ax2.set_ylim(-0.2, 0.2)
        cbar2 = fig.colorbar(pltObj2, ticks=np.round(np.linspace(0, np.max(depositionProfile2D)/1e6, 5)))
        
        ax4 = fig.add_subplot(224)
        ax4.plot(normFluxCoords, radialDepositionProfile/1e6, linewidth=5, label='Birth Point')
        ax4.plot(normFluxCoords, radialDepositionProfileNew/1e6, linewidth=5, label='Gyrocenter')
        ax4.set_ylabel('Deposition Profile [MW/m]')
        ax4.set_xlabel(r'$\Psi / \Psi_0$')
        ax4.legend()
        
        plt.show()
    
    return normFluxCoords, radialDepositionProfileNew

#%% Load synthetic data

#Load the synthetic data from Tony
rawData = np.load('C:/Users/kunal/Downloads/32.npz')

timeArr = rawData['t']*1000 #ms
xArr = rawData['x']
yArr = rawData['y']
zArr = rawData['z']

# The data structure is-
# 0 - time
# 1 - z
# 2 - y
# 3 - x
# I only care about 1 z-position
densArr = rawData['ne'][:,10,:,:]

#Rescale the density to some WHAM relevant value
maxDens = 20*3e19 #m^{-3}
densArr/=np.max(densArr)
densArr*=maxDens

#Replace all negative density values with 0
densArr[densArr<0] = 0

#Rescale the distances to WHAM size
maxDist = 15 #cm
xArr/=np.max(xArr)
xArr*=maxDist
yArr/=np.max(yArr)
yArr*=maxDist

#Plotting arrays
XARR, YARR = np.meshgrid(xArr, yArr)

#%% Shine-thru signal for 11 detectors

### Calculate the shine-thru fraction

detectorPosArr = np.array([4.213,
                           3.504,
                           2.795,
                           2.087,
                           1.387,
                           0,
                           -1.024,
                           -1.732,
                           -2.441,
                           -3.150,
                           -3.858]) * 2.54 #cm

#Array to store the line integrated densities
integratedDensArr = np.zeros(shape=(len(timeArr), len(detectorPosArr)))
#Array to store the shine-thru fractions
shineThruFracArr = np.zeros(shape=(len(timeArr), len(detectorPosArr)))

#Go over each timestep
for i in range(len(timeArr)):
    
    #Go over each detector position
    for j in range(len(detectorPosArr)):
        
        #Get the index of the x value closest to the detector position in xArr
        closestIndex = (np.abs(xArr - detectorPosArr[j])).argmin()
        
        #Get the 1D density array at that x value
        lineDensArr = densArr[i, :, closestIndex]
        
        #Get the line integrated density
        integratedDens = np.trapz(y=lineDensArr, dx=(xArr[1]-xArr[0])/100)
        integratedDensArr[i, j] = integratedDens
        
        #Get the neutral beam shine-thru fraction
        shineThruFrac = neutral_shine_thru(25e3, integratedDens)
        shineThruFracArr[i, j] = shineThruFrac

### Plot the data

#Colors for the shine-thru array positions
cmap = matplotlib.cm.get_cmap('winter')
detectorPosColors = cmap((detectorPosArr/np.max(detectorPosArr)))

fig = plt.figure(figsize=(35, 15), constrained_layout=True)

subfigs = fig.subfigures(1, 3)
mainTitleArray = [r'n$_i$ [m$^{-3}$]', r'$\int n.dl$ [m$^{-2}$]', 'Shine-thru (%)']

for outerInd, subfig in enumerate(subfigs.flat):
    
    if outerInd == 0:
        
        ax = subfig.subplots(1,1)
        
        pltObj = ax.contourf(XARR, YARR, densArr[1], 
                             levels=np.linspace(0, maxDens, 100),
                             cmap = 'inferno')
        
        #Plot the SEE detectors line of sights
        for i in range(len(detectorPosArr)):
            
            ax.axhline(detectorPosArr[i], 
                       color = detectorPosColors[i],
                       linestyle = 'dashed',
                       linewidth = 5)
        
        ax.set_xlabel('x [cm]')
        ax.set_ylabel('y [cm]')
        ax.set_title(mainTitleArray[outerInd])
        
        ax.set_aspect('equal')
        
        cbar = fig.colorbar(pltObj, ticks=np.linspace(0, maxDens, 5))
    
    elif outerInd == 1:
        
        subfig.suptitle(mainTitleArray[outerInd])
        axs = subfig.subplots(len(detectorPosArr), 1)
        
        #Go over each sub-subplot
        for innerInd, ax in enumerate(axs.flat):
            
            ax.plot(timeArr, integratedDensArr[:, innerInd],
                    linewidth = 5, color='orange')
            
            ax.set_ylim(0, np.max(integratedDensArr))
            ax.set_xlim(0, np.max(timeArr))
            
            if innerInd < len(detectorPosArr)-1:    
                ax.set_xticks([])
            else:
                ax.set_xlabel('Time [ms]')
    
    else:
        
        subfig.suptitle(mainTitleArray[outerInd])
        axs = subfig.subplots(len(detectorPosArr), 1)
        
        #Go over each sub-subplot
        for innerInd, ax in enumerate(axs.flat):
            
            ax.plot(timeArr, shineThruFracArr[:, innerInd]*100,
                    linewidth = 5, color='orange')
            
            # ax.set_ylim(50, 100)
            ax.set_xlim(0, np.max(timeArr))
            
            if innerInd < len(detectorPosArr)-1:    
                ax.set_xticks([])
            else:
                ax.set_xlabel('Time [ms]')
 
plt.show()

#%% Spectrogram of all the data

#Take the spectrogram of a single channel to get the time and frequency axis sizes
f, t, Sxx = sc.signal.spectrogram(x = shineThruFracArr[:, 5], 
                                  fs = 1000 / (timeArr[1] - timeArr[0]),
                                  window = np.ones(100), 
                                  nfft = 100,
                                  noverlap = 99)

#Array to store the spectrograms of all the channels
spectrogramData = np.zeros(shape = (len(detectorPosArr),
                                    len(f),
                                    len(t)))

#Go over each channel and take the spectrogram
for i in range(len(detectorPosArr)):
    
    #Get the current spectrogram
    fTemp, tTemp, Sxx = sc.signal.spectrogram(x = shineThruFracArr[:, i], 
                                              fs = 1000 / (timeArr[1] - timeArr[0]),
                                              window = np.ones(100), 
                                              nfft = 100,
                                              noverlap = 99)
    
    #Store the data into spectrogramData
    spectrogramData[i] = Sxx

#### Plot all the data

for i in range(len(timeArr)):

    # if i%20 == 0:
    if i == 1:
        
        print(f'{i} of {len(timeArr)}')
    
        fig = plt.figure(constrained_layout=True, figsize=(30, len(detectorPosArr)*1))
        gs = fig.add_gridspec(len(detectorPosArr), 2,
                              width_ratios=[1, 2])
        
        #### Plot the raw density data
        ax = fig.add_subplot(gs[:, 0])
        
        cmap = matplotlib.cm.get_cmap('winter')
        detectorPosColors = cmap((detectorPosArr/np.max(detectorPosArr)))
        
        pltObj = ax.contourf(XARR, YARR, densArr[i], 
                             levels=np.linspace(0, maxDens, 100),
                             cmap = 'inferno')
        
        #Plot the SEE detectors line of sights
        for j in range(len(detectorPosArr)):
            
            ax.axhline(detectorPosArr[j], 
                       color = detectorPosColors[j],
                       linestyle = 'dotted',
                       linewidth = 5)
        
        ax.set_xlabel('x [cm]')
        ax.set_ylabel('y [cm]')
        ax.set_title(r'n$_i$ [m$^{-3}$]')
        
        ax.set_aspect('equal')
        
        cbar = fig.colorbar(pltObj, ticks=np.linspace(0, maxDens, 5))
        
        #### Plot the spectrograms
        
        for j in range(len(detectorPosArr)):
            
            ax = fig.add_subplot(gs[j, 1])
            
            #Spectrogram contour
            pltObj = ax.contourf(t*1e3, f, spectrogramData[j], 
                                 cmap='inferno', levels=200)
            #Time vertical line
            ax.axvline(timeArr[i], 
                       color = detectorPosColors[j],
                       linestyle = 'dotted',
                       linewidth = 5)
            
            ax.set_ylim(0, 7500)
            ax.set_xlim(0.25, 11.25)
            
            if j == len(detectorPosArr)-1:
                ax.set_xlabel('Time [ms]')
            else:
                ax.set_xticks([])
                ax.set_yticks([])
                
        plt.show()
        # plt.savefig(plotDest+'Spectrogram/'+f'{i : 05d}'[1:]+'.png')
        # plt.close()

#%% Spectrogram of a single channel

singleChannel = shineThruFracArr[:, 5]
freq = 1000 / (timeArr[1] - timeArr[0])

f, t, Sxx = sc.signal.spectrogram(singleChannel, freq, window=np.ones(200), nfft=200, noverlap=199)
# f, t, Sxx = sc.signal.spectrogram(singleChannel, freq, window=('boxcar', 50), nfft=50)

fig = plt.figure(figsize=(35, 15), constrained_layout=True)

#### Plot the raw data
ax = fig.add_subplot(211)

ax.plot(timeArr, singleChannel*100,
        linewidth=5)

ax.set_ylabel('Shine-thru (%)')

ax.set_xlim(0, 12)
ax.set_xticks([])

#### Plot the spectrogram
ax = fig.add_subplot(212)

ax.contourf(t*1e3, f, Sxx,
            cmap='inferno', levels=200)

ax.set_ylabel('Frequency [Hz]')
ax.set_xlabel('Time [ms]')

ax.set_xlim(0, 12)
ax.set_ylim(0, 2500)

plt.show()

#%% Generate lookup table
"""
The goal of this code block is to generate a lookup table for various line 
integrated densities and NBI energies. This is because in the actual
experiment, we will have to infer the line integrated densities from the NBI
shine-thru % and NBI voltage at that instant in time.
"""

#Line integrated densities to scan over
lineDensScanArr = np.logspace(17, 21, 100)

#NBI voltages to scan over [eV]
nbiVoltageScanArr = np.arange(4e3, 80e3, 1e3)

#Array to store the shine=thru %
shineThruTable = np.zeros(shape=(len(lineDensScanArr),
                                 len(nbiVoltageScanArr)))

#Go over each density
for i in range(len(lineDensScanArr)):
    
    print(f'{i} of {len(lineDensScanArr)}')
    
    #Go over each NBI voltage
    for j in range(len(nbiVoltageScanArr)):
        
        #Get the neutral beam shine-thru fraction
        shineThruFrac = neutral_shine_thru(nbiVoltageScanArr[j], lineDensScanArr[i],
                                           ionSpecies='H', species='H2')
        
        shineThruTable[i, j] = shineThruFrac
#%%
# Save the data as a .npz file
np.savez(dataDest+'shine_thru_table.npz', 
          shineThruTable = shineThruTable, 
          lineDensScanArr = lineDensScanArr,
          nbiVoltageScanArr = nbiVoltageScanArr)

print('Finished saving the data')

#### Plot the data
fig = plt.figure(figsize=(12, 8), constrained_layout=True)
ax = fig.add_subplot(111)

pltObj = ax.contourf(nbiVoltageScanArr/1e3, np.log10(lineDensScanArr), shineThruTable*100,
                     cmap='inferno', levels=np.linspace(0, 100, 200))

cbar = fig.colorbar(pltObj, ticks=np.linspace(0, 100, 5))
cbar.set_label('Shine-Thru %')

ax.set_xlabel('NBI Voltage [kV]')
ax.set_ylabel(r'Line Integrated Density [$\log(\int n\cdot dl)$]')

plt.savefig(plotDest+'shine_thru_contour.png', dpi=600, bbox_inches='tight')
plt.show()
#%%
#### Plot the data for a given voltage slice

fig = plt.figure(figsize=(12, 8), tight_layout=True)
ax = fig.add_subplot(111)

voltagesToPlot = [10, 25, 80]

for i in range(len(voltagesToPlot)):
    
    voltageInd = (np.abs(nbiVoltageScanArr - voltagesToPlot[i]*1e3)).argmin()
    
    ax.plot(lineDensScanArr, shineThruTable[:, voltageInd]*100, 
            linewidth = 5,
            label = f'{voltagesToPlot[i]}keV')

ax.set_xscale('log')
ax.set_ylim(0, 100)
ax.legend()
ax.set_xlabel(r'$\int n\cdot dl$ [m$^{-2}$]')
ax.set_ylabel('Shine-Thru %')

plt.show()
# plt.savefig(plotDest+'shine_thru_lineplot.png', dpi=600, bbox_inches='tight')
# plt.close()

#%% REAL ANALYSIS- Shine-thru % to line integrated density

# We expect to be able to get the shine-thru % directly from the signal by
# comparing to a shot with no plasma

#### Load the data

# =============================================================================
# Line integrated density lookup table
# =============================================================================
lookupTable = np.load(dataDest+'shine_thru_table.npz')

shineThruTable = lookupTable['shineThruTable']
lineDensScanArr = lookupTable['lineDensScanArr']
nbiVoltageScanArr = lookupTable['nbiVoltageScanArr']

# =============================================================================
# NBI voltage vs time
# =============================================================================
shotNum = 25

#Beam characteristics time offset
offsetTimeArr = {25:-7.45, 28:-7.41, 29:-7.44, 31:-8.34, 33:-8.34, 35:-7.74, 36:-8.31, 37:-8.35}

npz_filepath = f'C:/Users/kunal/OneDrive - UW-Madison/WHAM/Data/Beam Data 12-20-23/shotnum_2312200{shotNum}.npz'

#Load the npz object
npzObj = np.load(npz_filepath)
#Beam Current [A]
beamI = npzObj['arr_0']
#Beam Voltage [kV]
beamV = npzObj['arr_1']
#Beam Power [kW]
beamPow = npzObj['arr_2']
#Time Array
timeArrBeamParams = npzObj['arr_3']
#Offset the time array to match the picoscope data. This is done manually as
#the picoscope and beam do not have the same trigger.
timeArrBeamParams += offsetTimeArr[shotNum]

# Create an interpolation function for the NBI voltage as the timebase for the
# shine-thru and NBI voltage signals may not be the same
beam_voltage_function = sc.interpolate.interp1d(timeArrBeamParams, beamV)

# =============================================================================
# Shine-thru % vs. time
# =============================================================================

shineThruFracArr = shineThruFracArr
timeArrShineThru = timeArr

#### Calculate the line integrated density

# Array to store the line integrated density
lineIntegratedDensArr = np.zeros(shape=np.shape(shineThruFracArr))

# Go over each timestep
for i in range(len(timeArrShineThru)):
    
    # Current time value
    currTime = timeArrShineThru[i]
    
    # Get the NBI voltage at this timestep [eV]
    currNBIVoltage = np.round(beam_voltage_function(currTime)) * 1000
    
    # Get the index of currNBIVoltage in nbiVoltageScanArr
    nbiVoltageInd = np.where(nbiVoltageScanArr == currNBIVoltage)[0][0]
    
    # Get the shine-thru vs. density for this beam voltage
    currShineThruTable = shineThruTable[:, nbiVoltageInd]
    
    # Go over each shine-thru detector
    for j in range(len(shineThruFracArr[0])):
    
        # Index where the measured shine-thru matches closest to the lookup table
        lineDensInd = (np.abs(currShineThruTable - shineThruFracArr[i, j])).argmin()
        
        #Add that line integrated density to the array
        lineIntegratedDensArr[i, j] = lineDensScanArr[lineDensInd]
        
#%% Compare line integrated density from the simulation vs from the lookup table

# =============================================================================
# Simulation line-integrated density
# =============================================================================

simulationDensArr = integratedDensArr
simulationTimeArr = timeArr

# =============================================================================
# 'Measured' line integrated density
# =============================================================================

measuredDensArr = lineIntegratedDensArr
mesauredTimeArr = timeArr

#### Plot all chords

fig = plt.figure(constrained_layout=True, figsize=(20, len(detectorPosArr)*2))
gs = fig.add_gridspec(len(measuredDensArr[0]))

# Go over each detector
for i in range(len(measuredDensArr[0])):
    
    ax = fig.add_subplot(gs[i])
    
    ax.plot(simulationTimeArr, simulationDensArr[:, i], 
            color='red', label='Simulation', linewidth=5)
    
    ax.plot(mesauredTimeArr, measuredDensArr[:, i], 
            color='blue', label='Measured', linewidth=5)
    
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 1e20)
    
    #Only plot the time axis and legend for the last plot
    if i == len(measuredDensArr[0])-1:
        ax.set_xlabel('Time [ms]')
        ax.set_ylabel(r'm$^{-2}$')
        
    elif i == 0:
        ax.text(6, 1.1e20, 'From Table', color='blue')
        ax.text(8, 1.1e20, 'Simulated', color='red')
        ax.text(2, 1.1e20, 'Line Integrated Density', color='black')
        ax.tick_params(labelleft=False, labelbottom=False)
        
    else:
        ax.tick_params(labelleft=False, labelbottom=False)
        
plt.savefig(plotDest+'simulation_vs_table.png', dpi=600, bbox_inches='tight')
plt.show()
plt.close()

#### Plot central chord

fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111)

ax.plot(simulationTimeArr, simulationDensArr[:, 5],
        color='red', label='Simulation', linewidth=5)

ax.plot(mesauredTimeArr, measuredDensArr[:, 5], 
        color='blue', label='From Table', linewidth=5)

ax.set_xlim(0, 12)
ax.set_ylim(0, 1e20)

ax.set_xlabel('Time [ms]')
ax.set_ylabel(r'm$^{-2}$')

ax.legend(loc=1)

plt.savefig(plotDest+'simulation_vs_table_central_chord.png', dpi=600, bbox_inches='tight')
plt.show()
plt.close()

#%% REAL ANALYSIS- Radial density profile

import abel

radialDensProfilePlotDest = 'C:/Users/kunal/OneDrive - UW-Madison/WHAM/Plots/SEE Synthetic Diagnostic/Radial Profile/'

# =============================================================================
#Array with the radial offsets of all the detectors
radialOffsetDetectors = np.abs(detectorPosArr) /100 #cm to m
#Sorted
sortedRadialOffsetDetectors = np.sort(radialOffsetDetectors)

#Array to store the radial density profile from Abel inversions
radialDensCalc = np.zeros(shape=(len(integratedDensArr), 100))
# =============================================================================


# =============================================================================
#Convert (x,y) to r positions for the simulation data
RARR = np.sqrt(XARR**2 + YARR**2) / 100 #cm to m
#Flatten into a 1D array
radialArrSim = RARR.flatten()
#Sorted
radialArrSortedSim = np.sort(radialArrSim)
#Unique values
uniqueRadialArrSim = np.unique(radialArrSortedSim)

#Array to store the radial density profile from the simulation
radialDensSim = np.zeros(shape=(len(timeArr),
                                len(uniqueRadialArrSim)))
# =============================================================================

#Go over each timestep and get the radial density from both methods
for i in range(len(timeArr)):
# for i in range(20):
    
    if i%20 == 0:
    
        fig = plt.figure(figsize=(30, 8))
        gs = fig.add_gridspec(1, 2,
                              width_ratios=[1, 1])
        
        # =====================================================================
        # Simulation contour plot
        # =====================================================================
        
        ax = fig.add_subplot(gs[0, 0])
        
        cmap = matplotlib.cm.get_cmap('winter')
        detectorPosColors = cmap((detectorPosArr/np.max(detectorPosArr)))
        
        pltObj = ax.contourf(XARR, YARR, densArr[i], 
                             levels=np.linspace(0, maxDens, 100),
                             cmap = 'inferno')
        
        #Plot the SEE detectors line of sights
        for j in range(len(detectorPosArr)):
            
            ax.axhline(detectorPosArr[j], 
                       color = detectorPosColors[j],
                       linestyle = 'dotted',
                       linewidth = 5)
        
        ax.set_xlabel('x [cm]')
        ax.set_ylabel('y [cm]')
        ax.set_title(r'n$_i$ [m$^{-3}$]')
        
        ax.set_aspect('equal')
        
        cbar = fig.colorbar(pltObj, ticks=np.linspace(0, maxDens, 5))
        
        # =====================================================================
        # Radial profiles
        # =====================================================================
        
        ax = fig.add_subplot(gs[0, 1])
        
        #### Abel inversion density
        
        #Line integrated density at this timestep
        currDensArr = lineIntegratedDensArr[i, :]
        
        #Sort this array based on the detector positions
        currDensSorted = np.array([x for _,x in sorted(zip(radialOffsetDetectors, currDensArr))])
        
        #Add a few points with dens = 0 to make the Abel inversion work better
        abelInversionDensArr = np.zeros(shape = len(currDensSorted)+8)
        abelInversionDensArr[:len(currDensSorted)] = currDensSorted
        abelInversionDensArr[len(currDensSorted):] = np.zeros(8)
        
        #Add the same number of points for the shine-thru detectors
        abelInversionRadialArr = np.zeros(shape = len(sortedRadialOffsetDetectors)+8)
        abelInversionRadialArr[:len(sortedRadialOffsetDetectors)] = sortedRadialOffsetDetectors
        abelInversionRadialArr[len(sortedRadialOffsetDetectors):] = np.linspace(0.12, 0.19, 8)
        
        # Interpolate the data to go from 11 chords to 100
        abelInterpRadialArr = np.linspace(0, 0.2, 100)
        abelInterpDensArr = np.interp(abelInterpRadialArr, abelInversionRadialArr, abelInversionDensArr)
        
        #Abel invert the data
        abel11Chords = abel.direct.direct_transform(abelInversionDensArr,
                                                          r = abelInversionRadialArr,
                                                          direction = 'inverse',
                                                          method = 'onion_peeling',
                                                          degree = 3,
                                                          correction=True)[:len(currDensSorted)]
        
        currRadialDensCalc = abel.direct.direct_transform(abelInterpDensArr,
                                                          r = abelInterpRadialArr,
                                                          direction = 'inverse',
                                                          method = 'onion_peeling',
                                                          degree = 3,
                                                          correction=True)
        
        #Append to the array
        radialDensCalc[i, :] = currRadialDensCalc
        
        ax.scatter(abelInterpRadialArr*100, radialDensCalc[i, :], 
                   color='blue', label='Abel Interpolated', s=200, zorder=5)
        
        ax.scatter(sortedRadialOffsetDetectors*100,  abel11Chords, 
                    color='green', label='Abel 11 chords', s=200, zorder=10)
        
        #### Simulation density
        
        #Get the current 2D simulation density
        currSimDens = densArr[i]
        
        #Flatten into a 1D array
        flatSimDensArr = currSimDens.flatten()
        
        #Sort this array based on the simulation mesh
        flatSimDensArr = np.array([x for _,x in sorted(zip(radialArrSim, flatSimDensArr))])
        
        #Go over each unique radial value in the simulation and get the average density there
        
        for j in range(len(uniqueRadialArrSim)):
            
            denstoAvgArr = flatSimDensArr[radialArrSortedSim == uniqueRadialArrSim[j]]
            
            radialDensSim[i, j] = np.average(denstoAvgArr)
            
        ax.scatter(uniqueRadialArrSim*100, radialDensSim[i, :], 
                   color='red', label='Simulation Profile', s=25)
        
        ax.set_title('Time = '+str(np.round(timeArr[i],2))+'ms')
        ax.set_xlim(0, 20)
        ax.set_ylim(0, 6e20)
        ax.set_xlabel('r [cm]')
        ax.set_ylabel(r'n$_i$ [m$^{-3}$]')
        
        ax.legend(loc=1)
        
        plt.savefig(radialDensProfilePlotDest+f'{i : 05d}'[1:]+'.png', bbox_inches='tight')
        plt.close()

#%% REAL ANALYSIS- Spectrogram

# Load the measured line integrated density
lineIntegratedDensArr = lineIntegratedDensArr
# Load the associated time axis
timeArrShineThru = timeArrShineThru

# Window shape for spectrogram
windowSpectrogram = sc.signal.get_window('tukey', 200)
# Frequency of the data
freq = 1000 / (timeArrShineThru[1] - timeArrShineThru[0])

#Take the spectrogram of a single channel to get the time and frequency axis sizes
f, t, Sxx = sc.signal.spectrogram(x = lineIntegratedDensArr[:, 0], 
                                  fs = freq,
                                  window = windowSpectrogram, 
                                  nfft = 200,
                                  noverlap = 199)

#Array to store the spectrograms of all the channels
spectrogramData = np.zeros(shape = (len(lineIntegratedDensArr[0]),
                                    len(f),
                                    len(t)))

#Go over each channel and take the spectrogram
for i in range(len(spectrogramData)):
    
    #Get the current spectrogram
    fTemp, tTemp, Sxx = sc.signal.spectrogram(x = lineIntegratedDensArr[:, i], 
                                              fs = freq,
                                              window = windowSpectrogram, 
                                              nfft = 200,
                                              noverlap = 199)
    
    #Store the data into spectrogramData
    spectrogramData[i] = Sxx
    
# Set all 0 values to 1e-5 (helps when taking the log)
spectrogramData[spectrogramData == 0.0] = 1e-5

#### Plot all the spectrograms

for i in range(len(timeArrShineThru)):

    # if i%20 == 0:
    if i == 1:
        
        print(f'{i} of {len(timeArrShineThru)}')
    
        fig = plt.figure(constrained_layout=True, figsize=(30, len(detectorPosArr)*1))
        gs = fig.add_gridspec(len(detectorPosArr), 2,
                              width_ratios=[1, 2])
        
        #### Plot the raw density data
        ax = fig.add_subplot(gs[:, 0])
        
        cmap = matplotlib.cm.get_cmap('winter')
        detectorPosColors = cmap((detectorPosArr/np.max(detectorPosArr)))
        
        pltObj = ax.contourf(XARR, YARR, densArr[i], 
                             levels=np.linspace(0, maxDens, 100),
                             cmap = 'inferno')
        
        #Plot the SEE detectors line of sights
        for j in range(len(detectorPosArr)):
            
            ax.axhline(detectorPosArr[j], 
                       color = detectorPosColors[j],
                       linestyle = 'dotted',
                       linewidth = 5)
        
        ax.set_xlabel('x [cm]')
        ax.set_ylabel('y [cm]')
        ax.set_title(r'n$_i$ [m$^{-3}$]')
        
        ax.set_aspect('equal')
        
        cbar = fig.colorbar(pltObj, ticks=np.linspace(0, maxDens, 5))
        
        #### Plot the spectrograms
        
        for j in range(len(detectorPosArr)):
            
            ax = fig.add_subplot(gs[j, 1])
            
            #Spectrogram contour
            pltObj = ax.contourf(t*1e3, f, np.log(spectrogramData[j]), 
                                 cmap='inferno', levels=200)
            #Time vertical line
            ax.axvline(timeArrShineThru[i], 
                       color = detectorPosColors[j],
                       linestyle = 'dotted',
                       linewidth = 5)
            
            ax.set_ylim(0, 7500)
            ax.set_xlim(0.25, 11.25)
            
            if j == len(detectorPosArr)-1:
                ax.set_xlabel('Time [ms]')
            else:
                ax.set_xticks([])
                ax.set_yticks([])
                
        plt.show()
        # plt.savefig(plotDest+'Spectrogram/'+f'{i : 05d}'[1:]+'.png')
        # plt.close()

#### Plot 1 spectrogram

# Data from a single detector
singleChannel = lineIntegratedDensArr[:, 5]

# Remove the average to just study the oscillations
singleChannelOsc = singleChannel - np.mean(singleChannel)

# Frequency of data collection
freq = 1000 / (timeArrShineThru[1] - timeArrShineThru[0])

# Window shape for spectrogram
window = sc.signal.get_window('tukey', 200)
f, t, Sxx = sc.signal.spectrogram(singleChannelOsc, freq, window=window, nfft=200, noverlap=199)

# Set all 0 values to 1e-5 (helps when taking the log)
Sxx[Sxx == 0.0] = 1e-5

fig = plt.figure(figsize=(35, 15), constrained_layout=True)

#### Plot the raw data
ax = fig.add_subplot(211)

ax.plot(timeArrShineThru, singleChannel*100,
        linewidth=5)

ax.set_ylabel(r'$\int n \cdot dl$ [m$^{-2}$]')

ax.set_xlim(0, 12)
ax.set_xticks([])

#### Plot the spectrogram
ax = fig.add_subplot(212)

ax.contourf(t*1e3, f, np.log(Sxx),
            cmap='inferno', levels=200)

ax.set_ylabel('Frequency [Hz]')
ax.set_xlabel('Time [ms]')

ax.set_xlim(0, 12)
ax.set_ylim(0, 5000)

plt.show()

#%% Shine-thru signal at SEE positions

# x-positions of the 4 detectors
detectorPosArr = np.array([-3.543, -1.772, 0, 1.772, 3.543]) * 2.54 #cm

#Array to store the line integrated densities
integratedDensArr = np.zeros(shape=(len(timeArr), len(detectorPosArr)))
#Array to store the shine-thru fractions
shineThruFracArr = np.zeros(shape=(len(timeArr), len(detectorPosArr)))

#Go over each timestep
for i in range(len(timeArr)):
    
    #Go over each detector position
    for j in range(len(detectorPosArr)):
        
        #Get the index of the x value closest to the detector position in xArr
        closestIndex = (np.abs(xArr - detectorPosArr[j])).argmin()
        
        #Get the 1D density array at that x value
        lineDensArr = densArr[i, :, closestIndex]
        
        #Get the line integrated density
        integratedDens = np.trapz(y=lineDensArr, dx=(xArr[1]-xArr[0])/100)
        integratedDensArr[i, j] = integratedDens
        
        #Get the neutral beam shine-thru fraction
        shineThruFrac = neutral_shine_thru(25e3, integratedDens)
        shineThruFracArr[i, j] = shineThruFrac
        
#%% Plot the shine-thru data

#Colors for the shine-thru array positions
cmap = matplotlib.cm.get_cmap('winter')
detectorPosColors = cmap((detectorPosArr/np.max(detectorPosArr)))

fig = plt.figure(figsize=(35, 15), constrained_layout=True)

subfigs = fig.subfigures(1, 3)
mainTitleArray = [r'n$_i$ [m$^{-3}$]', r'$\int n.dl$ [m$^{-2}$]', 'Shine-thru (%)']

for outerInd, subfig in enumerate(subfigs.flat):
    
    if outerInd == 0:
        
        ax = subfig.subplots(1,1)
        
        pltObj = ax.contourf(XARR, YARR, densArr[1], 
                             levels=np.linspace(0, maxDens, 100),
                             cmap = 'inferno')
        
        #Plot the SEE detectors line of sights
        for i in range(len(detectorPosArr)):
            
            ax.axhline(detectorPosArr[i], 
                       color = detectorPosColors[i],
                       linestyle = 'dashed',
                       linewidth = 5)
        
        ax.set_xlabel('x [cm]')
        ax.set_ylabel('y [cm]')
        ax.set_title(mainTitleArray[outerInd])
        
        ax.set_aspect('equal')
        
        cbar = fig.colorbar(pltObj, ticks=np.linspace(0, maxDens, 5))
    
    elif outerInd == 1:
        
        subfig.suptitle(mainTitleArray[outerInd])
        axs = subfig.subplots(len(detectorPosArr), 1)
        
        #Go over each sub-subplot
        for innerInd, ax in enumerate(axs.flat):
            
            ax.plot(timeArr, integratedDensArr[:, innerInd],
                    linewidth = 5, color='orange')
            
            ax.set_ylim(0, np.max(integratedDensArr))
            ax.set_xlim(0, np.max(timeArr))
            
            if innerInd < len(detectorPosArr)-1:    
                ax.set_xticks([])
            else:
                ax.set_xlabel('Time [ms]')
    
    else:
        
        subfig.suptitle(mainTitleArray[outerInd])
        axs = subfig.subplots(len(detectorPosArr), 1)
        
        #Go over each sub-subplot
        for innerInd, ax in enumerate(axs.flat):
            
            ax.plot(timeArr, shineThruFracArr[:, innerInd]*100,
                    linewidth = 5, color='orange')
            
            ax.set_ylim(50, 100)
            ax.set_xlim(0, np.max(timeArr))
            
            if innerInd < len(detectorPosArr)-1:    
                ax.set_xticks([])
            else:
                ax.set_xlabel('Time [ms]')
 
plt.show()

#%% Animate the shine-thru data

import matplotlib.animation as animation

#Colors for the shine-thru array positions
cmap = matplotlib.cm.get_cmap('winter')
detectorPosColors = cmap((detectorPosArr/np.max(detectorPosArr)))

for j in range(len(timeArr)):
    
    if j%15 == 0:
        
        print(f'Timestep {j} of {len(timeArr)}')
        
        fig = plt.figure(figsize=(35, 15), constrained_layout=True)
        fig.suptitle('Time = '+str(np.round(timeArr[j],2))+'ms')
        
        subfigs = fig.subfigures(1, 3)
        mainTitleArray = [r'n$_i$ [m$^{-3}$]', r'$\int n.dl$ [m$^{-2}$]', 'Shine-thru (%)']
        
        for outerInd, subfig in enumerate(subfigs.flat):
            
            if outerInd == 0:
                
                ax = subfig.subplots(1,1)
                
                pltObj = ax.contourf(XARR, YARR, densArr[j], 
                                     levels=np.linspace(0, maxDens, 100),
                                     cmap = 'inferno')
                
                #Plot the SEE detectors line of sights
                for i in range(len(detectorPosArr)):
                    
                    ax.axhline(detectorPosArr[i], 
                               color = detectorPosColors[i],
                               linestyle = 'dashed',
                               linewidth = 5)
                
                ax.set_xlabel('x [cm]')
                ax.set_ylabel('y [cm]')
                ax.set_title(mainTitleArray[outerInd])
                
                cbar = fig.colorbar(pltObj, ticks=np.linspace(0, maxDens, 5))
            
            elif outerInd == 1:
                
                subfig.suptitle(mainTitleArray[outerInd])
                axs = subfig.subplots(len(detectorPosArr), 1)
                
                #Go over each sub-subplot
                for innerInd, ax in enumerate(axs.flat):
                    
                    #Plot the integrated density
                    ax.plot(timeArr, integratedDensArr[:, innerInd],
                            linewidth = 5, color='orange')
                    
                    #Plot the timeslice
                    ax.axvline(timeArr[j], color=detectorPosColors[innerInd], 
                               linewidth=5,
                               linestyle='dashed')
                    
                    ax.set_ylim(0, np.max(integratedDensArr))
                    ax.set_xlim(0, np.max(timeArr))
                    
                    if innerInd < len(detectorPosArr)-1:    
                        ax.set_xticks([])
                    else:
                        ax.set_xlabel('Time [ms]')
            
            else:
                
                subfig.suptitle(mainTitleArray[outerInd])
                axs = subfig.subplots(len(detectorPosArr), 1)
                
                #Go over each sub-subplot
                for innerInd, ax in enumerate(axs.flat):
                    
                    #Plot the shine-thru fraction
                    ax.plot(timeArr, shineThruFracArr[:, innerInd]*100,
                            linewidth = 5, color='orange')
                    
                    #Plot the timeslice
                    ax.axvline(timeArr[j], color=detectorPosColors[innerInd], 
                               linewidth=5,
                               linestyle='dashed')
                    
                    ax.set_ylim(50, 100)
                    ax.set_xlim(0, np.max(timeArr))
                    
                    if innerInd < len(detectorPosArr)-1:    
                        ax.set_xticks([])
                    else:
                        ax.set_xlabel('Time [ms]')
        
        plt.savefig(plotDest+'SEE Animation/'+f'{j : 05d}'[1:]+'.png')
        plt.close()
        
#%% Load real data

import csv
import scipy as sc
from scipy.fftpack import rfft, irfft, fftfreq, fft

# Specify the path to the CSV file
csv_file_path = 'C:/Users/kunal/Documents/Beam Data 12-6-23/vertical_pos (2).csv'

#Arrays to store the data
timeArrReal = [] #ms
ch1Arr = [] #V
ch2Arr = [] #V
ch3Arr = [] #V
ch4Arr = [] #V

# Open the CSV file
with open(csv_file_path, 'r') as file:
    
    # Create a CSV reader object
    csv_reader = csv.reader(file)

    #Skip the 1st 3 rows of the file (header stuff in the way picoscope saves data)
    next(csv_reader)
    next(csv_reader)
    next(csv_reader)

    # Go over all the rows of the file
    for i, row in enumerate(csv_reader):
        
        try:
            
            #Add data to the respective arrays
            timeArrReal.append(float(row[0]))
            ch1Arr.append(float(row[1]))
            ch2Arr.append(float(row[2]))
            ch3Arr.append(float(row[3]))
            ch4Arr.append(float(row[4]))
            
        except:
            
            print(i)
        
#Convert to numpy and remove the DC offset in the signal
timeArrReal = np.array(timeArrReal)
ch1Arr = np.array(ch1Arr) + 2.5
ch2Arr = np.array(ch2Arr) + 2.5
ch3Arr = np.array(ch3Arr) + 2.5
ch4Arr = np.array(ch4Arr) + 2.5

#Crop the time array to match the length of the signal arrays
timeArrReal = timeArrReal[:len(ch1Arr)]

#### fft of the data

fft1 = rfft(ch1Arr)
fft2 = rfft(ch2Arr)
fft3 = rfft(ch3Arr)
fft4 = rfft(ch4Arr)

#Frequency array
fftFreq = sc.fft.fftfreq(len(timeArrReal), (timeArrReal[1] - timeArrReal[0])/1e3)

#Create a copy
fft1Copy = fft1.copy()
fft2Copy = fft2.copy()
fft3Copy = fft3.copy()
fft4Copy = fft4.copy()

#Cut all data above 0.5MHz
fft1Copy[(fftFreq>500e3)] = 0
fft2Copy[(fftFreq>500e3)] = 0
fft3Copy[(fftFreq>500e3)] = 0
fft4Copy[(fftFreq>500e3)] = 0

#Go back to the time domain
filterCH1Arr = irfft(fft1Copy)
filterCH2Arr = irfft(fft2Copy)
filterCH3Arr = irfft(fft3Copy)
filterCH4Arr = irfft(fft4Copy)

#%% Adjust data based on shine-thru signal

#Create an interpolation function for the real data
real_data_func = sc.interpolate.interp1d(timeArrReal, filterCH1Arr)

#Get the real data at each timestep of the synthetic data
realData = real_data_func(timeArr)

#Scale the real data based on the shine-thru signal
adjustedData = realData * shineThruFracArr[:, 1]

#Plot the results

fig = plt.figure(figsize=(30,8))
ax = fig.add_subplot(111)

ax.plot(timeArr, adjustedData, linewidth=5, label='With plasma')
ax.plot(timeArrReal, filterCH1Arr, linewidth=5, label='Without plasma')
ax.axvline(timeArr[-1], linewidth=5, color='black', linestyle='dashed', 
           label='Simulation End')

ax.set_xlabel('Time [ms]')
ax.set_ylabel('Signal [V]')
ax.set_xlim(-1, 25)
ax.set_ylim(0, 4)

ax.legend(loc=(1.01, 0))
ax.grid(True)

plt.savefig(plotDest+'adjusted_signal.png', dpi=600, bbox_inches='tight')
plt.show()

#%% Analyze undershoot of density prediction

# Get the density (measured and from simulation) of the central chord

measuredCentralDens = lineIntegratedDensArr[:, 5]
simulationCentralDens = integratedDensArr[:, 5]
timeArr = timeArr

# Get the NBI voltage and associated time array
beamV = beamV
timeArrBeamParams = timeArrBeamParams

# % difference between simulation and measured
percentDiff = -100 * ((measuredCentralDens - simulationCentralDens) / simulationCentralDens)

fig = plt.figure(figsize=(20, 8), constrained_layout=True)

ax1 = fig.add_subplot(111)
ax1.plot(timeArr, percentDiff, color='red', linewidth=5)
ax1.set_xlabel('Time [ms]')
ax1.set_ylabel('% difference', color='red')
ax1.tick_params(axis='y', labelcolor='red')
ax1.set_xlim(0, 11)

ax2 = ax1.twinx()
ax2.plot(timeArrBeamParams, beamV, color='blue')
ax2.set_ylabel('Beam Voltage [kV]', color='blue')
ax2.tick_params(axis='y', labelcolor='blue')

plt.show()
plt.savefig(plotDest+'density_variation_vs_beamV.png', dpi=600)

#%% Abel inversion testing

#### Gaussian profile with a known amplitude and divergence

def gaussian_profile(amp, stddev):
    
    xArr = np.linspace(-15, 15, 51) / 100
    yArr = np.linspace(-15, 15, 51) / 100
    
    XARR, YARR = np.meshgrid(xArr, yArr)
    
    RARR = np.sqrt(XARR**2 + YARR**2)
    
    exponent = - (RARR/stddev)**2
    densityArr = amp * np.exp(exponent)
    
    return XARR, YARR, densityArr

def tanh_profile(amp, radius, n, m):
    
    xArr = np.linspace(-15, 15, 51) / 100
    yArr = np.linspace(-15, 15, 51) / 100
    
    XARR, YARR = np.meshgrid(xArr, yArr)
    
    RARR = np.sqrt(XARR**2 + YARR**2)
    
    term1 = (RARR/radius)**n
    densityArr = amp*(1-term1)**m
    
    densityArr = np.nan_to_num(densityArr)
    densityArr[densityArr<0] = 0
    
    return XARR, YARR, densityArr

def flat_profile(amp, radius):
    
    xArr = np.linspace(-15, 15, 51) / 100
    yArr = np.linspace(-15, 15, 51) / 100
    
    XARR, YARR = np.meshgrid(xArr, yArr)
    
    RARR = np.sqrt(XARR**2 + YARR**2)
    
    densityArr = np.zeros(shape=np.shape(RARR))
    
    densityArr[RARR<=radius] = amp
    
    return XARR, YARR, densityArr

#### Use one of the fancier abel inversion schemes in the pyAbel package
def fancy_abel(lineIntegratedDensArr, method='daun'):
    
    # Make a 2D image out of the 1D data
    twoDImage = np.zeros(shape=(len(lineIntegratedDensArr), len(lineIntegratedDensArr)))
    
    for i in range(len(lineIntegratedDensArr)):
        twoDImage[i] = lineIntegratedDensArr
        
    # Perform the abel inversion
    abelInvertedData = abel.Transform(twoDImage, 
                                      method=method,
                                      direction='inverse').transform

    return abelInvertedData[0, 25:]

#### Code up my own abel inversion function

def abel_inversion(lineIntegratedArr, yPositions):
    
    # dF/dy
    dr = np.gradient(yPositions)
    # print(dr)
    
    f = np.gradient(lineIntegratedArr) / dr
    f *= -1/np.pi
        
    return f

amp = 5e20 # m^-3
stddev = 30 / 100 # m

# Get the known gaussian profile
XARR, YARR, densityArr = gaussian_profile(amp, stddev)
XARR, YARR, densityArr = tanh_profile(amp, stddev, 3, 1)
# XARR, YARR, densityArr = flat_profile(amp, stddev)
RARR = np.sqrt(XARR**2 + YARR**2)

# Plot the gaussian profile
fig = plt.figure(figsize=(12, 10), tight_layout='True')
fig.suptitle('Peak Density = {}'.format(amp)+r'm$^{-3}$;'+r' $\sigma$ = {}cm'.format(stddev*100))

ax = fig.add_subplot(111)
pltObj = ax.contourf(XARR*100, YARR*100, densityArr, 
                     levels = np.linspace(0, amp, 100),
                     cmap = 'inferno')
cbar = fig.colorbar(pltObj, ticks=np.linspace(0, amp, 5))

ax.set_xlabel('X [cm]')
ax.set_ylabel('Y [cm]')

# plt.savefig(plotDest+'synthetic_profile.png', bbox_inches='tight')
# plt.show()

#### Calculate the line integrated density for each x value

lineIntegratedDensArr = np.zeros(shape=len(XARR))

for i in range(len(XARR)):
    
    # Get the density along the chord under consideration
    lineIntegratedDensArr[i] = np.trapz(densityArr[i], XARR[i])

#### Perform an abel inversion of the data to recreate the radial density profile

# Only use the data from r>0

radialDensityAbel = abel.direct.direct_transform(lineIntegratedDensArr[25:],
                                                 r = XARR[1][25:],
                                                 direction = 'inverse',
                                                 method = 'daun',
                                                 degree = 3)

homemadeAbel = abel_inversion(lineIntegratedDensArr[25:], XARR[1, 25:])

#### Perform an abel inversion with the SEE detector positions

detectorYPosArr = np.array([3.858,
                            2.441,
                            1.024,
                           -1.378,
                           -2.795,
                           -4.213,
                            3.150,
                            1.732,
                           -2.087,
                           -3.504,
                            0,
                            0,
                            0]) * 2.54 / 100 # m

detectorXPosArr = np.array([0.426,
                            0.426,
                            0.426,
                            0.426,
                            0.426,
                            0.426,
                           -0.426,
                           -0.426,
                           -0.426,
                           -0.426,
                           -3.543,
                           -1.772,
                            0]) * 2.54 / 100 # m

# Rotate the array by the angle specified
rotationAng = np.deg2rad(10) # radians
detectorYPosArr = -detectorXPosArr*np.sin(rotationAng) +detectorYPosArr*np.cos(rotationAng)

detectorYPosArr = np.sort(np.abs(detectorYPosArr))
if rotationAng == 0.0:
    detectorYPosArr = detectorYPosArr[2:]

lineIntegratedDensDetectorsArr = np.zeros(shape=len(detectorYPosArr))

for i in range(len(detectorYPosArr)):
    
    # Get the index closest to the detector position
    closestInd = (np.abs(XARR[1] - detectorYPosArr[i])).argmin()
    
    # Get the line integrated density at that position
    lineIntegratedDensDetectorsArr[i] = lineIntegratedDensArr[closestInd]

radialDensityDetectorsAbel = abel.direct.direct_transform(lineIntegratedDensDetectorsArr,
                                                          r = detectorYPosArr,
                                                          direction = 'inverse',
                                                          method = 'daun',
                                                          degree = 3)

#### Plot the radial density profile vs. the abel reconstruction

fig = plt.figure(figsize = (20, 8), tight_layout='True')
fig.suptitle('Peak Density = {}'.format(amp)+r'm$^{-3}$;'+r' $\sigma$ = {}cm; '.format(stddev*100)+r'$\theta$ = {}$^o$'.format(np.rad2deg(rotationAng)))
fig.suptitle('a=3')
fig.suptitle('Peak Density = {}'.format(amp)+r'm$^{-3}$;'+r' r$_{lim}$ '+'= {}cm'.format(stddev*100))

ax = fig.add_subplot(111)
ax.scatter(RARR.flatten()*100, densityArr.flatten(), label='Input Profile', linewidth=3, color='blue')
ax.plot(XARR[1][25:]*100, radialDensityAbel, label='6mm Spacing', linewidth=3, color='orange')
ax.plot(detectorYPosArr*100, radialDensityDetectorsAbel, label='Detector Positions', linewidth=3, color='green')
ax.scatter(detectorYPosArr*100, radialDensityDetectorsAbel, linewidth=3, color='green')
# ax.plot(XARR[1, 25:]*100, homemadeAbel, label='Homemmade', linewidth=3)

ax.set_xlim(0, 20)
ax.set_ylabel(r'Density [m$^{-3}$]')
ax.set_xlabel('r [cm]')
ax.legend()

# plt.savefig(plotDest+'abel_reconstruction_flat_profile_r_{}.png'.format(stddev*100), bbox_inches='tight')
plt.show()

#%% 240803 shots analysis

# Reference shot - 240803108
# Plasma shot- 240803094

#### Get the raw data and plot it

# Get the shinethru lookup table
lookupTable = np.load(dataDest+'shine_thru_table.npz')

shineThruTable = lookupTable['shineThruTable']
lineDensScanArr = lookupTable['lineDensScanArr']
nbiVoltageScanArr = lookupTable['nbiVoltageScanArr']

# Get the shinethru data from the reference and plasma shots
# dataTable = np.load(dataDest+'shinethru_data_240811.npz')
dataTable = np.load(dataDest+'shinethru_data.npz')

# shotnum = 240811042
# refShotnum = 240811041
shotnum = 240803094
refShotnum = 240803108

refSignals = dataTable['ref']
plasmaSignals = dataTable['data']
timeArr = np.arange(-5e-3, 35e-3, 1e-6)

# Correct the data so the timings match
refSignals = refSignals[:, 1000:]
plasmaSignals = plasmaSignals[:, :-1000]
timeArr = timeArr[:-1000]

# Plot the raw data

fig = plt.figure(figsize=(24, 12), tight_layout='True')

ax = fig.add_subplot(211)
for i in range(len(refSignals)):
    
    ax.plot(timeArr, refSignals[i])
    
ax.set_title('Reference Data; {}'.format(refShotnum))
ax.set_xticks([])
ax.set_ylabel('Signal [mA]')

ax = fig.add_subplot(212)
for i in range(len(refSignals)):
    
    ax.plot(timeArr, plasmaSignals[i])
    
ax.set_title('Plasma Data; {}'.format(shotnum))
ax.set_xlabel('Time [s]')
ax.set_ylabel('Signal [mA]')

plt.savefig(plotDest+'raw_data_{}.png'.format(shotnum), bbox_inches='tight')
plt.close()

# Get the shinethru fraction and the corresponding line integrated densities

# 1 = no plasma, 0 = super dense plasma
shineThruFracArr = plasmaSignals/refSignals

#### Get the line integrated densities that correspond to the given shine-thru fraction

# Array to store the line integrated density
# 1st index = detector number
# 2nd index = time value
lineIntegratedDensArr = np.zeros(shape=np.shape(shineThruFracArr))

# Go over each timestep
for i in range(len(timeArr)):
        
    # Get the NBI voltage at this timestep [eV]
    currNBIVoltage = 20 * 1000
    
    # Get the index of currNBIVoltage in nbiVoltageScanArr
    nbiVoltageInd = np.where(nbiVoltageScanArr == currNBIVoltage)[0][0]
    
    # Get the shine-thru vs. density for this beam voltage
    currShineThruTable = shineThruTable[:, nbiVoltageInd]
    
    # Go over each shine-thru detector
    for j in range(len(shineThruFracArr)):
    
        # Index where the measured shine-thru matches closest to the lookup table
        lineDensInd = (np.abs(currShineThruTable - shineThruFracArr[j, i])).argmin()
        
        #Add that line integrated density to the array
        lineIntegratedDensArr[j, i] = lineDensScanArr[lineDensInd]

#### Only keep the data that is needed

# Use the 4 side detectors to re-construct the data for the middle detector
middleDetLineIntegratedDensArr = lineIntegratedDensArr[11:].mean(axis=0)

# Remove the data from the middle detector
noMiddleLineIntegratedDensArr = np.delete(lineIntegratedDensArr, (5), axis=0)[:-4]

# Make an array with the 11 line integrated density values
newLineIntegratedDensArr = np.zeros(shape = (11, len(lineIntegratedDensArr[0])))

# Populate it with the values
for i in range(len(newLineIntegratedDensArr)):
    
    # Signal from the middle is placed at the end
    if i == len(newLineIntegratedDensArr)-1:
        newLineIntegratedDensArr[i] = middleDetLineIntegratedDensArr
        
    else:
        newLineIntegratedDensArr[i] = noMiddleLineIntegratedDensArr[i]
        
#### Calculate the radial density profile via abel inversion
        
# Detector positions
detectorPosArr = np.array([4.213,
                           3.504,
                           2.795,
                           2.087,
                           1.387,
                          -1.024,
                          -1.732,
                          -2.441,
                          -3.150,
                          -3.858,
                           0]) * 2.54 / 100 # m

# Go from y positions to r positions
detectorPosArrAbs = np.abs(detectorPosArr)
# Sort the array of the radial positions
sortedDetectorPosArr = np.sort(detectorPosArrAbs)

# Array to store the abel inverted data
# 1st index = detector number
# 2nd index = time array
# It is transposed once the data is collected
radialDensProf = []
# Time array for the abel inverted data
timeArrAbel = []

# Array to store the vertical offset of the plasma
verticalOffsetArr = []

# Go over each timestep
for i in range(len(timeArr)):
    
    # Only do this between 2ms and 25ms
    if timeArr[i]>=2e-3 and timeArr[i]<=25e-3:
        
        # Only do this every 10us
        if i%10 == 0:
            
            # Get the line integrated data for the current time point
            # Average the data 10us around this point
            currTimeValDensity = np.mean(newLineIntegratedDensArr[:, i-50:i+50], axis=1)
            
            # Fit a gaussian to the data to get the vertical offset of the plasma
            model = models.Gaussian1D()
            fitter = fitting.LevMarLSQFitter()
            fittedModel = fitter(model, detectorPosArr, currTimeValDensity/np.max(currTimeValDensity))
            
            # if the standard deviation is too large, ignore this point
            # if the vertical offset is too large, ignore as well
            # if fittedModel.stddev[0]<0.2 and np.abs(fittedModel.mean[0])<0.1:
            # if np.abs(fittedModel.mean[0])<0.1:
            if True:
                
                # Correct the detector positions with the vertical offset from the fitting
                correctedDetectorPosArr = detectorPosArr - fittedModel.mean[0]
                sortedCorrectedDetectorPosArr = np.sort(np.abs(correctedDetectorPosArr))
                
                # Sort the line integrated data based on the new detector positions
                sortedCurrTimeValDensity = np.array([x for _,x in sorted(zip(np.abs(correctedDetectorPosArr), currTimeValDensity))])
                
                # Abel invert the data
                currRadialDensityProfile = abel.direct.direct_transform(sortedCurrTimeValDensity,
                                                                        r = sortedCorrectedDetectorPosArr,
                                                                        direction = 'inverse',
                                                                        method = 'daun',
                                                                        degree = 3)
                
                # Turn the data into an interpolation function
                interpFunc = sc.interpolate.interp1d(sortedCorrectedDetectorPosArr, currRadialDensityProfile,
                                                     kind = 'linear',
                                                     fill_value = 'extrapolate')
            
                # Get the radial density at the radial positions of the detectors
                radialDensProf.append(interpFunc(sortedDetectorPosArr))
                timeArrAbel.append(timeArr[i])
                verticalOffsetArr.append(fittedModel.mean[0])

verticalOffsetArr = np.array(verticalOffsetArr)
timeArrAbel = np.array(timeArrAbel)
radialDensProf = np.transpose(np.array(radialDensProf))
# Cleanup the data
radialDensProf = np.nan_to_num(radialDensProf)
radialDensProf[radialDensProf>1e20] = 0
radialDensProf[radialDensProf<0] = 0

#### Plot the centerline density and the vertical offsets

fig = plt.figure(figsize=(20, 16), tight_layout='True')

ax = fig.add_subplot(211)
ax.set_title('r=0 Density')
ax.plot(timeArrAbel, radialDensProf[0], linewidth=3)
ax.set_xlim(2e-3, 11e-3)
ax.set_xlabel('Time [ms]')
ax.set_ylabel(r'[m$^{-3}$]')

ax = fig.add_subplot(212)
ax.plot(timeArrAbel, verticalOffsetArr, linewidth=3)
ax.set_xlim(2e-3, 11e-3)
ax.set_ylim(-0.1, 0.1)
ax.set_xlabel('Time [ms]')
ax.set_ylabel(r'[m]')

plt.show()
#%%
#### Plot contours of the line integrated and the abel inverted radial density profiles

fig = plt.figure(figsize=(20, 16), tight_layout='True')

ax = fig.add_subplot(211)
ax.set_title('Line Integrated Density; {}'.format(shotnum))
tempPos = np.sort(detectorPosArr)
tempDens = np.array([x for _,x in sorted(zip(detectorPosArr, newLineIntegratedDensArr))])
pltObj = ax.contourf(timeArr, tempPos, tempDens,
                     levels = np.linspace(0, 1e19, 100), cmap='inferno')
cbar = fig.colorbar(pltObj, ticks=np.linspace(0, 1e19, 5))
cbar.set_label(r'[m$^{-2}$]')
ax.set_ylabel('y [m]')
ax.set_xticks([])
ax.set_xlim(2e-3, 11e-3)

ax = fig.add_subplot(212)
ax.set_title('Radial Density; {}'.format(shotnum))
pltObj = ax.contourf(timeArrAbel, sortedDetectorPosArr, radialDensProf,
                     levels = np.linspace(0, 5e19, 100), cmap='inferno')
cbar = fig.colorbar(pltObj, ticks=np.linspace(0, 5e19, 6))
cbar.set_label(r'[m$^{-3}$]')
ax.set_ylabel('r [m]')
ax.set_xlabel('Time [ms]')
ax.set_xlim(2e-3, 11e-3)

plt.savefig(plotDest+'density_contours_{}.png'.format(shotnum), bbox_inches='tight')
plt.show()
#%%
# Sort the line integrated densities with respect to the detector positions
sortedLineIntegratedDensArr = np.array([x for _,x in sorted(zip(detectorPosArrAbs, newLineIntegratedDensArr))])

#### Plot all the line integrated densities
fig = plt.figure(figsize=(20, 12), tight_layout='True')

ax = fig.add_subplot(111)
ax.set_title('Line Integrated Density; {}'.format(shotnum))
for i in range(len(sortedLineIntegratedDensArr)):
    ax.plot(timeArr*1e3, sortedLineIntegratedDensArr[i],
            color = [0, 0, sortedDetectorPosArr[i]/np.max(sortedDetectorPosArr)],
            label = r'r = {}cm'.format(np.round(sortedDetectorPosArr[i]*100, 2)))

ax.set_xlim(2, 13)
ax.set_ylim(0, 2e19)
ax.set_xlabel('Time [ms]')
ax.set_ylabel(r'Line Integrated Density [m$^{-2}$]')
ax.legend(loc = (1.01, 0))
plt.savefig(plotDest+'line_integrated_calculation_{}.png'.format(shotnum), bbox_inches='tight')
plt.close()

#### Plot just the inner and outermost r values
fig = plt.figure(figsize=(20, 12), tight_layout='True')

ax = fig.add_subplot(111)
ax.set_title('Line Integrated Density; {}'.format(shotnum))
for i in range(len(sortedLineIntegratedDensArr)):
    
    if i == 0 or i == len(sortedLineIntegratedDensArr)-1:
        ax.plot(timeArr*1e3, sortedLineIntegratedDensArr[i],
                color = [0, 0, sortedDetectorPosArr[i]/np.max(sortedDetectorPosArr)],
                label = r'r = {}cm'.format(np.round(sortedDetectorPosArr[i]*100, 2)))

ax.set_xlim(2, 13)
ax.set_ylim(0, 2e19)
ax.set_xlabel('Time [ms]')
ax.set_ylabel(r'Line Integrated Density [m$^{-2}$]')
ax.legend(loc = (1.01, 0))
plt.savefig(plotDest+'line_integrated_calculation_extrema_{}.png'.format(shotnum), bbox_inches='tight')
plt.show()

#### Plot the data for 2 different timepoints
#%%
fig = plt.figure(figsize=(20, 8), tight_layout='True')

ax = fig.add_subplot(111)
ax.set_title('{}'.format(shotnum))

timeValArr = np.array([5.4895, 5.2]) * 1e-3 # s

for timeVal in timeValArr:
    
    # Index for that timepoint
    timeInd = (np.abs(timeArr - timeVal)).argmin()
    
    # Get the data for that timepoint
    currTimeValData = np.mean(newLineIntegratedDensArr[:, timeInd-5:timeInd+5], axis=1)
    
    # # Fit a gaussian to the data
    
    # # Astropy fitter
    # fitter = fitting.LevMarLSQFitter()
    
    # # The model is a gaussian
    # model = models.Gaussian1D()
    
    # fittedModel = fitter(model, detectorPosArr, currTimeValData/np.max(currTimeValData))
    
    # tempDetectorPosArr = detectorPosArr - fittedModel.mean[0]
    # tempDetectorSortedArr = np.sort(np.abs(tempDetectorPosArr))
    
    # sortedCurrTimeValData = np.array([x for _,x in sorted(zip(np.abs(tempDetectorPosArr), currTimeValData))])
    
    # ax.scatter(tempDetectorPosArr, currTimeValData, 
    #            s=200, label='t = {}ms'.format(timeVal*1e3))
    
    tempDetectorPosArr = np.sort(detectorPosArr)
    sortedCurrTimeValData = np.array([x for _,x in sorted(zip(detectorPosArr, currTimeValData))])
    
    ax.plot(tempDetectorPosArr, sortedCurrTimeValData,
            linewidth=3)
    ax.scatter(tempDetectorPosArr, sortedCurrTimeValData, 
               s=200, label='t = {}ms'.format(timeVal*1e3))

ax.set_xlabel('r position [m]')
ax.set_ylabel(r'Line Integrated Density [m$^{-2}$]')
ax.legend()
plt.savefig(plotDest+'2_timepoints_{}.png'.format(shotnum), bbox_inches='tight')
plt.show()

#%%

#### Plot the comparison between the interferometer and shine-thru signals

# Get the interferometer data
data = np.load(dataDest+'interferometer_240811042.npz')
timeArrInter = data['time']
densityInter = data['data']

fig = plt.figure(figsize=(20, 8), tight_layout='True')

ax = fig.add_subplot(111)
ax.plot(timeArr*1e3, sortedLineIntegratedDensArr[0]/np.sqrt(2), label='Shinethru')
ax.plot(timeArrInter*1e3, densityInter, label='Interferometer')
ax.set_xlim(2, 23)
ax.set_ylim(0, 5e18)
ax.set_xlabel('Time [ms]')
ax.set_ylabel(r'Line Integrated Density [m$^{-2}$]')
ax.set_title('Diagnostic Comparison; 240811042')
ax.legend()
plt.savefig(plotDest+'diagnostic_comparison_240811042.png', bbox_inches='tight')
plt.show()

#%%
#### Plot the data from a given time point

# Time value
timeVal = 8.8 * 1e-3 # s
# Index for that timepoint
timeInd = (np.abs(timeArr - timeVal)).argmin()

# Get the data for that timepoint
currTimeValData = np.mean(newLineIntegratedDensArr[:, timeInd-5:timeInd+5], axis=1)

# Fit a gaussian to the data

# Astropy fitter
fitter = fitting.LevMarLSQFitter()

# The model is a gaussian
model = models.Gaussian1D()

fittedModel = fitter(model, detectorPosArr, currTimeValData/np.max(currTimeValData))

tempDetectorPosArr = detectorPosArr - fittedModel.mean[0]
tempDetectorSortedArr = np.sort(np.abs(tempDetectorPosArr))

sortedCurrTimeValData = np.array([x for _,x in sorted(zip(np.abs(tempDetectorPosArr), currTimeValData))])

fig = plt.figure(figsize=(20, 8), tight_layout='True')

ax = fig.add_subplot(111)
ax.scatter(detectorPosArr, currTimeValData, 
           s=200, label='raw', color='orange')
ax.plot(np.sort(detectorPosArr), fittedModel(np.sort(detectorPosArr))*np.max(currTimeValData), 
        label='Gaussian Fit', color='orange', linewidth=3)
ax.set_title('Time = {}ms; '.format(np.round(timeVal*1e3, 2))+'Offset = {}cm; '.format(np.round(fittedModel.mean[0]*100, 2))+'{}'.format(shotnum))
ax.scatter(tempDetectorPosArr, currTimeValData, 
           s=200, label='mean corrected', color='blue')
ax.scatter(tempDetectorSortedArr, sortedCurrTimeValData, 
            s=200, label='Radial', color='green', marker='x', linewidth=5)
ax.set_xlabel('y position [m]')
ax.set_ylabel(r'Line Integrated Density [m$^{-2}$]')
ax.legend()
plt.savefig(plotDest+'offset_correction_{}.png'.format(shotnum), bbox_inches='tight')
plt.show()

# abel invert the data
radialProfile = abel.direct.direct_transform(sortedCurrTimeValData,
                                             r = tempDetectorSortedArr,
                                             direction = 'inverse',
                                             method = 'daun',
                                             degree = 3)

fig = plt.figure(figsize=(20, 8), tight_layout='True')

ax = fig.add_subplot(111)
ax.set_title('Abel Reconstruction; Time = {}ms; '.format(np.round(timeVal*1e3, 2))+'{}'.format(shotnum))
ax.scatter(tempDetectorSortedArr, radialProfile, s=200)
ax.plot(tempDetectorSortedArr, radialProfile)
ax.set_xlabel('r position [m]')
ax.set_ylabel(r'Density [m$^{-3}$]')
plt.savefig(plotDest+'abel_reconstruction_{}.png'.format(shotnum), bbox_inches='tight')
plt.show()

#%% PAPER PLOTS- Shinethru fraction vs line integrated density

#Line integrated densities to scan over
lineDensScanArr = np.logspace(17, 21, 100)

#NBI voltages to scan over [eV]
nbiVoltageScanArr = np.arange(4e3, 81e3, 1e3)

#Array to store the shine=thru %
shineThruTable = np.zeros(shape=(len(lineDensScanArr),
                                 len(nbiVoltageScanArr)))

#Go over each density
for i in range(len(lineDensScanArr)):
    
    print(f'{i} of {len(lineDensScanArr)}')
    
    #Go over each NBI voltage
    for j in range(len(nbiVoltageScanArr)):
        
        #Get the neutral beam shine-thru fraction
        shineThruFrac = neutral_shine_thru(nbiVoltageScanArr[j], lineDensScanArr[i])
        
        shineThruTable[i, j] = shineThruFrac

# Save the data as a .npz file
np.savez(dataDest+'shine_thru_table_paper.npz', 
          shineThruTable = shineThruTable, 
          lineDensScanArr = lineDensScanArr,
          nbiVoltageScanArr = nbiVoltageScanArr)

print('Finished saving the data')

# =============================================================================
# Line integrated density lookup table
# =============================================================================
lookupTable = np.load(dataDest+'shine_thru_table_paper.npz')

shineThruTable = lookupTable['shineThruTable']
lineDensScanArr = lookupTable['lineDensScanArr']
nbiVoltageScanArr = lookupTable['nbiVoltageScanArr']

#### Plot the data for certain voltages
#%%
fig = plt.figure(figsize=(12, 8), tight_layout=True)
ax = fig.add_subplot(111)

voltagesArr = np.array([10, 25, 80]) # [kV]

for i in range(len(voltagesArr)):
    index = np.where(nbiVoltageScanArr == voltagesArr[i]*1e3)[0][0]
    ax.plot(lineDensScanArr, shineThruTable[:, index], 
            linewidth=5, label='{} keV'.format(voltagesArr[i]))

ax.set_ylim(0, 1)
ax.set_xscale('log')
ax.set_xlabel(r'$\int n_p\cdot dl$ [m$^{-2}$]')
ax.set_ylabel(r'$n_{B,f}/n_{B,i}$')

ax.legend(loc=3)

plt.show()
# plt.savefig(plotDest+'energy_dependence.png', dpi=600, bbox_inches='tight')
# plt.close()

#%% Density difference in a H vs. D plasma

# NBI energies
nbiEnergyArr = np.array([16, 25, 40]) * 1e3

# Line integrated densities to scan over
lineDensScanArr = np.logspace(17, 21, 500)

# Array to store the shinethru fraction for each E_beam and \int n.dl for H and D
h2Signal = np.zeros(shape=(len(nbiEnergyArr), len(lineDensScanArr)))
d2Signal = np.zeros(shape=(len(nbiEnergyArr), len(lineDensScanArr)))

for i in range(len(nbiEnergyArr)):
    
    for j in range(len(lineDensScanArr)):
        
        h2Signal[i, j] = neutral_shine_thru(nbiEnergyArr[i], lineDensScanArr[j], ionSpecies='H', species='H2')
        d2Signal[i, j] = neutral_shine_thru(nbiEnergyArr[i], lineDensScanArr[j], ionSpecies='D', species='D2')

fig = plt.figure(figsize=(18, 8), tight_layout='True')
ax = fig.add_subplot(111)

for i in range(len(nbiEnergyArr)):
    
    ax.plot(lineDensScanArr, h2Signal[i], linewidth=3, color='C{}'.format(i), 
            label=r'H$_2$ '+'({}keV)'.format(nbiEnergyArr[i]/1e3))
    ax.plot(lineDensScanArr, d2Signal[i], linewidth=3, color='C{}'.format(i), linestyle='dashed',
            label=r'D$_2$ '+'({}keV)'.format(nbiEnergyArr[i]/1e3))
    
ax.set_ylabel('Shinethru Fraction')
ax.set_xlabel(r'$\int n_p \cdot dl$ [m$^{-2}$]')
ax.set_xscale('log')
ax.legend(loc=(1.01, 0))

plt.show()

#%% C vs. H cx cross section

# Energy array [eV]
energyArr = np.logspace(2, 5, 500)

# Arrays to store the cross sections
hCX = np.zeros(len(energyArr))
c1CX = np.zeros(len(energyArr))
c2CX = np.zeros(len(energyArr))
c3CX = np.zeros(len(energyArr))
c4CX = np.zeros(len(energyArr))
c5CX = np.zeros(len(energyArr))
c6CX = np.zeros(len(energyArr))

for i in range(len(energyArr)):
    
    hCX[i]  = ion_to_neutral_cross_section(energyArr[i], ionSpecies='H', neutralSpecies='H')
    c1CX[i] = c1_cx(energyArr[i])
    c2CX[i] = c2_cx(energyArr[i])
    c3CX[i] = c3_cx(energyArr[i])
    c4CX[i] = c4_cx(energyArr[i])
    c5CX[i] = c5_cx(energyArr[i])
    c6CX[i] = c6_cx(energyArr[i])
    
# Convert m^2 to cm^2
hCX *= 1e4
c1CX *= 1e4
c2CX *= 1e4
c3CX *= 1e4
c4CX *= 1e4
c5CX *= 1e4
c6CX *= 1e4
    
fig = plt.figure(figsize=(18, 8), tight_layout='True')
ax = fig.add_subplot(111)

colors = plt.cm.cool(np.linspace(0, 1, 6))

ax.plot(energyArr, hCX, linewidth=8, label=r'H$^{+}$', color='green', zorder=10)
ax.plot(energyArr, c1CX, linewidth=5, label=r'C$^{+}$', color=colors[0])
ax.plot(energyArr, c2CX, linewidth=5, label=r'C$^{2+}$', color=colors[1])
ax.plot(energyArr, c3CX, linewidth=5, label=r'C$^{3+}$', color=colors[2])
ax.plot(energyArr, c4CX, linewidth=5, label=r'C$^{4+}$', color=colors[3])
ax.plot(energyArr, c5CX, linewidth=5, label=r'C$^{5+}$', color=colors[4])
ax.plot(energyArr, c6CX, linewidth=5, label=r'C$^{6+}$', color=colors[5])

ax.axvline(25e3, color=[0,0,0], label='25keV H', linewidth=5)
ax.axvline(12.5e3, color=[0,0,0], label='25keV D', linewidth=5, linestyle='dashed')

ax.set_title('CX cross sections')
ax.set_xlabel('Energy [eV/amu]')
ax.set_ylabel(r'Cross section [cm$^2$]')
ax.set_xscale('log')
ax.set_yscale('log')
ax.legend(loc=(1.01, 0))

plt.show()

#%% Predicted signals for carbon plasmas in different charge states

# Line integrated densities to scan over
lineDensScanArr = np.logspace(17, 21, 200)
# lineDensScanArr = [1e19]

# Beam energy
eBeam = 25e3

# Arrays to store the signal for H and Cq+ plasmas
h2Signal = np.zeros(len(lineDensScanArr))
c1Signal = np.zeros(len(lineDensScanArr))
c2Signal = np.zeros(len(lineDensScanArr))
c3Signal = np.zeros(len(lineDensScanArr))
c4Signal = np.zeros(len(lineDensScanArr))
c5Signal = np.zeros(len(lineDensScanArr))
c6Signal = np.zeros(len(lineDensScanArr))

for i in range(len(lineDensScanArr)):
    
    h2Signal[i] = neutral_shine_thru(eBeam, lineDensScanArr[i], ionSpecies='H', species='H')
    c1Signal[i] = neutral_shine_thru(eBeam, lineDensScanArr[i], ionSpecies='H', species='C+')
    c2Signal[i] = neutral_shine_thru(eBeam, lineDensScanArr[i], ionSpecies='H', species='C2+')
    c3Signal[i] = neutral_shine_thru(eBeam, lineDensScanArr[i], ionSpecies='H', species='C3+')
    c4Signal[i] = neutral_shine_thru(eBeam, lineDensScanArr[i], ionSpecies='H', species='C4+')
    c5Signal[i] = neutral_shine_thru(eBeam, lineDensScanArr[i], ionSpecies='H', species='C5+')
    c6Signal[i] = neutral_shine_thru(eBeam, lineDensScanArr[i], ionSpecies='H', species='C6+')
    
fig = plt.figure(figsize=(18, 8), tight_layout='True')
ax = fig.add_subplot(111)

colors = plt.cm.cool(np.linspace(0, 1, 6))

ax.plot(lineDensScanArr, h2Signal, linewidth=6, label=r'H$^+$', color='green')
ax.plot(lineDensScanArr, c1Signal, linewidth=3, label=r'C$^+$', color=colors[0])
ax.plot(lineDensScanArr, c2Signal, linewidth=3, label=r'C$^{2+}$', color=colors[1])
ax.plot(lineDensScanArr, c3Signal, linewidth=3, label=r'C$^{3+}$', color=colors[2])
ax.plot(lineDensScanArr, c4Signal, linewidth=3, label=r'C$^{4+}$', color=colors[3])
ax.plot(lineDensScanArr, c5Signal, linewidth=3, label=r'C$^{5+}$', color=colors[4])
ax.plot(lineDensScanArr, c6Signal, linewidth=3, label=r'C$^{6+}$', color=colors[5])

ax.set_title('25keV H NBI')
ax.set_ylabel('Shinethru Fraction')
ax.set_xlabel(r'$\int n_{p,species} \cdot dl$ [m$^{-2}$]')
ax.set_xscale('log')
ax.legend(loc=(1.01, 0), title='Species')

plt.show()

#%% Beam attenuation along the plasma

# =============================================================================
# Initial Condtions
# =============================================================================

#Beam Current [A]
beamCurr=40
#Beam Radius [m]
beamRad=0.1
#Beam Energy [eV]
beamEnergy=1e3

#Ion species
ionSpecies='H'

#Neutral species
species='C6+'

#Cross sections
sigma1_0=ion_to_neutral_cross_section(beamEnergy, ionSpecies=ionSpecies, neutralSpecies=species)
sigma0_1=neutral_to_ion_cross_section(beamEnergy, ionSpecies=ionSpecies, neutralSpecies=species)
sigma0_n1=neutral_to_negative_cross_section(beamEnergy, ionSpecies=ionSpecies, neutralSpecies=species)
sigma1_n1=ion_to_negative_ion_cross_section(beamEnergy, ionSpecies=ionSpecies, neutralSpecies=species)
sigman1_0=negative_to_neutral_cross_section(beamEnergy, ionSpecies=ionSpecies, neutralSpecies=species)
sigman1_1=negative_to_ion_cross_section(beamEnergy, ionSpecies=ionSpecies, neutralSpecies=species)
crossSectionArray=np.array([sigma1_0,sigma0_1,sigma0_n1,sigma1_n1,sigman1_0,sigman1_1])

#Initial fast ion density based on current and cross section
nFastIonInit=(beamCurr/const.e) * (1/(np.pi*beamRad**2)) * np.sqrt(2*const.m_p/(2*const.e*beamEnergy))
#Initial density of fast neutrals is always 0
#Shape of array-
#nInit[0] = D+ density
#nInit[1] = D0 density
#nInit[2] = D- density
# nInit=np.array([nFastIonInit,0,0])
# nInit=np.array([0,0,nFastIonInit])
nInit=np.array([0, nFastIonInit, 0])

#Array over which to evaluate the answer
#Length of the neutralizer is 80cm per the technical manual
# evalPos=np.linspace(0,0.8,1000)
evalPos=np.linspace(0,1,1000)

#Background density [m^-3]
nBackground = 1e20

# =============================================================================
# Solve the equations
# =============================================================================

#Solve the differential equations
soln = sc.integrate.solve_ivp(fun=rhs_plasma,                       #RHS of the coupled ODE's
                 t_span=(0,evalPos[-1]),        #Start and end position of the neutralizer
                 y0=nInit,                      #Initial conditions
                 t_eval=evalPos,                #Positions at which to save the solutions
                 args=(crossSectionArray,nBackground))     #Cross sections for the various processes

#Normalize with respect to the initial fast ion density
solnArr=soln.y/nFastIonInit

# =============================================================================
# Plotting
# =============================================================================

#Plot the solution
fig=plt.figure(figsize=(15,8), tight_layout='True')
ax=fig.add_subplot(111)

# Convert position to line integrated density

# ax.plot(evalPos,solnArr[0],linewidth=5,label=r'D+')
# ax.plot(evalPos,solnArr[2],linewidth=5,label=r'D-')
ax.plot(evalPos*nBackground,solnArr[1],linewidth=5,label=r'D0')

# ax.set_xlabel('Position along neutralizer [m]')
ax.set_xlabel(r'Line Integrated Density ($\int n \cdot dl$) [m$^{-2}$]')
ax.set_ylabel(r'Population fraction')
ax.set_title(r'E$_{beam}$= '+str(beamEnergy/1e3)+'keV')

# ax.text(1.7e20,0.5, 'Neutral Fraction= '+str(np.round(solnArr[1,-1],2)), bbox=dict(boxstyle='round', facecolor='white', alpha=0.5))
ax.legend(loc=(1.01,0.65))
# plt.savefig(plotDest+'BEAM_beam_d2_250keV.png', dpi=300, bbox_inches='tight')
plt.show()

#%% Z_eff (really bad claim)

plt.close('all')

# Get the data from the shot
dataObj = np.load('C:/Users/kunal/OneDrive - UW-Madison/WHAM/Data/250322085_SummaryData.npz')
dataObjShinethru = np.load('C:/Users/kunal/OneDrive - UW-Madison/WHAM/Data/250322085_shinethru.npz')
dataObjShinethruRef = np.load('C:/Users/kunal/OneDrive - UW-Madison/WHAM/Data/250322062_shinethru.npz')

# Time windows where we are evaluating Z_eff
tStart = 4 # ms
tStop = 15 # ms

# Get the density data
# Use shinethru for this shot since it matches the interferometer well
infDens = dataObj['n_shinethru']
# Assume a plasma radius of 10cm
infDens *= 0.3
infTime = dataObj['t_shinethru']
# Trim the data
startInd = (np.abs(infTime - tStart)).argmin()
stopInd = (np.abs(infTime - tStop)).argmin()
infDens = infDens[startInd:stopInd]
infTime = infTime[startInd:stopInd]

# Get the raw shinethru data
rawShinethru = dataObjShinethru['currents']
shinethruTime = dataObjShinethru['time'] * 1e3
# Get the reference shinethru data
refShinethru = dataObjShinethruRef['currents']

# Interpolate the shinethru data based on the density data
rawShinethru = sc.interpolate.interp1d(shinethruTime, rawShinethru)(infTime)
refShinethru = sc.interpolate.interp1d(shinethruTime, refShinethru)(infTime)

# Rename infTime since all the data is on the same time basis
time = infTime

# Use the 6th detector for this analysis (closest to the interferometer)
R = np.log(refShinethru[7]/rawShinethru[7])

# Assume a 25keV NBI (fairly good assumption for our current set of shots)
beamEnergy = 20e3 # eV

# Get the cross sections for all the relevant interactions
# =============================================================================
# Notation is flipped for what is the ion and what is the neutral for
# historical code reasons. It was originally writted just to understand how
# beam neutralizers work.
# =============================================================================
sigmaH = ion_to_neutral_cross_section(beamEnergy, ionSpecies='H', neutralSpecies='H')
sigmaC1 = ion_to_neutral_cross_section(beamEnergy, ionSpecies='H', neutralSpecies='C+')
sigmaC2 = ion_to_neutral_cross_section(beamEnergy, ionSpecies='H', neutralSpecies='C2+')
sigmaC3 = ion_to_neutral_cross_section(beamEnergy, ionSpecies='H', neutralSpecies='C3+')
sigmaC4 = ion_to_neutral_cross_section(beamEnergy, ionSpecies='H', neutralSpecies='C4+')
sigmaC5 = ion_to_neutral_cross_section(beamEnergy, ionSpecies='H', neutralSpecies='C5+')
sigmaC6 = ion_to_neutral_cross_section(beamEnergy, ionSpecies='H', neutralSpecies='C6+')
sigmaCArr = np.array([0, sigmaC1, sigmaC2, sigmaC3, sigmaC4, sigmaC5, sigmaC6,])
sigmaE = 5.4e-20

# Functions to read the coronal equilibrium from the OPEN-ADAS dataset
def read_adf11(filename, absolute = 0, extrapolate_t = 0):   
    f = open(filename, 'r')
    line = f.readline()
    lnvals = line.split()
    numion = int(lnvals[0])
    nn = int(lnvals[1])
    nt = int(lnvals[2])
    elem = lnvals[5]
    f.readline()
    
    ##Define temp and density grids
    denarr = np.zeros(nn)
    temparr = np.zeros(nt)
    ratearr = np.zeros([nn,nt,numion])   
    ##case where data is log10 of actual values
    if absolute == 0 :
        nfull = 0
        tfull = 0
        i = 0
        #fill density array
        while nfull != 1:
            line = f.readline(); lnvals = line.split()          
            for x in lnvals:
                denarr[i] = float(x)
                i = i+1
                if i == nn: nfull = 1
        i = 0
        #fill temperature array
        while tfull != 1:
            line = f.readline(); lnvals = line.split()
            for x in lnvals:
                temparr[i] = float(x)
                i = i+1
                if i == nt: tfull = 1
        
        f.readline()        
        #read rate coefficients
        n = 0
        t = 0
        z = 0
        while z != numion:
            t = 0
            while t != nt:
                n = 0
                while n != nn:
                    line = f.readline(); lnvals = line.split()
                    for x in lnvals:
                        ratearr[n,t,z] = float(x)
                        n = n+1
                t = t+1
            f.readline()
            z = z+1
            
        atomdat = {}
        atomdat['denarr'] = denarr
        atomdat['temparr'] = temparr
        atomdat['ratearr'] = ratearr
        atomdat['nion'] = numion      
    return atomdat
def corona(acdfile,scdfile):
    ''' 
    this code reads the acd and scd files, interpolates the data and calculates the Corona equilibrium
    '''
        
    from scipy import interpolate

    ## define temperature array between 1 ev and 10 keV
    ntemp=100
    temp_log10 = np.linspace(0,3,ntemp)
    
    ## define get log10 density. Note here that the corona equilibrium does not depend on the density
    ## therefore, we just need to use a value, covered in the tables.
    dens_log10=12.
    
    ## read ionization rates
    atomdatscd = read_adf11(scdfile)
    ## interpolate ionization rates onto a 2D grid (change-state, ntemp)
    s = np.zeros([ntemp, atomdatscd['nion']])
    for i in range(atomdatscd['nion']):
        ## interpolate ionization rates
        f = interpolate.interp2d(atomdatscd['temparr'], atomdatscd['denarr'], atomdatscd['ratearr'][:,:,i])
        s[:,i] = 10**f(temp_log10, dens_log10) ## 1/s


    ## read recombination reates
    atomdatacd = read_adf11(acdfile)    
    ## interpolate recombination rates onto a 2D grid (change-state, ntemp)    
    al = np.zeros([ntemp, atomdatacd['nion']])
    for i in range(atomdatacd['nion']):
        ## interpolate recombination rates
        f = interpolate.interp2d(atomdatacd['temparr'], atomdatacd['denarr'], atomdatacd['ratearr'][:,:,i])
        al[:,i] = 10**f(temp_log10, dens_log10) ## 1/s
        
        
     

    ## define density array (density as a function of the temperature and ionization state)
    fz = np.zeros([ntemp, atomdatacd['nion'] +1])
    ## set the density of the neutrals icharge=0 to unity.
    fz[:, 0] = 1
    
    ## -------------------------------------
    ## iterate over the charge states
    ## -------------------------------------   
    for nz in range(1,atomdatacd['nion'] +1):
        fz[:,nz] = fz[:,nz-1]*(s[:,nz-1]/al[:,nz-1])

    ## normalize the data to one (sum of all charge states at a given temperature should be one)
    for i in range(ntemp):
        fz[i,:] = fz[i,:]/np.sum(fz[i,:])

    ## return data
    return(fz,10**temp_log10)

# ACD and SCD files for Carbon
acdfile = 'C:/Users/kunal/OneDrive - UW-Madison/Physics 527 (Heating and Confinement)/Code/adf11/acd96_c.dat'
scdfile = 'C:/Users/kunal/OneDrive - UW-Madison/Physics 527 (Heating and Confinement)/Code/adf11/scd96_c.dat'

# Coronal equilibrium
fz, TeArr = corona(acdfile, scdfile)

# Solve for a specific Te
Te = 120 #eV
TeInd = (np.abs(TeArr - Te)).argmin()
fZ = fz[TeInd, :]

# Fractional weighted charge
Z = np.sum(fZ*np.arange(0, len(fZ)))
print(Z)

# Fractional weighted cross section
sigmaC = np.sum(fZ*sigmaCArr)

# Solve for the line integrated hydrogen and carbon densities
carbonDens = (R - (sigmaH+sigmaE)*infDens)/(sigmaC - sigmaH*Z)
hydrogenDens = infDens - Z*carbonDens

# Filter the data
import scipy as sc

carbonDens = sc.signal.savgol_filter(carbonDens, window_length=200, polyorder=3)
hydrogenDens = sc.signal.savgol_filter(hydrogenDens, window_length=200, polyorder=3)

# Convert from line integrated to line averaged
nC = carbonDens / 0.3
nH = hydrogenDens / 0.3

# Calculate Zeff
num = nH + nC*(np.sum(fZ*(np.arange(0, len(fZ))**2)))
den = nH + nC*(np.sum(fZ*np.arange(0, len(fZ))))
Zeff = num/den

fig = plt.figure(figsize=(15, 16), tight_layout='True')
ax = fig.add_subplot(211)

ax.plot(time, carbonDens, label=r'$\int n_C \cdot dl$')
ax.plot(time, hydrogenDens, label=r'$\int n_H \cdot dl$')
ax.plot(time, infDens, label=r'$\int n_e \cdot dl$')

ax.set_xticks([])
# ax.set_xlabel('Time [ms]')
ax.set_ylabel(r'Line Integrated Density [m$^{-2}$]')

ax.legend(loc = (1.01, 0))

ax = fig.add_subplot(212)

ax.plot(time, Zeff, label=r'Z$_{eff}$')


ax.set_xlabel('Time [ms]')
ax.legend()

#### Zeff Te scan

TeScan = np.logspace(1, 3, 500)
ZeffArr = np.zeros(len(TeScan))

for i in range(len(TeScan)):
    
    # Solve for a specific Te
    Te = TeScan[i] #eV
    # print(Te)
    TeInd = (np.abs(TeArr - Te)).argmin()
    fZ = fz[TeInd, :]

    # Fractional weighted charge
    Z = np.sum(fZ*np.arange(0, len(fZ)))
    # print(Z)

    # Fractional weighted cross section
    sigmaC = np.sum(fZ*sigmaCArr)

    # Solve for the line integrated hydrogen and carbon densities
    carbonDens = (R - (sigmaH+sigmaE)*infDens)/(sigmaC - sigmaH*Z)
    hydrogenDens = infDens - Z*carbonDens

    # Filter the data
    import scipy as sc

    carbonDens = sc.signal.savgol_filter(carbonDens, window_length=200, polyorder=3)
    hydrogenDens = sc.signal.savgol_filter(hydrogenDens, window_length=200, polyorder=3)

    # Convert from line integrated to line averaged
    nC = carbonDens / 0.3
    nH = hydrogenDens / 0.3

    # Calculate Zeff
    num = nH + nC*(np.sum(fZ*(np.arange(0, len(fZ))**2)))
    den = nH + nC*(np.sum(fZ*np.arange(0, len(fZ))))
    Zeff = num/den
    
    ZeffArr[i] = Zeff[-1]

fig = plt.figure(figsize=(12, 8), tight_layout='True')
ax = fig.add_subplot(111)

ax.plot(TeScan, ZeffArr)

ax.set_xscale('log')
ax.set_xlabel(r'T$_e$ [eV]')
ax.set_ylabel(r'Z$_{eff}$')

plt.show()

#%% Test power_deposition_profile_chord

# Radial positions and density profile
radialPositions = np.arange(-0.2, 0.2+1e-2, 1e-2)
densityProfile = 1e20 * np.exp(-(radialPositions/(2*0.08))**2)

# Beam energy array
beamEnergyArr = np.arange(10, 90, 10) * 1e3
# Colors for making a nice plot
cmap = matplotlib.pyplot.cm.coolwarm(np.linspace(0, 1, len(beamEnergyArr)))

fig = plt.figure(figsize=(15, 18), tight_layout='True')

ax1 = fig.add_subplot(311)
ax1.plot(radialPositions, densityProfile, linewidth=5)
ax1.set_ylabel(r'Density [m$^{-3}$]')
ax1.set_ylim(0, None)

ax2 = fig.add_subplot(312)
ax3 = fig.add_subplot(313)

for i in range(len(beamEnergyArr)):
    
    radialPositions, beamPower, depositionProfile, _ = power_deposition_profile_chord(beamEnergyArr[i], densityProfile, radialPositions)
    
    ax2.plot(radialPositions, beamPower, linewidth=5, color=cmap[i], label=str(beamEnergyArr[i]/1e3)+'keV')
    ax3.plot(radialPositions, depositionProfile, linewidth=5, color=cmap[i], label=str(beamEnergyArr[i]/1e3)+'keV')
    
ax2.set_ylabel('Normalized power')
ax2.set_ylim(0, None)
    
ax3.legend(loc = (1.01, 0))
ax3.set_ylabel('Deposition Rate [/m]')
ax3.set_xlabel('Radial position [m]')
ax3.set_ylim(0, None)

plt.show()

#%% 1D vs. 2D power deposition profile

beamWidth = 0.1
plasmaWidth = 0.08

# Radial positions and density profile
radialPositions = np.arange(-0.2, 0.2+1e-2, 1e-2)
densityProfile = 1e20 * np.exp(-(radialPositions/(2*plasmaWidth))**2)

beamEnergy = 25e3

# Data for the 1D power deposition profile
_, _, normFluxCoords1D, depositionProfile1D = power_deposition_profile_chord(beamEnergy, densityProfile, radialPositions)
# 2D
_, _, normFluxCoords2D, depositionProfile2D = power_deposition_profile(beamEnergy, beamWidth, densityProfile, radialPositions)
# Gyrocenter corrected
normFluxCoordsGyro, depositionProfileGyro = power_deposition_profile_gyrocenter(beamEnergy, beamWidth, densityProfile, radialPositions)

fig = plt.figure(figsize=(12, 8), tight_layout='True')
ax = fig.add_subplot(111)

ax.plot(normFluxCoords1D, depositionProfile1D/1e6, linewidth=5, label='1D')
ax.plot(normFluxCoords2D, depositionProfile2D/1e6, linewidth=5, label='2D')
ax.plot(normFluxCoordsGyro, depositionProfileGyro/1e6, linewidth=5, label='Gyrocenter')

ax.set_ylabel('Deposition profile [MW/m]')
ax.set_xlabel(r'$\Psi / \Psi_0$')

ax.legend()

plt.show()