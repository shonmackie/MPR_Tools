from __future__ import annotations
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from numpy.polynomial.legendre import legval
from scipy import integrate
from scipy.interpolate import PPoly, make_interp_spline, RegularGridInterpolator

from ..config.constants import ELECTRON_REST_ENERGY, NEUTRON_MASS, CLASSICAL_ELECTRON_RADIUS, FINE_STRUCTURE_CONSTANT


class GenericInteraction:
    def __init__(
            self,
            name: str,
            target_density: float,
            cross_section_path: Path,
    ):
        """
        Load a cross section from an ENDF data file
        
        Args:
            name: a uniquely identifying string, for plotting purposes
            target_density: Number density of the targets being interacted with in m^-3
            cross_section_path: Name of the data file with the total cross section data
        """
        self.name = name
        self.target_density = target_density
        self.cross_section_data = np.genfromtxt(cross_section_path, skip_header=6, usecols=(0, 1), unpack=True)
        self.recoil_particle = None
        print(f'Loaded cross sections from {cross_section_path}')
    
    def get_cross_section(self, energy_MeV: float | np.ndarray) -> float | np.ndarray:
        """ get the total macroscopic cross section, for calculating attenuation, in m^-1 """
        energy_eV = energy_MeV * 1e6
        if np.any(energy_eV < self.cross_section_data[0][0]) or np.any(energy_eV > self.cross_section_data[0][-1]):
            raise ValueError(f"I don't have {self.name} cross section data for {energy_MeV} MeV")
        cross_section_barns = np.interp(
            energy_eV,
            self.cross_section_data[0],
            self.cross_section_data[1])
        cross_section_m2 = cross_section_barns * 1e-28  # barns to m^2
        return self.target_density * cross_section_m2
        
    def get_angle_distribution(self, incident_energy: float) -> Optional[ContinuousProbabilityDistribution]:
        """ return the recoil angle probability distribution (radians) for the given incident particle energy"""
        raise ValueError("This interaction does not produce recoil particles.")

    def get_recoil_energy(self, incident_energy: float, recoil_angle: float, rng: np.random.Generator) -> float:
        """ calculate the energy of a recoil particle with a given scattering angle """
        raise ValueError("This interaction does not produce recoil particles.")
    
    def get_incident_energy(self, recoil_energy: float) -> float:
        """
        estimate the incident particle energy that corresponds to a recoil particle distribution with the given peak,
        or raise a ValueError if this interaction does not produce peaked recoil particle distributions.
        """
        raise ValueError("This interaction does not produce recoil particles.")


class ElasticScattering(GenericInteraction):
    def __init__(
            self,
            name: str,
            recoil_particle: str,
            target_density: float,
            cross_section_path: Path,
            differential_xs_path: Path,
            particle_mass: float,
    ):
        """
        Initialize an elastic neutron-ion scattering process and load its cross sections from an ENDF data file
        
        Args:
            name: a uniquely identifying string, for plotting purposes
            recoil_particle: Name of the recoil particle species this produces
            target_density: Number density of the targets being scattered off of in m^-3
            cross_section_path: Name of the data file with the total cross section data
            differential_xs_path: Name of the data file with the angular distribution data
            particle_mass: Mass of the particle getting scattered in amu
        """
        super().__init__(name, target_density, cross_section_path)
        self.recoil_particle = recoil_particle
        
        # Need to read as a pandas df and convert to numpy because some
        # differential cross sections have different number of Legendre
        # coefficients for each energy
        self.differential_xs_data = pd.read_csv(differential_xs_path, sep=r'\s+', comment='#').to_numpy(dtype=np.float64).T
        print(f'Loaded differential scattering data from {differential_xs_path}')
        
        self.particle_mass = particle_mass
        gamma = NEUTRON_MASS / self.particle_mass
        self.energy_factor = 4 * gamma / (1 + gamma)**2
    
        # Extract energy grid
        energies = self.differential_xs_data[0]
        # Cosine grid
        cos_theta_cm = np.linspace(-1, 1, 100)
        
        # Initialize lookup table
        sigma_cm = np.zeros((len(energies), len(cos_theta_cm)))
        
        # Fill lookup table
        for i, energy in enumerate(energies):
            # Extract coefficients for this energy
            # a0 term is always 1
            coefficients = np.append(np.array([1.0]), self.differential_xs_data[1:, i])
            
            # Remove nan values
            coefficients = coefficients[(~np.isnan(coefficients)) & (coefficients != 0)]
            
            # Get energy cross section
            sigma_E = self.get_cross_section(energy / 1e6)
            
            # Evaluate for all cosine theta values
            for j, cos_theta in enumerate(cos_theta_cm):
                legendre_coefficient = ElasticScattering._evaluate_legendre(coefficients, cos_theta)
                sigma_cm[i, j] = sigma_E / (2 * np.pi) * legendre_coefficient
        
        '''
        Convert center of mass frame to lab frame
        From Dan Casey MIT Thesis (2012), Appendix A
        '''
        # This is the angle and differential cross section for the recoil particle, NOT the scattered incident particle
        cos_theta_lab_recoil = np.sqrt((1 - cos_theta_cm) / 2)
        sigma_lab = 4 * cos_theta_lab_recoil * sigma_cm
        
        # Create interpolation object for fast lookups
        self.theta_lab = np.arccos(cos_theta_lab_recoil)
        self.diff_xs_recoil_interpolator = make_interp_spline(
            energies, sigma_lab, k=1, axis=0)  # Linear interpolation, no smoothing
    
    @staticmethod
    def _evaluate_legendre(coefficients, cos_theta):
        """ Helper function to evaluate Legendre expansion """
        # Build coefficient array for legval
        legendre_coeffs = np.zeros(len(coefficients))
        
        for l in range(len(legendre_coeffs)):
            # Weight factor is (2l+1)/2 for the expansion
            weight = (2*l + 1) / 2
            legendre_coeffs[l] = weight * coefficients[l]
        
        # Evaluate at cos_theta
        return legval(cos_theta, legendre_coeffs)
    
    def _calculate_differential_xs_lab(self, energy_MeV: float) -> np.ndarray:
        """
        Calculate lab-frame differential scattering cross section
        
        Args:
            energy_MeV: Incident particle energy in MeV
            
        Returns:
            Lab-frame differential cross section
        """
        # Convert to energy in eV and use interpolator
        energy_eV = energy_MeV * 1e6
        return self.diff_xs_recoil_interpolator(energy_eV)*np.sin(self.theta_lab)
    
    def get_angle_distribution(self, incident_energy: float) -> Optional[ContinuousProbabilityDistribution]:
        """ return the recoil angle probability distribution (radians) for the given incident particle energy """
        return ContinuousProbabilityDistribution(
            self.theta_lab,
            self._calculate_differential_xs_lab(incident_energy))
    
    def get_recoil_energy(self, incident_energy: float, recoil_angle: float, rng: np.random.Generator) -> float:
        """ calculate the energy of a recoil particle with a given scattering angle """
        # Initialize recoil energy
        recoil_energy = self.energy_factor * incident_energy
        
        # Apply kinematic energy loss
        if recoil_angle != 0:
            # Calculate energy loss from (382) of https://farside.ph.utexas.edu/teaching/336k/Newtonhtml/node52.html
            recoil_energy *= np.cos(recoil_angle)**2
        
        return recoil_energy
    
    def get_incident_energy(self, recoil_energy: float) -> float:
        """
        estimate the incident particle energy that corresponds to a recoil particle distribution with the given peak,
        or raise a ValueError if this interaction does not produce peaked recoil particle distributions.
        """
        return recoil_energy / self.energy_factor


class ComptonScattering:
    def __init__(
            self,
            target_density: float,
    ):
        """
        Initialize a Compton scattering process
        
        Args:
            target_density: Electron number density in m^-3
        """
        self.name = "Compton"
        self.target_density = target_density
        self.recoil_particle = "electron"
        
        incident_energies = np.linspace(1, 25, 25)
        self.photon_angles = np.linspace(np.pi, 0, 73)
        photon_energy_grid, photon_angle_grid = np.meshgrid(incident_energies, self.photon_angles, indexing='ij')
        differential_cross_section = self._get_differential_cross_section(photon_energy_grid, photon_angle_grid)
        photon_angle_distributions = differential_cross_section*np.sin(photon_angle_grid)
        
        # Create interpolation object for fast lookups
        self.photon_angle_distribution_interpolator = make_interp_spline(
            incident_energies, photon_angle_distributions, k=1, axis=0)

    def get_cross_section(self, incident_energy: float | np.ndarray) -> float | np.ndarray:
        """ get the total macroscopic cross section, for calculating attenuation, in m^-1 """
        if np.any(incident_energy <= ELECTRON_REST_ENERGY*2):
            raise ValueError("This formula only works for photon energies much greater than the electron rest energy")
        s0 = 8/3*np.pi*CLASSICAL_ELECTRON_RADIUS**2  # m2
        a0 = incident_energy / ELECTRON_REST_ENERGY
        return s0 * 3 / 8 / a0 * (np.log(2 * a0) + 0.5) * self.target_density

    @staticmethod
    def klein_nishina_cross_section(incident_energy: float | np.ndarray) -> float | np.ndarray:
        """Exact Klein-Nishina total cross section per free electron, in m^2, for photon energies in MeV.

        Valid at all energies (get_cross_section uses the high-energy approximation and needs E > 2 m_e c^2).
        With k = E / m_e c^2:
            sigma = 2 pi r_e^2 { (1+k)/k^2 [ 2(1+k)/(1+2k) - ln(1+2k)/k ] + ln(1+2k)/(2k) - (1+3k)/(1+2k)^2 }
        O. Klein and Y. Nishina, Z. Phys. 52, 853 (1929); in this form in R. D. Evans, The Atomic Nucleus
        (McGraw-Hill, 1955), ch. 23.
        Below k = 1e-3 the Thomson-limit series sigma_T (1 - 2k + 26k^2/5) is used instead to avoid round-off
        (the low-energy expansion of the same formula).
        """
        k = np.asarray(incident_energy, dtype=float) / ELECTRON_REST_ENERGY
        sigma_thomson = 8 / 3 * np.pi * CLASSICAL_ELECTRON_RADIUS**2
        with np.errstate(divide='ignore', invalid='ignore'):
            log_term = np.log1p(2 * k)
            exact = 2 * np.pi * CLASSICAL_ELECTRON_RADIUS**2 * (
                (1 + k) / k**2 * (2 * (1 + k) / (1 + 2 * k) - log_term / k)
                + log_term / (2 * k)
                - (1 + 3 * k) / (1 + 2 * k)**2
            )
        series = sigma_thomson * (1 - 2 * k + 26 / 5 * k**2)
        return np.where(k < 1e-3, series, exact)

    def get_total_cross_section_exact(self, incident_energy: float | np.ndarray) -> float | np.ndarray:
        """Total macroscopic Compton cross section from the exact Klein-Nishina formula, in m^-1."""
        return self.klein_nishina_cross_section(incident_energy) * self.target_density

    def _get_differential_cross_section(self, incident_energy: np.ndarray, photon_angle: np.ndarray):
        alpha_0 = incident_energy / ELECTRON_REST_ENERGY
        cos_theta = np.cos(photon_angle)
        return (
                CLASSICAL_ELECTRON_RADIUS**2
                * (1 + cos_theta**2)
                / (1 + alpha_0 * (1 - cos_theta)) ** 2
                * (
                        1
                        + (alpha_0**2 * (1 - cos_theta) ** 2)
                        / ((1 + cos_theta**2) * (1 + alpha_0 * (1 - cos_theta)))
                )
        ) * self.target_density
    
    @staticmethod
    def _convert_to_electron_angle(incident_energy: float, photon_angle: np.ndarray) -> np.ndarray:
        a_0 = incident_energy / ELECTRON_REST_ENERGY
        with np.errstate(divide='ignore'):  # there's a divide-by-zero that we can ignore here because arctan handles it just fine
            electron_angle = np.arctan(
                1 / ((a_0 + 1) * np.tan(photon_angle / 2))
            )
        return electron_angle
    
    @staticmethod
    def _convert_to_photon_angle(incident_energy: float, electron_angle: float) -> float:
        a_0 = incident_energy / ELECTRON_REST_ENERGY
        with np.errstate(divide='ignore'):  # there's a divide-by-zero that we can ignore here because arctan handles it just fine
            photon_angle = 2*np.arctan(
                1 / ((a_0 + 1) * np.tan(electron_angle))
            )
        return photon_angle
    
    @staticmethod
    def _photon_to_electron_jacobian(incident_energy: float, electron_angle: np.ndarray) -> np.ndarray:
        a_0 = incident_energy / ELECTRON_REST_ENERGY
        return -2 * (1 + a_0) / np.cos(electron_angle)**2 / (1 + (1 + a_0)**2 * np.tan(electron_angle)**2)
    
    def get_angle_distribution(self, incident_energy: float) -> Optional[ContinuousProbabilityDistribution]:
        """ return the recoil angle probability distribution (radians) for the given incident particle energy """
        electron_angles = ComptonScattering._convert_to_electron_angle(incident_energy, self.photon_angles)
        photon_angle_distribution = self.photon_angle_distribution_interpolator(incident_energy)
        electron_angle_distribution = photon_angle_distribution * abs(
            ComptonScattering._photon_to_electron_jacobian(incident_energy, electron_angles))
        return ContinuousProbabilityDistribution(
            electron_angles, electron_angle_distribution)
    
    def get_recoil_energy(self, incident_energy: float, electron_angle: float, rng: np.random.Generator) -> float:
        """ calculate the energy of a recoil particle with a given scattering angle """
        if electron_angle != 0:
            a_0 = incident_energy / ELECTRON_REST_ENERGY
            photon_angle = ComptonScattering._convert_to_photon_angle(incident_energy, electron_angle)
            a = a_0 / (1 + a_0 * (1 - np.cos(photon_angle)))
            electron_energy = (a_0 - a) * ELECTRON_REST_ENERGY
        else:
            electron_energy = incident_energy/(1 + 1/2*ELECTRON_REST_ENERGY/incident_energy)
        return electron_energy
    
    def get_incident_energy(self, recoil_energy: float) -> float:
        """
        estimate the incident particle energy that corresponds to a recoil particle distribution with the given peak,
        or raise a ValueError if this interaction does not produce peaked recoil particle distributions.
        """
        return recoil_energy + ELECTRON_REST_ENERGY/2
    
    
class PairProduction:
    def __init__(self, target_density: float, charge: int):
        """
        Initialize a pair production process for a given matter particle,
        and calculate the double-differential cross section
        
        Args:
            target_density: Number density of the interacting particle in m^-3
            charge: Charge number of the interacting particle
        """
        self.name = "pair production"
        self.target_density = target_density
        self.recoil_particle = "electron"
        
        # photon energies at which to calculate the cross section
        self.incident_energy_table = np.geomspace(2*ELECTRON_REST_ENERGY, 25, 11)  # MeV
        # electron parameters at which to calculate the cross section
        self.energy_fraction_table = np.linspace(0, 1, 51)
        self.angle_CM_table = np.linspace(0, np.pi/2, 51)
        # positron parameters to integrate over when calculating the cross section
        positron_angle_CM_table = np.linspace(0, np.pi/2, 51)
        dihedral_angle_table = np.linspace(0, np.pi, 21)
        # the double-differential cross section ma pat each input energy
        self.total_xs_table, differential_xs_table, double_differential_xs_table = PairProduction._calculate_cross_section(
            charge, self.incident_energy_table, self.energy_fraction_table,
            self.angle_CM_table, positron_angle_CM_table, dihedral_angle_table)
        
        print(f'Calculated pair production tables for {len(self.incident_energy_table)} photon energies')
    
        # Create interpolation objects for fast lookups
        self.differential_xs_interpolator = make_interp_spline(
            self.incident_energy_table, differential_xs_table, k=1, axis=0)
        self.double_differential_xs_interpolator = RegularGridInterpolator(
            (self.incident_energy_table, self.angle_CM_table), double_differential_xs_table)

    @staticmethod
    def _calculate_cross_section(
            charge: int, incident_energy: np.ndarray, energy_fraction: np.ndarray,
            electron_angle_CM: np.ndarray, positron_angle_CM: np.ndarray, dihedral_angle: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        calculate the double-differential cross section that will be used to sample electron angles and energies
        
        unlike elastic scattering, which is fully defined by two numbers (theta and phi),
        pair-production requires four numbers to be fully defined, and is energy-dependent.
        this function assumes that the mass of the interacting particle is much greater than the photon energy
        and ignores electron screening.
        
        the angles passed should all be in the quasi-CM frame (see _convert_CM_to_lab) even tho the integration
        and sampling is all done in the lab frame,
        
        Args:
            charge: the charge number of the particle with which the photon is interacting
            incident_energy: the incident photon energies at which to calculate the cross section (MeV)
            energy_fraction: the fractions of kinetic energy given to the electron at which to calculate the cross section
            electron_angle_CM: the angles between the photon and electron trajectories at which to calculate the cross section (rad)
            positron_angle_CM: the angles between the photon and positron trajectories to sample (rad)
            dihedral_angle: the angles between the electron and positron trajectories in the plane normal to the photon trajectory to sample (rad)
        
        Returns:
            0: a 1D array of the total microscopic cross section at each given energy, in m^2
            1: a 2D array of the differential microscopic cross section at each combination of energy and electron angle, in m^2/sr
            2: a 3D array of the double-differential microscopic cross section at each combination of energy, electron angle, and electron energy fraction, in m^2/sr/MeV
        """
        incident_energy, energy_fraction, electron_angle_CM, positron_angle_CM, dihedral_angle = np.meshgrid(
            incident_energy, energy_fraction, electron_angle_CM, positron_angle_CM, dihedral_angle,
            indexing="ij", sparse=True)
        
        # convert from these normalized coordinates to the coordinates over which we'll actual integrate
        electron_kinetic_energy = energy_fraction*(incident_energy - 2*ELECTRON_REST_ENERGY)  # MeV
        electron_angle = PairProduction._convert_CM_to_lab(electron_angle_CM, incident_energy)
        positron_angle = PairProduction._convert_CM_to_lab(positron_angle_CM, incident_energy)
        
        # this section of the code uses abbreviated notation: γ for photons, n for electrons, and p for positrons
        # E is total relativistic energy in MeV, p is momentum magnitude in MeV/c,
        # and q is recoiling nucleus momentum in MeV/c
        Eγ = incident_energy
        En = electron_kinetic_energy + ELECTRON_REST_ENERGY
        Ep = Eγ - En
        pn2 = np.maximum(0, En**2 - ELECTRON_REST_ENERGY**2)  # these should both always >= 0 in theory but because of roundoff we have to enforce that
        pp2 = np.maximum(0, Ep**2 - ELECTRON_REST_ENERGY**2)
        pn = np.sqrt(pn2)
        pp = np.sqrt(pp2)
        
        pny = pn * np.sin(electron_angle)
        pnR = pny
        pnz = pn * np.cos(electron_angle)
        ppR = pp * np.sin(positron_angle)
        ppx = pp * np.sin(positron_angle) * np.sin(dihedral_angle)
        ppy = pp * np.sin(positron_angle) * np.cos(dihedral_angle)
        ppz = pp * np.cos(positron_angle)
        qx = -ppx
        qy = -pny - ppy
        qz = Eγ - pnz - ppz
        q2 = qx**2 + qy**2 + qz**2
        q4 = q2**2
        
        quadruple_differential_xs = (
            FINE_STRUCTURE_CONSTANT * CLASSICAL_ELECTRON_RADIUS**2 * ELECTRON_REST_ENERGY**2
            / (2*np.pi)**2
            * charge**2
            * pp * pn / (q4 * Eγ**3)
            * (
                - (pnR / (En - pnz))**2 * (4*Ep**2 - q2)
                - (ppR / (Ep - ppz))**2 * (4*En**2 - q2)
                + 2/((Ep - ppz) * (En - pnz)) * ((ppR**2 + pnR**2) * Eγ**2 + ppy*pny * (2*Ep**2 + 2*En**2 - q2))
            )
        )  # m^2/sr^2/MeV
        
        # integrate out the positron parameters
        double_differential_xs = 2*integrate.simpson(  # factor of 2 because we only integrated over half the dihedral angles
            integrate.simpson(
                quadruple_differential_xs,
                dihedral_angle[:, :, :, :, :], axis=4),
            -np.cos(positron_angle[:, :, :, :, 0]), axis=3)
        
        differential_xs = integrate.simpson(
            double_differential_xs,
            electron_kinetic_energy[:, :, :, 0, 0], axis=1)  # m^2/sr
        
        total_xs = 2*np.pi*integrate.simpson(  # factor of 2pi to represent the integral over azimuthal angle
            differential_xs,
            -np.cos(electron_angle[:, 0, :, 0, 0]), axis=1)
        
        # the final distribution should have axes of 0: input energy, 1: electron angle, 2: electron energy
        double_differential_xs = np.transpose(double_differential_xs, (0, 2, 1))
        
        return total_xs, differential_xs, double_differential_xs
    
    @staticmethod
    def _convert_CM_to_lab(angle: np.ndarray, incident_energy: float | np.ndarray) -> np.ndarray:
        """
        convert an electron or positron trajectory angle from the quasi-center-of-mass frame to the lab frame.
        this isn't really the center of mass frame, since I think that would depend on the mass of the interacting
        nucleus, but it's the frame in which the photon energy is exactly 1.022 MeV.  this conversion assumes everything
        is fully relativistic.  I think.
        
        truthfully I (Justin) haven't done all of the math out, because it doesn't really matter, because this is just
        a convenient way to concentrate integration samples on the more probable parts of the distribution.
        none of the actual math is done in the quasi-CM frame.
        """
        return np.arctan(2*ELECTRON_REST_ENERGY/incident_energy*np.tan(angle))
    
    @staticmethod
    def _convert_lab_to_CM(angle: float, incident_energy: float) -> float:
        """
        convert an electron or positron trajectory angle from the lab frame to the quasi-center-of-mass frame.
        see _convert_CM_to_lab() for more details.
        """
        return np.arctan(incident_energy/(2*ELECTRON_REST_ENERGY)*np.tan(angle))
    
    def get_cross_section(self, incident_energy: float | np.ndarray) -> float | np.ndarray:
        """ get the total macroscopic cross section, for calculating attenuation, in m^-1 """
        if np.any(incident_energy > self.incident_energy_table[-1]):
            raise ValueError(f"I didn't calculate the PP xs for {incident_energy} MeV photons")
        else:
            return np.where(
                incident_energy > 2*ELECTRON_REST_ENERGY,
                self.target_density * np.interp(
                    incident_energy,
                    self.incident_energy_table,
                    self.total_xs_table),
                0,
            )
    
    def get_angle_distribution(self, incident_energy: float) -> Optional[ContinuousProbabilityDistribution]:
        """ return the recoil angle probability distribution (radians) for the given incident particle energy """
        # calculate the angular distribution
        differential_xs = self.differential_xs_interpolator(incident_energy)
        angle_table = PairProduction._convert_CM_to_lab(self.angle_CM_table, incident_energy)
        return ContinuousProbabilityDistribution(
            angle_table,
            differential_xs * np.sin(angle_table))
    
    def get_recoil_energy(self, incident_energy: float, electron_angle: float, rng: np.random.Generator) -> float:
        """ calculate the energy of a recoil particle with a given scattering angle """
        # calculate the energy distribution
        electron_energy_table = self.energy_fraction_table * (incident_energy - 2*ELECTRON_REST_ENERGY)
        electron_angle_CM = PairProduction._convert_lab_to_CM(electron_angle, incident_energy)
        electron_energy_distribution = ContinuousProbabilityDistribution(
            electron_energy_table,
            self.double_differential_xs_interpolator((incident_energy, electron_angle_CM)),
        )
        # draw an energy from it
        electron_energy = electron_energy_distribution.draw(rng)
        return electron_energy
    
    def get_incident_energy(self, recoil_energy: float) -> float:
        """
        estimate the incident particle energy that corresponds to a recoil particle distribution with the given peak,
        or raise a ValueError if this interaction does not produce peaked recoil particle distributions.
        """
        raise ValueError("Pair production emits a contiuum; it is impossible to infer the incident photo energy from one electron energy.")


Interaction = GenericInteraction | ComptonScattering | PairProduction
""" an interaction between radiation and matter """


class ContinuousProbabilityDistribution:
    def __init__(self, values: np.ndarray, probability_densities: np.ndarray):
        """
        A one-dimensional continuous probability distribution based on interpolating between some known probability densities
        
        Args:
            values: The values of the random variable at which the probability density is defined
            probability_densities: The probability density at each given value (it does not need to be normalized)
        """
        if np.any(np.diff(values) < 0):
            raise ValueError("the x-axis for a probability distribution must always be monotonically increasing.")
        self.min_value = values[0]
        self.max_value = values[-1]
        
        # make a piecewise 1st-order polynomial out of the given PDF
        if self.max_value != self.min_value:
            intercepts = probability_densities[0:-1]
            slopes = np.diff(probability_densities)/np.diff(values)
            self.pdf = PPoly(
                np.stack([slopes, intercepts], axis=0),
                values, extrapolate=False)
            # this object can then be integrated efficiently and exactly
            self.cdf = self.pdf.antiderivative()
        # or, if there's only one probability, it gets a bit degenerate so do this hacky lambda stuff
        else:
            value = self.max_value
            self.pdf = lambda x: np.inf if x == value else 0
            self.cdf = lambda x: 0 if x < value else 1
            self.cdf.solve = lambda x: [value]
    
    def integral(self, lower: float, upper: float):
        """
        calculate the fraction of the distribution that lies between two points
        """
        absolute_min = self.cdf(self.min_value)
        absolute_max = self.cdf(self.max_value)
        interval_min = self.cdf(max(lower, self.min_value))
        interval_max = self.cdf(min(upper, self.max_value))
        return (interval_max - interval_min)/(absolute_max - absolute_min)
    
    def draw(self, rng: np.random.Generator, lower: float = -np.inf, upper: float = np.inf):
        """
        randomly draw a number from the probability distribution
        
        Args:
            rng: the random number generator to use
            lower: pass a number to truncate the distribution to above this point
            upper: pass a number to truncate the distribution to below this point
        """
        u_min = self.cdf(max(lower, self.min_value))
        u_max = self.cdf(min(upper, self.max_value))
        u = rng.uniform(u_min, u_max)
        return self.cdf.solve(u)[0]

    def draw_many(self, rng: np.random.Generator, size: int, n_grid: int = 2001) -> np.ndarray:
        """
        randomly draw `size` numbers from the probability distribution at once (vectorized)

        Inverts the CDF by linear interpolation on n_grid evenly spaced points, which is much faster than
        calling draw() once per number (that root-solves the CDF for every draw).  The error this adds is
        far below the resolution of the tabulated distributions.

        Args:
            rng: the random number generator to use
            size: how many numbers to draw
            n_grid: number of points on which the CDF is tabulated
        """
        if self.max_value == self.min_value:
            return np.full(size, self.min_value, dtype=float)
        x = np.linspace(self.min_value, self.max_value, n_grid)
        cdf = self.cdf(x)
        cdf = (cdf - cdf[0]) / (cdf[-1] - cdf[0])
        keep = np.concatenate([[True], np.diff(cdf) > 0])  # np.interp needs increasing x
        return np.interp(rng.random(size), cdf[keep], x[keep])


class DiscreteProbabilityDistribution:
    def __init__(self, values: np.ndarray, probability_masses: np.ndarray):
        """
        A one-dimensional discrete probability distribution with explicitly tabulated probabilities
        
        Args:
            values: The values of the random variable at which the probability density is defined
            probability_masses: The probability of each given value (it does not need to be normalized)
        """
        self.values = values
        self.probabilities = probability_masses / probability_masses.sum()

    def draw(self, rng: np.random.Generator):
        """
        randomly draw a number from the probability distribution
        
        Args:
            rng: the random number generator to use
        """
        return rng.choice(self.values, p=self.probabilities)


ProbabilityDistribution = ContinuousProbabilityDistribution | DiscreteProbabilityDistribution
""" A one-dimensional probability distribution """