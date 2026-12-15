"""Performance analysis methods for MPR spectrometer."""

from __future__ import annotations

from concurrent.futures import Executor
from typing import Dict, Tuple, Optional, Union
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
from scipy.interpolate import UnivariateSpline
from tqdm import tqdm

from ..core.spectrometer import MPRSpectrometer
from ..core.dual_foil_spectrometer import DualFoilSpectrometer



class PerformanceAnalyzer:
    """Handles performance analysis for MPR spectrometer."""
    
    def __init__(self, spectrometer: Union[MPRSpectrometer, DualFoilSpectrometer]):
        if isinstance(spectrometer, MPRSpectrometer):
            self.spectrometer = spectrometer
        elif isinstance(spectrometer, DualFoilSpectrometer):
            self.spectrometer = spectrometer.spec_ch2
            self.dual_spectrometer = spectrometer.spec_cd2
        else:
            raise ValueError(f"Unsupported spectrometer type: {type(spectrometer)}")
    
    @staticmethod
    def fwfm(data: np.ndarray, fractional_max, bandwidth_method: str | float = "scott", _recursions=0) -> tuple[float, float, float, float]:
        """
        Estimate the full-width fractional-max (FWFM) of a 1D distribution using a KDE.

        Parameters
        ----------
        data      : 1D array of position samples
        fractional_max : Fractional position at which to estimate the full width (e.g. 0.5 for FWHM)
        bandwidth_method : KDE bandwidth — "scott", "silverman", or a sigma as a float in data units
        _recursions: The number of times this function has called itself

        Returns
        -------
        Tuple of (full_width, position, lower, upper) where position is the KDE peak,
        and lower/upper are the left and right edges of the fractional-max interval.
        """
        data = np.asarray(data, dtype=float)

        if isinstance(bandwidth_method, (int, float)):
            bandwidth_method = bandwidth_method / np.std(data)
        kde = gaussian_kde(data, bw_method=bandwidth_method)

        bandwidth_factor = kde.factor
        bandsigma = bandwidth_factor * np.std(data)
        bandwidth = 2*np.sqrt(2*np.log(2)) * bandsigma

        # Estimate the peak location so that we can clip the data if it's extremely broad compared to the bandwidth
        data_min, data_max = data.min(), data.max()
        if data_max - data_min > 1e9*bandwidth:
            approximate_position = np.median(data)
        else:
            coarse_bin_edges = np.linspace(data.min(), data.max(), round((data.max() - data.min()) / bandwidth))
            coarse_bin_centers = (coarse_bin_edges[0:-1] + coarse_bin_edges[1:])/2
            coarse_histogram, _ = np.histogram(data, coarse_bin_edges)
            approximate_position = coarse_bin_centers[np.argmax(coarse_histogram)]
        lower_bound = data[data >= approximate_position - 100*bandwidth].min()  # this limits it to 1000 samples
        upper_bound = data[data <= approximate_position + 100*bandwidth].max()

        # Calculate the density curve
        x = np.linspace(lower_bound, upper_bound, max(4, round(5 * (upper_bound - lower_bound) / bandwidth)))
        y = kde(x)

        # Find the most extreme data points where y >= y_cutoff
        y_cutoff = y.max() * fractional_max
        roots = UnivariateSpline(x, y - y_cutoff, s=0).roots()
        if y[0] >= y_cutoff:
            lower = x[0]
        else:
            lower = roots[0]
        if y[-1] >= y_cutoff:
            upper = x[-1]
        else:
            upper = roots[-1]
            
        full_width = upper - lower
        position = (upper + lower)/2
        
        # If the kernel seems like it could be smaller
        if full_width < 3*bandwidth and _recursions < 5:
            # Reduce the kernel size to aim for bandwidth < full_width/3
            reduction = 4*bandwidth/full_width
            return PerformanceAnalyzer.fwfm(
                data, fractional_max, bandwidth_method=bandsigma/reduction, _recursions=_recursions + 1)

        else:
            return full_width, position, lower, upper

    def analyze_monoenergetic_performance(
        self,
        incident_energy: float,
        delta_energy: float = 0.05,
        num_recoil_particles: int = 10000,
        fractional_max: float = 0.5,
        spectrometer: Optional[MPRSpectrometer] = None,
        include_kinematics: bool = True,
        include_stopping_power_loss: bool = True,
        map_order: int = 5,
        verbose: bool = False,
        executor: Optional[Executor] = None,
        max_workers: Optional[int] = None,
    ) -> Tuple[float, float, float, float]:
        """
        Analyze spectrometer performance for monoenergetic incident particles.
        
        Args:
            incident_energy: Incident particle energy in MeV
            delta_energy: Percentage deviation from target energy for resolution calculation
            num_recoil_particles: Number of recoil particles to simulate
            fractional_max: Fractional position at which to estimate the full width (e.g. 0.5 for FWHM)
            spectrometer: MPRSpectrometer to analyze (defaults to self.spectrometer)
            include_kinematics: Include kinematic energy transfer
            include_stopping_power_loss: Include stopping power energy loss via SRIM
            map_order: Order of transfer map to apply (1-5 typically)
            verbose: Print detailed results
            executor: Pool of workers to use (if None, we will make our own)
            max_workers: Maximum number of worker processes (None for CPU count)
            
        Returns:
            Tuple of (position_mean in m, std_deviation in m, energy_resolution in keV, dispersion in m/MeV)
        """
        if spectrometer is None:
            spectrometer = self.spectrometer

        foil_name = spectrometer.conversion_foil.foil_material
        print(f'\nAnalyzing {foil_name} performance for {incident_energy:.3f} MeV monoenergetic incident particles...')
        
        # Helper function for generating recoil positions mean and std
        def _get_positions(energy: float, num_recoils: int) -> Tuple[float, float]:
            spectrometer.generate_monte_carlo_rays(
                np.array([energy]), 
                np.array([1.0]), 
                num_recoils,
                include_kinematics, 
                include_stopping_power_loss,
                save_beam=False,
                executor=executor,
                max_workers=max_workers,
            )
            spectrometer.apply_transfer_map(
                map_order=map_order, save_beam=False, executor=executor, max_workers=max_workers)
            positions = spectrometer.output_beam[:, 0]
            width, center, _, _ = PerformanceAnalyzer.fwfm(positions, fractional_max=fractional_max)
            return center, width
        
        # Analyze focal plane distribution of target energy +/- delta
        E_low = incident_energy * (1 - delta_energy)
        E_high = incident_energy * (1 + delta_energy)
        # To save compute time, since we're only interested in the mean, use less recoils
        position_center_low, _ = _get_positions(E_low, num_recoil_particles // 10)
        position_center_high, _ = _get_positions(E_high, num_recoil_particles // 10)
        
        # Analyze focal plane distribution of target energy beamlet
        position_center_0, position_width_0 = _get_positions(incident_energy, num_recoil_particles)

        position_means = np.r_[position_center_low, position_center_0, position_center_high]
        energies = np.r_[E_low, incident_energy, E_high]

        dispersion = np.gradient(position_means, energies)[1]

        energy_resolution = 1000 / (dispersion / position_width_0) if position_width_0 > 0 else 0 # keV

        if verbose:
            print('Ion Optical Image Parameters:')
            print(f'  Position [cm]: {position_center_0 * 100:.3f}')
            print(f'  fwfm [cm]: {position_width_0 * 100:.3f}')
            print(f'  Energy resolution [keV]: {energy_resolution:.2f}')
        
        return position_center_0, position_width_0, energy_resolution, dispersion
    
    def generate_performance_curve(
        self,
        num_energies: int = 40,
        num_recoils_per_energy: int = 10000,
        fractional_max: float = 0.5,
        include_kinematics: bool = True,
        include_stopping_power_loss: bool = True,
        output_filename: Optional[str] = None,
        map_order: int = 5,
        reset: bool = True,
        executor: Optional[Executor] = None,
        max_workers: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        Generate comprehensive performance analysis including location, resolution, and efficiency.
        If a dual-foil spectrometer is used, analyzes both foils.

        Args:
            num_energies: Number of energy points to simulate
            num_recoils_per_energy: Number of recoil events per energy point for location/resolution
            fractional_max: Fraction of maximum of spatial peak to use for resolution calculation (defaults to 0.5 for FWHM)
            include_kinematics: Include kinematic effects
            include_stopping_power_loss: Include stopping power energy loss via SRIM
            output_filename: Name for output data file
            map_order: Order of transfer map to apply (1-5 typically)
            reset: Whether to regenerate the dataset rather than loading an existing one
            executor: Pool of workers to use (if None, we will make our own)
            max_workers: Maximum number of worker processes (None for CPU count)
            
        Returns:
            Pandas dataframe containing energies in MeV, position (center of fractional-max interval) in m, positions_width in m, energy_resolutions in keV, total_efficiencies, foil_species
        """
        print('\nGenerating comprehensive performance analysis...')

        # Save comprehensive data
        if output_filename == None:
            output_filename = f'{self.spectrometer.data_directory}/comprehensive_performance.csv'
        else:
            output_filename = f'{self.spectrometer.data_directory}/{output_filename}'

        if reset:
            # Determine spectrometers to analyze
            spectrometers = [self.spectrometer]
            if hasattr(self, 'dual_spectrometer'):
                spectrometers.append(self.dual_spectrometer)

            all_dfs = []

            for spec in spectrometers:
                foil_name = spec.conversion_foil.foil_material
                print(f'\nAnalyzing {foil_name} foil...')

                # Energy range
                energies = np.linspace(spec.min_incident_energy, spec.max_incident_energy, num_energies)

                positions_center = np.zeros_like(energies)
                positions_width = np.zeros_like(energies)
                positions_lower = np.zeros_like(energies)
                positions_upper = np.zeros_like(energies)
                scattering_efficiencies = np.zeros_like(energies)
                geometric_efficiencies = np.zeros_like(energies)
                total_efficiencies = np.zeros_like(energies)

                for i, energy in enumerate(tqdm(energies, desc=f'Calculating {foil_name} performance...')):
                    # Calculate location and resolution from monoenergetic analysis
                    spec.generate_monte_carlo_rays(np.array([energy]), 
                        np.array([1.0]), 
                        num_recoils_per_energy,
                        include_kinematics, 
                        include_stopping_power_loss,
                        save_beam=False,
                        executor=executor,
                        max_workers=max_workers,)
                    spec.apply_transfer_map(save_beam=False,
                        executor=executor,
                        max_workers=max_workers,
                        map_order=map_order)
                    
                    positions = spec.output_beam[:,0]
                    positions_width[i], positions_center[i], positions_lower[i], positions_upper[i] = PerformanceAnalyzer.fwfm(
                        positions, fractional_max=fractional_max)
                    scattering_efficiencies[i] = spec.beam_scattering_efficiency
                    geometric_efficiencies[i] = spec.beam_geometric_efficiency
                    total_efficiencies[i] = spec.beam_efficiency
                
                gradients = np.gradient(positions_center, energies)
                energy_resolutions = positions_width / gradients * 1000

                # Create DataFrame for this foil
                foil_df = pd.DataFrame({
                    'foil': foil_name,
                    'energy [MeV]': energies,
                    'position [m]': positions_center,
                    'position lower [m]': positions_lower,
                    'position upper [m]': positions_upper,
                    'position width [m]': positions_width,
                    'fractional max': fractional_max,
                    'gradient [m/MeV]': gradients,
                    'resolution [keV]': energy_resolutions,
                    'scattering efficiency': scattering_efficiencies,
                    'geometric efficiency': geometric_efficiencies,
                    'total efficiency': total_efficiencies
                })
                all_dfs.append(foil_df)

            # Combine all foil DataFrames
            df = pd.concat(all_dfs, ignore_index=True)
            df.to_csv(output_filename, index=False)

            print(f'Comprehensive performance data saved to {output_filename}')

        else:
            df = pd.read_csv(output_filename)

        return df
    
    def _load_performance_curve(self, performance_curve_file: Optional[str] = None) -> pd.DataFrame:
        filename = performance_curve_file or 'comprehensive_performance.csv'
        try:
            return pd.read_csv(f'{self.spectrometer.data_directory}/{filename}')
        except FileNotFoundError:
            raise FileNotFoundError(
                f'Performance curve {filename} not found in {self.spectrometer.data_directory}. '
                'Run generate_performance_curve() first.')

    @staticmethod
    def _get_foil_efficiencies(
        spec: MPRSpectrometer,
        performance_df: pd.DataFrame,
    ) -> np.ndarray:
        """Interpolate per-particle foil efficiency from the performance curve."""
        df = performance_df
        if 'foil' in df.columns:
            df = df[df['foil'] == spec.conversion_foil.foil_material]
        input_energies = spec.input_beam[:, 6]
        if len(df) > 0:
            return np.interp(
                input_energies,
                df['energy [MeV]'].to_numpy(),
                df['total efficiency'].to_numpy(),
            )
        else:
            raise ValueError("the performance dataframe is empty, or has the wrong foil.")

    def build_response_matrix(
        self,
        energy_grid: np.ndarray,
        num_recoils_per_energy: int = 10000,
        include_kinematics: bool = True,
        include_stopping_power_loss: bool = True,
        output_filename: Optional[str] = None,
        reset: bool = True,
        executor=None,
        max_workers: Optional[int] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Build the instrument response matrix for each foil.

        Returns a dict mapping foil material name to R of shape (n_energies, n_channels).
        R[i, k] is the expected signal in hodoscope channel k per source particle at energy
        energy_grid[i].  so when you multiply this by a spectrum, you're assuming that the incident spectrum is a
        combination of many Dirac energy distributions, and each element of the matrix is dimensionless.
        foil.geometric_factor is already baked in.

        Units of R[i, k]:
            detector_used=True  -> MeV deposited per source particle
            detector_used=False -> counts per source particle (dimensionless)

        Files are cached as <base>_<foil>.npz.

        Args:
            energy_grid: 1-D array of incident energies [MeV].
            num_recoils_per_energy: Monte Carlo rays per energy point.
            include_kinematics: Passed to generate_monte_carlo_rays.
            include_stopping_power_loss: Passed to generate_monte_carlo_rays.
            output_filename: Base path for .npz cache files (foil name appended).
                             Defaults to <data_directory>/response_matrix.
                             Each file contains arrays: R, energy_grid, bin_edges_cm.
            reset: If True, regenerate and save. If False, load from file.
            executor: Worker pool (if None, a fresh pool is created).
            max_workers: Maximum worker processes.

        Returns:
            Dict mapping foil material name -> np.ndarray of shape (n_energies, n_channels).
        """
        base = output_filename if output_filename is not None else f'{self.spectrometer.data_directory}/response_matrix'
        performance_df = self._load_performance_curve()

        def _build_for_spec(spec: MPRSpectrometer) -> tuple[str, np.ndarray]:
            key = spec.conversion_foil.foil_material
            cache_path = f'{base}_{key}.npz'

            if not reset:
                data = np.load(cache_path)
                R = data['R']
                print(f'Response matrix {key} loaded from {cache_path}')
                return key, R

            n_energies = len(energy_grid)
            R = np.zeros((n_energies, spec.hodoscope.total_channels))
            print(f'\nBuilding response matrix for {key}...')
            for i, energy in enumerate(tqdm(energy_grid, desc=key)):
                if energy < spec.min_incident_energy or energy > spec.max_incident_energy:
                    continue
                spec.generate_monte_carlo_rays(
                    np.array([energy]),
                    np.array([1.0]),
                    num_recoils_per_energy,
                    include_kinematics,
                    include_stopping_power_loss,
                    save_beam=False,
                    executor=executor,
                    max_workers=max_workers,
                )
                spec.apply_transfer_map(
                    save_beam=False,
                    executor=executor,
                    max_workers=max_workers,
                )
                signal, _, _ = spec.bin_hodoscope_response()
                R[i, :] = signal

            bin_edges_cm = spec.hodoscope.channel_edges * 100  # m → cm
            np.savez(cache_path, R=R, energy_grid=energy_grid, bin_edges_cm=bin_edges_cm)
            print(f'Response matrix {key} saved to {cache_path}')
            return key, R

        result = {}
        k, R = _build_for_spec(self.spectrometer)
        result[k] = R
        if hasattr(self, 'dual_spectrometer'):
            k2, R2 = _build_for_spec(self.dual_spectrometer)
            result[k2] = R2
        return result
