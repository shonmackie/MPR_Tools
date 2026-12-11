from concurrent.futures import Executor
import os
from typing import Optional, Literal, Tuple
import numpy as np
import pandas as pd

from .conversion_foil import ConversionFoil
from .hodoscope import Hodoscope
from .spectrometer import MPRSpectrometer


class DualFoilSpectrometer:
    """
    Dual-foil Magnetic Proton Recoil (MPR) spectrometer system.
    
    Manages two independent spectrometers with CH2 (protons, positive y) 
    and CD2 (deuterons, negative y) conversion foils for simultaneous 
    proton and deuteron spectroscopy.
    """    
    def __init__(
        self,
        foil_radius: float,
        thickness_ch2: float,
        thickness_cd2: float,
        aperture_distance: float,
        proton_transfer_map_path: str,
        deuteron_transfer_map_path: str,
        proton_reference_energy: float,
        deuteron_reference_energy: float,
        ch2_min_energy: float,
        ch2_max_energy: float,
        cd2_min_energy: float,
        cd2_max_energy: float,
        hodoscope_ch2: Hodoscope,
        hodoscope_cd2: Hodoscope,
        foil_geometric_factor: Optional[float] = None,
        target_to_foil_distance: Optional[float] = None,
        burn_duration: Optional[float] = None,
        central_ray_length: Optional[float] = None,
        aperture_radius: Optional[float] = None,
        aperture_width: Optional[float] = None,
        aperture_height: Optional[float] = None,
        run_directory: str = '.',
        aperture_type: Literal['circ', 'rect'] = 'circ',
        **shared_foil_kwargs
    ):
        """
        Initialize dual-foil spectrometer system.

        Args:
            foil_radius: Foil radius in cm (same for both foils)
            thickness_ch2: CH2 foil thickness in μm
            thickness_cd2: CD2 foil thickness in μm
            aperture_distance: Distance from foil to aperture in cm
            proton_transfer_map_path: Path to COSY transfer map file for protons
            deuteron_transfer_map_path: Path to COSY transfer map file for deuterons
            proton_reference_energy: Reference energy in MeV for protons
            deuteron_reference_energy: Reference energy in MeV for deuterons
            ch2_min_energy: Minimum acceptance energy in MeV for CH2 foil
            ch2_max_energy: Maximum acceptance energy in MeV for CH2 foil
            cd2_min_energy: Minimum acceptance energy in MeV for CD2 foil
            cd2_max_energy: Maximum acceptance energy in MeV for CD2 foil
            hodoscope_ch2: Hodoscope for the CH2 (proton) spectrometer
            hodoscope_cd2: Hodoscope for the CD2 (deuteron) spectrometer
            foil_geometric_factor: Fraction of incident particles covered by conversion foil as seen from the particle source.
                Used for yield calculations and plotting. Divided by 2 for each foil since they share the same radius.
            target_to_foil_distance: Distance from neutron source to foil in meters
            burn_duration: FWHM duration of the neutron source in seconds
            central_ray_length: Path length of the reference ray through the spectrometer in meters
            aperture_radius: Aperture radius in cm (required for circular apertures)
            aperture_width: Aperture width in cm (required for rectangular apertures)
            aperture_height: Aperture height in cm (required for rectangular apertures)
            run_directory: Directory for saving run data and figures
            aperture_type: Type of aperture ('circ' or 'rect')
            **shared_foil_kwargs: Additional arguments passed to both ConversionFoil instances
        """
        print('='*70)
        print('Initializing Dual-Foil MPR Spectrometer...')
        print('='*70)
        
        self.data_directory = f'{run_directory}/data'
        self.proton_reference_energy = proton_reference_energy
        self.deuteron_reference_energy = deuteron_reference_energy
        self.ch2_min_energy = ch2_min_energy
        self.ch2_max_energy = ch2_max_energy
        self.cd2_min_energy = cd2_min_energy
        self.cd2_max_energy = cd2_max_energy
        
        # Create directories if they don't exist
        if not os.path.exists(self.data_directory):
            os.makedirs(self.data_directory)
        
        shared_foil_args = dict(
            foil_radius=foil_radius,
            aperture_distance=aperture_distance,
            aperture_radius=aperture_radius,
            aperture_width=aperture_width,
            aperture_height=aperture_height,
            aperture_type=aperture_type,
            **shared_foil_kwargs
        )
        shared_spec_kwargs = dict(
            run_directory=run_directory,
            foil_geometric_factor=foil_geometric_factor / 2 if foil_geometric_factor is not None else None,  # Divide by 2 since each foil covers half the area
            target_to_foil_distance=target_to_foil_distance,
            burn_duration=burn_duration,
            central_ray_length=central_ray_length,
        )

        # Create CH2 foil and spectrometer (positive y half)
        print('\n--- Initializing CH2 (Proton) Spectrometer ---')
        self.spec_ch2 = MPRSpectrometer(
            conversion_foil=ConversionFoil(**shared_foil_args, thickness=thickness_ch2, foil_material='CH2'),
            transfer_map_path=proton_transfer_map_path,
            reference_energy=self.proton_reference_energy,
            min_energy=ch2_min_energy,
            max_energy=ch2_max_energy,
            hodoscope=hodoscope_ch2,
            **shared_spec_kwargs
        )

        # Create CD2 foil and spectrometer (negative y half)
        print('\n--- Initializing CD2 (Deuteron) Spectrometer ---')
        self.spec_cd2 = MPRSpectrometer(
            conversion_foil=ConversionFoil(**shared_foil_args, thickness=thickness_cd2, foil_material='CD2'),
            transfer_map_path=deuteron_transfer_map_path,
            reference_energy=self.deuteron_reference_energy,
            min_energy=cd2_min_energy,
            max_energy=cd2_max_energy,
            hodoscope=hodoscope_cd2,
            **shared_spec_kwargs
        )
        
        # Combined beam storage
        # columns: x0, p_x_relative, y0, p_y_relative, foil_time, energy_relative, incident_energy, weight, species
        self.combined_incident_beam = np.zeros((0, 9))
        # columns: x0, p_x_relative, y0, p_y_relative, detector_time, energy_relative, weight, species
        self.combined_output_beam = np.zeros((0, 8))

        print('\n' + '='*70)
        print('Dual-Foil MPR Spectrometer initialization complete!')
        print('='*70 + '\n')

    def generate_monte_carlo_rays(
        self,
        incident_energies: np.ndarray,
        probability_distribution: np.ndarray,
        num_recoil_particles: int,
        include_kinematics: bool = True,
        include_stopping_power_loss: bool = True,
        z_sampling: Literal['exp', 'uni'] = 'exp',
        save_beam: bool = True,
        executor: Optional[Executor] = None,
        max_workers: Optional[int] = None,
        continuous_energy_sampling: bool = True,
        importance_sampling: bool = False,
    ) -> None:
        """
        Generate recoil rays for both foils with y-restrictions.

        Args:
            incident_energies: Array of incident particle energies in MeV
            probability_distribution: Relative probability distribution
            num_recoil_particles: Total number of recoil particles to simulate
            include_kinematics: Include kinematic energy transfer
            include_stopping_power_loss: Include SRIM energy loss
            z_sampling: Depth sampling method ('exp' or 'uni')
            save_beam: Whether to save beams to CSV
            executor: Pool of workers to use (if None, we will make our own)
            max_workers: Maximum number of worker processes
            continuous_energy_sampling: If True, sample energy continuously via inverse CDF. If False,
                                        sample from discrete bin centres.
            importance_sampling: If True, sample all energies uniformly and weight each particle
                                 by p_weighted(E) / p_uniform(E) (source biasing).
        """
        # Split recoil events between foils.
        # With importance_sampling, allocate proportional to the rage of energy bins each foil covers.
        # Without importance_sampling, allocate proportional to integrated probability.
        ch2_idx = (incident_energies >= self.ch2_min_energy) & (incident_energies <= self.ch2_max_energy)
        cd2_idx = (incident_energies >= self.cd2_min_energy) & (incident_energies <= self.cd2_max_energy)
        if importance_sampling:
            ch2_weight = np.sum(ch2_idx)
            cd2_weight = np.sum(cd2_idx)
        else:
            ch2_weight = np.sum(probability_distribution[ch2_idx])
            cd2_weight = np.sum(probability_distribution[cd2_idx])
        ch2_fraction = ch2_weight / (ch2_weight + cd2_weight)
        num_ch2 = int(num_recoil_particles * ch2_fraction)
        num_cd2 = num_recoil_particles - num_ch2
        
        
        shared_mc_kwargs = dict(
            incident_energies=incident_energies,
            probability_distribution=probability_distribution,
            include_kinematics=include_kinematics,
            include_stopping_power_loss=include_stopping_power_loss,
            z_sampling=z_sampling,
            save_beam=False,
            executor=executor,
            max_workers=max_workers,
            continuous_energy_sampling=continuous_energy_sampling,
            importance_sampling=importance_sampling,
        )

        print(f'\nGenerating {num_ch2} CH2 (proton) rays with positive y restriction...')
        self.spec_ch2.generate_monte_carlo_rays(**shared_mc_kwargs, num_recoil_particles=num_ch2, y_restriction='positive')

        print(f'\nGenerating {num_cd2} CD2 (deuteron) rays with negative y restriction...')
        self.spec_cd2.generate_monte_carlo_rays(**shared_mc_kwargs, num_recoil_particles=num_cd2, y_restriction='negative')
        
        # Combine beams
        self._combine_input_beams()
        
        if save_beam:
            self._save_combined_input_beam()
    
    def apply_transfer_map(
        self,
        map_order: int = 5,
        save_beam: bool = True,
        executor: Optional[Executor] = None,
        max_workers: Optional[int] = None
    ) -> None:
        """
        Apply ion optical transfer map to both spectrometers.
        
        Args:
            map_order: Order of transfer map to apply
            save_beam: Whether to save output beams to CSV
            executor: Pool of workers to use (if None, we will make our own)
            max_workers: Maximum number of worker processes
        """
        print('\nApplying transfer map to CH2 (proton) beam...')
        self.spec_ch2.apply_transfer_map(
            map_order=map_order,
            save_beam=False,
            executor=executor,
            max_workers=max_workers
        )
        
        print('\nApplying transfer map to CD2 (deuteron) beam...')
        self.spec_cd2.apply_transfer_map(
            map_order=map_order,
            save_beam=False,
            executor=executor,
            max_workers=max_workers
        )
        
        # Combine beams
        self._combine_output_beams()
        
        if save_beam:
            self._save_combined_output_beam()
    
    def _combine_input_beams(self) -> None:
        """Combine input beams from both foils with particle type marker."""
        # Add particle type column: 1 = proton (CH2), 2 = deuteron (CD2)
        ch2_beam = np.hstack([
            self.spec_ch2.input_beam,
            np.ones((len(self.spec_ch2.input_beam), 1))
        ])
        
        cd2_beam = np.hstack([
            self.spec_cd2.input_beam,
            2 * np.ones((len(self.spec_cd2.input_beam), 1))
        ])
        
        self.combined_input_beam = np.vstack([ch2_beam, cd2_beam])
        print(f'\nCombined input beam: {len(ch2_beam)} protons + {len(cd2_beam)} deuterons = {len(self.combined_input_beam)} total')
    
    def _combine_output_beams(self) -> None:
        """Combine output beams from both foils with particle type marker."""
        # Add particle type column: 1 = proton (CH2), 2 = deuteron (CD2)
        ch2_beam = np.hstack([
            self.spec_ch2.output_beam,
            np.ones((len(self.spec_ch2.output_beam), 1))
        ])
        
        cd2_beam = np.hstack([
            self.spec_cd2.output_beam,
            2 * np.ones((len(self.spec_cd2.output_beam), 1))
        ])
        
        self.combined_output_beam = np.vstack([ch2_beam, cd2_beam])
        print(f'\nCombined output beam: {len(ch2_beam)} protons + {len(cd2_beam)} deuterons = {len(self.combined_output_beam)} total')
        
        
    def calculate_physical_separation(self) -> dict:
        """
        Calculate the physical separation statistics for the dual-foil system.
        
        Analyzes how many recoil particles from each foil half end up crossing the y=0 line
        at the detector plane.
        
        Returns:
            Dictionary containing separation statistics
        """
        if len(self.combined_output_beam) == 0:
            raise ValueError("No output beam data available. Run apply_transfer_map() first.")
        
        # Extract y-positions at detector
        y_proton = self.spec_ch2.output_beam[:, 2]  # meters
        y_deuteron = self.spec_cd2.output_beam[:, 2]  # meters
        
        # Count crossovers
        protons_total = len(y_proton)
        deuterons_total = len(y_deuteron)
        
        # Protons that crossed to positive y (should be negative)
        protons_crossed = np.sum(y_proton > 0)
        protons_stayed = np.sum(y_proton <= 0)
        
        # Deuterons that crossed to negative y (should be positive)
        deuterons_crossed = np.sum(y_deuteron < 0)
        deuterons_stayed = np.sum(y_deuteron >= 0)
        
        # Calculate percentages
        proton_separation_pct = (protons_stayed / protons_total * 100) if protons_total > 0 else 0
        deuteron_separation_pct = (deuterons_stayed / deuterons_total * 100) if deuterons_total > 0 else 0
        overall_separation_pct = ((protons_stayed + deuterons_stayed) / 
                                 (protons_total + deuterons_total) * 100) if (protons_total + deuterons_total) > 0 else 0
        
        results = {
            'protons_total': protons_total,
            'protons_stayed_positive': protons_stayed,
            'protons_crossed_to_negative': protons_crossed,
            'proton_separation_percentage': proton_separation_pct,
            
            'deuterons_total': deuterons_total,
            'deuterons_stayed_negative': deuterons_stayed,
            'deuterons_crossed_to_positive': deuterons_crossed,
            'deuteron_separation_percentage': deuteron_separation_pct,
            
            'total_recoils': protons_total + deuterons_total,
            'total_stayed_separated': protons_stayed + deuterons_stayed,
            'total_crossed': protons_crossed + deuterons_crossed,
            'overall_separation_percentage': overall_separation_pct
        }
        
        return results
    
    def _save_combined_input_beam(self, filepath: Optional[str] = None) -> None:
        """Save combined input beam to CSV."""
        if filepath is None:
            filepath = f'{self.data_directory}/combined_input_beam.csv'
        
        df = pd.DataFrame({
            'x0': self.combined_input_beam[:, 0],
            'p_x_relative': self.combined_input_beam[:, 1],
            'y0': self.combined_input_beam[:, 2],
            'p_y_relative': self.combined_input_beam[:, 3],
            'foil_time': self.combined_input_beam[:, 4],
            'energy_relative': self.combined_input_beam[:, 5],
            'incident_energy': self.combined_input_beam[:, 6],
            'importance_weight': self.combined_input_beam[:, 7],
            'particle_type': self.combined_input_beam[:, 8].astype(int)  # 1=proton, 2=deuteron
        })
        df.to_csv(filepath, index=False)
        print(f'Combined input beam saved to {filepath}')
    
    def _save_combined_output_beam(self, filepath: Optional[str] = None) -> None:
        """Save combined output beam to CSV."""
        if filepath is None:
            filepath = f'{self.data_directory}/combined_output_beam.csv'
        
        df = pd.DataFrame({
            'x0': self.combined_output_beam[:, 0],
            'p_x_relative': self.combined_output_beam[:, 1],
            'y0': self.combined_output_beam[:, 2],
            'p_y_relative': self.combined_output_beam[:, 3],
            'detector_time': self.combined_output_beam[:, 4],
            'energy_relative': self.combined_output_beam[:, 5],
            'importance_weight': self.combined_output_beam[:, 6],
            'particle_type': self.combined_output_beam[:, 7].astype(int)  # 1=proton, 2=deuteron
        })
        df.to_csv(filepath, index=False)
        print(f'Combined output beam saved to {filepath}')
    
    def read_beams(
        self,
        combined_input_path: Optional[str] = None,
        combined_output_path: Optional[str] = None
    ) -> None:
        """
        Read combined beams from file and split into individual spectrometers.
        
        Args:
            combined_input_path: Path to combined input beam CSV
            combined_output_path: Path to combined output beam CSV
        """
        # Read combined beams
        if combined_input_path is None:
            combined_input_path = f'{self.data_directory}/combined_input_beam.csv'
        if combined_output_path is None:
            combined_output_path = f'{self.data_directory}/combined_output_beam.csv'
        
        input_df = pd.read_csv(combined_input_path)
        output_df = pd.read_csv(combined_output_path)
        
        self.combined_input_beam = input_df.to_numpy()
        self.combined_output_beam = output_df.to_numpy()
        
        # Split by particle type: protons = 1, deuterons = 2
        proton_mask_in = self.combined_input_beam[:, 8] == 1
        deuteron_mask_in = self.combined_input_beam[:, 8] == 2

        self.spec_ch2.input_beam = self.combined_input_beam[proton_mask_in, :8]
        self.spec_cd2.input_beam = self.combined_input_beam[deuteron_mask_in, :8]
        
        # Split by particle type
        proton_mask_out = self.combined_output_beam[:, 7] == 1
        deuteron_mask_out = self.combined_output_beam[:, 7] == 2

        self.spec_ch2.output_beam = self.combined_output_beam[proton_mask_out, :7]
        self.spec_cd2.output_beam = self.combined_output_beam[deuteron_mask_out, :7]
        
        print(f'Read {len(self.spec_ch2.input_beam)} protons and {len(self.spec_cd2.input_beam)} deuterons from combined beams')

    def bin_hodoscope_response(
        self,
        particle_yield: float = 1.0,
        time_gate_percentiles: Tuple[float, float] = (0, 100)
    ) -> dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """Bin the output beam into hodoscope channels.  This does not include background.
        
        Parameters:
            particle_yield: number of incident particles (any units)
            time_gate_percentiles: breakpoints, expressed as percentiles of the actual recoil particles
        Returns (signal, unclipped_signal, channel_time_windows) per channel
        signal: weighted by detector_sensitivity.
                Units: MeV deposited (detector_used=True) or counts (detector_used=False).
        signal_std: Units: MeV deposited (detector_used=True) or counts (detector_used=False).
        unclipped_signal:  signal summed over all x-accepted particles (denominator for coverage).
        channel_time_windows: shape (n_bins, 2) arrival-time percentile bounds [s]; NaN when use_time_gating is False.
        """
        responses = {}
        for spec in [self.spec_ch2, self.spec_cd2]:
            responses[spec.conversion_foil.foil_material] = spec.bin_hodoscope_response(
                particle_yield=particle_yield,
                time_gate_percentiles=time_gate_percentiles)
        return responses
