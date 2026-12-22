"""Main MPR spectrometer system implementation."""

import os
from typing import Tuple, Optional, Literal
import numpy as np
import pandas as pd
from tqdm import tqdm
from concurrent.futures import Executor
import multiprocessing as mp

from ..config.constants import LIGHT_SPEED, MASS_TO_MEV
from .conversion_foil import ConversionFoil
from .hodoscope import Hodoscope
from .parallelization import run_concurrently


class MPRSpectrometer:
    """
    Complete Magnetic Proton Recoil (MPR) spectrometer system.
    
    Combines conversion foil, ion optics transfer map, and hodoscope detector
    for neutral particle spectroscopy via charged particle recoil.
    """
    
    def __init__(
        self,
        conversion_foil: ConversionFoil,
        transfer_map_path: str,
        reference_energy: float,
        min_energy: float,
        max_energy: float,
        hodoscope: Hodoscope,
        run_directory: str = '.',
        target_to_foil_distance: Optional[float] = None,
        burn_duration: Optional[float] = None,
        central_ray_length: Optional[float] = None,
    ):
        """
        Initialize complete MPR spectrometer system.

        Args:
            conversion_foil: ConversionFoil object
            transfer_map_path: Path to COSY transfer map file
            reference_energy: Reference energy in MeV
            min_energy: Minimum recoil particle acceptance energy in MeV
            max_energy: Maximum recoil particle acceptance energy in MeV
            hodoscope: Hodoscope detector system
            run_directory: Directory for saving run data and figures
            target_to_foil_distance: Distance from neutron source to foil in meters. When provided,
                                     the arrival time at the foil is calculated from the incident
                                     particle's energy and mass. If None, arrival time is set to 0.
            burn_duration: FWHM duration of the neutron source in seconds. When provided (along with
                           target_to_foil_distance), Gaussian timing noise is added to each particle's foil arrival time.
            central_ray_length: Path length of the reference (central) ray through the
                spectrometer in meters.
        """
        print(f'Initializing Magnetic {conversion_foil.particle.capitalize()} Recoil Spectrometer...')
        
        self.conversion_foil = conversion_foil
        self.reference_energy = reference_energy
        self.min_energy = min_energy
        self.max_energy = max_energy
        self.hodoscope = hodoscope
        self.target_to_foil_distance = target_to_foil_distance  # m
        self.burn_duration = burn_duration  # s
        self.central_ray_length = central_ray_length
        self.figure_directory = f'{run_directory}/figures'
        self.data_directory = f'{run_directory}/data'
        
        # Create directories if they don't exist
        if not os.path.exists(self.figure_directory):
            os.makedirs(self.figure_directory)
        if not os.path.exists(self.data_directory):
            os.makedirs(self.data_directory)
        
        # calculate approximate incident particle energy bounds
        self.min_incident_energy = conversion_foil.get_incident_energy(min_energy)
        self.max_incident_energy = conversion_foil.get_incident_energy(max_energy)
        
        # Load transfer map
        # TODO: add functionality to check if a calibration curve exists for this map. If not, generate one!
        self.transfer_map = np.genfromtxt(transfer_map_path, unpack=True)
        print(f'Loaded COSY transfer map from {transfer_map_path}\n')
        
        # Initialize recoil beam arrays
        self.beam_scattering_efficiency: float = np.nan
        self.beam_geometric_efficiency: float = np.nan
        self.beam_efficiency: float = np.nan
        # columns: x0, p_x_relative, y0, p_y_relative, foil_time, energy_relative, incident_energy, weight
        self.input_beam: np.ndarray = np.zeros((0, 8))
        # columns: x0, p_x_relative, y0, p_y_relative, detector_time, energy_relative, weight
        self.output_beam: np.ndarray = np.zeros((0, 7))
        # Pulse-mode hodoscope response, set by compute_pulse_response
        self.pulse_response: Optional[dict] = None
        # Pulse-mode signal-to-background result, set by compute_signal_to_background
        self.signal_to_background: Optional[dict] = None

        print(f'MPR spectrometer initialization complete.\n')
    
    def generate_characteristic_rays(
        self,
        radial_points: int,
        angular_points: int, 
        aperture_radial_points: int,
        aperture_angular_points: int,
        energy_points: int,
        min_energy: float,
        max_energy: float,
    ) -> None:
        """
        Generate characteristic rays on a phase space grid.
        
        Args:
            radial_points: Number of radial points in foil (0 for on-axis only)
            angular_points: Number of angular points in foil
            aperture_radial_points: Number of radial points in aperture
            aperture_angular_points: Number of angular points in aperture
            energy_points: Number of energy points (total = 2*energy_points + 1), equally spread around reference
            min_energy: Minimum energy in MeV
            max_energy: Maximum energy in MeV
        """
        if radial_points == 0:
            num_rays = 2 * energy_points + 1
        else:
            num_rays = ((2 * energy_points + 1) * (radial_points + 1) * angular_points * 
                       (aperture_radial_points + 1) * aperture_angular_points)
        
        # Find all energy values to generate rays for
        energy_values = np.append(
            np.linspace(min_energy, self.reference_energy, energy_points + 1),
            np.linspace(self.reference_energy, max_energy, energy_points + 1)[1:] # don't repeat reference energy
        )
        energy_offset_values = energy_values - self.reference_energy
        
        particle_rest_energy = self.conversion_foil.particle_mass * MASS_TO_MEV  # MeV
        reference_gamma = 1 + self.reference_energy/particle_rest_energy  # Lorentz factor of the central ray

        # 7 columns: x0, p_x_relative, y0, p_y_relative, foil_time, energy_relative, incident_energy
        # Characteristic rays carry no time information, so foil_time is set to 0.
        # incident_energy is set to 0 (no single incident energy for characteristic rays).
        self.input_beam = np.zeros((num_rays, 8))
        print(f'Characteristic ray energy range: {min_energy:.3f}-{max_energy:.3f} MeV')
        
        ray_index = 0
        duplicates = 0
        
        # Energy loop
        for energy_offset, energy in tqdm(zip(energy_offset_values, energy_values), desc=f'Generating {num_rays} characteristic rays...'):
            
            if radial_points == 0:
                # On-axis ray only; foil_time = 0 (no time info for characteristic rays)
                self.input_beam[ray_index] = [0, 0, 0, 0, 0, energy_offset, 0, 1]
                ray_index += 1
            else:
                # Full phase space grid
                for r_idx in range(radial_points + 1):
                    for ang_idx in range(angular_points):
                        theta = 2 * np.pi * ang_idx / angular_points
                        x_foil = (self.conversion_foil.foil_radius * np.cos(theta) *
                                 r_idx / radial_points)
                        y_foil = (self.conversion_foil.foil_radius * np.sin(theta) *
                                 r_idx / radial_points)

                        for ar_idx in range(aperture_radial_points + 1):
                            for aang_idx in range(aperture_angular_points):
                                if self.conversion_foil.aperture_type == 'circ':
                                    phi = 2 * np.pi * aang_idx / aperture_angular_points
                                    x_aperture = (x_foil + self.conversion_foil.aperture_radius *
                                                np.cos(phi) * ar_idx / aperture_radial_points)
                                    y_aperture = (y_foil + self.conversion_foil.aperture_radius *
                                                np.sin(phi) * ar_idx / aperture_radial_points)
                                else:
                                    x_frac = ar_idx / aperture_radial_points - 0.5
                                    y_frac = (aang_idx / (aperture_angular_points - 1) - 0.5
                                              if aperture_angular_points > 1 else 0.0)
                                    x_aperture = x_foil + self.conversion_foil.aperture_width * x_frac
                                    y_aperture = y_foil + self.conversion_foil.aperture_height * y_frac
                                
                                # Calculate angles
                                total_distance = np.sqrt(
                                    (x_aperture - x_foil)**2 + (y_aperture - y_foil)**2 +
                                    self.conversion_foil.aperture_distance**2)
                                sin_angle_x = (x_aperture - x_foil) / total_distance
                                sin_angle_y = (y_aperture - y_foil) / total_distance
                                
                                # Calculate relative transverse momenta since that's what COSY uses instead of angle fsr
                                gamma = 1 + energy/particle_rest_energy  # lorentz factor of the ray
                                p_relative = np.sqrt((gamma**2 - 1)/(reference_gamma**2 - 1))
                                p_x_relative = p_relative * sin_angle_x
                                p_y_relative = p_relative * sin_angle_y

                                # foil_time = 0 (no time info for characteristic rays); incident_energy = 0
                                ray = [x_foil, -p_x_relative, y_foil, -p_y_relative, 0, energy_offset, 0, 1]
                                is_duplicate = False
                                
                                for prev_idx in range(ray_index):
                                    if np.allclose(self.input_beam[prev_idx], ray):
                                        duplicates += 1
                                        is_duplicate = True
                                        break
                                
                                if not is_duplicate:
                                    self.input_beam[ray_index] = ray
                                    ray_index += 1
        
        print(f'Generated {ray_index} unique rays')
        print(f'Found {duplicates} duplicate rays')
    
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
        y_restriction: Optional[Literal['positive', 'negative']] = None,
        continuous_energy_sampling: bool = True,
        importance_sampling: bool = False,
    ) -> None:
        """
        Generate recoil rays from incident particle energy distribution using Monte Carlo with multiprocessing.

        Args:
            incident_energies:   Array of incident particle energies in MeV.
            probability_distribution: Relative probability for each energy bin. Normalized automatically.
            num_recoil_particles: Number of recoil particles to simulate.
            include_kinematics: Include kinematic energy transfer.
            include_stopping_power_loss: Include stopping power energy loss via SRIM.
            z_sampling: Depth sampling method ('exp' or 'uni').
            save_beam: Whether to save input beam to CSV.
            executor: Pool of workers to use (if None, a new pool is created).
            max_workers: Maximum number of worker processes (None -> CPU count).
            y_restriction: Restrict sampled foil y position to 'positive' or 'negative' half.
            continuous_energy_sampling: If True, sample energy continuously via inverse CDF. If False,
                                        sample from discrete bin centres.
            importance_sampling: If True, sample all energies with equal (uniform) probability and
                                 attach a per-particle weight w = p_weighted(E) / p_uniform(E) so
                                 that low-probability energies are sampled more uniformly while
                                 preserving the correct weighted response.
        """
        # Run the foil's generation routine
        beam, scattering_efficiency, geometric_efficiency = self.conversion_foil.generate_monte_carlo_rays(
            incident_energies, probability_distribution, num_recoil_particles,
            stop_condition='successes',
            reference_energy=self.reference_energy,
            include_kinematics=include_kinematics,
            include_stopping_power_loss=include_stopping_power_loss,
            z_sampling=z_sampling,
            target_to_foil_distance=self.target_to_foil_distance,
            burn_duration=self.burn_duration,
            min_energy=self.min_energy, max_energy=self.max_energy,
            executor=executor, max_workers=max_workers,
            y_restriction=y_restriction,
            continuous_energy_sampling=continuous_energy_sampling,
            importance_sampling=importance_sampling)
        
        # Store the generated rays along with the total particle fluence
        self.input_beam = beam
        self.beam_scattering_efficiency = scattering_efficiency
        self.beam_geometric_efficiency = geometric_efficiency
        self.beam_efficiency = scattering_efficiency * geometric_efficiency
        
        # Save input beam to file
        if save_beam:
            self.save_input_beam()


    def apply_transfer_map(
        self,
        map_order: int = 5,
        save_beam: bool = True,
        executor: Optional[Executor] = None,
        max_workers: Optional[int] = None,
    ) -> None:
        """
        Apply ion optical transfer map to transport recoil particles through spectrometer using multiprocessing.
        
        Args:
            map_order: Order of transfer map to apply (1-5 typically)
            save_beam: Whether or not to save output beam to csv
            executor: Pool of workers to use (if None, we will make our own)
            max_workers: Maximum number of worker processes (None for CPU count)
        """
        if max_workers is None:
            max_workers = mp.cpu_count()
        
        num_recoil_particles = len(self.input_beam)
        
        if num_recoil_particles == 0:
            print("Warning: No input beam data available. Generate rays first.")
            return
        
        print(f'Applying order {map_order} transfer map to {num_recoil_particles} {self.conversion_foil.particle}s using {max_workers} processes...')

        # Precompute reference-particle constants for COSY l -> transit time conversion.
        # COSY Eq. 1: l = -(t - t0) * v0 * gamma / (1 + gamma)
        particle_rest_energy = self.conversion_foil.particle_mass * MASS_TO_MEV  # MeV
        reference_gamma = 1.0 + self.reference_energy / particle_rest_energy
        reference_velocity = LIGHT_SPEED * np.sqrt(1.0 - 1.0 / reference_gamma**2)  # m/s
        reference_detector_time = (
            self.central_ray_length / reference_velocity if self.central_ray_length is not None else 0.0
        )

        # Calculate recoil particles per process
        particles_per_process = num_recoil_particles // max_workers
        remaining_particles = num_recoil_particles % max_workers

        # Execute in parallel
        worker_args = []
        start_idx = 0
        for i in range(max_workers):
            batch_size = particles_per_process + (1 if i < remaining_particles else 0)
            if batch_size > 0:  # Only submit if there's work to do
                end_idx = start_idx + batch_size

                # Package parameters for worker
                worker_args.append((
                    self.input_beam[start_idx:end_idx],
                    self.transfer_map,
                    map_order,
                ))
                
                start_idx = end_idx
        
        output_batches = run_concurrently(
            self._apply_transfer_map_worker, worker_args, executor,
            progress_counter_total=self.transfer_map.shape[1]*max_workers,
            task_title=f'Applying order {map_order} transfer map',
        )
        
        self.output_beam = np.concatenate(output_batches)
        
        # Convert COSY l coordinate to detector time
        # Eq (1), Sec 3.2.1: l = -(t - t0) * v0 * gamma / (1 + gamma)
        energy_MeV = self.reference_energy * (1 + self.output_beam[:, 5])  # Convert relative energy back to absolute energy in MeV
        gamma = 1 + energy_MeV / particle_rest_energy  # Lorentz factor of each ray based on its energy
        detector_time = -self.output_beam[:, 4] / (reference_velocity * gamma) * (1 + gamma) + reference_detector_time
        detector_time += self.input_beam[:, 4]  # Add back foil arrival time to get absolute detector time
        self.output_beam[:, 4] = detector_time # Overwrite l column with detector time
        
        print('Transfer map applied successfully!')
        
        # Save output beam to file
        if save_beam:
            self.save_output_beam()

    def _apply_transfer_map_worker(
        self,
        input_batch: np.ndarray,
        transfer_map: np.ndarray,
        map_order: int,
        progress_counter,
        progress_lock
    ) -> np.ndarray:
        """
        Worker method to apply the COSY transfer map to a batch of recoil particles.

        Args:
            input_batch: Input rays [N x 7]: x0 (m), p0_x_rel, y0 (m), p0_y_rel, ~ignored~, energy_rel, incident_energy (MeV).
            transfer_map: COSY transfer map coefficients.
            map_order: Maximum polynomial order of terms to include.
            progress_counter: Shared counter for progress tracking.
            progress_lock: Lock for thread-safe progress updates.

        Returns:
            Output rays [N x 6]: x (m), p_x_rel, y (m), p_y_rel, l (m), energy_rel.
        """
        batch_size = len(input_batch)

        # Convert the last row of the transfer map (term indices) from integers to
        # per-coordinate power arrays, e.g. 123456 to [1, 2, 3, 4, 5, 6]
        term_indices = transfer_map[-1].astype(int)

        # Find maximum number of digits
        max_digits = len(str(np.max(term_indices)))

        # Convert to zero-padded strings
        term_indices_str = np.array([str(x).zfill(max_digits) for x in term_indices])

        # Extract digits for each term
        term_powers_array = np.array([list(s) for s in term_indices_str], dtype=int)

        ### Apply transfer map to each recoil ray ###
        # Columns 0–4: COSY outputs [x, p_x, y, p_y, l] accumulated from the map.
        # Column  5  : energy_relative passed through unchanged from the input.
        # Column  6  : weight passed through unchanged from the input.
        output_batch = np.zeros((batch_size, 7))
        output_batch[:, 5] = input_batch[:, 5]
        output_batch[:, 6] = input_batch[:, 7]

        # input_batch[:, 4] is the foil arrival time in seconds
        # But for simplicity, since the COSY map uses the l coordinate, we will assume that all particles arrive at the foil at the same time (t0) so that l_i=0.
        # We will correct for the transit time to the foil later and convert l_f to a detector time.
        # Accumulate the polynomial transfer map term by term
        for j, term_powers in enumerate(term_powers_array):
            # Only include terms up to specified order
            if np.sum(term_powers) <= map_order:
                # Calculate monomial: x^p1 · a^p2 · y^p3 · b^p4 · l^p5 · deltaK^p6
                monomial = (
                    np.prod([input_batch[:, k]**term_powers[k] for k in range(4)], axis=0)
                    * 0**term_powers[4] # Assume l_i = 0 for all particles since they all arrive at the foil at the same time (t0)
                    * input_batch[:, 5]**term_powers[5]
                )

                # Add contributions to each COSY output coordinate: x, p_x, y, p_y, l
                for coord in range(5):
                    output_batch[:, coord] += transfer_map[coord, j] * monomial

            # Update progress counter thread-safely
            with progress_lock:
                progress_counter.value += 1
                
        # Apply the correction for detector tilt and curvature
        if self.hodoscope.tilt_angle != 0 or not np.isinf(self.hodoscope.arc_radius):
            angle = np.radians(self.hodoscope.tilt_angle)  # convert this to radians
            curvature = -1/(self.hodoscope.arc_radius*1e-2)  # convert this to signed inverse meters (now positive means bending away from the magnets)
            output_batch = ray_cylinder_intersection(
                output_batch, 0, angle, curvature,
                self.reference_energy, self.conversion_foil.particle_mass)
        
        return output_batch
    
    def save_input_beam(self, filepath: Optional[str] = None) -> None:
        """Save input beam to CSV file."""
        if filepath is None:
            filepath = f'{self.data_directory}/input_beam.csv'
        
        df = pd.DataFrame({
            'x0': self.input_beam[:, 0],
            'p_x_relative': self.input_beam[:, 1],
            'y0': self.input_beam[:, 2],
            'p_y_relative': self.input_beam[:, 3],
            'foil_time': self.input_beam[:, 4],
            'energy_relative': self.input_beam[:, 5],
            'incident_energy': self.input_beam[:, 6],
            'importance_weight': self.input_beam[:, 7],
        })
        df.to_csv(filepath, index=False)
        print(f'Input beam saved to {filepath}')
    
    def save_output_beam(self, filepath: Optional[str] = None) -> None:
        """Save output beam to CSV file."""
        if filepath is None:
            filepath = f'{self.data_directory}/output_beam.csv'
        
        df = pd.DataFrame({
            'x0': self.output_beam[:, 0],
            'p_x_relative': self.output_beam[:, 1],
            'y0': self.output_beam[:, 2],
            'p_y_relative': self.output_beam[:, 3],
            'detector_time': self.output_beam[:, 4],
            'energy_relative': self.output_beam[:, 5],
            'importance_weight': self.output_beam[:, 6],
        })
        df.to_csv(filepath, index=False)
        print(f'Output beam saved to {filepath}')
        
    def read_beams(
        self,
        input_beam_path: Optional[str] = None,
        output_beam_path: Optional[str] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Read input and output beams from file
        
        Args:
            input_beam_path: Input beam path location 
            output_beam_path: Output beam path location 
        """
        # Read input beam
        if input_beam_path == None:
            input_beam_path = f'{self.data_directory}/input_beam.csv'
            
        input_beam_df = pd.read_csv(input_beam_path)
        self.input_beam = input_beam_df.to_numpy()

        # Read output beam
        if output_beam_path is None:
            output_beam_path = f'{self.data_directory}/output_beam.csv'

        output_beam_df = pd.read_csv(output_beam_path)
        self.output_beam = output_beam_df.to_numpy()
        
        return self.input_beam, self.output_beam
    
    def bin_hodoscope_response(
        self,
        particle_yield: float = 1.0,
        add_noise: bool = False,
        add_background: bool = False,
        random_seed: int = 43,
        time_gate_percentiles: Tuple[float, float] = (0, 100)
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Bin the output beam into hodoscope channels.  This does not include background.
        
        Parameters:
            particle_yield: number of incident particles (any units)
            add_noise: whether to add Poisson noise (in which case recoil_particle_yield will be interpreted
                       as an absolute time-integrated number of particles)
            add_background: whether to include background
            random_seed: a random seed to use if adding noise
            time_gate_percentiles: breakpoints, expressed as percentiles of the actual recoil particles
        Returns (signal, unclipped_signal, channel_time_windows) per channel
        signal: weighted by detector_sensitivity.
                Units: MeV deposited (detector_used=True) or counts (detector_used=False).
        total:  signal summed over all x-accepted particles (denominator for coverage).
        channel_time_windows: shape (n_bins, 2) arrival-time percentile bounds [s]; NaN when use_time_gating is False.
        """
        rng = np.random.default_rng(random_seed) if add_noise else None
        
        signal, unclipped_signal, channel_time_windows = self.hodoscope.bin_to_channels(
            self.output_beam, self.reference_energy, self.conversion_foil.particle,
            recoil_particle_yield=particle_yield * self.beam_efficiency,
            add_noise=add_noise, rng=rng,
            time_gate_percentiles=time_gate_percentiles)
        
        if add_background:
            neutron_background, photon_background = self.hodoscope.compute_background(
                particle_yield, add_noise, rng, channel_time_windows=channel_time_windows)
            signal = signal + neutron_background + photon_background
        
        return signal, unclipped_signal, channel_time_windows

    def compute_pulse_response(
        self,
        particle_yield: float = 1.0,
        thresholds: Optional[np.ndarray] = None,
        bin_width: float = 0.1,
        bin_edges: Optional[np.ndarray] = None,
        max_steps: int = 60,
    ) -> dict:
        """Pulse-mode hodoscope response of the output beam: energy deposition, light output spectra,
        counts above threshold and loss fractions.

        Runs Hodoscope.compute_energy_deposition on self.output_beam (with this spectrometer's reference energy
        and recoil particle mass), then Hodoscope.light_output_spectra, counts_above_threshold (if thresholds
        are given) and compute_loss_fractions.  The yield is normalized as in bin_hodoscope_response: the
        output beam represents particle_yield * beam_efficiency recoil particles.  The result is also stored
        in self.pulse_response for the plotting functions.

        Args:
            particle_yield: number (or rate) of incident particles; spectra and counts are in the same units
                            (e.g. pass a neutron rate in n/s to get events/s).
            thresholds: light-output threshold [MeVee], one value or one per channel.  If None, no counts.
            bin_width, bin_edges: light-output binning [MeVee], see Hodoscope.light_output_spectra.
            max_steps: see Hodoscope.compute_energy_deposition.

        Returns a dict with:
            'hits', 'rays': from compute_energy_deposition;
            'recoil_particle_yield': particle_yield * beam_efficiency;
            'bin_edges', 'spectra', 'spectra_err', 'spectra_secondary': light-output spectra (all hits, and the
                                                                       cross-talk part);
            'thresholds', 'counts', 'counts_err': events at or above threshold per channel (None if no thresholds);
            'fractions': from compute_loss_fractions (f_VL, f_CT, f_Al, ...).
        """
        if self.hodoscope.detector_mode != 'pulse':
            raise ValueError("compute_pulse_response needs a pulse-mode hodoscope (detector_mode='pulse').")
        if len(self.output_beam) == 0:
            raise ValueError('No output beam data available. Run apply_transfer_map() first.')
        hod = self.hodoscope
        hits, rays = hod.compute_energy_deposition(
            self.output_beam, self.reference_energy, self.conversion_foil.particle_mass, max_steps=max_steps)
        recoil_particle_yield = particle_yield * self.beam_efficiency
        bin_edges, spectra, spectra_err = hod.light_output_spectra(
            hits, rays, recoil_particle_yield, bin_width=bin_width, bin_edges=bin_edges)
        _, spectra_secondary, _ = hod.light_output_spectra(
            hits, rays, recoil_particle_yield, bin_edges=bin_edges, hit_type='secondary')
        counts = counts_err = None
        if thresholds is not None:
            thresholds = np.broadcast_to(np.asarray(thresholds, dtype=float), (hod.total_channels,)).copy()
            counts, counts_err = hod.counts_above_threshold(hits, rays, thresholds, recoil_particle_yield)
        self.pulse_response = {
            'hits': hits, 'rays': rays, 'recoil_particle_yield': recoil_particle_yield,
            'bin_edges': bin_edges, 'spectra': spectra, 'spectra_err': spectra_err,
            'spectra_secondary': spectra_secondary,
            'thresholds': thresholds, 'counts': counts, 'counts_err': counts_err,
            'fractions': hod.compute_loss_fractions(hits, rays),
        }
        return self.pulse_response

    def compute_signal_to_background(
        self,
        background,
        particle_yield: Optional[float] = None,
        n_events: int = 1_000_000,
        seed: Optional[int] = None,
        objective: Literal['significance', 'purity'] = 'significance',
        min_peak_fraction: float = 0.95,
        tail_as_background: bool = True,
        T_step: float = 0.02,
        apply_resolution: bool = False,
        reference_threshold: Optional[float] = None,
    ) -> dict:
        """Pulse-mode signal-to-background with optimized per-channel thresholds.

        Simulates the background (if needed) and runs Hodoscope.optimize_thresholds on the signal from
        compute_pulse_response.  The signal is the full-energy-deposition peak; see optimize_thresholds for the
        objective and the threshold rules.  The result is also stored in self.signal_to_background for
        plot_pulse_height_spectra and plot_threshold_optimization.

        Args:
            background: a PulseBackground (its simulate(n_events, seed) is run), or background hits
                        {species: hits} from an earlier PulseBackground.simulate.  Its hodoscope must be this
                        spectrometer's hodoscope.
            particle_yield: incident particle rate [/s] (or number).  If given, compute_pulse_response(particle_yield)
                            is run first; if None, the stored pulse_response is used.  The background is a rate
                            [/s], so pass a rate here to compare like with like.
            n_events, seed: background events to simulate, and the random seed of the simulation and of the
                            resolution smearing.
            objective, min_peak_fraction, tail_as_background, T_step, apply_resolution: see
                            Hodoscope.optimize_thresholds.
            reference_threshold: an optional fixed threshold [MeVee] to compare with (e.g. 4.7).

        Returns the dict of Hodoscope.optimize_thresholds, plus:
            'background_hits': {species: hits};
            'signal_hits', 'signal_rays', 'signal_yield', 'apply_resolution': the inputs used;
            'at_reference': Hodoscope.evaluate_thresholds at reference_threshold (None if not given);
            'signal_channels': channels with full-deposition peak events;
            'total': {'S', 'B', 'SB'} summed over signal_channels at the optimum thresholds
                     (and 'S_reference', 'B_reference', 'SB_reference' with a reference_threshold).
        """
        hod = self.hodoscope
        if hod.detector_mode != 'pulse':
            raise ValueError("compute_signal_to_background needs a pulse-mode hodoscope (detector_mode='pulse').")
        if particle_yield is not None:
            self.compute_pulse_response(particle_yield)
        elif self.pulse_response is None:
            raise ValueError('No pulse-mode response available. Pass particle_yield or run '
                             'compute_pulse_response() first.')
        if hasattr(background, 'simulate'):
            if background.hodoscope is not hod:
                raise ValueError("The PulseBackground must be built on this spectrometer's hodoscope.")
            background_hits, _ = background.simulate(n_events=n_events, seed=seed)
        else:
            background_hits = background
        response = self.pulse_response
        result = hod.optimize_thresholds(
            response['hits'], response['rays'], response['recoil_particle_yield'], background_hits,
            objective=objective, min_peak_fraction=min_peak_fraction, tail_as_background=tail_as_background,
            T_step=T_step, apply_resolution=apply_resolution, seed=seed)
        result['background_hits'] = background_hits
        result.update(signal_hits=response['hits'], signal_rays=response['rays'],
                      signal_yield=response['recoil_particle_yield'], apply_resolution=apply_resolution)
        result['at_reference'] = (None if reference_threshold is None
                                  else hod.evaluate_thresholds(result, reference_threshold))
        result['reference_threshold'] = reference_threshold
        signal_channels = np.nonzero(result['S_peak'][:, 0] > 0)[0]
        result['signal_channels'] = signal_channels
        total = {}
        for suffix, values in (('', result['at_optimum']), ('_reference', result['at_reference'])):
            if values is None:
                continue
            S, B = values['S'][signal_channels].sum(), values['B'][signal_channels].sum()
            total.update({f'S{suffix}': S, f'B{suffix}': B, f'SB{suffix}': S / B if B > 0 else np.inf})
        result['total'] = total
        self.signal_to_background = result
        return result

    def get_system_summary(self) -> dict:
        """
        Get summary of spectrometer system parameters.
        
        Returns:
            Dictionary containing system parameters
        """
        summary = {
            'foil_radius_cm': self.conversion_foil.foil_radius_cm,
            'foil_thickness_um': self.conversion_foil.thickness_um,
            'aperture_distance_cm': self.conversion_foil.aperture_distance_cm,
            'aperture_type': self.conversion_foil.aperture_type,
            'particle': self.conversion_foil.particle,
            'reference_energy_MeV': self.reference_energy,
            'min_energy': self.min_energy,
            'max_energy': self.max_energy,
            'hodoscope_channels': self.hodoscope.total_channels,
            'detector_width_cm': self.hodoscope.detector_width_cm,
            'num_input_recoil_particles': len(self.input_beam),
            'num_output_recoil_particles': len(self.output_beam)  # NOTE: these should always be the same
        }
        if self.conversion_foil.aperture_type == 'circ':
            summary['aperture_radius_cm'] = self.conversion_foil.aperture_radius_cm
        else:
            summary['aperture_width_cm'] = self.conversion_foil.aperture_width_cm
            summary['aperture_height_cm'] = self.conversion_foil.aperture_height_cm
        return summary


def ray_cylinder_intersection(input_rays: np.ndarray, shift: float, tilt: float, bend: float, reference_energy: float, particle_mass: float) -> np.ndarray:
    """
    take some rays at a normal plane and propagate them straight forward or backward to where they intersect with a
    detector that is shifted along the central ray, rotated about the y-axis, and/or bent about the y-axis into an arc.
    Args:
        input_rays: the rays in regular COSY coordinates.  it should have seven columns which are, in order,
                    - x-position relative to the central ray in meters
                    - x-momentum as a fraction of the central ray momentum
                    - y-position relative to the central ray in meters
                    - y-momentum as a fraction of the central ray momentum
                    - some deranged negative time-of-flight metric in meters
                    - energy difference from the central ray as a fraction of the central ray energy
                    - particle weight in any units
        shift: distance along the central ray from the input plane to the detector, in meters.
               positive shift means the rays have to keep going forward to hit the detector;
               negative shift means the rays have to backtrack to get back to the detector.
        tilt: angle between the detector's normal vector and the central ray, in radians.
              positive tilt means the rays with positive x-values have to travel farther than those with negative x-values;
              negative tilt means the opposite.
        bend: curvature of the detector surface in inverse meters.
              positive bend means rays with extreme x-values have to travel farther than the central ray does;
              negative bend means the opposite.
        reference_energy: the kinetic energy of the central ray in MeV
        particle_mass: the mass of the ray particle in unified atomic mass units
    Returns:
        the rays in COSY coordinates relative to the detector:
        - the signed arc-length along the detector in meters
        - momentum that is transverse to both the detector and the y-axis, in the same units as before
        - y-position in meters
        - y-momentum in the same units as before
        - some deranged negative time-of-flight metric, updated to account for any additional or removed time-of-flight
        - the same as before (propagation to a new detector location doesn't change the energy)
        - the same as before (propagation to a new detector location doesn't change the weights)
    """
    # Unpack the input coordinates
    x_0, px_relative, y_0, py_relative, tau_0, energy_relative, weight = np.transpose(input_rays)
    z_0 = -shift
    
    # Convert to more useful coordinates
    energy = reference_energy*(1 + energy_relative)
    particle_rest_energy = particle_mass*931.494  # MeV
    gamma = 1 + energy/particle_rest_energy  # lorentz factor of the ray
    reference_gamma = 1 + reference_energy/particle_rest_energy
    p_relative = np.sqrt((gamma**2 - 1)/(reference_gamma**2 - 1))
    a = px_relative / p_relative  # this is like COSY's a but sensically defined
    b = py_relative / p_relative
    v_relative = np.sqrt((gamma**-2 - 1)/(reference_gamma**-2 - 1))
    l_0 = -tau_0 * v_relative / (gamma/(1 + gamma))  # this is like COSY's l but without the garbage nonsense factors
    
    # Pre-calculate some angles and ratios
    extraneous_angle = np.maximum(np.hypot(a, b)/0.999, 1)  # fix COSY's mistake if it gives you nonphysical angles
    a /= extraneous_angle
    b /= extraneous_angle
    sin_yaw = a/np.sqrt(1 - b**2)  # yaw is the angle of the ray that you see when looking along the y-axis
    cos_yaw = np.sqrt(1 - sin_yaw**2)
    yaw = np.arcsin(sin_yaw)
    sin_pitch = b  # pitch is the angle between the ray and the xz-plane
    cos_pitch = np.sqrt(1 - sin_pitch**2)
    tan_pitch = sin_pitch/cos_pitch
    sin_tilt = np.sin(tilt)
    cos_tilt = np.cos(tilt)
    
    # Solve the equation
    A = bend
    B = cos_yaw*cos_tilt - sin_yaw*sin_tilt - bend*(z_0*cos_yaw + x_0*sin_yaw)
    C = 2*(x_0*sin_tilt - z_0*cos_tilt) + bend*(x_0**2 + z_0**2)
    if np.any(A*C > B**2):
        raise ValueError("Some of these rays don't hit the curved detector.")
    distance = np.where(  # this is the signed distance between the two surfaces along the ray projected to the xz-plane
        abs(A*C) > 1e-12*B**2,
        (B - np.sqrt(B**2 - A*C))/A,
        C/(2*B),
    )
    assert not np.any(np.isnan(distance))
    x = x_0 + distance*sin_yaw
    y = y_0 + distance*tan_pitch
    z = z_0 + distance*cos_yaw
    l = l_0 + distance/cos_pitch
    
    # Calculate the new distances and angles for the new position
    q = x*cos_tilt + z*sin_tilt  # q is the signed distance in the direction orthogonal to the y-axis and tangent to the detector at the central ray
    yaw_D = yaw + tilt + np.arcsin(q*bend)
    
    # Convert to fancy new detector coordinates
    if bend != 0:
        x_D = np.arcsin(q*bend)/bend
    else:
        x_D = q
    px_D_relative = np.sqrt(1 - b**2) * np.sin(yaw_D) * p_relative
    tau = -l / v_relative * gamma/(1 + gamma)
    
    # pack it up and return
    return np.stack([x_D, px_D_relative, y, py_relative, tau, energy_relative, weight], axis=1)
