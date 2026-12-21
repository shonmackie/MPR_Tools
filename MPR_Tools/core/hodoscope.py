"""Hodoscope detector array implementation."""

from pathlib import Path
from typing import Optional, Tuple, Union, Literal
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

class Hodoscope:
    """
    Detector array at the focal plane.
    
    Detectors are assumed to be centered on the final position of the reference ray.
    """
    
    def __init__(
        self,
        channels: Optional[Union[str, np.ndarray]] = None,
        channels_left: Optional[int] = None,
        channels_right: Optional[int] = None,
        detector_width: Optional[float] = None,
        detector_height: Optional[float] = None,
        detector_material: Optional[str] = None,
        detector_thickness: Optional[float] = None,
        use_time_gating: bool = False,
        channel_y_centers: Union[float, np.ndarray] = 0.0,
        tilt_angle=0.0,
        arc_radius=np.inf,
        neutron_background_file: Optional[str] = None,
        photon_background_file: Optional[str] = None,
    ):
        """
        Initialize a linear or arc-shaped array of recoil particle detectors in one of three ways:
            as an array of identical detectors on either side of x=0 (the final position of the reference ray),
            from an array specifying detector positions and dimensions, or
            from a file containing such an array.

        If the first method is used, the arguments `channels_left`, `channels_right`, `detector_width`, and
        `detector_height` are used to generate the array of edge positions and channel heights.

        If one of the other two methods is used, the array or filename is passed to `channels`.
        The array or the contents of the file should have two columns representing
        the left edge and height of each channel (in cm); and a number of rows equal to one plus the number of channels.
        The right edge of each channel is assumed to be the left edge of the next one,
        and the right edge of the last channel is stored in the last row (the last element of the last row is ignored).

        Args:
            channels: Either an (n+1)×2 array containing information about the detector array,
                      or a filename pointing to a CSV file containing such an array. If `channels` is passed, then none
                      of `channels_left`, `channels_right`, `detector_width`, or `detector_height` should be passed.
            channels_left: Number of channels to the left of the central channel (low energy).
                           If this is passed, then `channels` should not be passed.
            channels_right: Number of channels to the right of the central channel (high energy).
                            If this is passed, then `channels` should not be passed.
            detector_width: Total detector width in cm.
                            If this is passed, then `channels` should not be passed.
            detector_height: Total detector height in cm.
                             If this is passed, then `channels` should not be passed.
            detector_material: The material of the detector. Only used for detector sensitivity calculation.
            use_time_gating: When True, background CSV files are expected to contain a 'time' column,
                             and load_background() will get the energy deposited as a function of time.
                             When False (default), all background calculations integrate over the full time axis.
            channel_y_centers: Vertical y-center of all channels in cm (default 0), or a per-channel array.
                              The y-acceptance of channel i is [channel_y_centers[i] - height/2, channel_y_centers[i] + height/2].
            tilt_angle: Incidence angle of the central ray on the detector, in degrees.  Positive angles mean the
                        high-energy side is angled away from the magnets.
            arc_radius: Radius of the arc formed by the detectors in cm, or inf if the hodoscope is flat.
            neutron_background_file: Path to neutron background CSV (energy/time-resolved). Used by
                                     compute_background() and plot_position_histogram() without
                                     needing to pass the path at each call site.
            photon_background_file: Same format as neutron_background_file, for photon backgrounds.
        """
        # Calculate detector centers
        if channels is not None:
            if channels_left or channels_right or detector_width or detector_height:
                raise ValueError('If channels is an array or filename, no other channel dimension arguments should be passed.')
            if type(channels) is str:
                channels = np.loadtxt(channels, delimiter=',', encoding='utf-8')
            self._calculate_channel_edges_from_array(channels)
        elif channels_left and channels_right and detector_width and detector_height:
            self._calculate_channel_edges_from_parameters(channels_left, channels_right, detector_width, detector_height)
        else:
            raise ValueError("There isn't enough information to constrain the channel dimensions.  Please pass either `channels` or all four of the channel dimension parameters.")

        if detector_material and detector_thickness:
            self.detector_material = detector_material
            self.detector_thickness = detector_thickness
            self._build_detector_sensitivity()
            self.detector_used = True
        else:
            self.detector_used = False
            
        # Save detector shape parameters
        self.tilt_angle = tilt_angle
        self.arc_radius = arc_radius

        # Whether to use time-resolved background data for per-channel time gating.
        self.use_time_gating = use_time_gating

        # Convert cm to m
        if np.isscalar(channel_y_centers):
            self.channel_y_centers = np.full(self.total_channels, float(channel_y_centers) * 1e-2)
        elif isinstance(channel_y_centers, np.ndarray):
            if len(channel_y_centers) != self.total_channels:
                raise ValueError(
                    f'channel_y_centers has {len(channel_y_centers)} elements but hodoscope has '
                    f'{self.total_channels} channels.'
                )
            self.channel_y_centers = channel_y_centers * 1e-2

        self.neutron_background_file = neutron_background_file
        self.photon_background_file = photon_background_file

    def _calculate_channel_edges_from_array(self, data: np.ndarray) -> None:
        """Calculate the dimensions and center positions of all channels"""
        # Extract channel x-coordinates from the left column
        self.channel_edges = data[:, 0] * 1e-2  # cm to m
        self.channel_centers = (self.channel_edges[:-1] + self.channel_edges[1:]) / 2
        self.channel_widths = np.diff(self.channel_edges)
        self.detector_width = self.channel_edges[-1] - self.channel_edges[0]

        # Create array of channel heights from the right column (ignoring the last row)
        self.channel_heights = data[:-1, 1] * 1e-2

        self.total_channels = data.shape[0] - 1

    def _calculate_channel_edges_from_parameters(
            self,
            channels_left: int,
            channels_right: int,
            detector_width: float,
            detector_height: float
    ) -> None:
        """Calculate the center positions of all channels."""
        self.detector_width = detector_width * 1e-2  # cm to m
        detector_height = detector_height * 1e-2  # cm to m

        self.total_channels = channels_left + channels_right + 1  # +1 for central channel

        # Calculate individual channel width
        channel_width = self.detector_width / self.total_channels
        
        # The central channel (index = channels_left) should be centered at x=0
        # So its left edge is at -channel_width/2 and right edge is at +channel_width/2
        central_left_edge = -channel_width / 2
        
        # Calculate all channel edges starting from the leftmost
        leftmost_edge = central_left_edge - channels_left * channel_width
        
        # Create array of all channel edges (N+1 edges for N channels)
        self.channel_edges = np.linspace(leftmost_edge, leftmost_edge + self.detector_width, self.total_channels + 1)
        
        # Calculate channel centers and widths for convenience
        self.channel_centers = (self.channel_edges[:-1] + self.channel_edges[1:]) / 2
        self.channel_widths = np.diff(self.channel_edges)
        
        self.channel_heights = np.full(self.total_channels, detector_height)

    @property
    def detector_width_cm(self) -> float:
        """Get detector length in cm."""
        return self.detector_width * 1e2

    def get_channel_for_position(self, x_position: float) -> Optional[int]:
        """
        Get the detector channel number for a given x position.
        
        Args:
            x_position: X position in meters
            
        Returns:
            Channel number (0-indexed) or None if outside detector array
        """
        # Check if position is within hodoscope bounds
        if x_position < self.channel_edges[0] or x_position >= self.channel_edges[-1]:
            return None
        
        # Find which channel the position falls into
        channel = np.searchsorted(self.channel_edges[1:], x_position)
        return int(channel)
    
    def _build_detector_sensitivity(self) -> None:
        """
        Build detector sensitivity from a CSV in data/detector_sensitivity/.
        The sensitivity matrices are pre-generated in a Geant4 simulation.
        The file is named '{detector_material}_sensitivity.csv' and must have columns:
        particle, energy_MeV, detector_material, detector_thickness_mm, mean_eDep_MeV.
        Sensitivity is defined as mean_eDep_MeV / energy_MeV (fraction of incident energy deposited).
        Each particle is stored as a scipy interp1d object over energy, with thickness interpolated
        from the available values in the CSV.
        """
        data_dir = Path(__file__).parent.parent / "data"
        csv_path = data_dir / "detector_sensitivity" / f"{self.detector_material}_sensitivity.csv"
        df = pd.read_csv(csv_path)
        df['sensitivity'] = df['mean_eDep_MeV'] / df['energy_MeV']

        self.sensitivity = {}
        for particle, particle_df in df.groupby('particle'):
            energies = np.sort(particle_df['energy_MeV'].unique())
            sensitivities = np.empty(len(energies))
            for i, energy in enumerate(energies):
                energy_df = particle_df[particle_df['energy_MeV'] == energy].sort_values('detector_thickness_mm')
                thicknesses = energy_df['detector_thickness_mm'].values
                sens_values = energy_df['sensitivity'].values
                if self.detector_thickness is None or len(thicknesses) == 1:
                    sensitivities[i] = sens_values[0]
                else:
                    sensitivities[i] = np.interp(self.detector_thickness, thicknesses, sens_values)
            self.sensitivity[particle] = interp1d(energies, sensitivities, bounds_error=False, fill_value=(sensitivities[0], sensitivities[-1]))
              
    def get_detector_response(
        self,
        energies: np.ndarray,
        particle: Literal['proton', 'deuteron', 'neutron', 'gamma']
    ) -> np.ndarray:
        """
        Get the detector response for each particle.

        Args:
            energies: Absolute kinetic energies in MeV.
            particle: Particle type.

        Returns:
            When detector_used is True: mean energy deposited per particle [MeV].
            When detector_used is False: ones (particle count weight).
        """
        if self.detector_used:
            return self.sensitivity[particle](energies) * energies  # mean_eDep [MeV]
        else:
            return np.ones(len(energies))
    
    def bin_to_channels(
        self,
        output_beam: np.ndarray,
        reference_energy: float,
        particle: Literal['proton', 'deuteron', 'neutron', 'gamma'],
        recoil_particle_yield: float,
        add_noise: bool,
        rng: Optional[np.random.Generator] = None,
        time_gate_percentiles: Tuple[float, float] = (0, 100),
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Bin the output beam into hodoscope channels.  This does not include background.
        
        Parameters:
            output_beam: an nx7 array with columns for
                         - x-position relative to the central ray in meters
                         - x-momentum as a fraction of the central ray momentum
                         - y-position relative to the central ray in meters
                         - y-momentum as a fraction of the central ray momentum
                         - arrival time at the detector in seconds (apply_transfer_map converts COSY's l to this)
                         - energy difference from the central ray as a fraction of the central ray energy
                         - particle weight in any units
            reference_energy: the energy of the central ray in MeV (needed for interpreting output_beam)
            particle: the name of the type of recoil particle
            recoil_particle_yield: the actual number of recoil particles represented by output_beam (any units)
            add_noise: whether to add Poisson noise (in which case recoil_particle_yield will be interpreted
                       as an absolute time-integrated number of particles)
            rng: a random number generator to use for noise
            time_gate_percentiles: breakpoints, expressed as percentiles of the actual recoil particles
        Returns (signal, unclipped_signal, channel_time_windows) per channel
        signal: weighted by detector_sensitivity.
                Units: MeV deposited (detector_used=True) or counts (detector_used=False).
        unclipped_signal: signal summed over all x-accepted particles (denominator for coverage).
        channel_time_windows: shape (n_bins, 2) arrival-time percentile bounds [s]; NaN when use_time_gating is False.
        """
        x_positions = output_beam[:, 0] * 100  # m → cm
        y_positions = output_beam[:, 2] * 100  # m → cm
        output_energies_MeV = reference_energy * (1 + output_beam[:, 5])
        
        sensitivities = self.get_detector_response(
            energies=output_energies_MeV,
            particle=particle,
        )
        particle_weights = output_beam[:, 6] * recoil_particle_yield / np.sum(output_beam[:, 6])  # in units of particle
        signal_weights = particle_weights * sensitivities
        
        bin_edges_cm = self.channel_edges * 100
        bin_heights_cm = self.channel_heights * 100
        channel_y_centers_cm = self.channel_y_centers * 100
        n_bins = len(bin_edges_cm) - 1
        bin_indices = np.digitize(x_positions, bin_edges_cm) - 1
        
        arrival_times = output_beam[:, 4]  # detector arrival time [s], set by MPRSpectrometer.apply_transfer_map
        signal_per_bin = np.zeros(n_bins)
        count_per_bin = np.zeros(n_bins)
        unclipped_signal_per_bin = np.zeros(n_bins)
        channel_time_windows = np.full((n_bins, 2), np.nan)
        for b in range(n_bins):
            in_bin = bin_indices == b
            accepted = in_bin & (
                np.abs(y_positions - channel_y_centers_cm[b]) <= bin_heights_cm[b] / 2
            )
            unclipped_signal_per_bin[b] = np.sum(signal_weights[in_bin])
            signal_per_bin[b] = np.sum(signal_weights[accepted])
            count_per_bin[b] = np.sum(particle_weights[accepted])
            if self.use_time_gating:
                times_in_channel = arrival_times[accepted]
                if len(times_in_channel) > 0:
                    channel_time_windows[b, 0] = np.percentile(times_in_channel, time_gate_percentiles[0])
                    channel_time_windows[b, 1] = np.percentile(times_in_channel, time_gate_percentiles[1])
        
        if add_noise:
            if rng is None:
                raise ValueError("you need to pass a random number generator if you want noise.")
            if self.detector_used:
                signal_std = signal_per_bin / np.where(signal_per_bin > 0, np.sqrt(count_per_bin), 1)
                signal_per_bin = rng.normal(signal_per_bin, signal_std)
            else:
                signal_per_bin = rng.poisson(signal_per_bin)
        
        return signal_per_bin, unclipped_signal_per_bin, channel_time_windows
        
        
    def compute_density_map(
        self,
        output_beam: np.ndarray,
        reference_energy: float,
        particle: Literal['proton', 'deuteron', 'neutron', 'gamma'],
        dx: float = 0.5,
        dy: float = 0.5,
        recoil_particle_yield: float = 1.0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute the 2-D focal-plane density map.

        Parameters:
            output_beam: the nx7 output beam (same columns as bin_to_channels; weight in column 6)
            reference_energy: the energy of the central ray in MeV
            particle: the name of the type of recoil particle
            dx, dy: cell size in cm
            recoil_particle_yield: the actual number of recoil particles represented by output_beam,
                                   normalized the same way as in bin_to_channels.  Pass
                                   particle_yield * spectrometer.beam_efficiency to get the fluence
                                   for a given incident particle yield.

        Returns (density_map, response_map_2d, density_x, density_y) — all shape (ny, nx).
        density_map is in particles/cm^2; response_map_2d is weighted by detector_sensitivity
        (zero when detector_used is False).  Summing density_map * dx * dy over the map gives
        recoil_particle_yield.
        """
        x_positions = output_beam[:, 0] * 100  # m → cm
        y_positions = output_beam[:, 2] * 100  # m → cm
        output_energies_MeV = reference_energy * (1 + output_beam[:, 5])

        sensitivities = self.get_detector_response(
            energies=output_energies_MeV,
            particle=particle,
        )
        particle_weights = output_beam[:, 6] * recoil_particle_yield / np.sum(output_beam[:, 6])  # in units of particle

        x_min, x_max = float(np.min(x_positions)), float(np.max(x_positions))
        y_min, y_max = float(np.min(y_positions)), float(np.max(y_positions))
        x_coords = np.linspace(x_min, x_max, int((x_max - x_min) / dx) + 1)
        y_coords = np.linspace(y_min, y_max, int((y_max - y_min) / dy) + 1)
        X_mesh, Y_mesh = np.meshgrid(x_coords, y_coords)
        density_map = np.zeros_like(X_mesh)
        response_map_2d = np.zeros_like(X_mesh)
        cell_area_cm2 = dx * dy

        xi = np.clip(((x_positions - x_min) / dx).astype(int), 0, density_map.shape[1] - 1)
        yi = np.clip(((y_positions - y_min) / dy).astype(int), 0, density_map.shape[0] - 1)
        np.add.at(density_map, (yi, xi), particle_weights)
        if self.detector_used:
            np.add.at(response_map_2d, (yi, xi), sensitivities * particle_weights)

        density_map /= cell_area_cm2
        response_map_2d /= cell_area_cm2

        return density_map, response_map_2d, X_mesh, Y_mesh

    def signal_relative_variance(
        self,
        output_beam: np.ndarray,
        reference_energy: float,
        particle: Literal['proton', 'deuteron', 'neutron', 'gamma'],
    ) -> np.ndarray:
        """Monte Carlo relative variance of the per-channel signal from bin_to_channels.

        For channel b, var(S_b)/S_b^2 = sum_i (w_i s_i)^2 / (sum_i w_i s_i)^2 over the rays
        accepted in b, where w_i is the ray weight and s_i the detector sensitivity.  This does not
        depend on the yield normalization, so it is valid whether the signal is in counts, MeV,
        or per source particle.  NaN where the channel has no signal.
        """
        x_positions = output_beam[:, 0] * 100  # m → cm
        y_positions = output_beam[:, 2] * 100  # m → cm
        output_energies_MeV = reference_energy * (1 + output_beam[:, 5])
        sensitivities = self.get_detector_response(
            energies=output_energies_MeV,
            particle=particle,
        )
        signal_weights = output_beam[:, 6] * sensitivities

        bin_edges_cm = self.channel_edges * 100
        bin_heights_cm = self.channel_heights * 100
        channel_y_centers_cm = self.channel_y_centers * 100
        n_bins = len(bin_edges_cm) - 1
        bin_indices = np.digitize(x_positions, bin_edges_cm) - 1

        relative_variance = np.full(n_bins, np.nan)
        for b in range(n_bins):
            accepted = (bin_indices == b) & (
                np.abs(y_positions - channel_y_centers_cm[b]) <= bin_heights_cm[b] / 2
            )
            total = np.sum(signal_weights[accepted])
            if total > 0:
                relative_variance[b] = np.sum(signal_weights[accepted] ** 2) / total ** 2
        return relative_variance
    
    def compute_background(
        self,
        particle_yield: float,
        add_noise: bool,
        rng: Optional[np.random.Generator] = None,
        channel_time_windows: Optional[np.ndarray] = None,
        return_std: bool = False,
    ) -> Tuple[np.ndarray, ...]:
        """Integrate time-resolved background into per-channel counts.

        Reads background time series from hodoscope.load_background() and
        integrates over each channel's time window (or the full window when
        time-gating is disabled).  Uses fractional bin overlap so windows
        narrower than a time bin are handled correctly at the edges.
        
        Parameters
            particle_yield: a multiplier on the loaded background levels
            add_noise: whether to add Poisson noise (in which case recoil_particle_yield will be interpreted
                       as an absolute time-integrated number of particles)
            rng: a random number generator to use for noise
            channel_time_windows: an nx2 array containing the bounds of the time window in each channel.
                                  A channel whose window is NaN integrates over the full time axis.
            return_std: if True, also return the Monte Carlo standard deviations of the background

        Returns n_bg, ph_bg — each shape (n_channels,).
        If return_std is True, returns n_bg, ph_bg, n_bg_std, ph_bg_std.
        """
        if self.use_time_gating and channel_time_windows is None:
            raise ValueError("you must specify the time windows for this shot if you want to compute time-resolved background")
        
        time_bins, n_bg_ts, n_bg_std_ts, ph_bg_ts, ph_bg_std_ts = self.load_background()
        channel_widths_cm = self.channel_widths * 100
        channel_heights_cm = self.channel_heights * 100
        n_ch = len(channel_widths_cm)
        dt = float(np.median(np.diff(time_bins))) if len(time_bins) > 1 else 1.0
        n_bg = np.zeros(n_ch)
        ph_bg = np.zeros(n_ch)
        n_bg_std = np.zeros(n_ch)
        ph_bg_std = np.zeros(n_ch)
        for k in range(n_ch):
            area = channel_widths_cm[k] * channel_heights_cm[k]
            if self.use_time_gating and not np.isnan(channel_time_windows[k, 0]):
                t_lo, t_hi = channel_time_windows[k]
                bin_left = time_bins - dt / 2
                bin_right = time_bins + dt / 2
                overlap = (
                    np.maximum(0.0, np.minimum(bin_right, t_hi) - np.maximum(bin_left, t_lo)) / dt
                )
            else:
                overlap = np.ones(len(time_bins))
            n_bg[k] = np.dot(n_bg_ts, overlap) * particle_yield * area
            ph_bg[k] = np.dot(ph_bg_ts, overlap) * particle_yield * area
            n_bg_std[k] = np.sqrt(np.dot(overlap ** 2, n_bg_std_ts ** 2)) * particle_yield * area
            ph_bg_std[k] = np.sqrt(np.dot(overlap ** 2, ph_bg_std_ts ** 2)) * particle_yield * area
        
        if add_noise:
            if rng is None:
                raise ValueError("you need to pass a random number generator if you want noise.")
            n_bg = rng.normal(n_bg, n_bg_std)
            ph_bg = rng.normal(ph_bg, ph_bg_std)

        if return_std:
            return n_bg, ph_bg, n_bg_std, ph_bg_std
        return n_bg, ph_bg
    
    def _load_background_2d(
        self,
        filepath: str
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Load a time- and energy-resolved background spectrum from a CSV.

        The CSV must have an 'energy' and 'mean' column, and optionally 'time' and 'std' columns:
            time: time bin centre [s]  (optional)
            energy: energy bin centre [MeV]
            mean: background fluence [particles / cm^2 / source particle] for that (time, energy) bin
            std: 1-sigma MC uncertainty on mean (optional; zeros assumed if absent)

        The data are pivoted into 2-D arrays so that downstream code can index them as
        bg_mean_2d[time_index, energy_index].

        Args:
            filepath: Path to the background CSV file.

        Returns:
            time_bins: 1-D array of unique sorted time values [s]
            energy_bins: 1-D array of unique sorted energy values [MeV]
            bg_mean_2d: 2-D array of shape (n_time_bins, n_energy_bins) [particles / cm^2 / source]
            bg_std_2d: 2-D array same shape as bg_mean_2d; zeros if 'std' column absent
        """
        df = pd.read_csv(filepath)
        energy_bins = np.sort(df['energy'].unique())
        has_std = 'std' in df.columns

        if 'time' in df.columns:
            time_bins = np.sort(df['time'].unique())
            bg_mean_2d = np.zeros((len(time_bins), len(energy_bins)))
            bg_std_2d = np.zeros((len(time_bins), len(energy_bins)))
            time_index = {t: i for i, t in enumerate(time_bins)}
            energy_index = {e: i for i, e in enumerate(energy_bins)}
            for _, row in df.iterrows():
                time_i = time_index[row['time']]
                energy_i = energy_index[row['energy']]
                bg_mean_2d[time_i, energy_i] = row['mean']
                if has_std:
                    bg_std_2d[time_i, energy_i] = row['std']
        else:
            time_bins = np.array([0.0])
            bg_mean_2d = np.zeros((1, len(energy_bins)))
            bg_std_2d = np.zeros((1, len(energy_bins)))
            energy_index = {e: i for i, e in enumerate(energy_bins)}
            for _, row in df.iterrows():
                energy_i = energy_index[row['energy']]
                bg_mean_2d[0, energy_i] += row['mean']
                if has_std:
                    bg_std_2d[0, energy_i] += row['std']

        return time_bins, energy_bins, bg_mean_2d, bg_std_2d

    def load_background(
        self,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute the background energy deposited in the detector from CSV files.

        Background spectra are loaded from self.neutron_background_file and
        self.photon_background_file. They can be time-resolved if use_time_gating is True.
        For each time bin the energy axis is contracted against the
        detector sensitivity:
            deposited(t) = sum_E  bg(t, E) * sensitivity(E) * E   [MeV / cm^2 / source]

        If the CSV files contain a 'std' column, the uncertainty is propagated in the same manner.

        Always returns a 5-tuple of arrays so callers are uniform regardless of use_time_gating.

        Returns:
            time_bins: 1-D array; length 1 (value 0.0) when use_time_gating=False
            neutron_background: 1-D array same length as time_bins [MeV / cm^2 / source]
            neutron_background_std: 1-D array, 1-sigma uncertainty on neutron_background
            photon_background: 1-D array same length as time_bins [MeV / cm^2 / source]
            photon_background_std: 1-D array, 1-sigma uncertainty on photon_background

        Raises:
            ValueError: If the detector has not been configured, if use_time_gating=True but a
                        background file lacks a 'time' column, or if the two files have different
                        time axes.
        """
        if not self.detector_used:
            raise ValueError("Detector not used; cannot calculate background.")
        if not self.neutron_background_file or not self.photon_background_file:
            raise ValueError("Background files not set; provide neutron_background_file and photon_background_file at construction.")

        if self.use_time_gating:
            for filepath in (self.neutron_background_file, self.photon_background_file):
                header = pd.read_csv(filepath, nrows=0)
                if 'time' not in header.columns:
                    raise ValueError(
                        f"use_time_gating=True but background file has no 'time' column: {filepath}"
                    )

        neutron_time_bins, neutron_energy_bins, neutron_bg_mean_2d, neutron_bg_std_2d = self._load_background_2d(self.neutron_background_file)
        photon_time_bins, photon_energy_bins, photon_bg_mean_2d, photon_bg_std_2d = self._load_background_2d(self.photon_background_file)

        if not np.array_equal(neutron_time_bins, photon_time_bins):
            raise ValueError(
                "Neutron and photon background files must share the same time axis. "
                f"Got neutron: {len(neutron_time_bins)} bins, photon: {len(photon_time_bins)} bins."
            )

        # Contract the energy axis against the detector sensitivity to get energy deposited per
        # unit area per source particle as a function of time [MeV / cm^2 / source].
        neutron_sensitivity = self.sensitivity['neutron'](neutron_energy_bins) * neutron_energy_bins
        neutron_background = neutron_bg_mean_2d @ neutron_sensitivity
        neutron_background_std = np.sqrt((neutron_bg_std_2d ** 2) @ (neutron_sensitivity ** 2))

        photon_sensitivity = self.sensitivity['gamma'](photon_energy_bins) * photon_energy_bins
        photon_background = photon_bg_mean_2d @ photon_sensitivity
        photon_background_std = np.sqrt((photon_bg_std_2d ** 2) @ (photon_sensitivity ** 2))

        if self.use_time_gating:
            # Return full time-resolved arrays so the caller can apply per-channel time windows.
            return neutron_time_bins, neutron_background, neutron_background_std, photon_background, photon_background_std
        else:
            # Collapse to a single time bin at t=0 so the return type is always a 5-tuple of
            # arrays.  The caller can treat both cases uniformly: time_bins has length 1 and
            # each background array contains the total energy deposited over all time.
            n_bg_total = float(np.sum(neutron_background))
            n_bg_std_total = float(np.sqrt(np.sum(neutron_background_std ** 2)))
            ph_bg_total = float(np.sum(photon_background))
            ph_bg_std_total = float(np.sqrt(np.sum(photon_background_std ** 2)))
            return (
                np.array([0.0]),
                np.array([n_bg_total]),
                np.array([n_bg_std_total]),
                np.array([ph_bg_total]),
                np.array([ph_bg_std_total]),
            )
