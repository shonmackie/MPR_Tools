"""Hodoscope detector array implementation."""

from pathlib import Path
from typing import Optional, Tuple, Union, Literal
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

from .conversion_foil import ConversionFoil
from .light_output import segment_light_output
from ..config.constants import SCINTILLATOR_MATERIALS, WRAP_MATERIALS, MASS_TO_MEV

# Fate codes returned by Hodoscope.compute_energy_deposition (rays['fate'])
EDEP_FATES = {
    0: 'stopped in scintillator',
    1: 'punch-through (back face)',
    2: 'escaped top/bottom (y)',
    3: 'escaped end of array (x)',
    4: 'missed hodoscope',
    5: 'unresolved',
    6: 'stopped in wrap',
}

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
        detector_mode: Literal['pulse', 'current'] = 'pulse',
        reference_channel: Optional[int] = None,
        scintillator_material: str = 'EJ276D',
        wrap_material: str = 'Al',
        wrap_thickness: float = 0.0,
    ):
        """
        Pulse mode (detector_mode='pulse', the default):
            The hodoscope is an array of scintillator bars, each read out as individual pulses.
            `channels` must be a filename or array in the per-bar format: one row per bar, with three columns
            giving the bar width (x), height (y), and thickness (z, along the beam) in cm.  These are the exact
            scintillator dimensions.  Each bar is wrapped on all faces with `wrap_thickness` µm of
            `wrap_material`, so neighbouring bars are separated by twice the wrap thickness.  The bars are placed
            side by side in x, with the centre of bar `reference_channel` at x=0 (the final position of the
            reference ray).  channel_edges are then the outer faces of the wrap (they tile x without gaps), and
            the scintillator faces are in bar_lo and bar_hi.
            The channels_left / channels_right / detector_width / detector_height arguments are not
            supported in pulse mode.

        Current mode (detector_mode='current'):
            The original behaviour, described below.  The pulse-mode arguments are ignored.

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
            detector_mode: 'pulse' (default) or 'current'.  See above.
            reference_channel: Pulse mode only (required): index (0-based) of the bar whose centre is placed at x=0.
            scintillator_material: Pulse mode only: scintillator material, a key of SCINTILLATOR_MATERIALS.
            wrap_material: Pulse mode only: wrap material, a key of WRAP_MATERIALS.
            wrap_thickness: Pulse mode only: wrap thickness on each face of each bar, in µm (0 = no wrap).
        """
        if detector_mode not in ('pulse', 'current'):
            raise ValueError(f"detector_mode must be 'pulse' or 'current', not {detector_mode!r}.")
        self.detector_mode = detector_mode

        if detector_mode == 'pulse':
            if channels is None or channels_left or channels_right or detector_width or detector_height:
                raise ValueError(
                    "In pulse mode, pass `channels` as a per-bar file or array (width, height, thickness in cm) "
                    "and no other channel dimension arguments.  Use detector_mode='current' for the original "
                    "channel definitions.")
            if reference_channel is None:
                raise ValueError("In pulse mode, `reference_channel` (the bar centred at x=0) is required.")
            if type(channels) is str:
                channels = np.loadtxt(channels, delimiter=',', comments='#', ndmin=2, encoding='utf-8')
            self._calculate_channel_edges_from_bars(channels, reference_channel, wrap_thickness * 1e-6)
            self._load_pulse_mode_materials(scintillator_material, wrap_material)
        # Calculate detector centers
        elif channels is not None:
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

    def _calculate_channel_edges_from_bars(
            self,
            data: np.ndarray,
            reference_channel: int,
            wrap_thickness: float,
    ) -> None:
        """Lay out wrapped scintillator bars from their exact sizes (pulse mode).

        Args:
            data: (n, 3) array of bar width, height, thickness in cm (one row per bar).
            reference_channel: index of the bar whose centre is placed at x=0.
            wrap_thickness: wrap thickness on each face, in m.
        """
        data = np.asarray(data, dtype=float)
        if data.ndim != 2 or data.shape[1] != 3:
            raise ValueError(
                f'The per-bar channel array must have 3 columns (width, height, thickness in cm), '
                f'but it has shape {data.shape}.')
        if np.any(data <= 0):
            raise ValueError('Bar widths, heights, and thicknesses must all be positive.')
        if wrap_thickness < 0:
            raise ValueError('wrap_thickness must not be negative.')
        n_bars = data.shape[0]
        if not 0 <= reference_channel < n_bars:
            raise ValueError(f'reference_channel must be between 0 and {n_bars - 1}, not {reference_channel}.')

        self.wrap_thickness = wrap_thickness                  # m, on each face
        self.bar_widths = data[:, 0] * 1e-2                   # cm to m, exact scintillator sizes
        self.bar_heights = data[:, 1] * 1e-2
        self.bar_thicknesses = data[:, 2] * 1e-2

        # Each channel is a bar plus its wrap; channels touch, so the outer wrap faces tile x.
        envelope_widths = self.bar_widths + 2 * wrap_thickness
        envelope_edges = np.concatenate([[0.0], np.cumsum(envelope_widths)])
        # Put the centre of the reference bar (= centre of its envelope) at x=0.
        envelope_edges -= (envelope_edges[reference_channel] + envelope_edges[reference_channel + 1]) / 2
        self.reference_channel = reference_channel

        self.channel_edges = envelope_edges
        self.channel_centers = (self.channel_edges[:-1] + self.channel_edges[1:]) / 2
        self.channel_widths = envelope_widths
        self.channel_heights = self.bar_heights + 2 * wrap_thickness
        self.detector_width = self.channel_edges[-1] - self.channel_edges[0]
        self.total_channels = n_bars

        # Scintillator faces in x (bar_hi - bar_lo == bar_widths exactly)
        self.bar_lo = self.channel_edges[:-1] + wrap_thickness
        self.bar_hi = self.channel_edges[1:] - wrap_thickness

    def _load_pulse_mode_materials(self, scintillator_material: str, wrap_material: str) -> None:
        """Load the scintillator and wrap SRIM tables as range tables (pulse mode).

        Sets scintillator_range and wrap_range: (energy [MeV], CSDA range [m]) arrays, the same form as
        ConversionFoil.integrated_stopping_data.
        """
        if scintillator_material not in SCINTILLATOR_MATERIALS:
            raise ValueError(f'Unknown scintillator_material {scintillator_material!r}; '
                             f'choose from {list(SCINTILLATOR_MATERIALS)}.')
        if wrap_material not in WRAP_MATERIALS:
            raise ValueError(f'Unknown wrap_material {wrap_material!r}; choose from {list(WRAP_MATERIALS)}.')
        self.scintillator_material = scintillator_material
        self.wrap_material = wrap_material
        self.scintillator_range = self._load_range_table(SCINTILLATOR_MATERIALS[scintillator_material]['ion_stopping_power'])
        self.wrap_range = self._load_range_table(WRAP_MATERIALS[wrap_material]['ion_stopping_power'])

    @staticmethod
    def _load_range_table(filename: str) -> Tuple[np.ndarray, np.ndarray]:
        """Read a SRIM proton stopping table from data/ and integrate it into (energy [MeV], range [m])."""
        data_dir = Path(__file__).parent.parent / "data"
        energy, electronic, nuclear = np.genfromtxt(data_dir / filename, skip_header=2, unpack=True)
        stopping_power = (electronic + nuclear) / 1e-3  # MeV/mm to MeV/m
        return ConversionFoil._preintegrate_stopping_data(energy, stopping_power)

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
        
        
    def compute_energy_deposition(
        self,
        output_beam: np.ndarray,
        reference_energy: float,
        particle_mass: float,
        max_steps: int = 60,
    ) -> Tuple[dict, dict]:
        """Energy deposited by each ray in the wrapped scintillator bars (pulse mode only).

        Each ray is followed in a straight line from its focal-plane position and direction, and slowed
        down with the continuous-slowing-down range table of the material it is in:
            E_after(E, s) = E_of_R(R(E) - s),   E_dep = E - E_after
        There is no straggling or multiple scattering.

        Geometry: all bars share the front plane z=0 (the focal plane, where output_beam is given); bar k
        occupies x in [bar_lo[k], bar_hi[k]], y in channel_y_centers[k] +/- bar_heights[k]/2, z in
        [0, bar_thicknesses[k]], and is wrapped with wrap_thickness on all six faces.  Wrapped bars touch.
        Rays are first traced back from z=0 to the front of the wrap at z=-wrap_thickness.  Each wrapped
        bar is split into 3x3x3 cuboid cells (wrap | scintillator | wrap along each axis) and each ray is
        walked from cell to cell.  A ray can stop in a scintillator, stop in the wrap, leave through the
        back (punch-through), leave through the top or bottom, leave through the end of the array, or
        cross into a neighbouring bar (crosstalk: one particle gives hits in two channels).  Energy
        deposited in the wrap is not seen; only scintillator deposits become hits.

        Args:
            output_beam: (n, 7) output beam in detector coordinates
                         [x (m), px/p0, y (m), py/p0, time (s), dE/E0, weight].
            reference_energy: kinetic energy of the central ray [MeV].
            particle_mass: mass of the recoil particle [amu] (ConversionFoil.particle_mass).
            max_steps: maximum number of cells one ray may cross; rays still moving are 'unresolved'.

        Returns (hits, rays):
            hits: dict of arrays, one entry per (ray, channel) pair with energy deposited in that channel's
                  scintillator:
                    'ray' (index into output_beam), 'channel',
                    'E_dep' [MeV],
                    'E_enter' [MeV] (energy on entering that scintillator; the light of a partial deposit
                              depends on it),
                    'primary' (True in the channel whose wrapped envelope the ray entered).
                  A straight ray crosses each scintillator at most once, so (ray, channel) pairs are unique.
            rays: dict of per-ray arrays:
                    'E_in' [MeV], 'entry_channel' (-1 if the ray missed), 'cos_theta' (to the detector normal),
                    'E_dep_total' (in scintillator) [MeV], 'E_dep_wrap' (in wrap, not seen) [MeV],
                    'E_exit' [MeV] (energy when leaving the hodoscope; 0 if stopped),
                    'fate' (see EDEP_FATES),
                    'x_entry', 'y_entry' [m] (position on the front face of the wrap, z = -wrap_thickness),
                    'weight' (ray weight, output_beam[:, 6]).
        """
        if self.detector_mode != 'pulse':
            raise ValueError("compute_energy_deposition is only available in pulse mode (detector_mode='pulse').")
        E_s, R_s = (np.asarray(a) for a in self.scintillator_range)
        E_w, R_w = (np.asarray(a) for a in self.wrap_range)

        n = len(output_beam)
        x = output_beam[:, 0].copy()
        y = output_beam[:, 2].copy()
        z = np.zeros(n)
        E_in = reference_energy * (1 + output_beam[:, 5])

        # Direction cosines: COSY momenta are relative to the reference momentum p0
        m = particle_mass * MASS_TO_MEV
        gamma, gamma0 = 1 + E_in / m, 1 + reference_energy / m
        p_rel = np.sqrt((gamma**2 - 1) / (gamma0**2 - 1))
        ux, uy = output_beam[:, 1] / p_rel, output_beam[:, 3] / p_rel
        norm = np.maximum(np.hypot(ux, uy) / 0.999, 1.0)  # guard against |u| >= 1
        ux, uy = ux / norm, uy / norm
        uz = np.sqrt(1 - ux**2 - uy**2)

        # Cell planes. x: global, 3 cells per channel (wrap | bar | wrap); y and z: per channel.
        n_ch = self.total_channels
        t = self.wrap_thickness
        X = np.empty(3 * n_ch + 1)
        X[0::3], X[1::3], X[2::3] = self.channel_edges, self.bar_lo, self.bar_hi
        y_lo = self.channel_y_centers - self.bar_heights / 2
        y_hi = self.channel_y_centers + self.bar_heights / 2
        Yp = np.stack([y_lo - t, y_lo, y_hi, y_hi + t], axis=1)  # (n_ch, 4)
        D = self.bar_thicknesses
        Zp = np.stack([np.full(n_ch, -t), np.zeros(n_ch), D, D + t], axis=1)

        # Start at the front of the wrap: trace back from the focal plane (z=0) to z=-t
        x -= ux / uz * t
        y -= uy / uz * t
        z[:] = -t
        x_entry, y_entry = x.copy(), y.copy()

        # Entry: the wrapped envelope the ray hits
        ix = np.searchsorted(X, x, side='right') - 1
        ch0 = np.clip(ix // 3, 0, n_ch - 1)
        active = (x >= X[0]) & (x < X[-1]) & (y >= Yp[ch0, 0]) & (y <= Yp[ch0, 3])
        entry_channel = np.where(active, ch0, -1)
        iy = (y >= Yp[ch0, 1]).astype(int) + (y >= Yp[ch0, 2])
        iz = np.zeros(n, int)
        fate = np.where(active, 5, 4)
        E_cur = E_in.copy()
        E_exit = np.zeros(n)
        E_wrap = np.zeros(n)
        hit_ray, hit_ch, hit_E, hit_E0 = [], [], [], []

        for _ in range(max_steps):
            idx = np.nonzero(active)[0]
            if idx.size == 0:
                break
            jx, jy, jz = ix[idx], iy[idx], iz[idx]
            c = jx // 3
            ax_, ay_, az_ = ux[idx], uy[idx], uz[idx]
            with np.errstate(divide='ignore', invalid='ignore'):
                s_x = np.where(ax_ > 0, (X[jx + 1] - x[idx]) / ax_,
                               np.where(ax_ < 0, (X[jx] - x[idx]) / ax_, np.inf))
                s_y = np.where(ay_ > 0, (Yp[c, jy + 1] - y[idx]) / ay_,
                               np.where(ay_ < 0, (Yp[c, jy] - y[idx]) / ay_, np.inf))
            s_z = (Zp[c, jz + 1] - z[idx]) / az_
            s_x, s_y, s_z = np.maximum(s_x, 0), np.maximum(s_y, 0), np.maximum(s_z, 0)
            s_exit = np.minimum(np.minimum(s_x, s_y), s_z)  # path length to leave this cell

            core = (jx % 3 == 1) & (jy == 1) & (jz == 1)
            R0 = np.where(core, np.interp(E_cur[idx], E_s, R_s), np.interp(E_cur[idx], E_w, R_w))
            stops = R0 <= s_exit
            R_left = np.maximum(R0 - s_exit, 0)
            E_new = np.where(stops, 0.0, np.where(core, np.interp(R_left, R_s, E_s),
                                                        np.interp(R_left, R_w, E_w)))
            dep = E_cur[idx] - E_new
            rec = core & (dep > 0)
            hit_ray.append(idx[rec]); hit_ch.append(c[rec]); hit_E.append(dep[rec])
            hit_E0.append(E_cur[idx][rec])  # energy entering this bar
            E_wrap[idx[~core]] += dep[~core]

            s = np.where(stops, R0, s_exit)
            x[idx] += ax_ * s; y[idx] += ay_ * s; z[idx] += az_ * s
            E_cur[idx] = E_new
            fate[idx[stops & core]] = 0
            fate[idx[stops & ~core]] = 6
            alive = ~stops

            # Leave the cell through the face that is reached first
            via_z = alive & (s_z <= np.minimum(s_x, s_y))
            via_y = alive & ~via_z & (s_y <= s_x)
            via_x = alive & ~via_z & ~via_y

            jz = jz + via_z
            back = via_z & (jz > 2)
            jy = jy + np.where(via_y, np.sign(ay_), 0).astype(int)
            y_out = via_y & ((jy < 0) | (jy > 2))
            jx = jx + np.where(via_x, np.sign(ax_), 0).astype(int)
            off_end = via_x & ((jx < 0) | (jx >= 3 * n_ch))

            # Crossing into a neighbouring bar: re-index y and z in that bar's planes
            new_rod = via_x & ~off_end & (jx // 3 != c)
            nc = np.clip(jx // 3, 0, n_ch - 1)
            y_miss = new_rod & ((y[idx] < Yp[nc, 0]) | (y[idx] > Yp[nc, 3]))
            z_miss = new_rod & ~y_miss & (z[idx] >= Zp[nc, 3])
            jy = np.where(new_rod, (y[idx] >= Yp[nc, 1]).astype(int) + (y[idx] >= Yp[nc, 2]), jy)
            jz = np.where(new_rod, (z[idx] >= Zp[nc, 1]).astype(int) + (z[idx] >= Zp[nc, 2]), jz)

            for mask, f in ((back, 1), (y_out | y_miss, 2), (off_end, 3), (z_miss, 1)):
                fate[idx[mask]] = f
                E_exit[idx[mask]] = E_new[mask]
            alive &= ~(back | y_out | y_miss | off_end | z_miss)
            ix[idx], iy[idx], iz[idx] = jx, jy, jz
            active[idx] = alive

        if active.any():
            print(f'compute_energy_deposition: warning: {active.sum()} rays still moving after '
                  f'{max_steps} cells (fate = unresolved).')

        hit_ray = np.concatenate(hit_ray).astype(int)
        hit_ch = np.concatenate(hit_ch).astype(int)
        hit_E = np.concatenate(hit_E)
        hit_E0 = np.concatenate(hit_E0)
        hits = {'ray': hit_ray, 'channel': hit_ch, 'E_dep': hit_E, 'E_enter': hit_E0,
                'primary': hit_ch == entry_channel[hit_ray]}
        rays = {'E_in': E_in, 'entry_channel': entry_channel, 'cos_theta': uz,
                'E_dep_total': np.bincount(hit_ray, weights=hit_E, minlength=n), 'E_dep_wrap': E_wrap,
                'E_exit': E_exit, 'fate': fate,
                'x_entry': x_entry, 'y_entry': y_entry, 'weight': output_beam[:, 6].copy()}
        return hits, rays

    def compute_loss_fractions(self, hits: dict, rays: dict) -> dict:
        """Per-channel fractions of signal protons that are likely to be lost below the counting threshold.

        Call this with the (hits, rays) returned by compute_energy_deposition for the same hodoscope.
        Definitions follow M. Dalla Rosa et al., "Impact of instrumental effects and target thickness on the
        SPARC magnetic proton recoil spectrometer response function", Rev. Sci. Instrum. 97, 113511 (2026),
        https://doi.org/10.1063/5.0350623, Sec. III C-D:

          f_VL(i) = N_i,out / N_i         (vertical loss, Eq. 1)
              N_i:     protons whose position on the front of the hodoscope is within channel i's horizontal
                       bounds (channel_edges);
              N_i,out: those that are outside the channel's length (y), so they miss the hodoscope.
          f_CT(i) = N_i->j!=i / N_i       (cross-talk, Eq. 2)
              N_i:          protons that enter channel i (rays['entry_channel'] == i);
              N_i->j!=i:    those that deposit part of their energy in a neighbouring channel's scintillator.
          f_Al(i) = N_i,Al / N_i          (wrap loss; not in the paper, defined in the same way)
              N_i:     protons that enter channel i;
              N_i,Al:  those that stop in the wrap (fate 'stopped in wrap'), so their remaining energy is not
                       seen.  This includes protons that deposit part of their energy in a scintillator first.

        The paper combines the factors as S_corr = (S_raw - background) / ((1 - f_VL)(1 - f_CT)) (Eq. 3).
        All counts are weighted by the ray weights.  Fractions are returned as fractions (not %), with 1-sigma
        binomial uncertainties sqrt(sum w^2 (k - f)^2) / sum w, where k is 1 for counted protons and 0 otherwise
        (this is sqrt(f (1 - f) / N) for equal weights).  NaN where a channel has no protons.

        Returns a dict of per-channel arrays:
            'f_VL', 'f_VL_err', 'N_VL'  (N_VL: weighted N_i of Eq. 1),
            'f_CT', 'f_CT_err', 'f_Al', 'f_Al_err', 'N_in'  (N_in: weighted N_i of Eq. 2 and of f_Al),
            'f_CT_and_Al' (fraction counted in both f_CT and f_Al),
            'f_end' (fraction that leave through the outer end of the array; would be cross-talk if
                     there were a neighbouring channel there).
        """
        if self.detector_mode != 'pulse':
            raise ValueError("compute_loss_fractions is only available in pulse mode (detector_mode='pulse').")
        n_rays = len(rays['fate'])
        if 'weight' not in rays or len(hits['ray']) and hits['ray'].max() >= n_rays:
            raise ValueError('hits and rays must both come from one call of compute_energy_deposition.')
        n_ch = self.total_channels
        w = rays['weight']
        entry = rays['entry_channel']
        fate = rays['fate']

        def fraction(selected, population, channel):
            """Weighted fraction of `population` that is `selected`, per channel, and its uncertainty."""
            N = np.bincount(channel[population], weights=w[population], minlength=n_ch)
            K = np.bincount(channel[population & selected], weights=w[population & selected], minlength=n_ch)
            with np.errstate(invalid='ignore', divide='ignore'):
                f = K / N
                k = selected.astype(float)
                f_ray = f[np.clip(channel, 0, n_ch - 1)]
                var = np.bincount(channel[population], weights=(w * (k - f_ray))[population] ** 2, minlength=n_ch)
                return f, np.sqrt(var) / N, N

        # f_VL: horizontal position within channel i's bounds, but outside its length
        x_channel = np.digitize(rays['x_entry'], self.channel_edges) - 1
        in_x = (x_channel >= 0) & (x_channel < n_ch)
        f_VL, f_VL_err, N_VL = fraction(entry < 0, in_x, x_channel)

        # f_CT and f_Al: protons that entered channel i
        entered = entry >= 0
        crossed = np.zeros(n_rays, bool)
        crossed[hits['ray'][~hits['primary']]] = True
        in_wrap = fate == 6
        f_CT, f_CT_err, N_in = fraction(crossed, entered, entry)
        f_Al, f_Al_err, _ = fraction(in_wrap, entered, entry)
        f_both, _, _ = fraction(crossed & in_wrap, entered, entry)
        f_end, _, _ = fraction(fate == 3, entered, entry)

        return {'f_VL': f_VL, 'f_VL_err': f_VL_err, 'N_VL': N_VL,
                'f_CT': f_CT, 'f_CT_err': f_CT_err, 'f_Al': f_Al, 'f_Al_err': f_Al_err, 'N_in': N_in,
                'f_CT_and_Al': f_both, 'f_end': f_end}

    def _hit_light_and_weights(
        self,
        hits: dict,
        rays: dict,
        recoil_particle_yield: float,
        hit_type: Literal['all', 'primary', 'secondary'],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Light [MeVee], channel and particle weight of each selected hit (pulse mode)."""
        if self.detector_mode != 'pulse':
            raise ValueError("Pulse-height spectra are only available in pulse mode (detector_mode='pulse').")
        if 'weight' not in rays or (len(hits['ray']) and hits['ray'].max() >= len(rays['weight'])):
            raise ValueError('hits and rays must both come from one call of compute_energy_deposition.')
        if hit_type == 'all':
            keep = np.ones(len(hits['ray']), bool)
        elif hit_type == 'primary':
            keep = hits['primary']
        elif hit_type == 'secondary':
            keep = ~hits['primary']
        else:
            raise ValueError(f"hit_type must be 'all', 'primary' or 'secondary', not {hit_type!r}.")
        L = self.light_output(hits['E_enter'][keep], hits['E_dep'][keep])
        # Same normalization as bin_to_channels: every ray in the beam carries weight / sum(weight) of the yield
        w = rays['weight'][hits['ray'][keep]] * recoil_particle_yield / np.sum(rays['weight'])
        return L, hits['channel'][keep], w

    def light_output_spectra(
        self,
        hits: dict,
        rays: dict,
        recoil_particle_yield: float = 1.0,
        bin_width: float = 0.1,
        bin_edges: Optional[np.ndarray] = None,
        hit_type: Literal['all', 'primary', 'secondary'] = 'all',
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Pulse-height (light output) spectrum of the signal in each channel (pulse mode only).

        Call this with the (hits, rays) returned by compute_energy_deposition.  Each hit is one event in its
        channel, with light L = light_output(E_enter, E_dep) [MeVee]; a proton that deposits energy in two
        channels (cross-talk) gives an event in each.

        Args:
            hits, rays: from compute_energy_deposition.
            recoil_particle_yield: the number of recoil particles represented by the whole output beam, as in
                                   bin_to_channels; pass particle_yield * spectrometer.beam_efficiency.
                                   With a rate [particles/s] the spectra are in events/s per bin.
            bin_width: light-output bin width [MeVee], used when bin_edges is not given.  The bins then run
                       from 0 to just above the largest light output.
            bin_edges: light-output bin edges [MeVee]; overrides bin_width.  Events outside are not counted.
            hit_type: 'all' (default), 'primary' (hits in the channel the proton entered), or 'secondary'
                      (cross-talk hits in a neighbouring channel).

        Returns (bin_edges, spectra, spectra_err):
            bin_edges: shape (n_bins + 1,) [MeVee].
            spectra: shape (n_channels, n_bins), events per bin (in the units of recoil_particle_yield).
            spectra_err: same shape, Monte Carlo 1-sigma uncertainty sqrt(sum of squared event weights).
        """
        L, channel, w = self._hit_light_and_weights(hits, rays, recoil_particle_yield, hit_type)
        if bin_edges is None:
            L_top = L.max() if L.size else bin_width
            bin_edges = np.arange(0.0, L_top + bin_width, bin_width)
            if bin_edges[-1] <= L_top:
                bin_edges = np.append(bin_edges, bin_edges[-1] + bin_width)
        bin_edges = np.asarray(bin_edges, dtype=float)
        n_bins, n_ch = len(bin_edges) - 1, self.total_channels

        b = np.searchsorted(bin_edges, L, side='right') - 1
        b[L == bin_edges[-1]] = n_bins - 1  # include the right edge of the last bin, like np.histogram
        inside = (b >= 0) & (b < n_bins)
        flat = channel[inside] * n_bins + b[inside]
        spectra = np.bincount(flat, weights=w[inside], minlength=n_ch * n_bins).reshape(n_ch, n_bins)
        var = np.bincount(flat, weights=w[inside] ** 2, minlength=n_ch * n_bins).reshape(n_ch, n_bins)
        return bin_edges, spectra, np.sqrt(var)

    def counts_above_threshold(
        self,
        hits: dict,
        rays: dict,
        thresholds: Union[float, np.ndarray],
        recoil_particle_yield: float = 1.0,
        hit_type: Literal['all', 'primary', 'secondary'] = 'all',
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Signal events per channel with light output at or above a threshold (pulse mode only).

        Counts are computed from the individual hits, so they do not depend on any histogram binning.

        Args:
            hits, rays: from compute_energy_deposition.
            thresholds: light-output threshold [MeVee], one value for all channels or one per channel.
            recoil_particle_yield: as in light_output_spectra (particle_yield * spectrometer.beam_efficiency).
            hit_type: 'all' (default), 'primary', or 'secondary' (see light_output_spectra).

        Returns (counts, counts_err): shape (n_channels,), events with L >= threshold of their channel, and the
        Monte Carlo 1-sigma uncertainty sqrt(sum of squared event weights).
        """
        n_ch = self.total_channels
        thresholds = np.asarray(thresholds, dtype=float)
        if thresholds.ndim == 0:
            thresholds = np.full(n_ch, float(thresholds))
        elif thresholds.shape != (n_ch,):
            raise ValueError(f'thresholds must be a single value or have one value per channel ({n_ch}), '
                             f'not shape {thresholds.shape}.')
        L, channel, w = self._hit_light_and_weights(hits, rays, recoil_particle_yield, hit_type)
        above = L >= thresholds[channel]
        counts = np.bincount(channel[above], weights=w[above], minlength=n_ch)
        counts_err = np.sqrt(np.bincount(channel[above], weights=w[above] ** 2, minlength=n_ch))
        return counts, counts_err

    def light_output(
        self,
        E_enter: np.ndarray,
        E_dep: np.ndarray,
        return_sigma: bool = False,
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """Scintillation light [MeVee] of proton hits in this hodoscope's scintillator (pulse mode only).

        Segment light L(E_enter) - L(E_enter - E_dep) with the proton light output function of
        scintillator_material; for EJ-276D this is Ngo et al., NIM A 1051 (2023) 168216, Eq. (4) and
        Table A.2.  See core/light_output.py.  Pass hits['E_enter'] and hits['E_dep'] from
        compute_energy_deposition.

        Returns L, or (L, sigma_L) with sigma_L the 1-sigma uncertainty from the fit covariance.
        """
        if self.detector_mode != 'pulse':
            raise ValueError("light_output is only available in pulse mode (detector_mode='pulse').")
        return segment_light_output(E_enter, E_dep, self.scintillator_material, return_sigma=return_sigma)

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
