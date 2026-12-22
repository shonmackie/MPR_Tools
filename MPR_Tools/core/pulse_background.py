"""Pulse-mode background: neutron and photon interactions in the hodoscope scintillator bars."""

from pathlib import Path
from typing import Dict, Optional, Tuple, Union
import numpy as np
import pandas as pd

from .hodoscope import Hodoscope
from .matter_interactions import ElasticScattering, ComptonScattering, ContinuousProbabilityDistribution
from ..config.constants import PROTON_MASS, ELECTRON_REST_ENERGY

DATA_DIR = Path(__file__).parent.parent / 'data'

# Spectrum = a CSV filename, or (E_lo [MeV], E_hi [MeV], flux per bin [/cm^2/s]) arrays
Spectrum = Union[str, Path, Tuple[np.ndarray, np.ndarray, np.ndarray]]

# Recoil particle and transport tables of each background species
RECOIL_PARTICLE = {'neutron': 'proton', 'photon': 'electron'}

# Default importance sampling: (E_high [MeV], fraction of events drawn from E >= E_high)
DEFAULT_IMPORTANCE = {'neutron': (8.0, 0.5), 'photon': (4.0, 0.5)}


def _isotropic(n: int, rng: np.random.Generator) -> np.ndarray:
    """n isotropic unit vectors, (n, 3)."""
    cos_t = rng.uniform(-1, 1, n)
    phi = rng.uniform(0, 2 * np.pi, n)
    sin_t = np.sqrt(1 - cos_t**2)
    return np.stack([sin_t * np.cos(phi), sin_t * np.sin(phi), cos_t], axis=1)


def _deflect(u: np.ndarray, theta: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Unit vectors at polar angle theta from the unit vectors u (n, 3), with a uniform random azimuth."""
    phi = rng.uniform(0, 2 * np.pi, len(u))
    # a unit vector perpendicular to u, then the second one from the cross product
    a = np.where(np.abs(u[:, [0]]) < 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]])
    e1 = np.cross(u, a)
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(u, e1)
    sin_t = np.sin(theta)[:, None]
    return np.cos(theta)[:, None] * u + sin_t * np.cos(phi)[:, None] * e1 + sin_t * np.sin(phi)[:, None] * e2


class PulseBackground:
    """
    Background radiation (neutrons and photons) interacting in the scintillator of a pulse-mode Hodoscope.

    The input is the neutron and/or photon flux at the hodoscope, as a binned energy spectrum averaged over
    the hodoscope volume (e.g. an OpenMC or MCNP cell flux tally).  A volume flux tally is track length per
    unit volume, so the rate of interactions of type i in a volume V is
        V * integral( phi(E) Sigma_i(E) dE )
    whatever the angular distribution of the flux.  The flux is assumed to be the same throughout the
    hodoscope, so bar k sees V_k / V_total of it.

    Interactions (one per incident particle, in the scintillator only):
        neutrons: elastic n-p scattering on hydrogen, Sigma = n_H sigma_np(E) (ENDF/B-VIII.0, data/np_*.txt)
        photons:  Compton scattering on electrons,   Sigma = n_e sigma_KN(E) (exact Klein-Nishina)
    Not modelled: carbon reactions and n-C elastic scattering, pair production, the photoelectric effect,
    second scatters, and interactions in the wrap (the wrap only slows recoils down).

    The absolute normalization is that of the input flux (times flux_scale): it must describe the same
    plasma scenario as the signal for signal-to-background ratios to be meaningful.
    """

    def __init__(
        self,
        hodoscope: Hodoscope,
        neutron_spectrum: Optional[Spectrum] = None,
        photon_spectrum: Optional[Spectrum] = None,
        flux_scale: float = 1.0,
        neutron_energy_cut: float = 1.0,
        photon_energy_cut: float = 0.1,
    ):
        """
        Args:
            hodoscope: a pulse-mode Hodoscope whose scintillator material has atom_densities and an
                       electron_stopping_power table (e.g. EJ276D).
            neutron_spectrum, photon_spectrum: the flux at the hodoscope, either
                a CSV filename with columns named 'min energy (MeV)', 'max energy (MeV)' and
                'flux (/cm^2/s)' (flux per bin; the OpenMC tally format, e.g.
                data/background/spectrum_unshielded_neutron.csv), or
                a tuple of arrays (E_lo [MeV], E_hi [MeV], flux per bin [/cm^2/s]).
                At least one must be given.
            flux_scale: multiplier on both fluxes (e.g. to rescale the fusion power).
            neutron_energy_cut: lowest neutron energy sampled [MeV] (bins with E_lo below it are left out).
                                The n-p cross section data start at 1 MeV.  Neutrons below a few MeV only
                                give low-light events, so the rates above a few-MeVee threshold do not depend
                                on this cut.
            photon_energy_cut: lowest photon energy sampled [MeV].
        """
        if hodoscope.detector_mode != 'pulse':
            raise ValueError("PulseBackground needs a pulse-mode Hodoscope (detector_mode='pulse').")
        if hodoscope.scintillator_atom_densities is None:
            raise ValueError(f'The scintillator material {hodoscope.scintillator_material!r} has no atom_densities.')
        if neutron_spectrum is None and photon_spectrum is None:
            raise ValueError('Pass a neutron_spectrum, a photon_spectrum, or both.')
        if flux_scale < 0:
            raise ValueError('flux_scale must not be negative.')
        self.hodoscope = hodoscope
        self.flux_scale = flux_scale
        self.energy_cuts = {'neutron': neutron_energy_cut, 'photon': photon_energy_cut}

        # Scintillator volume of each bar [cm^3] (exact bar sizes; the wrap is not a target)
        self.bar_volumes = hodoscope.bar_widths * hodoscope.bar_heights * hodoscope.bar_thicknesses * 1e6

        # Interaction models.  target densities in m^-3
        n_H = hodoscope.scintillator_atom_densities.get('H', 0.0)
        self.np_scattering = ElasticScattering(
            '(n,p) elastic', 'proton', n_H, DATA_DIR / 'np_crosssection.txt', DATA_DIR / 'np_diffxs.txt',
            PROTON_MASS)
        self.compton_scattering = ComptonScattering(hodoscope.scintillator_electron_density)

        self.spectra = {}
        for particle, spectrum in (('neutron', neutron_spectrum), ('photon', photon_spectrum)):
            if spectrum is not None:
                self.spectra[particle] = self._load_spectrum(spectrum, particle)

        if 'neutron' in self.spectra:
            E_min_data = self.np_scattering.cross_section_data[0][0] / 1e6   # MeV
            if neutron_energy_cut < E_min_data - 1e-9:
                raise ValueError(f'neutron_energy_cut = {neutron_energy_cut} MeV is below the lowest energy of the '
                                 f'n-p cross section data ({E_min_data:g} MeV).')
        self.interaction_rates = {p: self._interaction_rates(p) for p in self.spectra}

    @staticmethod
    def _load_spectrum(spectrum: Spectrum, particle: str) -> dict:
        """Read a binned flux spectrum: {'E_lo', 'E_hi' [MeV], 'flux' [/cm^2/s per bin]}."""
        if isinstance(spectrum, (str, Path)):
            df = pd.read_csv(spectrum)
            columns = {c.strip().lower(): c for c in df.columns}

            def column(prefix):
                matches = [c for key, c in columns.items() if key.startswith(prefix)]
                if len(matches) != 1:
                    raise ValueError(
                        f"The {particle} spectrum file {spectrum} needs one column starting with '{prefix}' "
                        f"(columns: {list(df.columns)}).  Expected the OpenMC format: 'min energy (MeV)', "
                        f"'max energy (MeV)', 'flux (/cm^2/s)' (per bin).")
                return df[matches[0]].to_numpy(dtype=float)

            E_lo, E_hi, flux = column('min energy'), column('max energy'), column('flux')
        else:
            E_lo, E_hi, flux = (np.asarray(a, dtype=float) for a in spectrum)
        if not (E_lo.shape == E_hi.shape == flux.shape) or E_lo.ndim != 1:
            raise ValueError(f'The {particle} spectrum arrays must be 1-D and of equal length.')
        if np.any(E_hi <= E_lo) or np.any(E_lo < 0):
            raise ValueError(f'The {particle} spectrum bins must have 0 <= E_lo < E_hi.')
        if np.any(flux < 0):
            raise ValueError(f'The {particle} spectrum flux must not be negative.')
        return {'E_lo': E_lo, 'E_hi': E_hi, 'flux': flux}

    def _interaction_rates(self, particle: str) -> dict:
        """Macroscopic cross section and interaction rates of one species (see interaction_rates)."""
        s = self.spectra[particle]
        E_lo, E_hi = s['E_lo'], s['E_hi']
        flux = s['flux'] * self.flux_scale
        E_mid = (E_lo + E_hi) / 2
        use = (E_lo >= self.energy_cuts[particle] - 1e-9) & (flux > 0)
        if particle == 'neutron':
            E_max_data = self.np_scattering.cross_section_data[0][-1] / 1e6   # MeV
            above = use & (E_mid > E_max_data)
            if above.any():
                print(f'PulseBackground: warning: {flux[above].sum():.3g} /cm^2/s of neutron flux above '
                      f'{E_max_data:g} MeV (end of the n-p cross section data) is left out.')
                use &= ~above
        Sigma = np.zeros_like(E_mid)                                            # [1/cm]
        if particle == 'neutron':
            Sigma[use] = self.np_scattering.get_cross_section(E_mid[use]) / 100  # m^-1 -> cm^-1
        else:
            Sigma[use] = self.compton_scattering.get_total_cross_section_exact(E_mid[use]) / 100
        rate_density = np.where(use, flux * Sigma, 0.0)                        # [/cm^3/s] per bin
        return {
            'E_lo': E_lo, 'E_hi': E_hi, 'flux': flux, 'use': use, 'Sigma': Sigma,
            'rate_density': rate_density,
            'rate_per_cm3': rate_density.sum(),                                  # [/cm^3/s]
            'rate_channel': self.bar_volumes * rate_density.sum(),              # [/s] per bar
        }

    def simulate(
        self,
        n_events: Union[int, Dict[str, int]] = 1_000_000,
        seed: Optional[int] = None,
        importance: Optional[Dict[str, Tuple[float, float]]] = DEFAULT_IMPORTANCE,
        max_steps: int = 400,
    ) -> Tuple[dict, dict]:
        """Monte Carlo of the background interactions and the transport of their recoils.

        For each species, n_events interactions are sampled:
            1. incident energy: a spectrum bin with probability ~ phi(E) Sigma(E) (see interaction_rates),
               uniform within the bin;
            2. interaction point: uniform in the scintillator volume (bar k with probability V_k / sum V, then
               uniform inside it; the wrap is not a target);
            3. incident direction: isotropic;
            4. recoil, from the interaction classes:
                 n-p:     recoil angle from ElasticScattering.get_angle_distribution (ENDF Legendre data, lab
                          frame), E_p = energy_factor * E_n * cos^2(theta)
                 Compton: photon angle from the Klein-Nishina dsigma/dOmega (ComptonScattering), electron angle
                          from ComptonScattering._convert_to_electron_angle, T = E - E / (1 + k (1 - cos theta));
               with a uniform azimuth about the incident direction.  The angular distribution is evaluated at
               the bin centre; the kinematics use each event's own energy.
        The recoils are then transported with Hodoscope.transport_from_inside (protons: SRIM tables;
        electrons: ESTAR tables, which include radiative loss, so electron deposits are very slightly
        overestimated; no multiple scattering).

        Each event carries a rate weight [events/s]:
            weight = (total interaction rate of the species) / n_events * p_true(bin) / p_sampled(bin)
        Importance sampling draws a fraction f of the events from bins with E_lo >= E_high only (where recoils
        can pass a threshold of a few MeVee) and the rest from the full spectrum; p_true / p_sampled corrects
        the weights, so all expected rates are unchanged and only the Monte Carlo noise moves to where it
        matters.  For MC uncertainties of weighted tallies use sums of squared weights, not event counts.

        Args:
            n_events: events per species (an int for both, or {'neutron': n, 'photon': m}).
            seed: random seed.
            importance: {species: (E_high [MeV], fraction)}; None (or fraction 0) for analog sampling.
            max_steps: maximum number of cells one recoil may cross (fast electrons cross many bars).

        Returns (hits, events), each {'neutron': ..., 'photon': ...} for the species that were given:
            hits: one entry per (event, channel) with energy deposited in that channel's scintillator:
                  'event', 'channel', 'E_dep' [MeV], 'E_enter' [MeV], 'primary' (the bar of the interaction),
                  'L' [MeVee] (protons: Hodoscope.light_output; electrons: L = E_dep), 'rate' [/s] (the weight
                  of the event).
            events: per event: 'E_inc' [MeV], 'E_rec' [MeV], 'theta' (recoil angle to the incident direction),
                  'channel', 'x', 'y', 'z' [m], 'u' (recoil direction, (n, 3)), 'weight' [/s], and from the
                  transport 'fate' (EDEP_FATES), 'E_dep_total', 'E_dep_wrap', 'E_exit' [MeV].
        """
        rng = np.random.default_rng(seed)
        importance = importance or {}
        hits, events = {}, {}
        for particle in ('neutron', 'photon'):
            if particle not in self.interaction_rates or self.interaction_rates[particle]['rate_per_cm3'] <= 0:
                continue
            n = n_events[particle] if isinstance(n_events, dict) else n_events
            ev = self._sample_events(particle, int(n), rng, importance.get(particle))
            position = np.stack([ev['x'], ev['y'], ev['z']], axis=1)
            h, tracks = self.hodoscope.transport_from_inside(
                ev['channel'], position, ev['u'], ev['E_rec'], RECOIL_PARTICLE[particle], max_steps)
            ev.update(tracks)
            if particle == 'neutron':
                h['L'] = self.hodoscope.light_output(h['E_enter'], h['E_dep'])   # proton light [MeVee]
            else:
                h['L'] = h['E_dep'].copy()                                       # electron light [MeVee]
            h['rate'] = ev['weight'][h['event']]
            hits[particle], events[particle] = h, ev
        return hits, events

    def _sample_events(self, particle: str, n: int, rng: np.random.Generator,
                       importance: Optional[Tuple[float, float]]) -> dict:
        """Sample n interactions of one species (see simulate)."""
        r = self.interaction_rates[particle]
        p_true = r['rate_density'] / r['rate_density'].sum()
        if importance is not None:
            E_high, fraction = importance
            if not 0 <= fraction <= 1:
                raise ValueError(f'The importance-sampling fraction must be in [0, 1], not {fraction}.')
            high = r['E_lo'] >= E_high - 1e-9
            f_high = fraction if p_true[high].sum() > 0 else 0.0
        else:
            high, f_high = np.zeros(len(p_true), bool), 0.0
        p_bin = (1 - f_high) * p_true + f_high * np.where(high, p_true, 0) / max(p_true[high].sum(), 1e-300)
        bins = rng.choice(len(p_bin), size=n, p=p_bin)
        E = rng.uniform(r['E_lo'][bins], r['E_hi'][bins])
        u_inc = _isotropic(n, rng)

        theta = np.empty(n)    # recoil angle to the incident direction
        E_rec = np.empty(n)
        photon_angles = np.linspace(0, np.pi, 721)
        for k in np.unique(bins):
            sel = np.nonzero(bins == k)[0]
            E_mid = (r['E_lo'][k] + r['E_hi'][k]) / 2
            if particle == 'neutron':
                theta[sel] = self.np_scattering.get_angle_distribution(E_mid).draw_many(rng, sel.size)
                E_rec[sel] = self.np_scattering.energy_factor * E[sel] * np.cos(theta[sel])**2
            else:
                pdf = self.compton_scattering._get_differential_cross_section(
                    np.full_like(photon_angles, E_mid), photon_angles) * np.sin(photon_angles)
                photon_angle = ContinuousProbabilityDistribution(photon_angles, pdf).draw_many(rng, sel.size)
                k_e = E[sel] / ELECTRON_REST_ENERGY
                E_rec[sel] = E[sel] - E[sel] / (1 + k_e * (1 - np.cos(photon_angle)))
                theta[sel] = ComptonScattering._convert_to_electron_angle(E[sel], photon_angle)
        u_rec = _deflect(u_inc, theta, rng)

        # Interaction point: uniform in the scintillator volume
        h = self.hodoscope
        V = self.bar_volumes
        channel = rng.choice(len(V), size=n, p=V / V.sum())
        x = rng.uniform(h.bar_lo[channel], h.bar_hi[channel])
        y = h.channel_y_centers[channel] + (rng.random(n) - 0.5) * h.bar_heights[channel]
        z = rng.random(n) * h.bar_thicknesses[channel]
        weight = r['rate_channel'].sum() / n * p_true[bins] / p_bin[bins]     # [events/s] per event
        return {'E_inc': E, 'E_rec': E_rec, 'theta': theta, 'channel': channel, 'x': x, 'y': y, 'z': z,
                'u': u_rec, 'weight': weight}

    def summary(self) -> str:
        """A short text summary of the fluxes and interaction rates."""
        lines = [f'PulseBackground: {self.hodoscope.total_channels} bars, scintillator volume '
                 f'{self.bar_volumes.sum():.1f} cm^3, flux_scale {self.flux_scale:g}']
        for particle, r in self.interaction_rates.items():
            process = 'n-p elastic' if particle == 'neutron' else 'Compton'
            lines.append(
                f'  {particle}: flux {r["flux"].sum():.4g} /cm^2/s ({r["flux"][r["use"]].sum():.4g} at E >= '
                f'{self.energy_cuts[particle]:g} MeV);  {process} interactions {r["rate_channel"].sum():.4g} /s '
                f'({r["rate_channel"].min():.4g} to {r["rate_channel"].max():.4g} /s per bar)')
        return '\n'.join(lines)
