"""Tests for the pulse-mode background (PulseBackground)."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from MPR_Tools import Hodoscope, PulseBackground

DATA = Path(__file__).parent.parent / 'MPR_Tools' / 'data'
BARS = np.array([  # width, height, thickness [cm]
    [2.0, 7.0, 0.36],
    [0.9, 9.0, 0.36],
    [2.0, 10.0, 0.36],
])
N_H = 4.647e22   # EJ-276D hydrogen [/cm^3]
N_E = 3.537e23   # EJ-276D electrons [/cm^3]


@pytest.fixture(scope='module')
def hodoscope():
    return Hodoscope(channels=BARS, reference_channel=1, wrap_thickness=12.7)


def test_single_bin_rates(hodoscope):
    """One narrow flux bin: rate in bar k = V_k * phi * Sigma(E)."""
    phi = 1000.0   # /cm^2/s
    bg = PulseBackground(hodoscope, neutron_spectrum=([14.0], [14.1], [phi]),
                         photon_spectrum=([0.95], [1.05], [phi]))
    V = BARS.prod(axis=1)   # cm^3
    np.testing.assert_allclose(bg.bar_volumes, V)
    # n-p: the ENDF/B-VIII.0 table, interpolated linearly at the bin centre
    E_eV, sigma_b = np.genfromtxt(DATA / 'np_crosssection.txt', skip_header=6, usecols=(0, 1), unpack=True)
    sigma_np = np.interp(14.05e6, E_eV, sigma_b) * 1e-24   # cm^2
    np.testing.assert_allclose(bg.interaction_rates['neutron']['rate_channel'], V * phi * N_H * sigma_np, rtol=1e-3)
    # Compton: Klein-Nishina at 1 MeV is 0.2112 b
    np.testing.assert_allclose(bg.interaction_rates['photon']['rate_channel'], V * phi * N_E * 0.2112e-24, rtol=2e-3)


def test_cuts_and_scale(hodoscope):
    E_lo = np.array([0.0, 0.5, 1.0, 5.0])
    spectrum = (E_lo, E_lo + 0.5, np.array([1e4, 1e4, 100.0, 0.0]))
    bg = PulseBackground(hodoscope, neutron_spectrum=spectrum, photon_spectrum=spectrum)
    assert bg.interaction_rates['neutron']['use'].tolist() == [False, False, True, False]   # >= 1 MeV, flux > 0
    assert bg.interaction_rates['photon']['use'].tolist() == [False, True, True, False]     # >= 0.1 MeV
    scaled = PulseBackground(hodoscope, neutron_spectrum=spectrum, flux_scale=2.5)
    np.testing.assert_allclose(scaled.interaction_rates['neutron']['rate_channel'],
                               2.5 * bg.interaction_rates['neutron']['rate_channel'])
    assert 'photon' not in scaled.interaction_rates


def test_openmc_file(hodoscope, tmp_path):
    """The OpenMC files are read by column name: flux per bin, not the per-MeV spectrum column."""
    path = DATA / 'background' / 'spectrum_unshielded_neutron.csv'
    df = pd.read_csv(path)
    bg = PulseBackground(hodoscope, neutron_spectrum=path)
    r = bg.interaction_rates['neutron']
    np.testing.assert_array_equal(r['flux'], df['flux (/cm^2/s)'].to_numpy())
    # same as passing the arrays
    arrays = PulseBackground(hodoscope, neutron_spectrum=(df.iloc[:, 0], df.iloc[:, 2], df.iloc[:, 3]))
    np.testing.assert_array_equal(arrays.interaction_rates['neutron']['rate_channel'], r['rate_channel'])
    # columns may be reordered
    reordered = tmp_path / 'reordered.csv'
    df[df.columns[::-1]].to_csv(reordered, index=False)
    np.testing.assert_array_equal(PulseBackground(hodoscope, neutron_spectrum=reordered)
                                  .interaction_rates['neutron']['rate_channel'], r['rate_channel'])
    assert 'neutron' in bg.summary()


@pytest.mark.parametrize('kwargs, message', [
    (dict(), 'neutron_spectrum'),
    (dict(neutron_spectrum=([1.0], [2.0], [1.0]), neutron_energy_cut=0.5), 'n-p cross section'),
    (dict(neutron_spectrum=([2.0], [1.0], [1.0])), 'E_lo < E_hi'),
    (dict(neutron_spectrum=([1.0], [2.0], [-1.0])), 'negative'),
    (dict(neutron_spectrum=([1.0], [2.0], [1.0]), flux_scale=-1), 'flux_scale'),
])
def test_bad_arguments(hodoscope, kwargs, message):
    with pytest.raises(ValueError, match=message):
        PulseBackground(hodoscope, **kwargs)


def test_bad_file(hodoscope, tmp_path):
    path = tmp_path / 'bad.csv'
    pd.DataFrame({'E': [1.0], 'phi': [1.0]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match='min energy'):
        PulseBackground(hodoscope, neutron_spectrum=path)


def test_needs_pulse_mode():
    current = Hodoscope(channels_left=2, channels_right=2, detector_width=10, detector_height=5,
                        detector_mode='current')
    with pytest.raises(ValueError, match='pulse-mode'):
        PulseBackground(current, neutron_spectrum=([1.0], [2.0], [1.0]))


def test_np_recoil_kinematics(hodoscope):
    """14 MeV n-p: E_p = energy_factor E_n cos^2(theta), and E_p is nearly flat in [0, E_n] (CM ~ isotropic)."""
    bg = PulseBackground(hodoscope, neutron_spectrum=([14.0], [14.1], [1.0]))
    _, events = bg.simulate(n_events=200_000, seed=1, importance=None)
    ev = events['neutron']
    np.testing.assert_allclose(ev['E_rec'], bg.np_scattering.energy_factor * ev['E_inc'] * np.cos(ev['theta'])**2)
    assert np.all((ev['theta'] >= 0) & (ev['theta'] <= np.pi / 2))
    counts, _ = np.histogram(ev['E_rec'] / (bg.np_scattering.energy_factor * ev['E_inc']), bins=10, range=(0, 1))
    np.testing.assert_allclose(counts / counts.mean(), 1, atol=0.08)


def test_compton_kinematics(hodoscope):
    """1 MeV Compton electrons: mean energy (Klein-Nishina), Compton edge, and the electron angle-energy relation."""
    E0 = 1.0
    bg = PulseBackground(hodoscope, photon_spectrum=([E0 - 1e-6], [E0 + 1e-6], [1.0]))
    _, events = bg.simulate(n_events=200_000, seed=2, importance=None)
    ev = events['photon']
    k = E0 / 0.510999
    edge = E0 * 2 * k / (1 + 2 * k)
    assert ev['E_rec'].max() <= edge * (1 + 1e-6) and ev['E_rec'].max() > 0.99 * edge
    assert ev['E_rec'].mean() == pytest.approx(0.4400, rel=0.01)   # <T> = E sigma_tr / sigma (Klein-Nishina)
    # electron kinetic energy from its angle: T = E 2k cos^2 / ((1 + k)^2 - k^2 cos^2)
    c2 = np.cos(ev['theta'])**2
    np.testing.assert_allclose(ev['E_rec'], ev['E_inc'] * 2 * k * c2 / ((1 + k)**2 - k**2 * c2), rtol=1e-5, atol=1e-9)


def test_sampling_weights_and_geometry(hodoscope):
    bg = PulseBackground(hodoscope,
                         neutron_spectrum=DATA / 'background' / 'spectrum_unshielded_neutron.csv',
                         photon_spectrum=DATA / 'background' / 'spectrum_unshielded_photon.csv')
    hits, events = bg.simulate(n_events={'neutron': 100_000, 'photon': 100_000}, seed=3)
    for particle in ('neutron', 'photon'):
        r, ev, h = bg.interaction_rates[particle], events[particle], hits[particle]
        n = len(ev['weight'])
        # importance-sampled weights reproduce the interaction rate in total and per energy range, within the
        # MC uncertainty sqrt(sum w^2)
        for lo, hi in ((0, 20), (0, 5), (5, 10), (10, 20)):
            sel = (ev['E_inc'] >= lo) & (ev['E_inc'] < hi)
            expected = r['rate_density'][(r['E_lo'] >= lo) & (r['E_lo'] < hi)].sum() * bg.bar_volumes.sum()
            if expected > 0:
                sigma = np.sqrt(np.sum(ev['weight'][sel]**2))
                assert abs(ev['weight'][sel].sum() - expected) < 5 * sigma, (particle, lo, hi)
        # uniform in the scintillator volume: events per bar ~ V_k
        frac = np.bincount(ev['channel'], minlength=3) / n
        np.testing.assert_allclose(frac, bg.bar_volumes / bg.bar_volumes.sum(), atol=0.01)
        # isotropic: no preferred recoil direction overall
        assert abs(ev['u'][:, 2].mean()) < 0.02 and abs(ev['u'][:, 0].mean()) < 0.02
        np.testing.assert_allclose(np.linalg.norm(ev['u'], axis=1), 1, rtol=1e-12)
        # energy balance, hit bookkeeping
        np.testing.assert_allclose(ev['E_dep_total'] + ev['E_dep_wrap'] + ev['E_exit'], ev['E_rec'], atol=1e-12)
        np.testing.assert_array_equal(h['rate'], ev['weight'][h['event']])
        if particle == 'neutron':
            np.testing.assert_allclose(h['L'], hodoscope.light_output(h['E_enter'], h['E_dep']))
        else:
            np.testing.assert_array_equal(h['L'], h['E_dep'])


def test_simulate_options(hodoscope):
    spectrum = ([10.0], [10.1], [1.0])
    bg = PulseBackground(hodoscope, neutron_spectrum=spectrum)
    h1, e1 = bg.simulate(n_events=1000, seed=5)
    h2, e2 = bg.simulate(n_events=1000, seed=5)
    assert list(h1) == ['neutron'] and list(e1) == ['neutron']
    np.testing.assert_array_equal(h1['neutron']['L'], h2['neutron']['L'])      # reproducible with a seed
    with pytest.raises(ValueError, match='fraction'):
        bg.simulate(n_events=10, importance={'neutron': (5.0, 1.5)})
