"""Tests for the pulse-mode Hodoscope geometry and material tables."""
import numpy as np
import pytest

from MPR_Tools import Hodoscope
from MPR_Tools.core.hodoscope import EDEP_FATES


BARS = np.array([  # width, height, thickness [cm]
    [2.0, 7.0, 0.36],
    [2.0, 7.0, 0.36],
    [0.9, 9.0, 0.36],
    [0.9, 9.0, 0.36],
    [2.0, 10.0, 0.36],
])
WRAP_UM = 12.7


def test_wrapped_layout():
    h = Hodoscope(channels=BARS, reference_channel=2, wrap_thickness=WRAP_UM)
    t = WRAP_UM * 1e-6
    assert h.detector_mode == 'pulse'
    assert h.total_channels == 5
    # scintillator sizes are exact
    np.testing.assert_allclose(h.bar_hi - h.bar_lo, BARS[:, 0] * 1e-2, rtol=0, atol=1e-15)
    np.testing.assert_allclose(h.bar_heights, BARS[:, 1] * 1e-2)
    np.testing.assert_allclose(h.bar_thicknesses, BARS[:, 2] * 1e-2)
    # channels are bar + wrap, and they tile x
    assert len(h.channel_edges) == 6
    np.testing.assert_allclose(h.channel_widths, BARS[:, 0] * 1e-2 + 2 * t)
    np.testing.assert_allclose(np.diff(h.channel_edges), h.channel_widths)
    np.testing.assert_allclose(h.bar_lo, h.channel_edges[:-1] + t)
    np.testing.assert_allclose(h.bar_hi, h.channel_edges[1:] - t)
    np.testing.assert_allclose(h.channel_heights, BARS[:, 1] * 1e-2 + 2 * t)
    # the reference bar is centred on x=0
    assert abs(h.bar_lo[2] + h.bar_hi[2]) < 1e-15
    assert abs(h.channel_centers[2]) < 1e-15
    # neighbouring bars are 2t apart
    np.testing.assert_allclose(h.bar_lo[1:] - h.bar_hi[:-1], 2 * t)


def test_no_wrap_layout():
    h = Hodoscope(channels=BARS, reference_channel=0)
    assert h.wrap_thickness == 0
    np.testing.assert_allclose(h.bar_lo, h.channel_edges[:-1])
    np.testing.assert_allclose(h.channel_edges, np.concatenate([[0], np.cumsum(BARS[:, 0])]) * 1e-2 - 0.01)


def test_per_bar_file(tmp_path):
    path = tmp_path / 'bars.csv'
    np.savetxt(path, BARS, delimiter=',', header='width_cm,height_cm,thickness_cm')
    h_file = Hodoscope(channels=str(path), reference_channel=2, wrap_thickness=WRAP_UM)
    h_array = Hodoscope(channels=BARS, reference_channel=2, wrap_thickness=WRAP_UM)
    np.testing.assert_array_equal(h_file.channel_edges, h_array.channel_edges)


def test_range_tables():
    h = Hodoscope(channels=BARS, reference_channel=2, wrap_thickness=WRAP_UM)
    for (E, R), E_test, R_srim in [
        (h.scintillator_range, 14.0, 2.048e-3),  # SRIM projected range of 14 MeV p in EJ-276D [m]
        (h.wrap_range, 14.0, 1.127e-3),          # ... in Al
    ]:
        assert E[0] == 0 and R[0] == 0 and np.all(np.diff(R) > 0)
        assert np.interp(E_test, E, R) == pytest.approx(R_srim, rel=0.01)


def test_electron_tables_and_composition():
    h = Hodoscope(channels=BARS, reference_channel=2, wrap_thickness=WRAP_UM)
    for (E, R), E_test, R_csda in [
        (h.wrap_electron_range, 1.0, 0.5546e-2 / 2.702),        # ESTAR CSDA range of 1 MeV e- in Al [m]
        (h.scintillator_electron_range, 1.0, 0.4504e-2 / 1.099), # ESTAR plastic scintillator table, integrated
    ]:
        assert E[0] == 0 and R[0] == 0 and np.all(np.diff(R) > 0)
        assert np.interp(E_test, E, R) == pytest.approx(R_csda, rel=0.01)
    # EJ-276D composition: electron density from the atom densities
    assert h.scintillator_atom_densities['H'] == pytest.approx(4.647e28)
    assert h.scintillator_electron_density == pytest.approx(3.537e29, rel=1e-3)


@pytest.mark.parametrize('kwargs, message', [
    (dict(channels=BARS), 'reference_channel'),
    (dict(channels=BARS, reference_channel=5), 'reference_channel'),
    (dict(channels=BARS[:, :2], reference_channel=0), '3 columns'),
    (dict(channels_left=3, channels_right=3, detector_width=10, detector_height=5, reference_channel=0), 'pulse mode'),
    (dict(channels=BARS, reference_channel=0, scintillator_material='NaI'), 'scintillator_material'),
    (dict(channels=BARS, reference_channel=0, wrap_material='Au'), 'wrap_material'),
    (dict(channels=BARS, reference_channel=0, wrap_thickness=-1), 'wrap_thickness'),
    (dict(channels=BARS, reference_channel=0, detector_mode='bogus'), 'detector_mode'),
])
def test_bad_arguments(kwargs, message):
    with pytest.raises(ValueError, match=message):
        Hodoscope(**kwargs)


PROTON_MASS = 1.00728  # amu
E_REF = 14.0  # MeV


def _ray(x, y, E, ux=0.0, uy=0.0):
    """One output_beam row for a proton at (x, y) [m] on the focal plane with direction cosines ux, uy."""
    m = PROTON_MASS * 931.494
    gamma, gamma0 = 1 + E / m, 1 + E_REF / m
    p_rel = np.sqrt((gamma**2 - 1) / (gamma0**2 - 1))
    return [x, ux * p_rel, y, uy * p_rel, 0.0, E / E_REF - 1, 1.0]


def _slow(table, E, s):
    """Energy after a path s [m] in a material with range table (E, R)."""
    E_tab, R_tab = table
    return np.interp(np.interp(E, E_tab, R_tab) - s, R_tab, E_tab)


def test_energy_deposition_hand_calculations():
    h = Hodoscope(channels=BARS, reference_channel=2, wrap_thickness=WRAP_UM)
    t, D = h.wrap_thickness, h.bar_thicknesses[0]
    xc = (h.bar_lo + h.bar_hi) / 2
    beam = np.array([
        _ray(xc[0], 0.0, 14.0),                          # 0: stops in bar 0
        _ray(xc[0], 0.0, 25.0),                          # 1: punches through bar 0
        _ray(h.channel_edges[1] + 1e-6, 0.0, 14.0),      # 2: straight down bar 1's left wrap (the 0|1 wall)
        _ray(h.bar_hi[0] - 0.3e-3, 0.0, 14.0, ux=0.3),   # 3: angled, crosses from bar 0 into bar 1
        _ray(xc[0], 0.0, 14.0, uy=0.6),                  # 4: leaves through the top (bar 0 is 7 cm high)
        _ray(h.bar_hi[-1] - 0.3e-3, 0.0, 17.0, ux=0.3),  # 5: leaves through the end of the array
        _ray(h.channel_edges[0] - 1e-3, 0.0, 14.0),      # 6: misses the hodoscope
    ])
    beam[4, 2] = h.bar_heights[0] / 2 - 0.2e-3
    hits, rays = h.compute_energy_deposition(beam, E_REF, PROTON_MASS)
    assert rays['fate'].tolist() == [0, 1, 6, 0, 2, 3, 4]
    assert rays['entry_channel'].tolist() == [0, 0, 1, 0, 0, 4, -1]

    # 0: 14 MeV loses its energy in the front wrap, then stops in the bar
    E_after_front = _slow(h.wrap_range, 14.0, t)
    i = np.nonzero(hits['ray'] == 0)[0]
    assert hits['channel'][i].tolist() == [0]
    assert hits['E_dep'][i[0]] == pytest.approx(E_after_front, rel=1e-9)
    assert hits['E_enter'][i[0]] == pytest.approx(E_after_front, rel=1e-9)
    assert rays['E_dep_wrap'][0] == pytest.approx(14.0 - E_after_front, rel=1e-9)

    # 1: 25 MeV: front wrap, scintillator of depth D, back wrap
    E1 = _slow(h.wrap_range, 25.0, t)
    E2 = _slow(h.scintillator_range, E1, D)
    E3 = _slow(h.wrap_range, E2, t)
    i = np.nonzero(hits['ray'] == 1)[0]
    assert hits['E_dep'][i[0]] == pytest.approx(E1 - E2, rel=1e-9)
    assert hits['E_enter'][i[0]] == pytest.approx(E1, rel=1e-9)
    assert rays['E_exit'][1] == pytest.approx(E3, rel=1e-9)

    # 2: never reaches a scintillator
    assert not np.any(hits['ray'] == 2) and rays['E_dep_wrap'][2] == pytest.approx(14.0)

    # 3: crosstalk: a primary hit in bar 0 and a secondary hit in bar 1
    i = np.nonzero(hits['ray'] == 3)[0]
    assert sorted(hits['channel'][i].tolist()) == [0, 1]
    assert hits['primary'][i].tolist() == [c == 0 for c in hits['channel'][i]]
    # the second bar is entered with the energy left after the first bar and the 2t wall
    first, second = (i[0], i[1]) if hits['channel'][i[0]] == 0 else (i[1], i[0])
    assert hits['E_enter'][second] < hits['E_enter'][first] - hits['E_dep'][first]

    # energy balance and E_enter >= E_dep for every ray and hit
    on = rays['fate'] != 4
    np.testing.assert_allclose((rays['E_dep_total'] + rays['E_dep_wrap'] + rays['E_exit'])[on],
                               rays['E_in'][on], rtol=0, atol=1e-12)
    assert np.all(hits['E_enter'] >= hits['E_dep'])


def test_transport_from_inside_hand_calculations():
    h = Hodoscope(channels=BARS, reference_channel=2, wrap_thickness=WRAP_UM)
    t, D = h.wrap_thickness, h.bar_thicknesses[0]
    xc = (h.bar_lo + h.bar_hi) / 2
    z0 = D / 2
    pos = np.array([
        [xc[0], 0.0, z0],                   # 0: +z, stops in the scintillator
        [xc[0], 0.0, z0],                   # 1: +z, leaves through the back
        [xc[0], 0.0, z0],                   # 2: -z, leaves through the front
        [h.bar_hi[0] - 0.1e-3, 0.0, z0],    # 3: +x, crosses into bar 1
        [h.bar_lo[0] + 0.1e-3, 0.0, z0],    # 4: -x, leaves through the end of the array
    ])
    u = np.array([[0, 0, 1], [0, 0, 1], [0, 0, -1], [1, 0, 0], [-1, 0, 0]], float)
    E = np.array([2.0, 20.0, 20.0, 10.0, 10.0])
    hits, tracks = h.transport_from_inside(np.zeros(5, int), pos, u, E)
    assert tracks['fate'].tolist() == [0, 1, 7, 0, 3]
    assert EDEP_FATES[7] == 'left through front face'

    def deposits(event):
        i = np.nonzero(hits['event'] == event)[0]
        return dict(zip(hits['channel'][i].tolist(), hits['E_dep'][i]))

    # 0: a 2 MeV proton (range ~0.07 mm) deposits everything where it starts
    assert deposits(0) == pytest.approx({0: 2.0}, rel=1e-12)
    # 1, 2: half the bar thickness in scintillator, then the wrap, then out (same path backwards or forwards)
    E1 = _slow(h.scintillator_range, 20.0, D / 2)
    E2 = _slow(h.wrap_range, E1, t)
    for event in (1, 2):
        assert deposits(event) == pytest.approx({0: 20.0 - E1}, rel=1e-9)
        assert tracks['E_exit'][event] == pytest.approx(E2, rel=1e-9)
    # 3: crosstalk into bar 1: the primary hit is in the starting bar
    assert sorted(deposits(3)) == [0, 1]
    i = np.nonzero(hits['event'] == 3)[0]
    assert hits['primary'][i].tolist() == [c == 0 for c in hits['channel'][i]]

    # electrons use the ESTAR tables and travel much further
    hits_e, tracks_e = h.transport_from_inside(np.zeros(1, int), pos[:1], u[:1], E[:1], particle='electron')
    assert tracks_e['fate'][0] == 1
    E1e = _slow(h.scintillator_electron_range, 2.0, D / 2)
    assert hits_e['E_dep'][0] == pytest.approx(2.0 - E1e, rel=1e-9)

    # energy balance
    for E_in, tr in ((E, tracks), (E[:1], tracks_e)):
        np.testing.assert_allclose(tr['E_dep_total'] + tr['E_dep_wrap'] + tr['E_exit'], E_in, rtol=0, atol=1e-12)

    with pytest.raises(ValueError, match='not inside'):
        h.transport_from_inside([0], [[xc[1], 0.0, z0]], [[0, 0, 1]], [1.0])
    with pytest.raises(ValueError, match='particle'):
        h.transport_from_inside([0], pos[:1], u[:1], [1.0], particle='alpha')


def test_transport_from_inside_isotropic_symmetry():
    """Isotropic recoils from the middle plane of the bars leave through the front and back equally often."""
    h = Hodoscope(channels=BARS, reference_channel=2, wrap_thickness=WRAP_UM)
    rng = np.random.default_rng(1)
    n = 40_000
    ch = rng.integers(0, 5, n)
    pos = np.stack([rng.uniform(h.bar_lo[ch], h.bar_hi[ch]),
                    h.channel_y_centers[ch] + (rng.random(n) - 0.5) * h.bar_heights[ch],
                    h.bar_thicknesses[ch] / 2], axis=1)
    cos_t, phi = rng.uniform(-1, 1, n), rng.uniform(0, 2 * np.pi, n)
    u = np.stack([np.sqrt(1 - cos_t**2) * np.cos(phi), np.sqrt(1 - cos_t**2) * np.sin(phi), cos_t], axis=1)
    _, tracks = h.transport_from_inside(ch, pos, u, np.full(n, 5.0), particle='electron')
    front, back = np.count_nonzero(tracks['fate'] == 7), np.count_nonzero(tracks['fate'] == 1)
    assert front > 1000 and abs(front - back) < 4 * np.sqrt(front + back)


def test_loss_fractions():
    h = Hodoscope(channels=BARS, reference_channel=2, wrap_thickness=WRAP_UM)
    xc = (h.bar_lo + h.bar_hi) / 2
    beam = np.array([
        _ray(xc[0], 0.0, 14.0),                          # 0: enters ch 0, stops in its scintillator
        _ray(xc[0], 0.0, 14.0),                          # 1: same
        _ray(h.bar_hi[0] - 0.3e-3, 0.0, 14.0, ux=0.3),   # 2: enters ch 0, cross-talk into ch 1
        _ray(h.channel_edges[1] + 1e-6, 0.0, 14.0),      # 3: enters ch 1 in its wrap, stops in the wrap
        _ray(xc[1], 0.0, 14.0),                          # 4: enters ch 1, stops in its scintillator
        _ray(xc[2], 0.06, 14.0),                         # 5: within ch 2's x bounds, above its 9 cm length
        _ray(xc[2], 0.0, 14.0),                          # 6: enters ch 2
        _ray(h.bar_hi[-1] - 0.3e-3, 0.0, 17.0, ux=0.3),  # 7: enters ch 4, leaves through the end of the array
    ])
    beam[:, 6] = [1, 1, 2, 1, 1, 1, 1, 1]  # ray 2 counts twice
    hits, rays = h.compute_energy_deposition(beam, E_REF, PROTON_MASS)
    assert rays['fate'].tolist() == [0, 0, 0, 6, 0, 4, 0, 3]
    F = h.compute_loss_fractions(hits, rays)

    nan = np.nan
    np.testing.assert_allclose(F['N_VL'], [4, 2, 2, 0, 1])
    np.testing.assert_allclose(F['f_VL'], [0, 0, 0.5, nan, 0])
    np.testing.assert_allclose(F['N_in'], [4, 2, 1, 0, 1])
    np.testing.assert_allclose(F['f_CT'], [0.5, 0, 0, nan, 0])   # weight 2 of 4
    np.testing.assert_allclose(F['f_Al'], [0, 0.5, 0, nan, 0])
    np.testing.assert_allclose(F['f_end'], [0, 0, 0, nan, 1])
    np.testing.assert_allclose(F['f_CT_and_Al'], [0, 0, 0, nan, 0])
    # weighted binomial error: sqrt(sum w^2 (k - f)^2) / sum w
    # ch 0: rays 0, 1 (w=1, not crossed) and ray 2 (w=2, crossed), f = 0.5
    assert F['f_CT_err'][0] == pytest.approx(np.sqrt(2 * 0.5**2 + 2**2 * 0.5**2) / 4)
    assert F['f_Al_err'][1] == pytest.approx(np.sqrt(0.5**2 + 0.5**2) / 2)   # = sqrt(f(1-f)/N)


def test_light_output_spectra_and_thresholds():
    from MPR_Tools import segment_light_output
    h = Hodoscope(channels=BARS, reference_channel=2, wrap_thickness=WRAP_UM)
    xc = (h.bar_lo + h.bar_hi) / 2
    beam = np.array([
        _ray(xc[0], 0.0, 14.0),                          # 0: stops in ch 0
        _ray(xc[0], 0.0, 12.0),                          # 1: stops in ch 0
        _ray(h.bar_hi[0] - 0.3e-3, 0.0, 14.0, ux=0.3),   # 2: primary hit in ch 0, cross-talk hit in ch 1
        _ray(xc[2], 0.0, 14.0),                          # 3: stops in ch 2
        _ray(h.channel_edges[0] - 1e-3, 0.0, 14.0),      # 4: misses (still counts in the normalization)
    ])
    beam[:, 6] = [1, 1, 2, 1, 1]
    hits, rays = h.compute_energy_deposition(beam, E_REF, PROTON_MASS)
    L = segment_light_output(hits['E_enter'], hits['E_dep'])
    w = beam[hits['ray'], 6] / beam[:, 6].sum() * 30.0   # recoil_particle_yield = 30

    edges, S, S_err = h.light_output_spectra(hits, rays, recoil_particle_yield=30.0, bin_width=0.5)
    assert edges[0] == 0 and np.allclose(np.diff(edges), 0.5) and edges[-1] > L.max()
    assert S.shape == (5, len(edges) - 1)
    for k in range(len(L)):
        b = int(L[k] // 0.5)
        assert S[hits['channel'][k], b] >= w[k] - 1e-12
    np.testing.assert_allclose(S.sum(axis=1), np.bincount(hits['channel'], weights=w, minlength=5))
    assert S_err.shape == S.shape and np.all(S_err >= 0)
    _, Sp, _ = h.light_output_spectra(hits, rays, 30.0, bin_edges=edges, hit_type='primary')
    _, Ss, _ = h.light_output_spectra(hits, rays, 30.0, bin_edges=edges, hit_type='secondary')
    np.testing.assert_allclose(Sp + Ss, S)
    assert Ss.sum() == pytest.approx(w[~hits['primary']].sum()) and Ss[1].sum() > 0

    # thresholds: one value, or one per channel
    c, c_err = h.counts_above_threshold(hits, rays, 0.0, recoil_particle_yield=30.0)
    np.testing.assert_allclose(c, S.sum(axis=1))
    thr = np.array([L[hits['ray'] == 1][0] + 1e-9, 100.0, 0.0, 0.0, 0.0])  # cut ray 1 in ch 0; all of ch 1
    c, c_err = h.counts_above_threshold(hits, rays, thr, recoil_particle_yield=30.0)
    expected = np.bincount(hits['channel'], weights=w * (L >= thr[hits['channel']]), minlength=5)
    np.testing.assert_allclose(c, expected)
    # ch 0 keeps only ray 0 (14 MeV, full deposit): ray 2's primary hit is a partial deposit with less light
    assert c[1] == 0 and c[0] == pytest.approx(30.0 / 6)
    np.testing.assert_allclose(c_err, np.sqrt(np.bincount(hits['channel'], weights=(w * (L >= thr[hits['channel']]))**2,
                                                          minlength=5)))
    with pytest.raises(ValueError, match='one value per channel'):
        h.counts_above_threshold(hits, rays, np.ones(3))
    with pytest.raises(ValueError, match='hit_type'):
        h.light_output_spectra(hits, rays, hit_type='bogus')


# Prototype EJ-276D bar resolution (CNR NSPC hodoscope design report, Table 8): used here only as test values
RESOLUTION = {'alpha': 0.0454, 'beta': 0.1572, 'gamma': 0.0}


def test_resolution_function():
    h = Hodoscope(channels=BARS, reference_channel=2, resolution=RESOLUTION)
    # FWHM / L through the two measured points: 20.8 % at 0.6 MeVee, 7.1 % at 8.3 MeVee
    for L, fwhm_over_L in ((0.6, 0.208), (8.3, 0.071)):
        assert 2.35482 * h.resolution_sigma(L) / L == pytest.approx(fwhm_over_L, abs=5e-4)
    # gamma adds an absolute width in quadrature (dominant at low light)
    hg = Hodoscope(channels=BARS, reference_channel=2, resolution={'alpha': 0, 'beta': 0, 'gamma': 0.1})
    np.testing.assert_allclose(hg.resolution_sigma([0.0, 1.0, 5.0]), 0.1 / 2.3548200450309493)
    # gamma is optional
    assert Hodoscope(channels=BARS, reference_channel=2,
                     resolution={'alpha': 0.05, 'beta': 0.1}).resolution['gamma'] == 0.0
    # smearing: unbiased Gaussian with the right width, never negative
    rng = np.random.default_rng(0)
    smeared = h.smear_light(np.full(200_000, 6.5), rng)
    assert smeared.mean() == pytest.approx(6.5, abs=0.002)
    assert smeared.std() == pytest.approx(h.resolution_sigma(6.5), rel=0.01)
    assert np.all(h.smear_light(np.zeros(1000), rng) >= 0)
    # no resolution: an error, not a silent ideal detector
    with pytest.raises(ValueError, match='no resolution'):
        Hodoscope(channels=BARS, reference_channel=2).smear_light([1.0], rng)


@pytest.mark.parametrize('resolution, message', [
    ({'alpha': 0.05}, 'missing'),
    ({'alpha': 0.05, 'beta': 0.1, 'delta': 1}, 'unknown'),
    ({'alpha': -0.05, 'beta': 0.1}, 'negative'),
    ((0.05, 0.1), 'dict'),
])
def test_resolution_bad_arguments(resolution, message):
    with pytest.raises(ValueError, match=message):
        Hodoscope(channels=BARS, reference_channel=2, resolution=resolution)


def test_resolution_in_spectra_and_thresholds():
    h = Hodoscope(channels=BARS, reference_channel=2, wrap_thickness=WRAP_UM, resolution=RESOLUTION)
    xc = (h.bar_lo + h.bar_hi) / 2
    rng = np.random.default_rng(4)
    n = 20_000
    beam = np.array([_ray(xc[2] + rng.uniform(-1e-3, 1e-3), 0.0, 14.0) for _ in range(n)])
    hits, rays = h.compute_energy_deposition(beam, E_REF, PROTON_MASS)
    L_true = h.light_output(hits['E_enter'], hits['E_dep'])[0]
    edges, S, _ = h.light_output_spectra(hits, rays, n, bin_edges=np.arange(0, 10.001, 0.05))
    _, S_res, _ = h.light_output_spectra(hits, rays, n, bin_edges=edges, apply_resolution=True, seed=1)
    # smearing moves events between bins but keeps them; the ideal peak is one bin, the smeared one is wide
    assert S_res.sum() == pytest.approx(S.sum())
    assert np.count_nonzero(S[2]) == 1 and np.count_nonzero(S_res[2]) > 10
    centres = (edges[:-1] + edges[1:]) / 2
    width = np.sqrt(np.average((centres - L_true)**2, weights=S_res[2]))
    assert width == pytest.approx(h.resolution_sigma(L_true), rel=0.05)
    # a threshold at the true peak keeps about half of the smeared events, all of the ideal ones
    c, _ = h.counts_above_threshold(hits, rays, L_true - 1e-9, n)
    c_res, _ = h.counts_above_threshold(hits, rays, L_true, n, apply_resolution=True, seed=1)
    assert c[2] == pytest.approx(n) and c_res[2] / n == pytest.approx(0.5, abs=0.02)
    # the same seed gives the same smeared light; another seed does not
    assert h.counts_above_threshold(hits, rays, L_true, n, apply_resolution=True, seed=1)[0][2] == c_res[2]
    assert h.counts_above_threshold(hits, rays, L_true, n, apply_resolution=True, seed=2)[0][2] != c_res[2]
    with pytest.raises(ValueError, match='no resolution'):
        Hodoscope(channels=BARS, reference_channel=2).light_output_spectra(hits, rays, apply_resolution=True)


def _threshold_setup():
    """A hodoscope, signal (hits, rays) with full deposits, partial deposits and cross-talk in ch 0 and 2,
    and hand-made background hits (as from PulseBackground.simulate) in ch 0, 2 and 4."""
    h = Hodoscope(channels=BARS, reference_channel=2, wrap_thickness=WRAP_UM, resolution=RESOLUTION)
    xc = (h.bar_lo + h.bar_hi) / 2
    rng = np.random.default_rng(11)
    beam = [_ray(xc[k] + rng.uniform(-1e-3, 1e-3), 0.0, rng.uniform(11.0, 14.0)) for k in (0, 2) for _ in range(300)]
    beam += [_ray(h.bar_hi[0] - rng.uniform(0.1e-3, 0.5e-3), 0.0, 14.0, ux=0.3) for _ in range(40)]  # cross-talk
    beam += [_ray(xc[2], 0.0, rng.uniform(20.0, 30.0)) for _ in range(40)]                            # punch-through
    beam = np.array(beam)
    beam[:, 6] = rng.uniform(0.5, 1.5, len(beam))
    hits, rays = h.compute_energy_deposition(beam, E_REF, PROTON_MASS)

    def bkg(n, L):
        return {'event': np.arange(n), 'channel': rng.choice([0, 2, 4], n), 'primary': np.ones(n, bool),
                'L': L, 'rate': rng.uniform(0.5, 2.0, n)}
    background = {'neutron': bkg(3000, rng.uniform(0.0, 9.0, 3000)), 'photon': bkg(3000, rng.exponential(1.0, 3000))}
    return h, hits, rays, background


def test_full_deposition_mask():
    h, hits, rays, _ = _threshold_setup()
    peak = h.full_deposition_mask(hits, rays)
    crossed = np.unique(hits['ray'][~hits['primary']])
    assert len(crossed) > 0 and np.any(rays['fate'] == 0) and np.any(rays['fate'] != 0)
    for i in range(len(hits['ray'])):
        r = hits['ray'][i]
        assert peak[i] == (hits['primary'][i] and rays['fate'][r] == 0 and r not in crossed)


def test_background_hits_in_spectra_and_thresholds():
    h, _, _, background = _threshold_setup()
    b = background['neutron']
    edges, S, S_err = h.light_output_spectra(b, None, bin_edges=np.arange(0, 10.001, 0.5))
    for k in (0, 2, 4):
        sel = b['channel'] == k
        np.testing.assert_allclose(S[k], np.histogram(b['L'][sel], edges, weights=b['rate'][sel])[0])
        np.testing.assert_allclose(S_err[k], np.sqrt(np.histogram(b['L'][sel], edges, weights=b['rate'][sel]**2)[0]))
    c, _ = h.counts_above_threshold(b, None, 3.0, recoil_particle_yield=2.0)   # a scale factor on the rates
    np.testing.assert_allclose(c, 2 * np.bincount(b['channel'], weights=b['rate'] * (b['L'] >= 3.0), minlength=5))
    c_res, _ = h.counts_above_threshold(b, None, 3.0, apply_resolution=True, seed=3)
    assert c_res[0] != c[0] / 2 and c_res[0] == pytest.approx(c[0] / 2, rel=0.05)
    with pytest.raises(ValueError, match="'L' and 'rate'"):
        h.counts_above_threshold({k: v for k, v in b.items() if k != 'L'}, None, 3.0)


@pytest.mark.parametrize('objective', ['significance', 'purity'])
@pytest.mark.parametrize('tail_as_background', [True, False])
def test_optimize_thresholds_brute_force(objective, tail_as_background):
    """The grid scan agrees with a direct count of the hits at every grid threshold."""
    h, hits, rays, background = _threshold_setup()
    Y = 1e4
    opt = h.optimize_thresholds(hits, rays, Y, background, objective=objective, min_peak_fraction=0.9,
                                tail_as_background=tail_as_background, T_step=0.05)
    T_grid = opt['T_grid']
    assert T_grid[0] == 0 and np.allclose(np.diff(T_grid), 0.05) and T_grid[-1] >= opt['L_signal'].max()

    L = h.light_output(hits['E_enter'], hits['E_dep'])
    w = rays['weight'][hits['ray']] * Y / rays['weight'].sum()
    peak = h.full_deposition_mask(hits, rays)
    for k in range(h.total_channels):
        def total(sel, L_, w_):
            return np.array([w_[sel & (L_ >= T)].sum() for T in T_grid])
        S = total(peak & (hits['channel'] == k), L, w)
        tail = total(~peak & (hits['channel'] == k), L, w)
        Bp = {p: total(b['channel'] == k, b['L'], b['rate']) for p, b in background.items()}
        B = Bp['neutron'] + Bp['photon'] + (tail if tail_as_background else 0)
        np.testing.assert_allclose(opt['S_peak'][k], S, rtol=1e-12, atol=1e-9)
        np.testing.assert_allclose(opt['S_tail'][k], tail, rtol=1e-12, atol=1e-9)
        np.testing.assert_allclose(opt['B'][k], B, rtol=1e-12, atol=1e-9)
        for p in background:
            np.testing.assert_allclose(opt['B_by_species'][p][k], Bp[p], rtol=1e-12, atol=1e-9)
        n_bkg = sum(((b['channel'] == k)[:, None] & (b['L'][:, None] >= T_grid)).sum(axis=0) for b in background.values())
        np.testing.assert_array_equal(opt['B_N'][k], n_bkg)
        if S[0] == 0:
            assert np.isnan(opt['T_opt'][k]) and opt['i_opt'][k] == len(T_grid) - 1
            continue
        with np.errstate(divide='ignore', invalid='ignore'):
            fom = S / np.sqrt(S + B) if objective == 'significance' else S / B
        fom = np.where((S >= 0.9 * S[0]) & (S > 0), np.nan_to_num(fom, nan=-1, posinf=1e300), -1)
        i = opt['i_opt'][k]
        assert fom[i] == pytest.approx(fom.max(), rel=1e-12) and opt['T_opt'][k] == T_grid[i]
        assert S[i] >= 0.9 * S[0]
        sel = peak & (hits['channel'] == k)   # peak_L: weighted median of the peak
        assert w[sel & (L < opt['peak_L'][k])].sum() <= w[sel].sum() / 2 <= w[sel & (L <= opt['peak_L'][k])].sum()
    assert np.isfinite(opt['T_opt'][[0, 2]]).all() and np.isnan(opt['T_opt'][[1, 3, 4]]).all()


def test_optimize_thresholds_options():
    h, hits, rays, background = _threshold_setup()
    opt = h.optimize_thresholds(hits, rays, 1e4, background)
    assert opt['objective'] == 'significance' and opt['min_peak_fraction'] == 0.95 and opt['tail_as_background']
    # the optimum keeps >= 95 % of the peak, and a lower fraction can only do as well or better
    assert np.all(opt['at_optimum']['frac'][[0, 2]] >= 0.95)
    loose = h.optimize_thresholds(hits, rays, 1e4, background, min_peak_fraction=0.5)
    k = [0, 2]
    assert np.all(loose['FOM'][k, loose['i_opt'][k]] >= opt['FOM'][k, opt['i_opt'][k]])
    # evaluate_thresholds: grid indices, or light thresholds rounded up to the grid
    at = h.evaluate_thresholds(opt, opt['i_opt'])
    np.testing.assert_array_equal(at['S'], opt['at_optimum']['S'])
    at_T = h.evaluate_thresholds(opt, np.nan_to_num(opt['T_opt'], nan=1e9))
    np.testing.assert_array_equal(at_T['S'], at['S'])
    one = h.evaluate_thresholds(opt, 4.71)
    i = np.searchsorted(opt['T_grid'], 4.71)
    assert np.all(one['T'] == opt['T_grid'][i]) and np.all(one['B'] == opt['B'][:, i])
    assert one['B_neutron'][0] + one['B_photon'][0] + one['tail'][0] == pytest.approx(one['B'][0])
    # the result agrees with counts_above_threshold at the optimum thresholds
    T = np.nan_to_num(opt['T_opt'], nan=1e9)
    c, _ = h.counts_above_threshold(hits, rays, T, 1e4)
    np.testing.assert_allclose(c, at['S'] + at['tail'], rtol=1e-12)
    # resolution: same seed reproduces, smeared light is used everywhere, and needs a resolution
    r1 = h.optimize_thresholds(hits, rays, 1e4, background, apply_resolution=True, seed=5)
    r2 = h.optimize_thresholds(hits, rays, 1e4, background, apply_resolution=True, seed=5)
    np.testing.assert_array_equal(r1['L_signal'], r2['L_signal'])
    assert not np.array_equal(r1['L_signal'], opt['L_signal'])
    assert not np.array_equal(r1['L_background']['photon'], background['photon']['L'])
    np.testing.assert_array_equal(opt['L_background']['photon'], background['photon']['L'])
    with pytest.raises(ValueError, match='no resolution'):
        Hodoscope(channels=BARS, reference_channel=2, wrap_thickness=WRAP_UM).optimize_thresholds(
            hits, rays, 1e4, background, apply_resolution=True)


@pytest.mark.parametrize('kwargs, message', [
    ({'objective': 'snr'}, 'objective'),
    ({'min_peak_fraction': 1.5}, 'min_peak_fraction'),
    ({'T_step': 0.0}, 'T_step'),
    ({'background_hits': {}}, 'at least one species'),
])
def test_optimize_thresholds_bad_arguments(kwargs, message):
    h, hits, rays, background = _threshold_setup()
    args = {'background_hits': background, **kwargs}
    with pytest.raises(ValueError, match=message):
        h.optimize_thresholds(hits, rays, 1e4, **args)


def test_resolution_needs_pulse_mode():
    with pytest.raises(ValueError, match='pulse mode'):
        Hodoscope(channels_left=2, channels_right=2, detector_width=10, detector_height=5,
                  detector_mode='current', resolution=RESOLUTION)


def test_energy_deposition_needs_pulse_mode():
    h = Hodoscope(channels=np.array([[-1.0, 5.0], [1.0, 0.0]]), detector_mode='current')
    with pytest.raises(ValueError, match='pulse mode'):
        h.compute_energy_deposition(np.array([_ray(0.0, 0.0, 14.0)]), E_REF, PROTON_MASS)


def test_current_mode_unchanged():
    edges = np.array([[-1.0, 5.0], [0.5, 6.0], [2.0, 0.0]])
    h = Hodoscope(channels=edges, detector_mode='current')
    assert h.detector_mode == 'current'
    np.testing.assert_allclose(h.channel_edges, [-0.01, 0.005, 0.02])
    np.testing.assert_allclose(h.channel_heights, [0.05, 0.06])
    assert not hasattr(h, 'bar_lo')
