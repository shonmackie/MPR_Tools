"""Tests for the pulse-mode Hodoscope geometry and material tables."""
import numpy as np
import pytest

from MPR_Tools import Hodoscope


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
