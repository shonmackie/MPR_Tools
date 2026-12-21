"""Tests for the scintillator proton light output (Ngo et al., NIM A 1051 (2023) 168216)."""
import warnings

import numpy as np
import pytest

from MPR_Tools import Hodoscope, proton_light_output, segment_light_output
from MPR_Tools.core.light_output import light_output_gradient

# Ngo et al. 2023, Table A.1: measured EJ-276 proton light output [MeVee] and uncertainty
E_MEAS = np.array([1.59, 1.79, 1.99, 2.19, 2.50, 2.65, 3.00, 4.00, 5.00,
                   14.8, 15.5, 16.0, 16.5, 17.0, 17.5, 18.0, 18.5, 19.0])
L_MEAS = np.array([0.239, 0.289, 0.338, 0.393, 0.489, 0.528, 0.679, 1.01, 1.47,
                   7.53, 7.87, 8.27, 8.66, 9.07, 9.51, 9.93, 10.3, 10.7])
L_MEAS_ERR = np.array([0.051] * 7 + [0.05] * 2 + [0.09, 0.10, 0.10, 0.10, 0.11, 0.11, 0.12, 0.1, 0.1])


def test_fit_reproduces_measurements():
    L, sigma = proton_light_output(E_MEAS, return_sigma=True)
    assert np.all(np.abs(L - L_MEAS) < 3 * L_MEAS_ERR)
    # sigma is clipped to 0 near 2.2 MeV, where the rounded published covariance gives a variance just below 0
    assert np.all(sigma >= 0) and np.all(sigma < L_MEAS_ERR)


def test_functional_form():
    a, b, c = 0.73, 3.5, 0.20
    E = np.linspace(0, 20, 11)
    np.testing.assert_allclose(proton_light_output(E, warn_range=False), a * E - b * (1 - np.exp(-c * E)))
    assert proton_light_output(0.0, warn_range=False) == 0.0


def test_gradient_matches_finite_differences():
    from MPR_Tools.config import constants
    E = np.array([1.0, 5.0, 14.0])
    lof = constants.SCINTILLATOR_MATERIALS['EJ276D']['proton_light_output']
    params = lof['params']
    g = light_output_gradient(E)
    for i in range(3):
        h = 1e-6
        up, down = list(params), list(params)
        up[i] += h; down[i] -= h
        a1, b1, c1 = up; a0, b0, c0 = down
        fd = ((a1 * E - b1 * (1 - np.exp(-c1 * E))) - (a0 * E - b0 * (1 - np.exp(-c0 * E)))) / (2 * h)
        np.testing.assert_allclose(g[i], fd, rtol=1e-6)


def test_segment_light():
    # a stopping proton gives the full light output
    E = np.array([2.0, 8.0, 14.0])
    np.testing.assert_allclose(segment_light_output(E, E), proton_light_output(E, warn_range=False))
    # a partial deposit gives L(E_enter) - L(E_exit), more than L(E_dep)
    L = segment_light_output(14.0, 4.4)
    assert L == pytest.approx(proton_light_output(14.0) - proton_light_output(9.6))
    assert L > proton_light_output(4.4)
    # values from the SBR notebook prototype (step 1f)
    np.testing.assert_allclose(segment_light_output([14.0, 14.0, 2.0], [4.4, 2.0, 2.0]),
                               [2.912, 1.355, 0.306], atol=5e-4)
    # sigma of a full deposit is the same as for proton_light_output
    _, s_seg = segment_light_output(E, E, return_sigma=True)
    _, s_full = proton_light_output(E, return_sigma=True)
    np.testing.assert_allclose(s_seg, s_full)


def test_range_warning_and_errors():
    with pytest.warns(UserWarning, match='outside the range'):
        proton_light_output([0.5, 5.0])
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        proton_light_output([0.0, 1.5, 19.0])  # zeros are ignored; inside the range
    with pytest.raises(ValueError, match='non-negative'):
        proton_light_output(-1.0)
    with pytest.raises(ValueError, match='No proton light output'):
        proton_light_output(5.0, material='NaI')


def test_hodoscope_light_output():
    bars = np.array([[2.0, 7.0, 0.36], [2.0, 7.0, 0.36]])
    h = Hodoscope(channels=bars, reference_channel=0, wrap_thickness=12.7)
    E_enter, E_dep = np.array([14.0, 14.0]), np.array([14.0, 3.0])
    np.testing.assert_array_equal(h.light_output(E_enter, E_dep), segment_light_output(E_enter, E_dep))
    L, s = h.light_output(E_enter, E_dep, return_sigma=True)
    assert L.shape == s.shape == (2,)
    h_current = Hodoscope(channels=np.array([[-1.0, 5.0], [1.0, 0.0]]), detector_mode='current')
    with pytest.raises(ValueError, match='pulse mode'):
        h_current.light_output(E_enter, E_dep)
