"""End-to-end test of the pulse-mode response through MPRSpectrometer and SpectrometerPlotter."""
import os
from concurrent.futures.process import ProcessPoolExecutor

import numpy as np
import pytest

from MPR_Tools import MPRSpectrometer, ConversionFoil, Hodoscope, SpectrometerPlotter


def _spectrometer(run_directory):
    bars = np.tile([0.2, 10.0, 0.36], (40, 1))  # 2 mm wide, 10 cm high, 3.6 mm thick
    return MPRSpectrometer(
        ConversionFoil(foil_radius=0.5, thickness=10, aperture_distance=100, aperture_radius=0.5,
                       foil_material='CH2', aperture_type='circ'),
        'tests/map_ideal.txt',  # dispersion = 1 cm/MeV
        10.0,
        10.0, 18.0,
        Hodoscope(channels=bars, reference_channel=0, wrap_thickness=12.7),
        run_directory=str(run_directory),
    )


def test_pulse_response_and_plots(tmp_path):
    spectrometer = _spectrometer(tmp_path)
    energies = np.linspace(10.0, 18.0, 9)
    with ProcessPoolExecutor(max_workers=4) as executor:
        spectrometer.generate_monte_carlo_rays(
            incident_energies=energies, probability_distribution=np.ones_like(energies),
            num_recoil_particles=5_000, continuous_energy_sampling=True, executor=executor)
    spectrometer.apply_transfer_map(save_beam=False)

    plotter = SpectrometerPlotter(spectrometer)
    with pytest.raises(ValueError, match='compute_pulse_response'):
        plotter.plot_loss_fractions()

    yield_ = 1e12
    response = spectrometer.compute_pulse_response(particle_yield=yield_, thresholds=2.0)
    assert spectrometer.pulse_response is response
    assert response['recoil_particle_yield'] == pytest.approx(yield_ * spectrometer.beam_efficiency)
    spectra, counts = response['spectra'], response['counts']
    assert spectra.shape == (40, len(response['bin_edges']) - 1)
    assert np.all(counts <= spectra.sum(axis=1) + 1e-9) and counts.sum() > 0
    assert np.all(response['spectra_secondary'] <= spectra + 1e-9)
    assert set(response['fractions']) >= {'f_VL', 'f_CT', 'f_Al'}

    # primary events (no threshold) agree with the current-mode count of the same beam, less the few protons
    # lost in the wrap
    hod = spectrometer.hodoscope
    primary, _ = hod.counts_above_threshold(response['hits'], response['rays'], 0.0,
                                            response['recoil_particle_yield'], hit_type='primary')
    current, _, _ = spectrometer.bin_hodoscope_response(particle_yield=yield_)
    assert 0.97 < primary.sum() / current.sum() <= 1.0

    # plots: one channel, all channels in a subdirectory, and the loss fractions
    busiest = int(np.argmax(spectra.sum(axis=1)))
    plotter.plot_pulse_height_spectra(channels=busiest)
    assert os.path.exists(f'{spectrometer.figure_directory}/pulse_height_spectrum_ch{busiest:02d}.png')
    plotter.plot_pulse_height_spectra(thresholds=np.full(40, 3.0))
    files = os.listdir(f'{spectrometer.figure_directory}/pulse_height_spectra')
    assert len(files) == int(np.sum(spectra.sum(axis=1) > 0)) and f'channel_{busiest:02d}.png' in files
    plotter.plot_loss_fractions()
    assert os.path.exists(f'{spectrometer.figure_directory}/loss_fractions.png')
    with pytest.raises(ValueError, match='does not exist'):
        plotter.plot_pulse_height_spectra(channels=40)


def test_signal_to_background_and_plots(tmp_path):
    from MPR_Tools import PulseBackground
    spectrometer = _spectrometer(tmp_path)
    hod = spectrometer.hodoscope
    hod.resolution = Hodoscope._check_resolution({'alpha': 0.0454, 'beta': 0.1572})
    energies = np.linspace(10.0, 18.0, 9)
    with ProcessPoolExecutor(max_workers=4) as executor:
        spectrometer.generate_monte_carlo_rays(
            incident_energies=energies, probability_distribution=np.ones_like(energies),
            num_recoil_particles=3_000, continuous_energy_sampling=True, executor=executor)
    spectrometer.apply_transfer_map(save_beam=False)
    background = PulseBackground(hod, *(f'MPR_Tools/data/background/spectrum_unshielded_{p}.csv'
                                        for p in ('neutron', 'photon')))
    plotter = SpectrometerPlotter(spectrometer)
    with pytest.raises(ValueError, match='compute_pulse_response'):
        spectrometer.compute_signal_to_background(background)
    with pytest.raises(ValueError, match='compute_signal_to_background'):
        plotter.plot_threshold_optimization()

    rate = 1e12
    sb = spectrometer.compute_signal_to_background(background, particle_yield=rate, n_events=50_000, seed=1,
                                                   reference_threshold=4.7)
    assert spectrometer.signal_to_background is sb and spectrometer.pulse_response is not None
    # the same as the Hodoscope calls it wraps
    hits, _ = background.simulate(n_events=50_000, seed=1)
    r = spectrometer.pulse_response
    direct = hod.optimize_thresholds(r['hits'], r['rays'], r['recoil_particle_yield'], hits)
    np.testing.assert_array_equal(sb['T_opt'], direct['T_opt'])
    np.testing.assert_array_equal(sb['B'], direct['B'])
    assert sb['objective'] == 'significance' and sb['min_peak_fraction'] == 0.95
    ch = sb['signal_channels']
    assert len(ch) > 0 and np.all(np.isfinite(sb['T_opt'][ch]))
    assert sb['total']['S'] == pytest.approx(sb['at_optimum']['S'][ch].sum())
    assert sb['total']['SB'] == pytest.approx(sb['total']['S'] / sb['total']['B'])
    np.testing.assert_array_equal(sb['at_reference']['T'], sb['T_grid'][np.searchsorted(sb['T_grid'], 4.7 - 1e-9)])
    # pre-simulated hits give the same result; the stored pulse response is used without particle_yield
    again = spectrometer.compute_signal_to_background(hits, reference_threshold=4.7)
    np.testing.assert_array_equal(again['T_opt'], sb['T_opt'])
    # resolution
    smeared = spectrometer.compute_signal_to_background(hits, apply_resolution=True, seed=2)
    assert smeared['apply_resolution'] and smeared['at_reference'] is None and 'SB_reference' not in smeared['total']
    assert not np.array_equal(smeared['L_signal'], again['L_signal'])
    other = Hodoscope(channels=np.tile([0.2, 10.0, 0.36], (40, 1)), reference_channel=0)
    with pytest.raises(ValueError, match="spectrometer's hodoscope"):
        spectrometer.compute_signal_to_background(PulseBackground(other, ([14.0], [14.1], [1.0])))

    # plots, with and without the background overlay
    spectrometer.compute_signal_to_background(hits, reference_threshold=4.7)
    busiest = int(ch[np.argmax(sb['S_peak'][ch, 0])])
    plotter.plot_pulse_height_spectra(channels=busiest)
    assert os.path.exists(f'{spectrometer.figure_directory}/pulse_height_spectrum_ch{busiest:02d}.png')
    plotter.plot_pulse_height_spectra(channels=[busiest], show_background=False)
    plotter.plot_pulse_height_spectra(thresholds=3.0)
    plotter.plot_threshold_optimization()
    assert os.path.exists(f'{spectrometer.figure_directory}/threshold_optimization.png')


def test_pulse_response_needs_pulse_mode(tmp_path):
    spectrometer = MPRSpectrometer(
        ConversionFoil(foil_radius=0.5, thickness=10, aperture_distance=100, aperture_radius=0.5,
                       foil_material='CH2', aperture_type='circ'),
        'tests/map_ideal.txt', 10.0, 10.0, 18.0,
        Hodoscope(channels=np.array([[-1.0, 5.0], [1.0, 0.0]]), detector_mode='current'),
        run_directory=str(tmp_path),
    )
    with pytest.raises(ValueError, match='pulse-mode hodoscope'):
        spectrometer.compute_pulse_response()
