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
