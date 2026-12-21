from concurrent.futures import ProcessPoolExecutor

from numpy import array, allclose, linspace, pi, ones, isclose, gradient
from numpy.ma.core import arange

from MPR_Tools import SpectrumFitter, ballabio_model, PerformanceAnalyzer, ConversionFoil, Hodoscope, MPRSpectrometer


def test_well_posed_problem():
    energy_grid = arange(3)
    response_matrix = array([
        [1., 0., 0., 0.],
        [1., 1., 0., 0.],
        [1., 1., 1., 0.],
    ])
    model = lambda x: x*100
    
    answer = array([2, 6, 1])
    data = response_matrix.T @ model(answer)
    
    fitter = SpectrumFitter(energy_grid, response_matrix)
    result = fitter.fit_spectrum(model, array([1., 1., 1.]), data)
    
    assert allclose(result.params, answer, rtol=0.01)


def test_ill_posed_problem():
    energy_grid = arange(4)
    response_matrix = array([
        [0., 0., 0.],
        [1., 0., 0.],
        [1., 1., 0.],
        [1., 1., 1.],
    ])
    model = lambda x: x*100
    
    answer = array([2, 6, 1])
    data = response_matrix @ model(answer)
    
    try:
        fitter = SpectrumFitter(energy_grid, response_matrix)
        fitter.fit_spectrum(model, array([1., 1., 1., 1.]), data)
    except ValueError:
        pass
    else:
        raise AssertionError("this should have thrown an error")


def test_realistic_problem():
    import matplotlib.pyplot as plt
    
    # unset Nick's default plot parameters
    plt.rcParams['font.size'] = 12
    plt.rcParams['xtick.labelsize'] = 12
    plt.rcParams['ytick.labelsize'] = 12
    plt.rcParams['lines.linewidth'] = 1.5
    
    # instantiate the spectrometer
    spectrometer = MPRSpectrometer(
        ConversionFoil(
            foil_radius=1.00,
            thickness=250,
            aperture_distance=50,
            aperture_radius=1.25,
            foil_material="B",
            aperture_type="circ",
            geometric_factor=0.01/(4*pi),
        ),
        "tests/map_second_order.txt",
        14.0,
        12.0, 16.0,
        Hodoscope(
            detector_mode='current',
            channels_left=30,
            channels_right=30,
            detector_width=18,
            detector_height=10,
        ),
        run_directory="tests/output"
    )
    
    energies = linspace(12, 16, 41)
    
    # come up with an input spectrum
    model, _, param_names, param_bounds = ballabio_model(energies)
    true_parameters = array([1e10, 10., -0.4, 200., 0.01, 1.0])
    initial_guess = array([1e9, 3., 0., 100., 0.00, 1.0])
    spectrum = model(true_parameters)
    
    # calculate the data
    with ProcessPoolExecutor(max_workers=4) as executor:
        spectrometer.generate_monte_carlo_rays(
            energies, spectrum,
            num_recoil_particles=10_000,
            executor=executor,
        )
        spectrometer.apply_transfer_map(
            executor=executor,
        )
    data = spectrometer.bin_hodoscope_response(
        particle_yield=spectrum.sum(),
        add_noise=True,
    )[0]
    
    # generate a response matrix
    analyzer = PerformanceAnalyzer(spectrometer)
    with ProcessPoolExecutor(max_workers=4) as executor:
        response_matrix = analyzer.build_response_matrix(
            energies, executor=executor, num_recoils_per_energy=1000)["B"]
        
    background = ones(spectrometer.hodoscope.total_channels)
    
    # perform the fit
    fitter = SpectrumFitter(energies, response_matrix, background)
    result = fitter.fit_spectrum(
        model, initial_guess, data,
        param_names, param_bounds, true_parameters,
        use_global_optimizer=False)
    
    fig, axs = plt.subplots(nrows=2, ncols=1)
    
    axs[0].fill_between(result.energy_grid, result.spectrum - result.uncertainties, result.spectrum + result.uncertainties, alpha=0.3)
    axs[0].plot(result.energy_grid, result.spectrum, label="Inference")
    axs[0].plot(energies, spectrum, label="Ground truth")
    axs[0].plot(energies, model(initial_guess), "C0--", label="Initial guess")
    axs[0].legend()
    axs[0].set_xlabel("Incident energy (MeV)")
    axs[0].set_ylabel("Spectrum")
    
    axs[1].stairs(response_matrix.T @ result.spectrum, label="Reconstruction")
    axs[1].stairs(data, label="Measurement")
    axs[1].legend()
    axs[1].set_xlabel("Channel #")
    axs[1].set_ylabel("Counts")
    
    fig.tight_layout()
    fig.savefig("tests/output/figures/test_fitting.png")
    
    for i in range(len(true_parameters)):
        assert isclose(result.params[i], true_parameters[i], atol=3*result.param_uncertainties[i])
