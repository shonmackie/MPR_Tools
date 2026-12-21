from numpy import all, random, isclose, ndarray, array, radians, arcsin

from MPR_Tools import MPRSpectrometer, ConversionFoil, Hodoscope
from MPR_Tools.core.spectrometer import ray_cylinder_intersection


def test_perfect_map():
    rng = random.default_rng(seed=0)
    input_rays = rng.normal(size=(100, 8))
    output_rays = apply_transfer_map(input_rays, "tests/map_identity.txt")
    assert all(isclose(output_rays[:, :6], input_rays[:, :6]))
    assert all(isclose(output_rays[:, 6], input_rays[:, 7]))
    

def test_first_order_map():
    input_rays = array([
        [0, 0, 0, 0, 0, 0, 14, 1],    # central ray
        [0.1, 0, 0, 0, 0, 0, 14, 1],  # x-perturbation
        [0, 0.1, 0, 0, 0, 0, 14, 1],  # a-perturbation
        [0, 0, 0.1, 0, 0, 0, 14, 1],  # y-perturbation
        [0, 0, 0, 0.1, 0, 0, 14, 1],  # b-perturbation
        [0, 0, 0, 0, 1e-8, 0, 14, 1], # t-perturbation
        [0, 0, 0, 0, 0, 0.1, 14, 1],  # dE-perturbation
        [0.1, 0.1, 0, 0, 0, 0, 14, 1],  # combined x- and a-perturbation
    ])
    output_rays = apply_transfer_map(input_rays, "tests/map_first_order.txt")
    expected_output_rays = array([
        [0, 0, 0, 0, 0, 0, 1],        # central ray
        [-0.1, -0.2, 0, 0, 0, 0, 1],  # x-perturbation
        [0, -0.1, 0, 0, 0, 0, 1],     # a-perturbation
        [0, 0, 0.1, 0, 0, 0, 1],      # y-perturbation
        [0, 0, 0.02, 0.1, 0, 0, 1],   # b-perturbation
        [0, 0, 0, 0, 1e-8, 0, 1],  # t-perturbation
        [0.05, 0, 0, 0, -1e-7, 0.1, 1],  # dE-perturbation
        [-0.1, -0.3, 0, 0, 0, 0, 1],  # combined x- and a-perturbation
    ])
    assert all(isclose(output_rays, expected_output_rays, rtol=1e-3))


def test_second_order_map():
    input_rays = array([
        [0.1, 0, 0, 0, 0, 0, 14, 1],
    ])
    output_rays = apply_transfer_map(input_rays, "tests/map_second_order.txt")
    expected_output_rays = array([
        [-0.2, -0.4, 0, 0, 0, 0, 1],  # n.b. the second order coefficients are not second derivatives.  so it goes like (x|xx)*x^2, not like 1/2! (x|xx)*x^2.
    ])
    assert all(isclose(output_rays, expected_output_rays))


def test_shifted_detector():
    input_rays = array([
        [0, 0, 0, 0, 0, 0, 1],  # central ray
        [.10, 0, 0, 0, 0, 0, 1],  # x-perturbation
        [0, 9/41, 0, 0, 0, 0, 1],  # a-perturbation (I'm using 9/41 because 9-40-41 is a pythagorean triple)
        [0, 0, .10, 0, 0, 0, 1],  # y-perturbation
        [0, 0, 0, 9/41, 0, 0, 1],  # b-perturbation
        [0, 0, 0, 0, 1.00, 0, 1],  # tau-perturbation
        [0, 0, 0, 0, 0, 0.1, 1],  # dE-perturbation
    ])
    output_rays = ray_cylinder_intersection(
        input_rays, +.40, 0, 0,  # making the path length 40 cm so that the diagonal path length is 41 cm
        reference_energy=10,
        particle_mass=1e-7,
    )
    expected_output_rays = array([
        [0, 0, 0, 0, -.40, 0, 1],  # central ray experiences longer time-of-flight (remember that longer is negative because we're using COSY's stupid system)
        [.10, 0, 0, 0, -.40, 0, 1],  # x-perturbation is transferred to the new plane
        [.09, 9/41, 0, 0, -.41, 0, 1],  # a-perturbation causes displacement in x and an even longer time-of-flight
        [0, 0, 0.1, 0, -.40, 0, 1],  # y-perturbation is transferred to the new plane
        [0, 0, 0.09, 9/41, -.41, 0, 1],  # b-perturbation causes displacement in y and a longer time-of-flight
        [0, 0, 0, 0, .60, 0, 1],  # tau-perturbation just translates in time
        [0, 0, 0, 0, -.40 + 2e-18, 0.1, 1],  # dE doesn't really change time-of-flight because it's fully relativistic
    ])
    assert all(isclose(output_rays, expected_output_rays))
    
    
def test_tilted_detector():
    input_rays = array([
        [0, 0, 0, 0, 0, 0, 1],  # central ray
        [.04, 5/13, 0, 0, 0, 0, 1],  # positive x-displacement, and angled slightly along the detector (using 5/13 because 5-12-13 is a pythagorean triple)
        [-.04, 5/13, 0, 0, 0, 0, 1],  # negative x-displacement, and angled slightly along the detector
        [0, 0, .10, 0, 0, 0, 1],  # y-perturbation has no effect since the tilt is about the y-axis
    ])
    output_rays = ray_cylinder_intersection(
        input_rays, 0, radians(53.130102), 0,  # this is the big 3-4-5 angle
        reference_energy=10,
        particle_mass=1e-7,
    )
    expected_output_rays = array([
        [0, 4/5, 0, 0, 0, 0, 1],  # central ray hits with a different angle of incidence
        [.15, 63/65, 0, 0, -.13, 0, 1],  # the ray has to go farther (remember that farther is negative because we're using COSY's stupid system), and has a much steeper angle of incidence
        [-.15, 63/65, 0, 0, .13, 0, 1],  # the ray has to backtrack (remember that backwards is positive because we're using COSY's stupid system), and has a much steeper angle of incidence
        [0, 4/5, .10, 0, 0, 0, 1],  # y-perturbation has no effect since the tilt is about the y-axis
    ])
    assert all(isclose(output_rays, expected_output_rays))


def test_curved_detector():
    input_rays = array([
        [0, 0, 0, 0, 0, 0, 1],  # central ray
        [.09, 0, 0, 0, 0, 0, 1],  # x-perturbation
        [0, 9/41, 0, 0, 0, 0, 1],  # a-perturbation
        [0, 0, .10, 0, 0, 0, 1],  # y-perturbation
    ])
    output_rays = ray_cylinder_intersection(
        input_rays, .41, 0, -1/.41,  # an arc of radius 41 cm centered on the origin
        reference_energy=10,
        particle_mass=1e-7,
    )
    expected_output_rays = array([
        [0, 0, 0, 0, -.41, 0, 1],  # central ray experiences a longer time-of-flight (remember that longer is negative because we're using COSY's stupid system)
        [.41*arcsin(9/41), -9/41, 0, 0, -.40, 0, 1],  # offset ray hits detector slightly sooner and has slightly skewed incidence
        [.41*arcsin(9/41), 0, 0, 0, -.41, 0, 1],  # this is a radius so it has the same time-of-flight and incidence angle
        [0, 0, .10, 0, -.41, 0, 1],  # y-perturbation has no effect since the bend is about the y-axis
    ])
    assert all(isclose(output_rays, expected_output_rays))


def test_slightly_curved_detector():
    input_rays = array([
        [0, 0, 0, 0, 0, 0, 1],  # central ray
        [.10, 0, 0, 0, 0, 0, 1],  # x-perturbation
    ])
    output_rays = ray_cylinder_intersection(
        input_rays, 0, 0, -1e-20,  # an arc with such a slight curvature that it could conceivably cause roundoff problems
        reference_energy=10,
        particle_mass=1e-7,
    )
    expected_output_rays = array([
        [0, 0, 0, 0, 0, 0, 1],
        [.10, -1e-22, 0, 0, 5e-23, 0, 1],  # don't worry about the fact that the tolerance is too coarse to catch this, because I don't care if it actually has roundoff problems or not; I just care that it doesn't freak out.
    ])
    assert all(isclose(output_rays, expected_output_rays))


def test_first_order_map_plus_tilted_detector():
    input_rays = array([
        [0, 0, 0, 0, 0, 0, 14, 1],  # central ray
        [.04, 5/13, 0, 0, 0, 0, 14, 1],  # positive x-displacement, and angled slightly along the detector (using 5/13 because 5-12-13 is a pythagorean triple)
        [0, 0, 0, 0, 1e-8, 0, 14, 1],  # t-perturbation
    ])
    output_rays = apply_transfer_map(
        input_rays,
        "tests/map_identity.txt",
        tilt_angle=53.130102)
    expected_output_rays = array([
        [0, 4/5, 0, 0, 0, 0, 1],  # central ray hits with a different angle of incidence
        [.15, 63/65, 0, 0, 1.3e-8, 0, 1],  # the ray takes longer, and has a much steeper angle of incidence
        [0, 4/5, 0, 0, 1e-8, 0, 1],
    ])
    assert all(isclose(output_rays, expected_output_rays, rtol=1e-3))


def apply_transfer_map(input_beam: ndarray, transfer_map_path: str, tilt_angle=0.):
    spectrometer = MPRSpectrometer(
        conversion_foil=ConversionFoil(1, 1, 10, 1),
        reference_energy=0.5218,  # this proton travels at exactly 10^7 m/s (gamma = 1.0006)
        min_energy=0.4, max_energy=0.6,
        transfer_map_path=transfer_map_path,
        hodoscope=Hodoscope(array([[-50, 1], [50, 1]]), tilt_angle=tilt_angle, detector_mode='current'),
    )
    spectrometer.input_beam = input_beam
    spectrometer.apply_transfer_map(executor=None, max_workers=1, save_beam=False)
    return spectrometer.output_beam
