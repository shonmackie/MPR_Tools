import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from numpy import random, pi, isclose, empty, degrees, log, exp, hypot, median, array

from MPR_Tools import ConversionFoil
from MPR_Tools.core.matter_interactions import Interaction, GenericInteraction, ElasticScattering, ComptonScattering, \
    PairProduction, ContinuousProbabilityDistribution

os.makedirs('tests/output/figures', exist_ok=True)


def test_nC12_scatter():
    carbon_scatter = GenericInteraction(
        name='(n,C12)',
        target_density=1,
        cross_section_path=Path('MPR_Tools/data/nC12_crosssection.txt'),
    )
    
    assert isclose(carbon_scatter.get_cross_section(14.0), 0.819214e-28, rtol=1e-9, atol=0)
    
    assert carbon_scatter.recoil_particle == None


def test_np_scatter():
    proton_scatter = ElasticScattering(
        name='(n,p)',
        recoil_particle='proton',
        target_density=1,
        particle_mass=1.007,
        cross_section_path=Path('MPR_Tools/data/np_crosssection.txt'),
        differential_xs_path=Path('MPR_Tools/data/np_diffxs.txt'),
    )
    
    assert isclose(proton_scatter.get_cross_section(14.0), 0.687562e-28, rtol=1e-9, atol=0)
    
    assert isclose(proton_scatter.get_incident_energy(14.0), 14.0, atol=0.01)
    
    angles, energies = generate_recoil_particles(proton_scatter, 14.0)
    assert all((angles >= 0) & (angles <= pi/2))
    assert all((energies >= 0) & (energies <= 14))
    
    assert proton_scatter.recoil_particle == "proton"
    
    plt.figure()
    plt.hist(energies, density=True, bins=50)
    plt.xlabel("Proton energy (MeV)")
    plt.ylabel("Proton spectrum (MeV^-1)")
    plt.title(f"Knock-on proton spectrum from 14 MeV neutrons")
    plt.tight_layout()
    plt.savefig("tests/output/figures/test_np_cross_section.png")
    plt.close()


def test_nd_scatter():
    deuteron_scatter = ElasticScattering(
        name='(n,d)',
        recoil_particle='deuteron',
        target_density=1,
        particle_mass=2.014,
        cross_section_path=Path('MPR_Tools/data/nd_crosssection.txt'),
        differential_xs_path=Path('MPR_Tools/data/nd_diffxs.txt'),
    )
    
    assert isclose(deuteron_scatter.get_cross_section(14.0), 0.6435662e-28, rtol=1e-9, atol=0)
    
    assert isclose(deuteron_scatter.get_incident_energy(12.444), 14.0, atol=0.01)
    
    angles, energies = generate_recoil_particles(deuteron_scatter, 14.0)
    assert all((angles >= 0) & (angles <= pi/2))
    assert all((energies >= 0) & (energies <= 12.5))
    
    assert deuteron_scatter.recoil_particle == "deuteron"
    
    plt.figure()
    plt.hist(energies, density=True, bins=50)
    plt.xlabel("Deuteron energy (MeV)")
    plt.ylabel("Deuteron spectrum (MeV^-1)")
    plt.title(f"Knock-on deuteron spectrum from 14 MeV neutrons")
    plt.tight_layout()
    plt.savefig("tests/output/figures/test_nd_cross_section.png")
    plt.close()


def test_compton_scatter():
    compton_scatter = ComptonScattering(
        target_density=1,
    )
    
    assert isclose(compton_scatter.get_cross_section(16.7), 0.0348e-28, rtol=0.05, atol=0)  # 3.5 mb is from the exact Klein-Nishina formula
    
    assert isclose(compton_scatter.get_incident_energy(16.45), 16.7, atol=0.01)
    
    angles, energies = generate_recoil_particles(compton_scatter, 16.7)
    assert all((angles >= 0) & (angles <= pi/2))
    assert all((energies >= 0) & (energies <= 16.45))
    
    assert compton_scatter.recoil_particle == "electron"
    
    plt.figure()
    plt.hist(degrees(angles), density=True, bins=100)
    plt.xlabel("Electron scattering angle (degrees)")
    plt.ylabel("Electron distribution (degrees^-1)")
    plt.title(f"{compton_scatter.name} electron distribution from 16.7 MeV photons")
    plt.tight_layout()
    plt.savefig("tests/output/figures/test_compton_cross_section.png")
    plt.close()


def test_klein_nishina_total():
    from numpy import linspace, trapezoid, sin, cos
    from MPR_Tools.config.constants import CLASSICAL_ELECTRON_RADIUS as r_e, ELECTRON_REST_ENERGY

    # Thomson limit and textbook values (barn = 1e-28 m^2)
    assert isclose(ComptonScattering.klein_nishina_cross_section(1e-6), 0.66524e-28, rtol=1e-4, atol=0)
    assert isclose(ComptonScattering.klein_nishina_cross_section(1.0), 0.2112e-28, rtol=1e-3, atol=0)
    assert isclose(ComptonScattering.klein_nishina_cross_section(10.0), 0.05099e-28, rtol=1e-3, atol=0)
    # continuous across the switch to the low-energy series
    k_switch = 1e-3 * ELECTRON_REST_ENERGY
    assert isclose(ComptonScattering.klein_nishina_cross_section(k_switch * 0.999),
                   ComptonScattering.klein_nishina_cross_section(k_switch * 1.001), rtol=1e-5, atol=0)
    # agrees with numerical integration of the Klein-Nishina dsigma/dOmega over all angles
    theta = linspace(0, pi, 20001)
    for E in [0.1, 0.5, 2.0, 14.0]:
        P = 1 / (1 + E / ELECTRON_REST_ENERGY * (1 - cos(theta)))
        dsigma = 0.5 * r_e**2 * P**2 * (P + 1 / P - sin(theta)**2)
        numeric = trapezoid(dsigma * 2 * pi * sin(theta), theta)
        assert isclose(ComptonScattering.klein_nishina_cross_section(E), numeric, rtol=1e-6, atol=0)
    # macroscopic version scales with the electron density
    assert isclose(ComptonScattering(target_density=3.5e29).get_total_cross_section_exact(1.0),
                   0.2112e-28 * 3.5e29, rtol=1e-3, atol=0)


def test_pair_production():
    pair_production = PairProduction(
        target_density=1,
        charge=5,
    )
    
    assert isclose(pair_production.get_cross_section(16.7), 0.07438e-28, rtol=0.05, atol=0)  # 74 mb is from NIST's XCOM database
    
    angles, energies = generate_recoil_particles(pair_production, 16.7)
    assert all((angles >= 0) & (angles <= pi))
    assert all((energies >= 0) & (energies <= 15.7))
    
    assert pair_production.recoil_particle == "electron"
    
    plt.figure()
    plt.hist(energies, density=True, bins=50)
    plt.xlabel("Electron energy (MeV)")
    plt.ylabel("Electron spectrum (MeV^-1)")
    plt.title(f"{pair_production.name} electron spectrum from 16.7 MeV photons")
    plt.tight_layout()
    plt.savefig("tests/output/figures/test_pair_production_cross_section.png")
    plt.close()


def test_z_sampling():
    foil = ConversionFoil(
        foil_radius=1.5,
        thickness=50,
        aperture_distance=50,
        aperture_radius=1.5,
        foil_material='B',
    )
    foil.max_angle = pi/2  # disable the angle limiting for this test
    
    rng = random.default_rng(0)
    dirac_delta = ContinuousProbabilityDistribution(array([-1e-20, 1e-20]), array([1, 1]))
    N = 10000
    x, y, z0, theta, phi = empty(N), empty(N), empty(N), empty(N), empty(N)
    for i in range(N):
        x[i], y[i], z0[i], theta[i], phi[i] = foil._sample_scattered_ray(
            rng,
            dirac_delta,
            attenuation=1/20e-6,
        )
    
    theoretical_median = -50e-6 - 20e-6*log(0.5 + 0.5*exp(-50/20))
    assert all(hypot(x, y) <= 1.5e-2)
    assert all((z0 >= -50e-6) & (z0 <= 0e-6))
    assert isclose(median(z0), theoretical_median, atol=3*0.2e-6, rtol=0)  # the std is about 20 um, so random error is about 0.2 um
    
    plt.figure()
    plt.hist2d(x/1e-2, y/1e-2, bins=20)
    plt.axis("square")
    plt.xlabel("x (cm)")
    plt.ylabel("y (cm)")
    plt.title("Recoil distribution (1.5 cm radius foil)")
    plt.tight_layout()
    plt.savefig("tests/output/figures/test_foil_xy_distribution.png")
    plt.close()
    
    plt.figure()
    plt.hist(z0/1e-6, density=True, bins=50)
    plt.xlabel("z (um)")
    plt.ylabel("Distribution (um^-1)")
    plt.title("Recoil distribution (20 um attenuation depth)")
    plt.tight_layout()
    plt.savefig("tests/output/figures/test_foil_z_distribution.png")
    plt.close()


def generate_recoil_particles(interaction: Interaction, incident_energy: float, num_particles=10000):
    rng = random.default_rng(0)
    angle_distribution = interaction.get_angle_distribution(incident_energy)
    angles = empty(num_particles)
    energies = empty(num_particles)
    for i in range(num_particles):
        angles[i] = angle_distribution.draw(rng=rng)
        energies[i] = interaction.get_recoil_energy(
            incident_energy, angles[i], rng=rng)
    return angles, energies
