"""Physical constants and default parameters."""

# Physical constants
AVOGADRO = 6.022e23
NEUTRON_MASS = 1.00867  # amu
ELECTRON_REST_ENERGY = 0.510999  # MeV
CLASSICAL_ELECTRON_RADIUS = 2.81794032e-15  # m
FINE_STRUCTURE_CONSTANT = 1/137.035999
LIGHT_SPEED = 2.99792458e8  # m/s
MASS_TO_MEV = 931.494  # MeV/amu

# Material properties
FOIL_MATERIALS = {
    'CH2': {
        'density': 0.98,  # g/cm^3
        'molecular_weight': 14.0266,  # g/mol
        'particle_mass': 1.00728,  # amu
        'ion_stopping_power': 'CH2srimdata.txt',
        'electron_stopping_power': 'CH2_estar.txt',
        'interactions': [
            {
                'type': 'elastic_scattering',
                'incident_particle': 'neutron',
                'recoil_particle': 'proton',
                'target_abundance': 2,
                'total_cross_section': 'np_crosssection.txt',
                'diff_cross_section': 'np_diffxs.txt'
            },
            {
                'type': 'generic',
                'incident_particle': 'neutron',
                'name': '(n,C12) elastic',
                'target_abundance': 1,
                'total_cross_section': 'nC12_crosssection.txt',
            },
            {
                'type': 'compton_scattering',
                'incident_particle': 'photon',
                'recoil_particle': 'electron',
                'target_abundance': 8,
            },
            {
                'type': 'pair_production',
                'incident_particle': 'photon',
                'recoil_particle': 'electron',
                'target_abundance': 1,
                'target_charge': 6,
            },
            {
                'type': 'pair_production',
                'incident_particle': 'photon',
                'recoil_particle': 'electron',
                'target_abundance': 2,
                'target_charge': 1,
            },
        ]
    },
    'CD2': {
        'density': 1.131,  # g/cm^3
        'molecular_weight': 16.0395,  # g/mol
        'particle_mass': 2.0136,  # amu
        'ion_stopping_power': 'CD2srimdata.txt',
        'electron_stopping_power': 'CD2_estar.txt',
        'interactions': [
            {
                'type': 'elastic_scattering',
                'incident_particle': 'neutron',
                'recoil_particle': 'deuteron',
                'target_abundance': 2,
                'total_cross_section': 'nd_crosssection.txt',
                'diff_cross_section': 'nd_diffxs.txt'
            },
            {
                'type': 'generic',
                'incident_particle': 'neutron',
                'recoil_particle': 'deuteron',
                'name': '(n,C12)',
                'target_abundance': 1,
                'total_cross_section': 'nC12_crosssection.txt',
            },
            {
                'type': 'compton_scattering',
                'incident_particle': 'photon',
                'recoil_particle': 'electron',
                'target_abundance': 8,
            },
            {
                'type': 'pair_production',
                'incident_particle': 'photon',
                'recoil_particle': 'electron',
                'target_abundance': 1,
                'target_charge': 6,
            },
            {
                'type': 'pair_production',
                'incident_particle': 'photon',
                'recoil_particle': 'electron',
                'target_abundance': 2,
                'target_charge': 1,
            },
        ]
    },
    'LiH': {
        'density': 0.78,  # g/cm^3
        'molecular_weight': 7.95,  # g/mol
        'particle_mass': 5.4858e-4,  # amu
        'electron_stopping_power': 'LiH_estar.txt',
        'interactions': [
            {
                'type': 'compton_scattering',
                'incident_particle': 'photon',
                'recoil_particle': 'electron',
                'target_abundance': 4,
            },
            {
                'type': 'pair_production',
                'incident_particle': 'photon',
                'recoil_particle': 'electron',
                'target_abundance': 1,
                'target_charge': 1,
            },
            {
                'type': 'pair_production',
                'incident_particle': 'photon',
                'recoil_particle': 'electron',
                'target_abundance': 1,
                'target_charge': 3,
            },
        ]
    },
    'Be': {
        'density': 1.845,  # g/cm^3
        'molecular_weight': 9.0122,  # g/mol
        'particle_mass': 5.4858e-4,  # amu
        'electron_stopping_power': 'Be_estar.txt',
        'interactions': [
            {
                'type': 'compton_scattering',
                'incident_particle': 'photon',
                'recoil_particle': 'electron',
                'target_abundance': 4,
            },
            {
                'type': 'pair_production',
                'incident_particle': 'photon',
                'recoil_particle': 'electron',
                'target_abundance': 1,
                'target_charge': 4,
            },
        ]
    },
    'B': {
        'density': 2.35,  # g/cm^3
        'molecular_weight': 10.81,  # g/mol
        'particle_mass': 5.4858e-4,  # amu
        'electron_stopping_power': 'B_estar.txt',
        'interactions': [
            {
                'type': 'compton_scattering',
                'incident_particle': 'photon',
                'recoil_particle': 'electron',
                'target_abundance': 5,
            },
            {
                'type': 'pair_production',
                'incident_particle': 'photon',
                'recoil_particle': 'electron',
                'target_abundance': 1,
                'target_charge': 5,
            },
        ]
    },
}

# Pulse-mode hodoscope materials.  ion_stopping_power is a SRIM proton table in data/
# (same format as CH2srimdata.txt: E[MeV], electronic and nuclear -dE/dx [MeV/mm]).
SCINTILLATOR_MATERIALS = {
    'EJ276D': {
        'density': 1.099,  # g/cm^3
        'ion_stopping_power': 'EJ276Dsrimdata.txt',
        # Proton light output L(E) = a*E - b*(1 - exp(-c*E)) [MeVee], see core/light_output.py.
        # K.D. Ngo et al., "Fast neutron response characterization of an EJ-276 plastic scintillator for use
        # as a neutron monitor", Nucl. Instrum. Methods Phys. Res. A 1051 (2023) 168216,
        # https://doi.org/10.1016/j.nima.2023.168216.  Measured for EJ-276; used here for EJ-276D.
        'proton_light_output': {
            'params': (0.73, 3.5, 0.20),  # (a, b, c), Ngo 2023 Eq. (4) / Table A.2
            'covariance': (               # of (a, b, c), Ngo 2023 Table A.2
                (3.57128e-4, 6.43e-3, -3.0075e-4),
                (6.43e-3, 1.1926e-1, -5.67e-3),
                (-3.0075e-4, -5.67e-3, 2.71886e-4),
            ),
            'valid_range': (1.0, 20.0),   # MeV; fit to 1.6-19 MeV, the authors warn against use below ~1 MeV
            'reference': 'Ngo et al., NIM A 1051 (2023) 168216',
        },
    },
}
WRAP_MATERIALS = {
    'Al': {
        'density': 2.702,  # g/cm^3
        'ion_stopping_power': 'Alsrimdata.txt',
    },
}
