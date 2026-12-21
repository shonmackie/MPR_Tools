"""Scintillator light output for recoil protons (pulse-mode hodoscope).

Functional form (empirical proton light output function, LOF):

    L(E) = a*E - b*(1 - exp(-c*E))        [L in MeVee, E in MeV]

where L(E) is the light from a proton that deposits all of its energy E in the scintillator.
For EJ-276 the parameters a, b, c and their covariance come from

    K.D. Ngo et al., "Fast neutron response characterization of an EJ-276 plastic scintillator for use
    as a neutron monitor", Nucl. Instrum. Methods Phys. Res. A 1051 (2023) 168216,
    https://doi.org/10.1016/j.nima.2023.168216
      - Eq. (4): the functional form above;
      - Table A.2: best-fit a, b, c and their covariance matrix;
      - Table A.1: the measured proton light output points the fit was made to (1.6-19 MeV).

The values are stored per material in config/constants.py (SCINTILLATOR_MATERIALS[...]['proton_light_output']).

Segment light.  The light emitted per MeV depends on the proton's local stopping power (ionization
quenching), and so on its energy along the track.  L(E) is the light of a proton slowing down from E to 0.
A proton that enters the scintillator with E_enter and deposits E_dep there (leaving with
E_exit = E_enter - E_dep) therefore gives

    L_segment = L(E_enter) - L(E_exit),

which equals L(E_dep) only if the proton stops (E_exit = 0).  This is consistent with Birks-type
quenching, where dL/dE depends only on E for a given particle and material.
"""

import warnings
from typing import Optional, Tuple, Union

import numpy as np

from ..config.constants import SCINTILLATOR_MATERIALS

ArrayLike = Union[float, np.ndarray]


def _lof(material: str) -> dict:
    """The proton light output entry for a scintillator material."""
    try:
        return SCINTILLATOR_MATERIALS[material]['proton_light_output']
    except KeyError:
        raise ValueError(f'No proton light output function is defined for scintillator material {material!r}.')


def proton_light_output(
    E: ArrayLike,
    material: str = 'EJ276D',
    return_sigma: bool = False,
    warn_range: bool = True,
) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """Light output [MeVee] of protons that deposit all of their energy E [MeV] (they stop).

    L(E) = a*E - b*(1 - exp(-c*E)), Ngo et al. 2023, Eq. (4) (see the module docstring).

    Args:
        E: proton energy deposited [MeV], scalar or array.  Must be non-negative.
        material: scintillator material, a key of SCINTILLATOR_MATERIALS.
        return_sigma: if True, also return the 1-sigma uncertainty of L from the fit covariance
                      (Ngo et al. 2023, Table A.2), by linear error propagation.
        warn_range: warn if any non-zero E lies outside the range where the fit can be trusted.

    Returns:
        L, or (L, sigma_L), with the shape of E.
    """
    lof = _lof(material)
    a, b, c = lof['params']
    E = np.asarray(E, dtype=float)
    if np.any(E < 0):
        raise ValueError('Proton energies must be non-negative.')
    if warn_range:
        lo, hi = lof['valid_range']
        nonzero = E[E > 0]
        if nonzero.size and (nonzero.min() < lo or nonzero.max() > hi):
            warnings.warn(
                f'Proton energies span {nonzero.min():.3g}-{nonzero.max():.3g} MeV, outside the range '
                f'{lo}-{hi} MeV where the {material} light output fit can be trusted ({lof["reference"]}).',
                stacklevel=2)

    L = a * E - b * (1.0 - np.exp(-c * E))
    if not return_sigma:
        return L
    g = light_output_gradient(E, material)
    return L, _propagate(g, lof['covariance'])


def light_output_gradient(E: ArrayLike, material: str = 'EJ276D') -> np.ndarray:
    """Gradient dL/d(a, b, c) of the light output function at E [MeV], shape (3, *E.shape)."""
    _, b, c = _lof(material)['params']
    E = np.asarray(E, dtype=float)
    return np.stack([E, -(1.0 - np.exp(-c * E)), -b * E * np.exp(-c * E)])


def segment_light_output(
    E_enter: ArrayLike,
    E_dep: ArrayLike,
    material: str = 'EJ276D',
    return_sigma: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """Light output [MeVee] of a proton track segment: L(E_enter) - L(E_enter - E_dep).

    For a proton that stops in the scintillator (E_dep = E_enter) this equals proton_light_output(E_dep).
    Use this for every hit from Hodoscope.compute_energy_deposition (hits['E_enter'], hits['E_dep']).

    Args:
        E_enter: proton energy on entering the scintillator [MeV].
        E_dep: energy deposited in the scintillator [MeV] (0 <= E_dep <= E_enter).
        material: scintillator material, a key of SCINTILLATOR_MATERIALS.
        return_sigma: if True, also return the 1-sigma fit uncertainty of the segment light
                      (Ngo et al. 2023, Table A.2 covariance; gradient g(E_enter) - g(E_exit)).

    Returns:
        L, or (L, sigma_L).
    """
    E_enter = np.asarray(E_enter, dtype=float)
    E_exit = np.clip(E_enter - np.asarray(E_dep, dtype=float), 0.0, None)
    L = (proton_light_output(E_enter, material, warn_range=False)
         - proton_light_output(E_exit, material, warn_range=False))
    if not return_sigma:
        return L
    g = light_output_gradient(E_enter, material) - light_output_gradient(E_exit, material)
    return L, _propagate(g, _lof(material)['covariance'])


def _propagate(g: np.ndarray, covariance) -> np.ndarray:
    """sigma = sqrt(g^T C g) for a gradient g of shape (3, ...).

    For EJ-276 a, b, c are 97-99.6% correlated, and the published (rounded) covariance matrix has a tiny
    negative eigenvalue (about -2.5e-8), so the variance can round to slightly below zero near
    E ~ 2 MeV; it is clipped at zero.
    """
    C = np.asarray(covariance, dtype=float)
    return np.sqrt(np.maximum(np.einsum('i...,ij,j...->...', g, C, g), 0.0))
