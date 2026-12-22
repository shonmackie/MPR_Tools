"""
MPR Spectrometer Analysis Toolkit

A comprehensive toolkit for analyzing the performance of Magnetic Proton Recoil (MPR) spectrometers.
"""

from .core.conversion_foil import ConversionFoil
from .core.hodoscope import Hodoscope, EDEP_FATES
from .core.pulse_background import PulseBackground
from .core.light_output import proton_light_output, segment_light_output
from .core.spectrometer import MPRSpectrometer
from .core.dual_foil_spectrometer import DualFoilSpectrometer
from .analysis.parameter_sweep import FoilSweeper
from .analysis.plotting import SpectrometerPlotter, SweepPlotter
from .analysis.performance import PerformanceAnalyzer
from .analysis.hodoscope_creation import HodoscopeCreator
from .analysis.forward_fitting import (
    SpectrumFitter, ForwardFittingResult,
    ballabio_model, nonstop_model
)

__version__ = "1.0.0"
__all__ = [
    'ConversionFoil', 'Hodoscope', 'PulseBackground', 'MPRSpectrometer', 'FoilSweeper',
    'DualFoilSpectrometer', 'SpectrometerPlotter', 'SweepPlotter',
    'PerformanceAnalyzer', 'HodoscopeCreator',
    'SpectrumFitter', 'ForwardFittingResult',
    'ballabio_model', 'nonstop_model',
    'EDEP_FATES', 'proton_light_output', 'segment_light_output',
]
