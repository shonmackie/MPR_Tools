# MPR_Tools

This is a python package designed for the design and analysis of Magnetic Particle Recoil (MPR) based spectrometers.
An MPR spectrometer measures a neutral input particle (neutrons or photons)
by converting it to a charged recoil particle (protons, deuterons, or electrons) via elastic scattering,
and then dispersing the recoil particles via magnetic fields onto a detector.

The code is built around objects that represent the various components of an MPR spectrometer, including the foil and aperture (termed acceptance), the ion/electron optical magnet system, and the hodoscope in the focal plane.
Each object has functionality that numerically simulates the action of that subsystem on the protons which constitute the signal under study.

This package is setup so that you can easily add MPR_Tools to your python path and import it in other scripts elsewhere on your machine. To do this, navigate to the directory this README is in, and run in the command prompt "pip install -e ."
This will automatically add MPR_Tools as an importable package.

There are also tests meant to be run using Pytest.
After pip installing MPR_Tools to your python path, navigate to the the directory this README is in and run `python -m pytest`.
If something is wrong with the code, they'll raise an error.
It also saves a bunch of plots to `tests/output/`.  Check those out to make sure they look okay and normal.

## Hodoscope modes: pulse (default) and current

A `Hodoscope` works in one of two modes, chosen with `detector_mode`:

- `detector_mode='pulse'` (the default): each channel is a scintillator bar read out event by event, and a
  proton is counted when its light output is above a threshold.  Build it from a per-bar file (or array) with
  one row per bar: width, height, thickness in cm (the exact scintillator sizes).  Required: `reference_channel`,
  the bar whose centre is placed at x = 0.  Optional: `scintillator_material` (default 'EJ276D'),
  `wrap_material` (default 'Al') and `wrap_thickness` in um on every face of every bar (default 0).
  Example:  `Hodoscope(channels='hodo_bars.csv', reference_channel=27, wrap_thickness=12.7)`
  Then `MPRSpectrometer.compute_pulse_response(particle_yield, thresholds)` gives, per channel, the
  light-output (pulse-height) spectrum, the counts above threshold (one threshold or one per channel), and the
  loss fractions f_VL, f_CT and f_Al.  `SpectrometerPlotter.plot_pulse_height_spectra` and
  `plot_loss_fractions` plot them.  See the pulse-mode section of Demo.ipynb.
- `detector_mode='current'`: the original model (mean energy deposited per channel, optional time gating and
  background).  Channels come from `channels` (edge file/array) or `channels_left`/`channels_right`/
  `detector_width`/`detector_height`, as before.

**Existing scripts that use the original model must now pass `detector_mode='current'`.**

Physics data used in pulse mode:
- Proton stopping powers: SRIM-2013 tables in `MPR_Tools/data/` (`EJ276Dsrimdata.txt`, `Alsrimdata.txt`).
- Proton light output of EJ-276: K.D. Ngo et al., "Fast neutron response characterization of an EJ-276 plastic
  scintillator for use as a neutron monitor", Nucl. Instrum. Methods Phys. Res. A 1051 (2023) 168216,
  https://doi.org/10.1016/j.nima.2023.168216 (Eq. 4 and Table A.2).
- Loss fraction definitions: M. Dalla Rosa et al., "Impact of instrumental effects and target thickness on the
  SPARC magnetic proton recoil spectrometer response function", Rev. Sci. Instrum. 97, 113511 (2026),
  https://doi.org/10.1063/5.0350623 (Eqs. 1-3).
