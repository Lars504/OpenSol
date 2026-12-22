"""Thin-film package: transfer-matrix solver of planar multilayer stacks on host numpy (coherent and incoherent layers,
s / p at any angle, reflection, transmission, absorption per layer, field and absorbed-power profiles, ellipsometry,
group delay) with library-material indices and closed-form references; imports only core.constants,
core.model_check and itself at module level (open_sol.materials inside functions).

Scripting API (SI units: metres, radians; exp(+j omega t), absorbing index n - j k = nk(n, k)):

    from open_sol import thin_film as tf
    stack = tf.Stack((tf.Layer(100e-9, 1.38), tf.Layer(1e-3, 'silica', coherent=False)), ambient=1.0, substrate=1.0)
    result = tf.solve(stack, wavelengths, angles)     # result.R, result.T, result.A_s, result.psi, ...
    profile = tf.field_profile(stack, 633e-9, 0.0, z)
"""
from .analytic import (bragg_peak_reflectance, brewster_angle, critical_angle, fresnel, incoherent_slab, interface,
                       normal_index, single_film, transmittance)
from .stack import (INDEX_SOURCES, Layer, LibraryIndex, Stack, antireflection_layer, bragg_mirror, library_index,
                    medium_index, nk, quarter_wave_thickness)
from .tmm import (POLARISATIONS, GroupDelay, ThinFilmProfile, ThinFilmResult, field_profile, group_delay,
                  normal_wavenumber, solve)

__all__ = [
    'Layer', 'Stack', 'LibraryIndex', 'INDEX_SOURCES', 'nk', 'library_index', 'medium_index',
    'quarter_wave_thickness', 'antireflection_layer', 'bragg_mirror',
    'solve', 'field_profile', 'group_delay', 'ThinFilmResult', 'ThinFilmProfile', 'GroupDelay', 'POLARISATIONS',
    'normal_wavenumber',
    'fresnel', 'interface', 'normal_index', 'brewster_angle', 'critical_angle', 'single_film', 'transmittance',
    'bragg_peak_reflectance', 'incoherent_slab',
]
