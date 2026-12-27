"""RCWA package: rigorous coupled-wave analysis (Fourier modal method) of layered periodic structures (1D gratings,
2D crossed gratings, metasurfaces, photonic-crystal slabs on a rectangular lattice) on host numpy: diffraction
efficiencies, complex order amplitudes, Jones matrices and fields; imports only core.constants and numpy at module
level (open_sol.materials and the BLAS thread limit of solvers.host_direct inside functions).

Scripting API (no model-layer type; a Stack is built in Python, not from a model's geometry):

    from open_sol import rcwa
    stack = rcwa.Stack(period=600e-9, superstrate=1.0, substrate='silica')
    stack.add_pattern(220e-9, background=1.0, shapes=[rcwa.Bar(0.0, 300e-9, 'silicon')])
    result = stack.solve(wavelengths, theta_deg=10.0, harmonics=41)     # wavelengths on worker threads (workers=)
    result.R[..., result.index(-1)], result.T_total, result.jones('t')
"""
from .fourier import FACTORIZATIONS, TRUNCATIONS, Harmonics, make_harmonics
from .media import Medium, as_medium, constant, library
from .results import RCWAResult, jones_vector
from .shapes import Bar, Circle, Polygon, Rectangle
from .stack import Layer, PointSolution, Stack

__all__ = [
    'Stack', 'Layer', 'PointSolution', 'RCWAResult',
    'Bar', 'Rectangle', 'Circle', 'Polygon',
    'Medium', 'constant', 'library', 'as_medium', 'jones_vector',
    'Harmonics', 'make_harmonics', 'FACTORIZATIONS', 'TRUNCATIONS',
]
