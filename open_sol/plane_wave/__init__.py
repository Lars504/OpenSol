"""Plane-wave package: band structure of lossless photonic crystals (periodic in 1, 2 or 3 directions, any lattice,
anisotropic inverse permittivity) on a uniform grid, matrix-free on numpy or cupy; imports only core.constants,
core.model_check and numpy at module level (the backend, the eigensolver and scipy inside functions).

Scripting API (no model-layer type; SI units, the crystal is an array of grid cells):

    from open_sol import plane_wave
    lattice = 0.5 * a * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])      # fcc, one vector per row [m]
    inverse_eps = plane_wave.averaged_inverse_eps(lattice, (32, 32, 32), lambda x, y, z: ...)
    crystal = plane_wave.PhotonicCrystal(lattice, inverse_eps)
    result = crystal.bands(k_points, 8)                                  # k along b1, b2, b3
    result.normalised(a), crystal.gap(result, 2)['relative_gap']
"""
from .crystal import (DEFAULT_TOLERANCE, BandResult, PhotonicCrystal, averaged_inverse_eps, memory_bytes,
                      reciprocal_vectors)

__all__ = ['PhotonicCrystal', 'BandResult', 'averaged_inverse_eps', 'reciprocal_vectors', 'memory_bytes',
           'DEFAULT_TOLERANCE']
