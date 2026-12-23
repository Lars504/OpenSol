"""Quantum-well package: subbands and optical gain of a stack of semiconductor layers on host numpy / scipy (strained
InGaAsP / InGaAs / InP and AlGaAs data, effective-mass electrons, 4x4 Luttinger-Kohn holes, TE / TM gain and
spontaneous emission spectra, their fits, the linewidth-enhancement factor, tables and material for drift-diffusion
devices); imports only core.constants, core.model_check and itself at module level (open_sol.materials inside
functions). Model files use it through the drift_diffusion feature quantum_well (physics.semiconductor
quantum_well_layer).

Scripting API (SI units; band energies, gaps and deformation potentials in eV as in the material library):

    from open_sol import quantum_well as qw
    stack = qw.quantum_wells(qw.ingaasp(0.4672, 1.0), 7e-9, qw.indium_phosphide(), outer_thickness=12e-9)
    model = qw.GainModel(qw.solve_bands(stack), refractive_index=3.5)
    gains = model.gain_map(np.linspace(1.35e-6, 1.65e-6, 100), np.linspace(0.5e24, 4e24, 10))
    gains.gain_te, gains.differential_te, gains.spontaneous_rate, gains.log_fit('te')
    model.linewidth_enhancement(1.54e-6, 2e24).alpha
    gain_rows, emission_rows = qw.gain_table(gains, 1.5e-6)    # tables of the drift_diffusion feature light_emission
    qw.well_material(model, wavelength=1.5e-6).band_gap         # and the bulk material that stands for the well
"""
from .bands import Bands, Layer, Stack, quantum_wells, solve_bands
from .device_table import WellMaterial, gain_table, well_material
from .gain import (POLARISATIONS, GainMap, GainModel, LinewidthEnhancement, LogGainFit, PeakGain,
                   confinement_factors, index_change)
from .materials import (GAAS_LATTICE_CONSTANT, INP_LATTICE_CONSTANT, OFFSET_RULES, Semiconductor, algaas,
                        indium_phosphide, ingaasp, matched_ingaasp)

__all__ = [
    'Semiconductor', 'ingaasp', 'matched_ingaasp', 'indium_phosphide', 'algaas', 'OFFSET_RULES',
    'INP_LATTICE_CONSTANT', 'GAAS_LATTICE_CONSTANT',
    'Layer', 'Stack', 'quantum_wells', 'Bands', 'solve_bands',
    'GainModel', 'GainMap', 'PeakGain', 'LogGainFit', 'LinewidthEnhancement', 'POLARISATIONS', 'index_change',
    'confinement_factors', 'gain_table', 'well_material', 'WellMaterial',
]
