"""London superconductors in the harmonic A types (setting superconductivity of magnetic_fields_ac and
magnetic_fields_ac_3d): the setting, material and scalar names and the solvers' read of the depth. numpy only (the
definitions and the solvers share it; Params, validation and estimates: definition_london)."""
# exp(+j omega t), peak phasors, E = v - j omega A:
# - The supercurrent J_s = -j S E / omega, S = 1 / (mu0 lambda^2) (core.superconducting_film.london_stiffness), joins
#   the normal fluid sigma_dc E: the eddy term j omega sigma_dc A becomes (j omega sigma_dc + S) A. S A is real and
#   does not contain the frequency, so with sigma_dc = 0 every frequency gives the static London solution (Meissner
#   state): there is no separate static type.
# - A body without a coil has v = 0: its current closes at infinity (planar) or around the ring (axisymmetric) with zero
#   fluxoid, the state of a loop cooled in zero field. A solid coil of current 0 is the strip with open ends.
# - The carriers' kinetic energy, time average,
#       w_k = mu0 lambda^2 |J_s|^2 / 4 = S |E|^2 / (4 omega^2),
#   is not in the magnetic energy: L |I|^2 / 4 = energy + kinetic_energy of one driven current I. Kinetic inductance
#   matrix of the unit-current solves:
#       L_k,ij = Re int S E_i . E_j* dV / omega^2.
# - Local law, static depth: no Pippard kernel, no vortices, no critical current.
import numpy as np

from ...core.superconducting_film import london_stiffness

SUPERCONDUCTIVITY_SETTING = 'superconductivity'
LONDON_ARRAY = 'london_depth'      # [m] per element, 0: not a superconductor
KINETIC_SCALARS = ('kinetic_energy', 'kinetic_fraction')
BINDING_TIME = 1e-12    # [s] S x this stands for a conductivity [S/m] in the terminal potential of a 3D conductor
MIN_LOSS_SHARE = 1e-7   # omega sigma / S of the complex step that reads int |A|^2 of a lossless sheet (thin_layers)


def london_stiffnesses(materials, read, solved, label) -> np.ndarray | None:
    """(n,) S = 1 / (mu0 lambda^2) [1/(H m)] of the solved items (bool; 0 elsewhere and where london_depth is 0), None
    when no material set london_depth. read(name): host float64 (n,) values. ValueError unless every depth is finite
    and >= 0."""
    if LONDON_ARRAY not in materials.property_names():
        return None
    depth = np.where(solved, read(LONDON_ARRAY), 0.0)
    if not (np.isfinite(depth).all() and (depth >= 0.0).all()):
        raise ValueError(f'{label}: london_depth must be finite and >= 0 wherever the field is solved (0: not '
                         'superconducting; an expression in the temperature must return 0 above T_c)')
    result = np.zeros(depth.size)
    items = depth > 0.0
    result[items] = london_stiffness(1.0) / depth[items] ** 2
    return result


def kinetic_scalars(kinetic_energy, magnetic_energy) -> dict:
    """KINETIC_SCALARS: the energy and its share of the magnetic + kinetic energy (nan without any field)."""
    total = kinetic_energy + magnetic_energy
    return {'kinetic_energy': kinetic_energy, 'kinetic_fraction': kinetic_energy / total if total else float('nan')}


def refuse_superconductors(present, what, label) -> None:
    """ValueError when a London conductor (bool per element) lies where a model has no supercurrent (what)."""
    if present.any():
        raise ValueError(f'{label}: a superconductor (london_depth > 0) lies in {what}, which knows normal conductors '
                         'only')


def refuse_stranded_superconductor(check, label) -> None:
    """The overridable refusal (core.model_check) of a superconductor in a stranded winding."""
    check.refuse(f'{label}: a superconductor (london_depth > 0) lies in a stranded coil, whose current density is '
                 'prescribed: make it a solid conductor',
                 'the winding carries its uniform current density without screening, its kinetic inductance is left '
                 'out and its resistance is that of sigma_dc (0 where unset)',
                 key=f'{label}: superconductor in a stranded coil')


def layer_stiffness(name, london_depth, mu_r, superconductivity) -> float:
    """London stiffness [1/(H m)] of a thin layer's london_depth [m] (0: a normal sheet); ValueError unless finite and
    >= 0 and, above 0, with superconductivity on and mu_r = 1."""
    depth = float(london_depth)
    if not (np.isfinite(depth) and depth >= 0.0):
        raise ValueError(f"thin layer '{name}': london_depth must be finite and >= 0 m, got {depth!r}")
    if depth == 0.0:
        return 0.0
    if not superconductivity or float(mu_r) != 1.0:
        raise ValueError(f"thin layer '{name}': london_depth > 0 needs the physics setting superconductivity on and "
                         'relative_permeability 1')
    return london_stiffness(depth)
