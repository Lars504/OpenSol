"""Names, material arrays, probe and mixing-table units and fields of magnetostrictive_vibration_3d: shared by its
definition and its solver (solver_vibration3d), free of solver imports (the definition loads without cupy)."""
from ...core.constants import FACES_3D
from ...core.mirror import plane_signs_text
from ...core.renderer import FieldInfo

TYPE_NAME = 'magnetostrictive_vibration_3d'
_AXES = 'xyz'
MATERIAL_SCHEMA = {'youngs_modulus': 0.0, 'poisson_ratio': 0.0, 'rho': 0.0, 'mechanical_loss_factor': 0.0,
                   **{f'mu_dc_{axis}{axis}': 1.0 for axis in _AXES},
                   **{f'sigma_dc_{axis}{axis}': 0.0 for axis in _AXES}}
PROBE_UNITS = {**{f'u_{axis}': 'm' for axis in _AXES}, **{f'velocity_{axis}': 'm/s' for axis in _AXES},
               **{f'B_{axis}': 'T' for axis in _AXES}}
MIXING_UNITS = {name: unit for name, unit in PROBE_UNITS.items() if unit != 'm/s'}   # columns of the mixing table
# stress component -> (Voigt row of the law, image parity: an off-diagonal ij flips across the planes normal to i or j)
STRESS_ROWS = {'xx': (0, 'even'), 'yy': (1, 'even'), 'zz': (2, 'even'), 'yz': (3, 'axial_x'), 'xz': (4, 'axial_y'),
               'xy': (5, 'axial_z')}
# the plane sign is that of tangential A; the strain is even in B, so u and the stress mirror as at +1 on both kinds
_MECHANICAL_PLANES = plane_signs_text(dict.fromkeys(FACES_3D, 1))


def _signed(name, label, unit, parity, plane_signs=''):
    return FieldInfo(name, label, unit=unit, signed=True, cmap='RdBu_r', parity=parity, plane_signs=plane_signs)


FIELD_INFOS = {info.name: info for info in (
    FieldInfo('u_abs', 'Vibration amplitude |u|', unit='m', cmap='viridis', primary=True),
    *(_signed(f'u_{axis}', f'Displacement {axis}, real part', 'm', f'polar_{axis}', _MECHANICAL_PLANES)
      for axis in _AXES),
    *(_signed(f'u_{axis}_im', f'Displacement {axis}, imaginary part', 'm', f'polar_{axis}', _MECHANICAL_PLANES)
      for axis in _AXES),
    FieldInfo('B_abs', 'Small-signal flux density |B|', unit='T', cmap='viridis'),
    *(_signed(f'B_{axis}', f'Small-signal flux density {axis}, real part', 'T', f'axial_{axis}') for axis in _AXES),
    *(_signed(f'bias_u_{axis}', f'Bias displacement {axis}', 'm', f'polar_{axis}', _MECHANICAL_PLANES)
      for axis in _AXES),
    FieldInfo('bias_B_abs', 'Bias flux density magnitude', unit='T', cmap='viridis'),
    *(_signed(f'bias_B_{axis}', f'Bias flux density {axis}', 'T', f'axial_{axis}') for axis in _AXES),
    *(_signed(f'bias_H_{axis}', f'Bias magnetic field {axis}', 'A/m', f'axial_{axis}') for axis in _AXES),
    *(_signed(f'bias_stress_{name}', f'Bias stress {name}', 'Pa', parity, _MECHANICAL_PLANES)
      for name, (_, parity) in STRESS_ROWS.items()))}
