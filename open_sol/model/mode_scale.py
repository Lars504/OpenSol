"""What the fields of a solved mode are scaled to: a mode has a shape and no amplitude, so 'u_abs = 1 m' is a scale.

`mode_scale(type)` is the scale of a physics type whose solver shows numbered modes; a study that shows them calls
Session.show_mode_of(physics), and the FieldInfo.normalised of every field read from then on names the scale. A new
physics type with modes gets an entry in _SCALES."""
import re
from dataclasses import dataclass

_SOLID_FIELDS = (r'u_|von_mises|stress_|principal_stress|max_shear|hydrostatic|strain_|elastic_strain|electric_|'
                 r'kinetic_energy|strength_utilisation|safety_factor')
_LIGHT_FIELDS = (r'[eh][xyz](_re|_im|_abs)?$|(er|et|ephi|hr|ht|hphi)(_abs)?$|[eh]_abs|e_intensity|w_e$|sz$|'
                 r'absorbed_power')
_EQUATION_FIELDS = r'[uvw][xyz]?$'


@dataclass(frozen=True)
class ModeScale:
    """reference: the quantity that the solver sets to a given value; fields: pattern of the names scaling with it."""
    reference: str
    fields: str

    def reference_of(self, name) -> str:
        """The reference for the field `name`; '' for one that does not scale with the mode (materials, phases, static
        or physical amplitudes)."""
        return self.reference if re.match(self.fields, name) else ''


_SOLID = ModeScale('peak |u| = 1 m', _SOLID_FIELDS)
_FILM = ModeScale('largest displacement = 1 m',
                  r'film_(eta|potential|temperature|velocity_([a-z]+_(re|im)|abs))(?!.*phase)')
_EQUATION = ModeScale('largest value = 1', _EQUATION_FIELDS)
_SCALES = {
    'solid_mechanics': _SOLID,
    'solid_mechanics_3d': _SOLID,
    'beam': ModeScale('peak |u| = 1 m', r'u_|rotation|bending|shear|axial'),
    'frame': ModeScale('peak |u| = 1 m', r'u_|rotation|bending|shear|axial|torsion'),
    'plate': ModeScale('peak |w| = 1 m', r'w$|w_(im|abs)$|rotation|moment|shear|stress|von_mises|principal'),
    'shell': ModeScale('peak |u| = 1 m', r'displacement|u_|theta_|membrane|moment|shear|stress|von_mises|principal'),
    'membrane': ModeScale('peak |w| = 1 m', r'w_(re|im|abs)$'),
    'magnetostrictive_vibration': ModeScale('peak |u| = 1 m', r'u_|A$|B_'),
    'magnetostrictive_vibration_3d': ModeScale('peak |u| = 1 m', r'u_|B_'),
    'superfluid_film': _FILM,
    'superfluid_film_axisymmetric': _FILM,
    'superfluid_film_3d': _FILM,
    'em_fdfd_ez': ModeScale('largest E_z = 1 V/m', _LIGHT_FIELDS),
    'em_fdfd_hz': ModeScale('largest H_z = 1 A/m', _LIGHT_FIELDS),
    'em_fdfd_bor': ModeScale('largest component of E = 1 V/m', _LIGHT_FIELDS),
    'em_fdfd_conical': ModeScale('largest component of E = 1 V/m', _LIGHT_FIELDS),
    'em_fdfd_sphere': ModeScale('peak |E| = 1 V/m', _LIGHT_FIELDS),
    'em_fdfd_3d': ModeScale('largest component of E = 1 V/m', _LIGHT_FIELDS),
    'em_modes': ModeScale('1 W in the mode', _LIGHT_FIELDS),
    'coefficient_form_pde': _EQUATION,
    'general_form_pde': _EQUATION,
    'weak_form_pde': _EQUATION,
}


def mode_scale(type_name):
    """ModeScale of a physics type; None for a type without solved modes."""
    return _SCALES.get(type_name)
