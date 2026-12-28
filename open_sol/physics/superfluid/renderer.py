"""Field vocabulary of the superfluid film types (thickness, thickness change, velocity potential, superfluid velocity) and
FilmLineRenderer, the (nx, 1) window renderer of a 1D film; triangle meshes use fem.renderer.FEMFieldRenderer."""
from dataclasses import replace

from ...core.renderer import FieldInfo, PhysicsRenderer
from ...model.schema import (EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY, OPTOMECHANICAL_STUDIES,
                             TIME_DEPENDENT_STUDY)

# studies that solve a wave; the stationary one has none
WAVE_STUDIES = (EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY, *OPTOMECHANICAL_STUDIES, TIME_DEPENDENT_STUDY)
EIGEN_STUDIES = (EIGENFREQUENCY_STUDY, *OPTOMECHANICAL_STUDIES)
STATE_FIELD_NAMES = ('film_thickness', 'film_eta_re', 'film_eta_im', 'film_eta_abs')   # state(): per mesh element
_AXIS_TEXTS = {'x': 'x', 'y': 'y', 'z': 'z', 's': 'along the outline', 'phi': 'around the axis'}


# in a run in time the fields are plain numbers of the moment, no phasors
_IN_TIME = ((' (real part)', ''), ('imaginary part', 'imaginary part: 0 in a run in time'),
            ('change amplitude', 'change (size)'), ('speed amplitude', 'speed of the waves'))


def film_field_infos(axes, wave_study=False, in_time=False, free_scale=False) -> dict:
    """FieldInfo per field, velocities with the components `axes` (FilmSpace.gradient_names; a line keeps 'y', 0).
    wave_study: the run solves a wave, whose thickness change is then its main field; a type's output_fields, listed
    before a study is known, name the thickness, which every study has. in_time: labels of a run in time;
    free_scale: the fields of a wave are those of a mode, whose size means nothing. Parities: a
    film is even about a mirror plane of the model; components along and around an outline are mirrored with it."""
    def wave(name, label, unit, signed=True, cmap='RdBu_r', primary=False, parity='scalar'):
        return FieldInfo(name, label, unit=unit, signed=signed, cmap=cmap, primary=primary, requires_study=WAVE_STUDIES,
                         parity=parity if signed else '')
    infos = [FieldInfo('film_thickness', 'Film thickness', unit='m', cmap='viridis', primary=not wave_study),
             wave('film_eta_re', 'Thickness change (real part)', 'm', primary=wave_study),
             wave('film_eta_im', 'Thickness change (imaginary part)', 'm'),
             wave('film_eta_abs', 'Thickness change amplitude', 'm', signed=False, cmap='viridis'),
             wave('film_eta_phase', 'Thickness change phase', 'rad', cmap='twilight', parity='phase_scalar'),
             wave('film_potential_re', 'Velocity potential (real part)', 'm^2/s'),
             wave('film_potential_im', 'Velocity potential (imaginary part)', 'm^2/s'),
             wave('film_temperature_re', 'Temperature change (real part)', 'K'),
             wave('film_temperature_im', 'Temperature change (imaginary part)', 'K'),
             wave('film_temperature_abs', 'Temperature change amplitude', 'K', signed=False, cmap='viridis')]
    for axis in axes:
        for part, text in (('re', 'real'), ('im', 'imaginary')):
            infos.append(wave(f'film_velocity_{axis}_{part}',
                              f'Superfluid velocity {_AXIS_TEXTS[axis]} ({text} part)', 'm/s',
                              parity=f'polar_{axis}' if axis in 'xyz' else 'scalar'))
    infos.append(wave('film_velocity_abs', 'Superfluid speed amplitude', 'm/s', signed=False, cmap='viridis'))
    infos.append(FieldInfo('film_velocity_background', 'Speed of the flow of vortices and persistent currents', unit='m/s',
                           cmap='viridis'))
    infos.append(FieldInfo('film_velocity_return', 'Speed of the superflow that feeds the evaporation', unit='m/s',
                           cmap='viridis'))
    if tuple(axes) in (('x', 'y'), ('x', 'y', 'z')):        # flat films and those in 3D
        infos.append(FieldInfo('vortex_energy', 'Energy of one vortex', unit='J', cmap='viridis'))
    if tuple(axes) == ('x', 'y'):              # flat films
        infos.append(FieldInfo('vortex_signal', 'Splitting of this wave by one vortex at each place', unit='Hz',
                               signed=True, cmap='RdBu_r', requires_study=EIGEN_STUDIES, parity='scalar'))
    if in_time:
        for old, new in _IN_TIME:
            infos = [replace(info, label=info.label.replace(old, new)) for info in infos]
    if free_scale:
        infos = [replace(info, label=f'{info.label}, free scale')
                 if info.requires_study == WAVE_STUDIES and info.unit != 'rad' else info for info in infos]
    return {info.name: info for info in infos}


class FilmLineRenderer(PhysicsRenderer):
    """Window-shaped float32 (nx, 1) fields of a 1D film (LineFilmPhysics.window_field)."""

    def __init__(self, physics, name, field_infos):
        self.physics, self.name, self.field_infos = physics, name, dict(field_infos)

    def device_field(self, component):
        self.field_info(component)
        return self.physics.window_field(component)

    def time_label(self):
        return self.physics.shown_label()
