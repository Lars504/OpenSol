"""Field vocabulary of the superfluid film types (thickness, thickness change, velocity potential, superfluid velocity) and
FilmLineRenderer, the (nx, 1) window renderer of a 1D film; triangle meshes use fem.renderer.FEMFieldRenderer."""
from ...core.renderer import FieldInfo, PhysicsRenderer

# studies that solve a wave (model.schema names, not imported by the runtime layer); the stationary one has none
WAVE_STUDIES = ('eigenfrequency', 'frequency_response', 'optomechanics', 'quantum_noise', 'time_dependent')
STATE_FIELD_NAMES = ('film_thickness', 'film_eta_re', 'film_eta_im', 'film_eta_abs')   # state(): per mesh element
_AXIS_TEXTS = {'x': 'x', 'y': 'y', 's': 'along the outline', 'phi': 'around the axis'}


def film_field_infos(axes, wave_study=False) -> dict:
    """FieldInfo per field, velocities with the components `axes` (FilmSpace.gradient_names; a line keeps 'y', 0).
    wave_study: the run solves a wave, whose thickness change is then the field shown first."""
    def wave(name, label, unit, signed=True, cmap='RdBu_r', primary=False):
        return FieldInfo(name, label, unit=unit, signed=signed, cmap=cmap, primary=primary, requires_study=WAVE_STUDIES)
    infos = [FieldInfo('film_thickness', 'Film thickness at rest', unit='m', cmap='viridis', primary=not wave_study),
             wave('film_eta_re', 'Thickness change (real part)', 'm', primary=wave_study),
             wave('film_eta_im', 'Thickness change (imaginary part)', 'm'),
             wave('film_eta_abs', 'Thickness change amplitude', 'm', signed=False, cmap='viridis'),
             wave('film_eta_phase', 'Thickness change phase', 'rad', cmap='twilight'),
             wave('film_potential_re', 'Velocity potential (real part)', 'm^2/s'),
             wave('film_potential_im', 'Velocity potential (imaginary part)', 'm^2/s')]
    for axis in axes:
        for part, text in (('re', 'real'), ('im', 'imaginary')):
            infos.append(wave(f'film_velocity_{axis}_{part}',
                              f'Superfluid velocity {_AXIS_TEXTS[axis]} ({text} part)', 'm/s'))
    infos.append(wave('film_velocity_abs', 'Superfluid speed amplitude', 'm/s', signed=False, cmap='viridis'))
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
