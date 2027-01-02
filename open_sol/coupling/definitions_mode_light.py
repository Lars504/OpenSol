"""Coupling type em_modes_currents_light: the light of a waveguide mode at a given power -> the light_intensity of the
electric currents (photovoltaic current, photoconductivity); discovered and registered by definitions.register. With
electrostatics_em_pockels back into the modes: the photorefractive index change of a waveguide."""
import numpy as np

from ..core.constants import TENSOR_MESH
from ..core.model_check import model_check_of
from ..model.definition_helpers import mesh_kind_of
from ..model.schema import CouplingType, Issue, Param
from ..model.varied_values import stays_idle
from ..physics.em.mode_perturbation import mode_intensity
from ..physics.potential.definition_photovoltaic import source_text_issues
from ..physics.potential.photovoltaic import LIGHT_ARRAYS, LIGHT_INTENSITY_SLOT, MODE_LIGHT_COUPLING
from .definitions_pockels import material_labels
from .index_terms import physics_and_type
from .material_field import MaterialFieldTerm

MODES_TYPE_NAME = 'em_modes'   # = physics.em.definition_modes._TYPE_NAME
# = physics.potential definition(_transient) CURRENTS_TYPE_NAME, CURRENTS_TRANSIENT_TYPE_NAME
_TRANSIENT_TYPE_NAME = 'electric_currents_transient'
_TARGET_TYPES = ('electric_currents', _TRANSIENT_TYPE_NAME)
_MISSING_CONSEQUENCE = 'no light reaches it there'


# ---- create callback (worker thread) ----
def _create_mode_light(ctx, coupling_spec, values, every):
    """Term of the mode's intensity: the modes are solved once, so it is made once per solve; before the first tick
    too (the charging starts lit)."""
    number, power = values['mode_number'], float(values['power'])
    waveform = str(values['waveform'] or '').strip()
    if waveform:
        ctx.sim.physics[coupling_spec.target].set_light_waveform(waveform)
    source_ctx = ctx.for_physics(coupling_spec.source)
    move = (lambda intensity: intensity) if source_ctx is ctx else _material_mover(ctx, source_ctx, coupling_spec)
    kept = {'solve': None, 'intensity': None}

    def transform(_field, modes, target=None):
        if kept['solve'] != modes.n_solves:
            kept.update(solve=modes.n_solves, intensity=move(power * mode_intensity(modes, number)))
        return kept['intensity']

    return MaterialFieldTerm(coupling_spec.source, 'e_intensity', coupling_spec.target, LIGHT_INTENSITY_SLOT, transform,
                             every=every, name=coupling_spec.name, initial_transfer=True)


def _material_mover(ctx, source_ctx, coupling_spec):
    """move(intensity of the optical mesh) -> per element of the currents' mesh: the mean over the optical cells of the
    same material (fem.material_transfer), on the elements whose material reads light; 0 elsewhere."""
    from ..fem.material_transfer import material_transfer

    # a literal 0 stays 0; any other value may be swept or follow a state during the run
    labels = [index + 1 for index, region in enumerate(ctx.material_regions)
              if any(region.properties.get(name) not in (None, 0) for name in LIGHT_ARRAYS)]
    target_labels = material_labels(ctx)
    cells = np.flatnonzero(np.isin(target_labels, labels))
    transfer = material_transfer(source_ctx.domain, material_labels(source_ctx), ctx.domain, target_labels, cells)
    if transfer.missing.size:
        names = [ctx.material_regions[label - 1].name for label in np.unique(target_labels[transfer.missing])]
        model_check_of(ctx.domain).refuse(
            f"coupling '{coupling_spec.name}': the mesh '{source_ctx.domain.mesh_name}' of '{coupling_spec.source}' "
            f"has no cell of the photovoltaic material(s) {', '.join(names)} at "
            f"{transfer.missing.size} of {cells.size} "
            f"elements of the mesh '{ctx.domain.mesh_name}' (thinner than its cells?): refine it there",
            _MISSING_CONSEQUENCE, key=('mode light cells', coupling_spec.name))

    def move(intensity):
        moved = np.zeros(target_labels.size)
        moved[transfer.cells] = transfer.transfer.apply(intensity)
        return moved
    return move


# ---- validation (CPU only) ----
def _validate_mode_light(vctx, coupling_spec, values):
    """Errors: a mode beyond n_modes, rectangular cells of the currents, a waveform on electric_currents; the waveform
    text; a warning at power 0. Materials without a light coefficient: photovoltaic_issues of the currents."""
    path = ('coupling', coupling_spec.name)
    source_spec, source_type = physics_and_type(vctx, coupling_spec.source)
    target_spec, target_type = physics_and_type(vctx, coupling_spec.target)
    if source_spec is None or target_spec is None:
        return []
    issues = []
    settings = vctx.values(source_type.settings, source_spec.settings)
    if settings is not None and values['mode_number'] > settings['n_modes']:
        issues.append(Issue('error', path, f"mode_number {values['mode_number']} exceeds n_modes {settings['n_modes']} "
                                           f"of '{source_spec.name}'"))
    if mesh_kind_of(vctx, target_spec) == TENSOR_MESH:
        issues.append(Issue('error', path, f"'{target_spec.name}' runs on rectangular cells, which read no light: use "
                                           'a triangle mesh for it (em_modes may keep its own mesh)'))
    waveform = str(values['waveform'] or '').strip()
    if waveform and target_type.name != _TRANSIENT_TYPE_NAME:
        issues.append(Issue('error', path, f'a waveform needs an {_TRANSIENT_TYPE_NAME} target: '
                                           f"'{target_spec.name}' has no time"))
    elif waveform:
        issues.extend(source_text_issues(vctx, waveform, coupling_spec.name, path))
    if values['power'] == 0.0 and stays_idle(vctx, coupling_spec.params, ('power',)):
        issues.append(Issue('warning', path, 'power is 0: no light'))
    return issues


# ---- type ----
MODE_LIGHT = CouplingType(
    MODE_LIGHT_COUPLING, 'Light of a waveguide mode (modes -> electric currents)', MODES_TYPE_NAME, _TARGET_TYPES,
    params=(
        Param('mode_number', 'int', 1, label='Mode', min=1,
              help='Mode k of the em_modes table (1 = highest Re n_eff) that carries the light.',
              tip='Which mode carries the light: 1 is the most strongly guided one.'),
        Param('power', 'float', 1e-3, label='Power', unit='W', min=0.0,
              help='Power of the mode through the whole cross-section (mirror planes: of the unfolded guide), constant '
                   'along the guide. In a resonator: the circulating power.',
              tip='Optical power in the waveguide. In a ring resonator this is the circulating power, which is much '
                  'larger than the power in the bus.'),
        Param('waveform', 'str', '', label='Waveform', parameter_text='braces',
              help='electric_currents_transient only: SPICE text scaling the power in time, as the waveform of its '
                   'light_intensity feature, e.g. PULSE(0 1 0 0 0 600 1e9) for 600 s of light, '
                   'each value also an expression of parameters in braces ({t_light}); empty: constant from t = 0.',
              tip='Time shape of the power in SPICE notation, e.g. PULSE(0 1 0 0 0 600 1e9) for ten minutes of light. '
                  'Empty for light that stays on. Only for the time-dependent electric currents.'),
    ),
    summary='Lets the light of a waveguide mode act on a crystal: it drives a photovoltaic current and makes the '
            'crystal conduct, so the waveguide charges up. Needs the photovoltaic values of the material.',
    description='I = (eps0 c / 2) sum_i n_i |E_i|^2 [W/m^2] of mode k at the given power, per element: the power flux '
                'of a plane wave with the local field, for which the coefficients are defined (absorbed power density '
                '= alpha I). Not the flux S_z along the guide, which leaves out the longitudinal field. It overwrites '
                'the light_intensity of the currents (one writer; light_intensity features add up with it): '
                'photovoltaic current b I and photoconductivity s I of the materials that set photovoltaic_x / _y / _z '
                'and photoconductivity. b is taken for the total intensity: enter the tensor entry of the main '
                'polarisation of the mode. Study time_dependent (or stationary for the steady end): em_modes is solved '
                'once, with the index of the start, and its light keeps that shape; electrostatics_em_pockels from the '
                'currents back to the modes changes their permittivity, whose first-order effect the em_modes feature '
                'index_shift records. Loss along the guide, interference of two modes and the depletion of the light '
                'are not counted. Meshes: the same triangles, or each its own (each element takes the mean over the '
                'optical cells of its own material).',
    create=_create_mode_light, validate=_validate_mode_light, writes=lambda vctx, coupling_spec: {
        LIGHT_INTENSITY_SLOT: ''},
    mesh_transfer='field')


def register(registry, physics):
    """The type, when em_modes and both electric currents types are registered (physics:
    definitions.RegisteredPhysics)."""
    if {MODES_TYPE_NAME, *_TARGET_TYPES} <= set(physics.names):
        registry.register_coupling(MODE_LIGHT)
