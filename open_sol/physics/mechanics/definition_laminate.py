"""Model-layer pieces of layered sections shared by the plate and shell definitions (laminate.LayerStack): the stack
settings, the features layer, thermal_load, layer_stress, bow, layer_charge and (plate) deposition_table, their
validation and estimate items, and the coupling heat_layered_thermal_strain (heat -> plate / shell; registered by
definition_shell.register)."""
import math
from dataclasses import replace

import numpy as np

from ...core import time_estimate as te
from ...core.backend import to_host
from ...core.constants import TRIANGLE_MESH
from ...coupling.coupling_term import CouplingTerm
from ...coupling.index_terms import after_source_step, physics_and_type
from ...model.schema import (EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY, CouplingType, FeatureType, Issue, Param,
                             feature_path)
from .coupling import make_temperature_rise_transform
from .definition_common import plain_value
from .definition_constant_loads import CONSTANT_LAYER_PARAM, CONSTANT_LOAD, CONSTANT_LOAD_PARAM
from .definition_structural_dynamics import TIME_FACTOR_PARAM, time_function
from .laminate import LAYER_FIELD_INFOS, REFERENCES, STRESS_POSITIONS, TEMPERATURE_SLOT, Layer, plane_stress_stiffness

LAYER_FEATURE = 'layer'
HEAT_LAYERED_NAME = 'heat_layered_thermal_strain'
_HEAT_TYPE_NAME = 'heat'                     # = physics.heat.definition.HEAT_TYPE_NAME (not imported)
_TARGET_TYPE_NAMES = ('plate', 'shell')      # = PLATE_TYPE_NAME, SHELL_TYPE_NAME (they import this module)
_MAGNETIC_THICKNESS_COUPLING = 'magnetic_shell_maxwell_force'   # reads the shell's homogeneous thickness
_CONSTANTS = ('drawn', 'material', 'isotropic', 'orthotropic')
_SECTION_BYTES = 8 * (4 * 9 + 4 + 12)        # section integrals per element
_LAYER_BYTES = 8 * (9 + 4 + 12)              # one layer's arrays per element
TEMPERATURE_SLOT_DOC = ('K', f'Temperature change of a layered section from {HEAT_LAYERED_NAME}, one value per mesh '
                             'element and uniform through the thickness, added to the thermal_load features; needs '
                             'layer features. Each transfer replaces it.')


# ---- settings ----
def stack_settings(what) -> tuple:
    """stack_reference, stack_offset, stress_layer, stress_position of a layered `what`."""
    return (
        Param('stack_reference', 'choice', 'middle', label='Drawn surface lies at', choices=REFERENCES,
              choice_labels=(('middle', 'Middle of the stack'), ('bottom', 'Bottom of the stack'),
                             ('top', 'Top of the stack')),
              help=f'Layered sections (layer features): the height of the stack that lies on the drawn {what} surface '
                   'z '
                   "= 0, element by element ('bottom': steps of the thickness appear on the upper side only). Supports "
                   'and loads act at z = 0.',
              tip='Which height of the layer stack the drawn surface stands for. Only used with layers.\n\n'
                  "Choose the bottom for films that cover parts of a common substrate, so the substrate stays level."),
        Param('stack_offset', 'float', 0.0, label='Offset of the stack', unit='m',
              help='Layered sections: shift of the whole stack along +z (the surface normal) from stack_reference.',
              tip='Moves the layer stack up from the drawn surface. Only used with layers.'),
        Param('stress_layer', 'str', '', label='Layer shown by the stress fields',
              help=f"Layered sections: name of the layer feature whose stress the fields "
                   f"{', '.join(LAYER_FIELD_INFOS)} "
                   "show; '' = per element the layer face with the largest von Mises stress.",
              tip='Name of the layer to show in the stress plots. Empty shows the most stressed layer everywhere.'),
        Param('stress_position', 'choice', 'extreme', label='Height in the layer', choices=STRESS_POSITIONS,
              choice_labels=(('extreme', 'Face with the larger von Mises stress'), ('bottom', 'Bottom of the layer'),
                             ('middle', 'Middle of the layer'), ('top', 'Top of the layer')),
              help="Layered sections: height inside the layer(s) at which the stress fields are taken; 'extreme' = the "
                   'bottom or top face, whichever has the larger von Mises stress.',
              tip='Where inside the layer the stress plots are taken.'),
    )


def stack_kwargs(values) -> dict:
    return {name: values[name] for name in ('stack_reference', 'stack_offset', 'stress_layer', 'stress_position')}


# ---- layer feature ----
_ENTERED = (('constants', ('isotropic', 'orthotropic')),)
_ORTHOTROPIC = (('constants', ('orthotropic',)),)
_NOT_MATERIAL = (('constants', ('drawn', 'isotropic', 'orthotropic')),)
_PIEZO = (('piezoelectric', ('d31', 'e31_f')),)


def _modulus(name, label, text, default):
    return Param(name, 'float', default, label=label, unit='Pa', min=0.0, min_exclusive=True, visible_if=_ORTHOTROPIC,
                 help=text, tip=text)


_LAYER_PARAMS = (
    Param('thickness', 'float', 1e-6, label='Layer thickness', unit='m', min=0.0, min_exclusive=True,
          help='Thickness of the layer.', tip='Thickness of this layer.'),
    Param('constants', 'choice', 'drawn', label='Elastic constants', choices=_CONSTANTS,
          choice_labels=(('drawn', 'Material drawn on the domain'), ('material', 'Another material of the model'),
                         ('isotropic', "Young's modulus and Poisson's ratio"),
                         ('orthotropic', 'Two directions (fibres, crystals)')),
          help="'drawn': youngs_modulus, poisson_ratio and rho of the material painted on each element; 'material': "
               'those and alpha of the material named by layer_material (constants only); \'isotropic\': E, nu, rho '
               'below; '
               "'orthotropic': E_1, E_2, nu_12, G_12, G_13, G_23, rho in axes turned by angle.",
          tip='Where the stiffness and density of the layer come from.'),
    Param('layer_material', 'ref', None, label='Material', ref_kind='material', optional=True,
          visible_if=(('constants', ('material',)),),
          help="constants 'material': a material of the model (it needs no domain of its own); its youngs_modulus, "
               'poisson_ratio, rho and alpha must be constants.',
          tip='The material this layer is made of. It may be listed in the model without covering any domain.'),
    Param('E', 'float', 70e9, label="Young's modulus", unit='Pa', min=0.0, min_exclusive=True,
          visible_if=(('constants', ('isotropic',)),), help="constants 'isotropic': Young's modulus.",
          tip="Young's modulus of the layer."),
    Param('nu', 'float', 0.3, label="Poisson's ratio", unit='1', min=-1.0, max=0.5, min_exclusive=True,
          visible_if=(('constants', ('isotropic',)),), help="constants 'isotropic': Poisson's ratio.",
          tip="Poisson's ratio of the layer."),
    _modulus('E_1', "Young's modulus along axis 1", 'Stiffness along the first layer axis (the fibre direction).',
             140e9),
    _modulus('E_2', "Young's modulus along axis 2", 'Stiffness across the first layer axis, in the plane.', 10e9),
    Param('nu_12', 'float', 0.3, label="Poisson's ratio 12", unit='1', visible_if=_ORTHOTROPIC,
          help='Contraction along axis 2 per strain along axis 1 under a stress along axis 1 (the major ratio when E_1 '
               '> E_2); nu_12^2 < E_1 / E_2.',
          tip='Contraction across per stretch along the first axis.'),
    _modulus('G_12', 'Shear modulus 12', 'Shear modulus in the plane of the layer.', 5e9),
    _modulus('G_13', 'Shear modulus 13', 'Shear modulus through the thickness, along axis 1.', 5e9),
    _modulus('G_23', 'Shear modulus 23', 'Shear modulus through the thickness, along axis 2.', 3.5e9),
    Param('rho', 'float', 0.0, label='Density', unit='kg/m^3', min=0.0, visible_if=_ENTERED,
          help="constants 'isotropic' / 'orthotropic': mass density (0: a massless layer; modes and dynamics need mass "
               'somewhere in every section).',
          tip='Mass density, used by eigenfrequencies and dynamics.'),
    Param('angle', 'float', 0.0, label='Angle of layer axis 1', unit='deg',
          help='Angle of layer axis 1 from element axis 1 (mesh x), counterclockwise about +z; turns the elastic, '
               'thermal, film-stress and piezoelectric axes of the layer together.',
          tip='Direction of the first layer axis, measured counterclockwise from x.'),
    Param('alpha_1', 'float', 0.0, label='Thermal expansion along axis 1', unit='1/K', visible_if=_NOT_MATERIAL,
          help="Linear thermal expansion along axis 1 ('material': alpha of that material instead).",
          tip='Thermal expansion coefficient of the layer.'),
    Param('alpha_2', 'float', None, label='Thermal expansion along axis 2', unit='1/K', optional=True,
          visible_if=_NOT_MATERIAL, help='Linear thermal expansion along axis 2; empty: alpha_1.',
          tip='Thermal expansion across the first axis; empty uses the same value.'),
    Param('stress_1', 'float', 0.0, label='Film stress along axis 1', unit='Pa',
          help='Stress (tension > 0) the layer has while the section is held flat and unstretched, i.e. as deposited '
               'on a rigid support; the released structure then stretches and bends until it balances.',
          tip='Built-in stress of the film as deposited, before the structure is released. Tension is positive.'),
    Param('stress_2', 'float', None, label='Film stress along axis 2', unit='Pa', optional=True,
          help='As stress_1, along axis 2; empty: stress_1 (an equibiaxial film stress).',
          tip='Built-in stress across the first axis; empty uses the same value.'),
    Param('stress_12', 'float', 0.0, label='Film shear stress', unit='Pa', help='Built-in shear stress in layer axes.',
          tip='Built-in shear stress; normally 0.'),
    Param('loss_factor', 'float', None, label='Mechanical loss factor', unit='1', min=0.0, optional=True,
          help='frequency_response study: structural loss factor eta of the layer, its elastic stiffness times (1 + j '
               'eta). Empty: the mechanical_loss_factor of the material the layer is made of (0 for constants entered '
               'here).',
          tip='Damping of this layer as a fraction of its stiffness. Used only by the frequency response study.'),
    Param('piezoelectric', 'choice', 'none', label='Piezoelectric data', choices=('none', 'd31', 'e31_f'),
          choice_labels=(('none', 'None'), ('d31', 'Strain per field (d31)'),
                         ('e31_f', 'Stress per field (e31,f of a film)')),
          help="'d31': free strain d_31 E_3, d_32 E_3 of the layer; 'e31_f': effective film constants, stress -e E_3 "
               'of the held layer (e_31,f = d_31 E_1 / (1 - nu) for an isotropic plane). E_3 = -voltage / thickness.',
          tip='Whether a voltage across this layer strains it, and which constant of the datasheet you have.'),
    Param('d_31', 'float', 0.0, label='d31', unit='m/V', visible_if=(('piezoelectric', ('d31',)),),
          help='Strain along axis 1 per field along +z. The layer is poled along +z (its +3 axis points to the top); '
               'for a film poled downwards change the sign.',
          tip='Strain per electric field (negative for most ceramics, poled upwards).'),
    Param('d_32', 'float', None, label='d32', unit='m/V', optional=True, visible_if=(('piezoelectric', ('d31',)),),
          help='As d_31, along axis 2; empty: d_31.', tip='Strain per field across the first axis; empty: the same.'),
    Param('e_31f', 'float', 0.0, label='e31,f', unit='C/m^2', visible_if=(('piezoelectric', ('e31_f',)),),
          help='Effective film constant along axis 1, poled along +z: a layer held in the plane has the stress -e_31,f '
               'E_3.',
          tip='Thin-film piezoelectric constant (negative for most films, poled upwards).'),
    Param('e_32f', 'float', None, label='e32,f', unit='C/m^2', optional=True,
          visible_if=(('piezoelectric', ('e31_f',)),), help='As e_31f, along axis 2; empty: e_31f.',
          tip='Constant across the first axis; empty uses the same value.'),
    Param('voltage', 'float', 0.0, label='Voltage (top minus bottom)', unit='V', time_dependent=True,
          visible_if=_PIEZO,
          help='V = potential of the top face minus that of the bottom face (may use t): E_3 = -V / thickness, so with '
               'd_31 < 0 a positive voltage stretches the layer. frequency_response: the amplitude (at t = 0) of the '
               'harmonic drive, phase 0.',
          tip='Voltage of the top electrode relative to the bottom one. In a frequency response study it is the '
              'amplitude of the alternating voltage.'),
    Param('bias_voltage', 'float', 0.0, label='Constant bias voltage', unit='V', visible_if=_PIEZO,
          help='Constant voltage added to `voltage` in every study; in a frequency_response it does not drive but '
               'prestresses the section (shell with prestressed_modes or large_deflection).',
          tip='A dc voltage on top of the voltage above. In a frequency response study it stays constant while the '
              'other one oscillates.'),
    Param('relative_permittivity', 'float', 1.0, label='Relative permittivity', unit='1', min=0.0, min_exclusive=True,
          visible_if=_PIEZO,
          help='epsilon_33 / epsilon_0 at constant in-plane strain, read by layer_charge only (from the stress-free '
               'value: subtract e_31,f d_31 + e_32,f d_32).',
          tip='Permittivity across the film; only the electrode charge uses it.'),
)


def _spec_material(spec, name):
    for material in spec.materials:
        if material.name == name:
            return material
    raise ValueError(f'unknown material {name!r}')


def _material_constants(spec, name, parameters) -> dict:
    """{'youngs_modulus', 'poisson_ratio', 'rho', 'alpha', 'mechanical_loss_factor': float} of a model material;
    ValueError when E or nu is missing or one of them is no constant."""
    from ...materials import effective_material_data   # open_sol.materials imports physics packages
    material = _spec_material(spec, name)
    properties, _ = effective_material_data(material.library, material.properties, material.dispersion)
    constants = {}
    for key, required in (('youngs_modulus', True), ('poisson_ratio', True), ('rho', False), ('alpha', False),
                          ('mechanical_loss_factor', False)):
        raw = properties.get(key)
        if raw is None and required:
            raise ValueError(f"material '{name}' has no {key}")
        value = 0.0 if raw is None else plain_value(raw, parameters)
        if value is None:
            raise ValueError(f"{key} of material '{name}' is no constant (a layer takes constants only)")
        constants[key] = value
    if any(properties.get(key) is not None for key in ('alpha_xx', 'alpha_yy', 'alpha_zz')):
        raise ValueError(f"material '{name}' expands by direction: enter the layer constants and alpha_1, alpha_2 here")
    return constants


def _isotropic(e, nu) -> tuple:
    shear = e / (2.0 * (1.0 + nu))
    return (e, e, nu, shear, shear, shear)


def _pair(first, second) -> tuple:
    return (first, first if second is None else second)


# the switch constant_load (shell only: the plate's linear buckling scales its given prestress, not the film stress)
_SHELL_LAYER_PARAMS = (*_LAYER_PARAMS, CONSTANT_LAYER_PARAM)


def layer_without_load(feature) -> bool:
    """A layer feature without film stress and voltage, as entered (constant_load_issues, no_load)."""
    params = feature.params or {}
    return feature.type == LAYER_FEATURE and params.get('piezoelectric', 'none') == 'none' and not any(
        params.get(name) for name in ('stress_1', 'stress_2', 'stress_12'))


def _layer(spec, name, values, parameters, cells, voltage) -> Layer:
    """laminate.Layer of the resolved values of a layer feature."""
    source = values['constants']
    elastic, rho, expansion = None, None, _pair(values['alpha_1'], values['alpha_2'])
    loss = values['loss_factor']
    if loss is None and source != 'drawn':
        loss = 0.0
    if source == 'material':
        if not values['layer_material']:
            raise ValueError(f"layer '{name}' names no layer_material")
        constants = _material_constants(spec, values['layer_material'], parameters)
        elastic = _isotropic(constants['youngs_modulus'], constants['poisson_ratio'])
        rho, expansion = constants['rho'], (constants['alpha'],) * 2
        if values['loss_factor'] is None:
            loss = constants['mechanical_loss_factor']
    elif source == 'isotropic':
        elastic, rho = _isotropic(values['E'], values['nu']), values['rho']
    elif source == 'orthotropic':
        elastic = tuple(values[key] for key in ('E_1', 'E_2', 'nu_12', 'G_12', 'G_13', 'G_23'))
        rho = values['rho']
    piezo, coefficients = '', (0.0, 0.0)
    if values['piezoelectric'] == 'd31':
        piezo, coefficients = 'strain', _pair(values['d_31'], values['d_32'])
    elif values['piezoelectric'] == 'e31_f':
        piezo, coefficients = 'stress', _pair(values['e_31f'], values['e_32f'])
    return Layer(name, cells, values['thickness'], elastic, rho, math.radians(values['angle']), expansion,
                 (*_pair(values['stress_1'], values['stress_2']), values['stress_12']), piezo, coefficients,
                 voltage if piezo else None, values['relative_permittivity'],
                 values['bias_voltage'] if piezo else 0.0, loss, bool(values.get(CONSTANT_LOAD)))


def _cells(ctx, selection):
    mask = ctx.domain_mask(selection.entities)
    return mask, np.asarray(to_host(mask), dtype=bool).reshape(-1)


def _apply_layer(ctx, solver, feature_spec, values, selection):
    _, cells = _cells(ctx, selection)
    voltage = time_function(ctx, values['voltage']) if values['piezoelectric'] != 'none' else None
    return solver.add_layer(_layer(ctx.spec, feature_spec.name, values, ctx.parameters, cells, voltage))


def _apply_thermal_load(ctx, solver, feature_spec, values, selection):
    mask, cells = _cells(ctx, selection)
    fields = []
    for name in ('temperature_change', 'temperature_gradient'):
        field = np.asarray(to_host(ctx.eval_field(values[name], mask)), dtype=np.float64)
        field = np.broadcast_to(field.reshape(-1) if field.ndim else field, cells.shape)
        fields.append(np.where(cells, field, 0.0))
    constant = {'constant': True} if values.get(CONSTANT_LOAD) else {}   # the shell's switch
    solver.add_thermal_load(*fields, time_function(ctx, values['time_factor']), **constant)


# ---- result features ----
def _apply_selected_cells(ctx, solver, feature_spec, values, selection):
    return _cells(ctx, selection)[1]


def _layer_stress_result(session, solver, cells, feature_spec, options):
    return {'kind': 'table',
            'columns': ['layer', 'face', 'stress_11', 'stress_22', 'stress_12', 'von_mises_max', 'principal_max',
                        'principal_min'],
            'units': ['', '', *(('Pa',) * 6)], 'rows': solver.layer_stress_rows(cells)}


_BOW_UNITS = {'curvature_xx': '1/m', 'curvature_yy': '1/m', 'curvature_xy': '1/m', 'bow': 'm', 'peak_to_valley': 'm',
              'residual': 'm'}


def _bow_result(session, solver, cells, feature_spec, options):
    fit = solver.curvature(cells)
    return {'kind': 'table', 'columns': ['feature', *_BOW_UNITS], 'units': ['', *_BOW_UNITS.values()],
            'rows': [[feature_spec.name, *(fit[name] for name in _BOW_UNITS)]], **fit}


_CHARGE_UNITS = {'voltage': 'V', 'charge': 'C', 'capacitance_blocked': 'F', 'capacitance': 'F',
                 'open_circuit_voltage': 'V'}


def _apply_layer_charge(ctx, solver, feature_spec, values, selection):
    return solver.record_layer_charge(str(values['layer']))


def _layer_charge_result(session, solver, layer, feature_spec, options):
    if solver.shown_response is not None:
        return solver.response_charges(layer)
    charge = solver.layer_charge(layer)
    names = [name for name in _CHARGE_UNITS if name in charge]
    return {'kind': 'table', 'columns': ['layer', *names], 'units': ['', *(_CHARGE_UNITS[name] for name in names)],
            'rows': [[layer, *(charge[name] for name in names)]], **charge}


# ---- deposition table (laminate.blanket_states) ----
DEPOSITION_TABLE = 'deposition_table'
_OVERESTIMATE_LIMIT = 0.05   # of the curvature by small-deflection theory: warned above it


def _apply_deposition(ctx, solver, feature_spec, values, selection):
    return (_cells(ctx, selection)[1], values)


def _blanket_layers(solver, cells, name) -> list:
    """The layers over `cells` with the constants of the drawn material filled in; ValueError when one covers only a
    part of the cells or the drawn material varies."""
    layers = []
    for layer in solver.layers.layers:
        covered = layer.cells[cells]
        if not covered.any():
            continue
        if not covered.all():
            raise ValueError(f"deposition_table '{name}': layer '{layer.name}' covers only a part of the selected "
                             'domains; select an area with one stack')
        if layer.elastic is None:
            materials = solver.domain.materials
            constants = [np.unique(np.asarray(to_host(array), dtype=np.float64).reshape(-1)[cells])
                         for array in (materials.youngs_modulus, materials.poisson_ratio)]
            if any(values.size != 1 for values in constants):
                raise ValueError(f"deposition_table '{name}': the drawn material of layer '{layer.name}' varies over "
                                 'the selected domains')
            layer = replace(layer, elastic=_isotropic(*(float(values[0]) for values in constants)))
        layers.append(layer)
    if not layers:
        raise ValueError(f"deposition_table '{name}': no layer covers the selected domains")
    return layers


def _deposition_result(session, solver, runtime, feature_spec, options):
    from .laminate import blanket_states
    cells, values = runtime
    layers = _blanket_layers(solver, cells, feature_spec.name)
    temperatures = list(values['deposition_temperatures'] or [293.15] * len(layers))
    if len(temperatures) != len(layers):
        raise ValueError(f"deposition_table '{feature_spec.name}': {len(temperatures)} deposition temperatures for "
                         f"{len(layers)} layers ({', '.join(layer.name for layer in layers)}): one per layer, the "
                         'wafer first')
    states = blanket_states(layers, temperatures, values['final_temperature'])
    radius = 0.5 * values['diameter']
    rows, worst = [], 0.0
    for index, state in enumerate(states):
        k_xx, k_yy, _ = (float(value) for value in state['curvature'])
        mean = 0.5 * (k_xx + k_yy)
        overestimate = state['overestimate'] * radius ** 4
        worst = max(worst, overestimate)
        stresses = [value for stress in state['stress'] for value in (float(stress[0]), float(stress[1]))]
        rows.append([index, layers[index].name if index < len(layers) else 'final temperature', state['temperature'],
                     k_xx, k_yy, 1.0 / mean if mean else math.nan, -0.5 * mean * radius ** 2, overestimate,
                     *stresses, *([math.nan] * (2 * len(layers) - len(stresses)))])
    warnings = []
    if worst > _OVERESTIMATE_LIMIT:
        warnings.append(f"deposition_table '{feature_spec.name}': the bow is not small against the wafer thickness; "
                        f'the small-deflection curvature is too large by about {100.0 * worst:.3g} % (energy estimate '
                        'for a free disc)')
    return {'kind': 'table',
            'columns': ['step', 'layer', 'temperature', 'curvature_xx', 'curvature_yy', 'radius', 'bow', 'overestimate',
                        *(f'stress_{axis}_{layer.name}' for layer in layers for axis in ('11', '22'))],
            'units': ['', '', 'K', '1/m', '1/m', 'm', 'm', '1', *(['Pa'] * (2 * len(layers)))], 'rows': rows,
            'curvature_xx': rows[-1][3], 'curvature_yy': rows[-1][4], 'radius': rows[-1][5], 'bow': rows[-1][6],
            'overestimate': rows[-1][7], 'warnings': warnings}


# ---- validation ----
def _enabled(physics_spec, kind) -> list:
    return [feature for feature in physics_spec.features if feature.enabled and feature.type == kind]


def _validate_layer(vctx, physics_spec, feature_spec, values):
    path = feature_path(physics_spec, feature_spec)
    issues = []
    try:
        if values['constants'] == 'material':
            if not values['layer_material']:
                return [Issue('error', path, 'name the material of the layer (layer_material)')]
            constants = _material_constants(vctx.spec, values['layer_material'], vctx.parameters)
            plane_stress_stiffness(*_isotropic(constants['youngs_modulus'], constants['poisson_ratio'])[:4])
        elif values['constants'] == 'orthotropic':
            plane_stress_stiffness(values['E_1'], values['E_2'], values['nu_12'], values['G_12'])
    except (ValueError, ZeroDivisionError) as exc:
        issues.append(Issue('error', path, f'{exc}'))
    kind = values['piezoelectric']
    if kind != 'none' and not any(values[name] for name in (('d_31', 'd_32') if kind == 'd31' else ('e_31f', 'e_32f'))):
        issues.append(Issue('warning', path, 'the piezoelectric constants are 0: the voltage does nothing'))
    return issues


def _validate_needs_layers(vctx, physics_spec, feature_spec, values):
    if _enabled(physics_spec, LAYER_FEATURE):
        return []
    return [Issue('error', feature_path(physics_spec, feature_spec),
                  f"{feature_spec.type} '{feature_spec.name}' needs a layered section: add layer features")]


def _validate_layer_charge(vctx, physics_spec, feature_spec, values):
    names = [feature.name for feature in _enabled(physics_spec, LAYER_FEATURE)
             if (feature.params or {}).get('piezoelectric', 'none') != 'none']
    if values['layer'] in names:
        return []
    return [Issue('error', feature_path(physics_spec, feature_spec),
                  f"layer_charge: '{values['layer']}' is no piezoelectric layer of '{physics_spec.name}' (there: "
                  f"{', '.join(names) or 'none'})")]


def stack_issues(vctx, physics_spec, settings_values, probe_type) -> list:
    """Issues of the layered section of a plate / shell physics as a whole."""
    path = ('physics', physics_spec.name)
    layers = _enabled(physics_spec, LAYER_FEATURE)
    issues = []
    if not layers:
        for feature in _enabled(physics_spec, probe_type):
            if (feature.params or {}).get('component') in LAYER_FIELD_INFOS:
                issues.append(Issue('error', feature_path(physics_spec, feature),
                                    f"'{feature.params['component']}' is a layer stress: add layer features"))
        return issues
    names = [feature.name for feature in layers]
    shown = settings_values.get('stress_layer')
    if shown and shown not in names:
        issues.append(Issue('error', path, f"stress_layer '{shown}' is no enabled layer (there: {', '.join(names)})"))
    if len(layers) == 1:
        issues.append(Issue('info', path, f"the section under '{names[0]}' is that layer alone: the thickness setting "
                                          'applies only where no layer lies, so a film on a plate needs the plate as a '
                                          'layer too'))
    for coupling in vctx.spec.couplings:
        if (coupling.enabled and coupling.type == _MAGNETIC_THICKNESS_COUPLING
                and coupling.target == physics_spec.name):
            issues.append(Issue('error', ('coupling', coupling.name),
                                f"{coupling.type} multiplies the force density by the thickness setting of a "
                                f"homogeneous shell, but '{physics_spec.name}' has layers"))
    return issues


def layers_carry_mass(physics_spec) -> bool:
    """True when some layer brings its own density, so a drawn material may have none (the solver checks the mass of
    every section)."""
    return any((feature.params or {}).get('constants', 'drawn') != 'drawn'
               for feature in _enabled(physics_spec, LAYER_FEATURE))


def initial_stress_sources(vctx, physics_spec) -> list:
    """Names of the features and couplings that give the layers an initial stress (non-zero or not constant)."""
    def set_value(params, name):
        value = (params or {}).get(name)
        return value is not None and plain_value(value, vctx.parameters) != 0.0
    sources = []
    # a frequency_response reads `voltage` as its drive
    voltages = ('bias_voltage',) if vctx.study_type == FREQUENCY_RESPONSE_STUDY else ('voltage', 'bias_voltage')
    for layer in _enabled(physics_spec, LAYER_FEATURE):
        params = layer.params or {}
        if (any(set_value(params, name) for name in ('stress_1', 'stress_2', 'stress_12'))
                or (params.get('piezoelectric', 'none') != 'none'
                    and any(set_value(params, name) for name in voltages))):
            sources.append(layer.name)
    sources += [feature.name for feature in _enabled(physics_spec, 'thermal_load')]
    sources += [coupling.name for coupling in vctx.spec.couplings
                if coupling.enabled and coupling.type == HEAT_LAYERED_NAME and coupling.target == physics_spec.name]
    return sources


def in_plane_note(vctx, physics_spec) -> list:
    """Info for a plate whose layers have an initial stress."""
    sources = initial_stress_sources(vctx, physics_spec)
    if not sources:
        return []
    unseen = {EIGENFREQUENCY_STUDY: 'the natural frequencies do',
              FREQUENCY_RESPONSE_STUDY: 'the frequency response does'}
    modes = f', and {unseen[vctx.study_type]} not see it at all' if vctx.study_type in unseen else ''
    return [Issue('info', ('physics', physics_spec.name),
                  f"the initial stress of {', '.join(sources)} bends the plate, whose edges move freely in the plane "
                  f'(only the prestress settings act as an in-plane force){modes}. For a film stretched between held '
                  'edges use the shell type with a flat surface')]


# ---- features ----
_DEPOSITION_FEATURE = FeatureType(
    DEPOSITION_TABLE, 'Wafer bow layer by layer', 'monitor', 'domain', result_kind='table',
    params=(
        Param('diameter', 'float', 0.1, label='Wafer diameter', unit='m', min=0.0, min_exclusive=True,
              help='Diameter D of the bow -(mean curvature) D^2 / 8; the drawn size does not matter.',
              tip='Diameter of the whole wafer.'),
        Param('deposition_temperatures', 'float_list', None, label='Deposition temperatures', unit='K', optional=True,
              min=0.0, min_exclusive=True,
              help='One temperature per layer in the order of the layers; the first one belongs to the wafer, which is '
                   'free of thermal strain there. Empty: every step at 293.15 K.',
              tip='Temperature at which each layer is put on, the wafer first (its value: the temperature it starts '
                  'flat at).'),
        Param('final_temperature', 'float', None, label='Final temperature', unit='K', min=0.0, min_exclusive=True,
              optional=True, help='Adds a last row at this temperature with every layer present. Empty: no such row.',
              tip='For example room temperature, to see the cooled wafer.')),
    summary='Lists radius, bow and film stresses of a free wafer after every deposited layer.',
    description="Result 'table' from laminate theory alone, for the stack over the selected domains (each layer over "
                'all of them), whatever the supports and loads of the model: the first layer is the wafer, the others '
                'are deposited in their order on the wafer as strained and bowed by then, each with its film stress '
                'stress_1 / stress_2 / stress_12 at the moment of its deposit. (The solved plate instead puts every '
                'layer on a flat plate at once.) Per step: curvature_xx, curvature_yy [1/m] (positive: the edges stand '
                'higher), radius [m] of their mean, bow [m] = height of the middle above the edge, the mean stress_11 '
                'and stress_22 [Pa] of every layer present, and overestimate = the share by which small-deflection '
                'theory overstates the curvature because the wafer must also stretch, about (1 - nu) / 4 (bow / '
                'thickness)^2, with a warning above 0.05. thermal_load features and voltages do not enter; edges are '
                'not resolved.',
    apply=_apply_deposition, result=_deposition_result, validate=_validate_needs_layers, grids=(TRIANGLE_MESH,))


def layer_features(what) -> tuple:
    """The FeatureTypes of a layered `what` ('plate' / 'shell'); the deposition table only for the flat plate."""
    normal = '+z' if what == 'plate' else 'the surface normal'
    curved = '' if what == 'plate' else (' On curved surfaces x and y are the drawn (unrolled) coordinates and the '
                                         'deflection is the normal displacement.')
    return (
        FeatureType(
            LAYER_FEATURE, 'Layer', 'domain_condition', 'domain',
            params=_LAYER_PARAMS if what == 'plate' else _SHELL_LAYER_PARAMS,
            summary=f'Adds a layer on top of the {what} section on the selected domains: a film, a ply or a '
                    'piezoelectric sheet, with its own stiffness, built-in stress and thermal expansion.',
            description=f'Layers are stacked along {normal} in the order of the features (the first is the lowest); '
                        'per element only the layers covering it count, and elements without any keep the drawn '
                        'material with the thickness and shear_correction settings (under a layer both are unused: a '
                        'film on a plate needs the plate as a layer). Classical laminate stiffness A, B, D of '
                        'plane-stress layers, a transverse shear stiffness from the equilibrium shear stress of the '
                        'stack (no correction factor; one layer gives 5/6 G h), mass and rotary inertia of the stack. '
                        'Initial stress: film stress, -C alpha dT (thermal_load, heat) and the piezoelectric stress of '
                        'the voltage; they stretch and bend the section.',
            apply=_apply_layer, validate=_validate_layer, grids=(TRIANGLE_MESH,)),
        FeatureType(
            'thermal_load', 'Temperature change', 'domain_condition', 'domain',
            params=(Param('temperature_change', 'float', 0.0, label='Temperature change', unit='K',
                          field_dependent=True,
                          help='T minus the temperature at which the layers are free of thermal strain, at the drawn '
                               'surface z = 0 (may use x, y).',
                          tip='Temperature minus the one at which the layers fitted together, e.g. room minus '
                              'deposition temperature.'),
                    Param('temperature_gradient', 'float', 0.0, label='Gradient through the thickness', unit='K/m',
                          field_dependent=True, help=f'dT/dz along {normal} (may use x, y).',
                          tip='How much hotter it gets per metre towards the top.'),
                    TIME_FACTOR_PARAM, *(() if what == 'plate' else (CONSTANT_LOAD_PARAM,))),
            summary=f'Heats or cools the layers of the {what}: layers of different expansion bend it.',
            description='Temperature change dT(z) = (temperature_change + z temperature_gradient) x time_factor(t) of '
                        'every layer on the selected elements; the thermal strain is alpha dT. Several add, also to '
                        f'the temperature of a {HEAT_LAYERED_NAME} coupling.',
            apply=_apply_thermal_load, validate=_validate_needs_layers, grids=(TRIANGLE_MESH,)),
        FeatureType(
            'layer_stress', 'Layer stresses', 'monitor', 'domain', result_kind='table',
            summary='Lists the stress at the bottom and top of every layer on the selected domains.',
            description="Result 'table' per layer and face: the area means of stress_11, stress_22, stress_12 (element "
                        'axes: mesh x, y) and the extremes of the von Mises and in-plane principal stresses [Pa] over '
                        'the selected elements, initial stress included (mode shapes: the stress of the shape alone). '
                        'Constant per element; free-edge and interlaminar stresses are not resolved.',
            apply=_apply_selected_cells, result=_layer_stress_result, validate=_validate_needs_layers,
            grids=(TRIANGLE_MESH,)),
        FeatureType(
            'bow', 'Bow and curvature', 'monitor', 'domain', result_kind='table',
            summary=f'Fits the curvature and the bow of the deformed {what} on the selected domains.',
            description='Least-squares fit w = plane + (curvature_xx x^2 + 2 curvature_xy x y + curvature_yy y^2) / 2 '
                        "through the nodal deflections. Result 'table' (and extras): the curvatures [1/m] (positive: "
                        'the edges stand higher than the middle), bow [m] (fitted height of the middle above the '
                        'corners of the selection: negative for positive curvatures), peak_to_valley [m] about the '
                        f'best-fit plane, residual [m] (rms misfit of the parabola).{curved}',
            apply=_apply_selected_cells, result=_bow_result, grids=(TRIANGLE_MESH,)),
        FeatureType(
            'layer_charge', 'Electrode charge', 'monitor', None, result_kind='table',
            params=(Param('layer', 'str', '', label='Layer', help='Name of the piezoelectric layer feature.',
                          tip='Name of the piezoelectric layer whose electrodes are read.'),),
            summary='Charge, capacitance and open-circuit voltage of the electrodes of a piezoelectric layer.',
            description="Result 'table' (and extras) of the last static solve or time step: voltage [V] applied, "
                        'charge [C] of the top electrode (the whole layer is one capacitor; short circuit: voltage 0), '
                        'capacitance_blocked [F] (held strain); in linear static runs also capacitance [F] (free to '
                        'deform as supported) and open_circuit_voltage [V]: the voltage at which the charge would be 0 '
                        'under the same loads. D_3 = e_31,f strain_1 + e_32,f strain_2 + permittivity E_3 at the '
                        'middle of the layer, strain without its thermal part; no pyroelectric charge. '
                        'frequency_response: the complex amplitudes per frequency instead, charge_re / charge_im [C] '
                        'and, when the voltage of this layer drives, the admittance j omega charge / voltage [S] '
                        '(no dielectric loss).',
            apply=_apply_layer_charge, result=_layer_charge_result, validate=_validate_layer_charge,
            grids=(TRIANGLE_MESH,)),
        *((_DEPOSITION_FEATURE,) if what == 'plate' else ()),
    )


# ---- estimates ----
def layer_memory_items(what, physics_spec, mesh) -> tuple:
    count = len(_enabled(physics_spec, LAYER_FEATURE))
    if not count:
        return ()
    elements = 2 * int(mesh.n_nodes)
    return ((f'{what}: section integrals of {count} layer(s) (host)',
             elements * (_SECTION_BYTES + count * _LAYER_BYTES)),)


def layer_time_items(what, physics_spec, mesh) -> tuple:
    count = len(_enabled(physics_spec, LAYER_FEATURE))
    if not count:
        return ()
    elements = 2 * int(mesh.n_nodes)
    return (te.TimeItem(f'{what}: layered section integrals', 'setup', 1.0, 'guess',
                        (te.HostStream(20 * elements * (_SECTION_BYTES + count * _LAYER_BYTES)),
                         te.PythonCalls(100 * count))),)


# ---- coupling: heat -> layers ----
def _create_heat(ctx, coupling_spec, values, every):
    return CouplingTerm(coupling_spec.source, 'T', coupling_spec.target, TEMPERATURE_SLOT,
                        make_temperature_rise_transform(tuple(ctx.domain.materials.shape), ctx.xp), every=every,
                        name=coupling_spec.name, after_source_step=after_source_step(ctx, coupling_spec, every))


def _validate_heat(vctx, coupling_spec, values):
    path = ('coupling', coupling_spec.name)
    target, _ = physics_and_type(vctx, coupling_spec.target)
    if target is None:
        return []
    layers = _enabled(target, LAYER_FEATURE)
    if not layers:
        return [Issue('error', path, f"'{target.name}' has no layer features: the temperature acts on the thermal "
                                     'expansion of layers')]
    if not any((layer.params or {}).get('constants') == 'material' or (layer.params or {}).get('alpha_1')
               or (layer.params or {}).get('alpha_2') for layer in layers):
        return [Issue('info', path, 'no layer has a thermal expansion (alpha_1, alpha_2), so the temperature does '
                                    'nothing')]
    return []


def _writes_heat(vctx, coupling_spec):
    return {TEMPERATURE_SLOT: ''}


HEAT_LAYERED_THERMAL_STRAIN = CouplingType(
    HEAT_LAYERED_NAME, 'Thermal expansion of layers (heat -> plate, shell)', _HEAT_TYPE_NAME, _TARGET_TYPE_NAMES,
    summary='Heats the layers of a plate or shell with the temperature of a heat physics drawn on the same outline: '
            'layers of different expansion bend it.',
    description="Each transfer writes dT = T - T0 of the heat physics (T0: the temperature free of thermal strain) per "
                f'element into the {TEMPERATURE_SLOT} slot of a plate or shell with layers; the temperature is the '
                'same through the thickness (add a thermal_load for a gradient) and adds to the thermal_load features. '
                'Stationary: after the heat solve; time_dependent: after each heat step. One-way: the deformation does '
                'not change the heat flow. An eigenfrequency study does not see it unless the heat runs first as a '
                'background physics and the shell takes prestressed modes.',
    create=_create_heat, validate=_validate_heat, writes=_writes_heat, mesh_transfer='value',
    value_kind='interpolate')
