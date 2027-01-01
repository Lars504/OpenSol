"""Nonlinear data of the material library for the nonlinear media ('from the material'): the library entry under a
feature's selection, its d_il / n2 / tpa_beta written into the resolved feature values, and what validation and build
say about them (the source, data far from the run's wavelengths, the two-photon edge, the optic axis)."""
from ...core.model_check import model_check_of
from ...core.nonlinear_crystals import CUT_ROTATIONS, chi2_from_voigt, rotate_tensor, voigt_matrix
from ...model.geometry import expand_entities
from ...model.schema import Issue, refusal_issue

MATERIAL_CHOICE = 'material'   # crystal_class (chi2_medium), strength (chi3_medium), kerr_data (nonlinear_medium)
WAVELENGTH_TOLERANCE = 0.1     # relative distance of the nearest input wavelength from the data's before a warning
_AXIS_COSINE = 0.999           # |cos| of the angle between the crystal c axis and the entry's optic axis (2.6 deg)
_OPTIC_AXES = {'x': 0, 'y': 1, 'z': 2}


def library_material(spec, entities):
    """materials.Material under a domain selection: every selected object (its last material, else the last background
    one; 'all': every material of the model) must have the same library entry; ValueError otherwise."""
    selections = [expand_entities(spec, material.selection) for material in spec.materials]
    objects = expand_entities(spec, entities)
    if not objects:
        raise ValueError('nothing is selected, so there is no material to take nonlinear data from')
    owners, background = {}, None
    for material, selected in zip(spec.materials, selections):
        owners.update((name, material) for name in selected)
        background = material if 'all' in selected else background
    if 'all' in objects:
        if background is None:
            raise ValueError("the selection 'all' also covers cells without a material: select the objects of the "
                             'nonlinear material to use its library data')
        found = list(spec.materials)
    else:
        found = [owners.get(name, background) for name in objects]
        bare = [name for name, material in zip(objects, found) if material is None]
        if bare:
            raise ValueError(f"{', '.join(bare)} has no material to take nonlinear data from")
    libraries = {material.library or None for material in found}
    names = ', '.join(sorted({material.name for material in found}))
    if None in libraries:
        raise ValueError(f'the selected region holds a material without a library entry ({names}): its nonlinear '
                         'coefficients must be typed in')
    if len(libraries) > 1:
        raise ValueError(f"the selected region holds several library materials ({', '.join(sorted(libraries))}): use "
                         'one nonlinear medium per material')
    from ...materials import REGISTRY   # materials imports physics.em
    library = libraries.pop()
    if library not in REGISTRY:
        raise ValueError(f"unknown library material '{library}'")
    return REGISTRY[library]


def library_data(spec, entities, order):
    """(library name, SecondOrderData (order 2) | ThirdOrderData (3)) under a selection; ValueError without data."""
    material = library_material(spec, entities)
    data = None if material.nonlinear is None else (material.nonlinear.chi2 if order == 2 else material.nonlinear.chi3)
    if data is None:
        from ...materials import REGISTRY
        what = 'second-order coefficients' if order == 2 else 'Kerr data'
        have = sorted(name for name, entry in REGISTRY.items() if entry.nonlinear is not None
                      and (entry.nonlinear.chi2 if order == 2 else entry.nonlinear.chi3) is not None)
        raise ValueError(f"library material '{material.name}' has no {what}: type the coefficients in (materials with "
                         f"such data: {', '.join(have)})")
    return material.name, data


def library_d_tensor(spec, entities):
    """(library name, SecondOrderData, d (3, 3, 3) [m/V] in model axes) under a selection: the crystal turned as the
    entry's index data has it (c axis along its optic_axis by the cut of that name; '' = crystal axes along the model
    axes); ValueError without data."""
    name, data = library_data(spec, entities, 2)
    d_tensor = 0.5 * chi2_from_voigt(voigt_matrix(data.crystal_class, data.coefficients))
    return name, data, rotate_tensor(d_tensor, CUT_ROTATIONS[f'{data.optic_axis or "z"}_cut'])


def with_library_chi2(spec, entities, values):
    """Resolved chi2_medium values with the crystal class, d_il and SHG pump wavelength (Miller reference) of the
    selected library material; `values` itself unless crystal_class is 'material'."""
    if values['crystal_class'] != MATERIAL_CHOICE:
        return values
    data = library_data(spec, entities, 2)[1]
    return {**values, 'crystal_class': data.crystal_class, 'reference_wavelength': data.wavelength,
            **data.coefficients}


def with_library_chi3(spec, entities, values):
    """Resolved chi3_medium values with n2, tpa_beta, their index and wavelength of the selected library material;
    `values` itself unless strength is 'material'."""
    if values['strength'] != MATERIAL_CHOICE:
        return values
    data = library_data(spec, entities, 3)[1]
    return {**values, 'strength': 'n2_beta', 'n2': data.n2, 'tpa_beta': data.tpa_beta, 'background_index': data.index,
            'reference_wavelength': data.wavelength}


def raman_library_data(spec, entities):
    """(library name, RamanData) under a selection; ValueError without data."""
    material = library_material(spec, entities)
    if material.nonlinear is None or material.nonlinear.raman is None:
        from ...materials import REGISTRY
        have = sorted(name for name, entry in REGISTRY.items() if entry.nonlinear is not None
                      and entry.nonlinear.raman is not None)
        raise ValueError(f"library material '{material.name}' has no Raman data: type the Raman response in (materials "
                         f"with such data: {', '.join(have)})")
    return material.name, material.nonlinear.raman


def with_library_raman(spec, entities, values):
    """Resolved chi3_medium values with the Raman response ('glass' or 'crystal' and its numbers) of the selected
    library material; `values` itself unless raman is 'material'."""
    if values.get('raman') != MATERIAL_CHOICE:
        return values
    data = raman_library_data(spec, entities)[1]
    if data.fraction is not None:
        return {**values, 'raman': 'glass', 'raman_fraction': data.fraction, 'raman_depolarized': 0.0,
                'raman_oscillation_time': data.times[0], 'raman_decay_time': data.times[1]}
    return {**values, 'raman': 'crystal', 'raman_gain': data.gain, 'raman_wavelength': data.wavelength,
            'raman_frequency': data.frequency, 'raman_linewidth': data.linewidth}


def with_library_kerr(spec, entities, values):
    """Resolved FDTD nonlinear_medium values with n2 and tpa_beta of the selected library material; `values` itself
    unless kerr_data is 'material'."""
    if values.get('kerr_data') != MATERIAL_CHOICE:
        return values
    data = library_data(spec, entities, 3)[1]
    return {**values, 'n2': data.n2, 'tpa_beta': data.tpa_beta}


def _findings(name, data, wavelengths, c_axis, rescaled):
    """[(severity, message, consequence)] on library data in a run: 'info' the values, 'warning' no input wavelength
    near the data's (unless `rescaled`: Miller's rule), 'refuse' an input beyond the two-photon edge from the data, or a
    crystal c axis (model axes, None: not checked) off the entry's optic axis."""
    second_order = hasattr(data, 'coefficients')
    if second_order:
        numbers = (f'class {data.crystal_class}, '
                   + ', '.join(f'{key} = {value:.4g} m/V' for key, value in data.coefficients.items()))
    else:
        numbers = (f'n2 = {data.n2:.4g} m^2/W, tpa_beta = {data.tpa_beta:.4g} m/W'
                   + ('' if data.tpa_beta else ' (assumed: photons below half the band gap, no measurement)'))
    at = f'{data.wavelength * 1e6:.4g} um' + (' (pump of second-harmonic generation)' if second_order else '')
    findings = [('info', f"library data of '{name}': {numbers} at {at}. Uncertainty: {data.uncertainty}. Source: "
                         f'{data.reference}', '')]
    wavelengths = sorted(wavelengths or ())
    if wavelengths and not rescaled:
        nearest = min(wavelengths, key=lambda wavelength: abs(wavelength - data.wavelength))
        if abs(nearest - data.wavelength) > WAVELENGTH_TOLERANCE * data.wavelength:
            findings.append(('warning', f"the nonlinear data of '{name}' hold at {at}, the nearest input wavelength is "
                                        f'{nearest * 1e6:.4g} um: they are used unchanged although nonlinear '
                                        'coefficients depend on the wavelength', ''))
    edge = None if second_order else data.half_gap_wavelength
    if edge is not None:
        beyond = [wavelength for wavelength in wavelengths if (wavelength < edge) != (data.wavelength < edge)]
        if beyond:
            absorbing = data.wavelength >= edge
            findings.append((
                'refuse', f"input wavelength {beyond[0] * 1e6:.4g} um and the Kerr data of '{name}' "
                f'({data.wavelength * 1e6:.4g} um) lie on opposite sides of its two-photon edge ({edge * 1e6:.4g} um): '
                'type n2 and tpa_beta for this wavelength', 'the run uses the data unchanged'
                + (', so the two-photon absorption of this wavelength is missing' if absorbing else '')))
    optic_axis = data.optic_axis if second_order else ''
    if optic_axis and c_axis is not None and abs(float(c_axis[_OPTIC_AXES[optic_axis]])) < _AXIS_COSINE:
        findings.append((
            'refuse', f"library material '{name}' has its optic axis along {optic_axis}, but the orientation of the "
            'nonlinear tensor puts the crystal c axis elsewhere: set orientation (c along x: x_cut, c along y: '
            'y_cut, c along z: z_cut) or choose the material entry of that cut',
            'the linear index and the nonlinear tensor belong to different crystal orientations'))
    return findings


def library_issues(spec, path, entities, order, wavelengths, c_axis=None, rescaled=False) -> list:
    """Validation Issues of a medium that takes its data from the library (an error when it has none)."""
    try:
        name, data = library_data(spec, entities, order)
    except ValueError as exc:
        return [Issue('error', path, str(exc))]
    return [refusal_issue(spec, path, message, consequence) if severity == 'refuse' else Issue(severity, path, message)
            for severity, message, consequence in _findings(name, data, wavelengths, c_axis, rescaled)]


def validated_library_values(spec, path, entities, values, order, wavelengths, c_axis=None, rescaled=False,
                             replaced=()):
    """(values, issues) of a chi2_medium (order 2) / chi3_medium (3) in validation: the library data filled in with
    library_issues when asked for (values None when the material has none), else `values` and no issue. replaced: {param
    name: default} the library overrides, reported when the user set another value."""
    try:
        filled = (with_library_chi2 if order == 2 else with_library_chi3)(spec, entities, values)
    except ValueError as exc:
        return None, [Issue('error', path, str(exc))]
    if filled is values:
        return values, []
    issues = library_issues(spec, path, entities, order, wavelengths, c_axis, rescaled)
    ignored = [name for name, default in dict(replaced).items()
               if values.get(name) not in (None, default, filled[name])]
    if ignored:
        issues.append(Issue('warning', path, f"{', '.join(ignored)} set here is not used: the library data bring "
                                             + ', '.join(f'{name} = {filled[name]:.5g}' for name in ignored)))
    return filled, issues


def check_library_data(ctx, entities, order, wavelengths=None, c_axis=None):
    """Build backstop of library_issues: its refusals through the ModelCheck of the build (warnings: validation)."""
    name, data = library_data(ctx.spec, entities, order)
    for severity, message, consequence in _findings(name, data, wavelengths, c_axis, True):
        if severity == 'refuse':
            model_check_of(ctx.domain).refuse(message, consequence)
