"""Coupling types of the 2D solid with the EM types: solid_em_strain_optic (solid_mechanics strain -> the index slots of
every registered family-'em' type, an E13 'index' contributor) and em_solid_optical_force (em_fdfd_ez -> the solid's
body force, a 'sum' contributor), plus the optomechanics templates bound to the registered EM types; discovered and
registered by definitions.register."""
from ..model.definition_helpers import evaluates_to, is_axisymmetric, merged_materials
from ..model.schema import CouplingType, Issue, Param
from ..physics.em.index_reference import INDEX_SLOTS
from ..physics.mechanics.definition import (OPTICAL_FORCE_COUPLING, SOLID_3D_TYPE_NAME, SOLID_MECHANICS,
                                            SOLID_TYPE_NAME, STRAIN_OPTIC_COUPLING)
from ..physics.mechanics.definition_optomechanics import register_optomechanics_templates
from ..physics.mechanics.optical_force import make_optical_force_transforms
from ..physics.mechanics.solver import PLANE_STRESS
from ..physics.mechanics.strain_optic import make_strain_optic_transform
from .coupling_term import CouplingGroup, CouplingTerm
from .definitions import dispersive_background_issues, tensor_mesh_issues
from .index_terms import after_source_step, index_contributor, index_slots, target_type, writes_index_slots

_FDFD_EZ_TYPE_NAME = 'em_fdfd_ez'        # source of the optical force (E_z phasor)
_PHOTOELASTIC_NAMES = ('photoelastic_p11', 'photoelastic_p12')
_CROSS_SECTION_EM_TYPE = 'em_modes'      # the EM type whose xy plane is a cross-section like the solid's


# ---- coupling: solid -> EM strain-optic index (E13 'index' contributor) ----
def _create_strain_optic(ctx, coupling_spec, values, every):
    """One 'index' contributor per index slot of the target type, a CouplingGroup when several."""
    return index_contributor(ctx, coupling_spec, every, 'strain_xx',
                             lambda slot: make_strain_optic_transform(slot, values['deformation']))


def _validate_strain_optic(vctx, coupling_spec, values):
    """Error without an index slot on the target; info for an in-plane (top-view) EM target; warnings for dispersive
    materials and when nothing changes."""
    path = ('coupling', coupling_spec.name)
    physics_type = target_type(vctx, coupling_spec)
    if physics_type is None:
        return []
    if not index_slots(physics_type):
        return [Issue('error', path, f"target physics '{coupling_spec.target}' ({physics_type.name}) has no "
                                     f"permittivity slot ({', '.join(INDEX_SLOTS)})")]
    issues = []
    source = next((physics for physics in vctx.spec.physics if physics.name == coupling_spec.source), None)
    source_values = (vctx.values(SOLID_MECHANICS.settings, source.settings) if source is not None else None) or {}
    if is_axisymmetric(source_values):
        issues.append(Issue('info', path,
                            f"'{coupling_spec.source}' is axisymmetric: the hoop strain is the zz strain of the index "
                            'change (eps_phiphi of an (r, z) EM target), while the deformation term sqrt(1 + strain_xx '
                            '+ strain_yy) leaves the hoop stretch out'))
    elif physics_type.name != _CROSS_SECTION_EM_TYPE and source_values.get('out_of_plane') != PLANE_STRESS:
        issues.append(Issue('info', path,
                            f"'{coupling_spec.target}' is an in-plane EM physics: the solid's plane strain (eps_zz = 0) "
                            'describes a structure long along z; a top view of a thin film is closer to plane stress '
                            "(the solid's out_of_plane setting), else the out-of-plane strain and its index change are "
                            'approximate there'))
    photoelastic = False
    for material, properties, _ in merged_materials(vctx):
        if properties is None:   # reported at the material: may be photoelastic
            photoelastic = True
            continue
        if material.selection and any(evaluates_to(properties.get(name), vctx.parameters, lambda value: value != 0.0)
                                      for name in _PHOTOELASTIC_NAMES):
            photoelastic = True
    issues += dispersive_background_issues(
        vctx, path, 'the strain-optic transfer changes',
        'a photoelastic change too small by about (n(omega) / n0)^4, a deformation term by its square root: scale '
        'photoelastic_p11 / _p12 by that ratio at the wavelength of interest',
        _PHOTOELASTIC_NAMES, ('youngs_modulus',) if values['deformation'] else (), target_type=physics_type)
    if values['deformation']:
        issues.append(Issue('info', path, 'deformation on: the stretch image n sqrt(1 + strain_xx + strain_yy) is exact '
                                          'for isotropic in-plane strain only; under uniaxial strain (e_xx != e_yy) '
                                          'the anisotropic part of the transformation-optics image (mu or eps_xx / '
                                          'eps_yy) is left out, a first-order phase error along the stretched axis'))
    if not photoelastic and not values['deformation']:
        issues.append(Issue('warning', path, 'no selected material sets photoelastic_p11 / photoelastic_p12 and '
                                             'deformation is off: the coupling changes no index'))
    return issues


def _strain_optic_coupling_type(em_types):
    """solid_em_strain_optic from solid_mechanics to every registered family-'em' type (sorted names em_types)."""
    return CouplingType(
        STRAIN_OPTIC_COUPLING, 'Strain-optic effect (solid mechanics -> electromagnetic waves)', SOLID_TYPE_NAME,
        em_types,
        params=(Param('deformation', 'bool', True, label='Include deformation',
                      help='Also map the deformation onto the fixed grid: n x sqrt(1 + strain_xx + strain_yy) (total '
                           'strain; the phase-index convention of heat_em_thermo_optic, which then drops its (1 + alpha '
                           'dT) factor on the same EM physics). Off: the photoelastic part only. Exact for isotropic '
                           'in-plane strain only: a stretch e_xx != e_yy has an anisotropic image (E_z: mu_xx, mu_yy x '
                           '(1 -/+ (e_xx - e_yy)); H_z: eps_xx, eps_yy alike) no index slot holds, so the phase along a '
                           "stretched axis (a strip under uniaxial tension, a ring's hoop strain) is off to first order "
                           'in e_xx - e_yy.',
                      tip='Also account for the structure growing or shrinking, not only for the stress-induced '
                          'index change.'),),
        summary='Changes the refractive index of a wave physics from the strain of the solid mechanics: stress-induced '
                'birefringence and the stretching of the structure.',
        description='Strain-optic effect: each transfer writes, per permittivity component ii of the EM type (E_z '
                    'types: zz; H_z types: xx, yy; em_modes: all three), dn_ii = (n0_ii + dn_pe) sqrt(1 + w (strain_xx '
                    '+ strain_yy)) - n0_ii, dn_pe = -1/2 n0_ii^3 (photoelastic_p11 e_ii + photoelastic_p12 (e_jj + '
                    'e_kk)) of the elastic strain e = elastic_strain_* (strain - alpha dT, e_zz = -alpha_zz dT: a '
                    'measured dn/dT already contains the free thermal expansion), w = 1 with deformation (void cells: '
                    '0). Isotropic or cubic (axes along x, y, z) p11 / p12; the shear term p44 strain_xy is not '
                    'modelled. An E13 index contributor: with heat_em_thermo_optic / electrostatics_em_pockels on the '
                    'same physics the slot gets eps = (n0 + sum of dn)^2, all with one every (n0 of '
                    'dispersive materials: see heat_em_thermo_optic). Plane strain is exact for '
                    'a cross-section (em_modes); an in-plane EM target gets a validation info. Stationary: after the '
                    'solid solve; frequency_domain / mode_analysis: once after the background solve. Source '
                    f'solid_mechanics only ({SOLID_3D_TYPE_NAME}: solid_em_strain_optic_3d).',
        create=_create_strain_optic,
        validate=_validate_strain_optic,
        writes=writes_index_slots)


# ---- coupling: em_fdfd_ez -> solid optical force ----
def _writes_optical_force(vctx, coupling_spec):
    return {'body_force_x': 'sum', 'body_force_y': 'sum'}


def _create_optical_force(ctx, coupling_spec, values, every):
    """CouplingGroup of the two E13 'sum' body-force terms sharing one OpticalForceDensity."""
    force_x, force_y = make_optical_force_transforms(ctx.domain)
    terms = [CouplingTerm(coupling_spec.source, 'ez_re', coupling_spec.target, slot, transform, every=1,
                          name=f'{coupling_spec.name}.{slot}', contribution='sum')
             for slot, transform in (('body_force_x', force_x), ('body_force_y', force_y))]
    return CouplingGroup(terms, every=every, name=coupling_spec.name,
                         after_source_step=after_source_step(ctx, coupling_spec, every))


def _validate_optical_force(vctx, coupling_spec, values):
    """Error when the EM source runs on an element mesh (the force is computed on its tensor cell faces); warning for
    dispersive solids."""
    issues = tensor_mesh_issues(vctx, coupling_spec, 'source', 'the optical force is built from the eps_r jumps across '
                                                              'tensor cell faces')
    return [*(issues or []), *dispersive_background_issues(
        vctx, ('coupling', coupling_spec.name), 'the optical force counts', 'use a material without poles, with the '
        'eps_r of the wavelength', ('youngs_modulus', 'c11'))]


OPTICAL_FORCE_TYPE = CouplingType(
    OPTICAL_FORCE_COUPLING, 'Optical force (electromagnetic waves -> solid mechanics)', _FDFD_EZ_TYPE_NAME,
    SOLID_TYPE_NAME,
    summary='Applies the force light exerts on material boundaries (radiation pressure, gradient force) to the solid '
            'mechanics. Needs a frequency-domain wave physics with the electric field out of the plane.',
    description='Optical (Maxwell-stress) force density f = -(eps0 / 4) |E_z|^2 grad eps_r, time-averaged (peak '
                'phasor E_z of the last em_fdfd_ez solve; non-magnetic; electrostriction, the absorption force and the '
                'sigma_e / pole part of eps ignored), as a face jump: each cell face carries -(eps0 / 4) |E_z|^2 (eps_r '
                'jump) x its length, split between its solid cells (c11 > 0, else youngs_modulus > 0) per area, so a '
                "dielectric boundary's force lands in full in the solid beside it (|E_z|^2 is continuous there). Adds "
                'into body_force_x / _y (sums with magnetic_solid_lorentz_force, one every; no field_transfer into '
                "those slots). em_fdfd_ez only (em_fdfd_hz's in-plane E has a discontinuous normal part), on a "
                'tensor mesh (validation error on triangles; the solid may sit on another mesh). Use a stationary '
                'study (frequency_domain does not feed harmonic solutions back).',
    create=_create_optical_force,
    validate=_validate_optical_force,
    writes=_writes_optical_force,
    # across meshes: computed on the EM mesh (the solid's stiffness painted there too), N/m^3 moved conservatively
    mesh_transfer='value', partner_materials=True)


def register(registry, physics):
    """With solid_mechanics registered: solid_em_strain_optic (to every family-'em' type, when there is one),
    em_solid_optical_force (with em_fdfd_ez) and the optomechanics templates (definition_optomechanics, per registered
    EM type); physics: definitions.RegisteredPhysics, so EM packages registered after mechanics count too."""
    if SOLID_TYPE_NAME not in physics.names:
        return
    if physics.em_types:
        registry.register_coupling(_strain_optic_coupling_type(physics.em_types))
    if _FDFD_EZ_TYPE_NAME in physics.names:
        registry.register_coupling(OPTICAL_FORCE_TYPE)
    register_optomechanics_templates(registry, physics.em_types)
