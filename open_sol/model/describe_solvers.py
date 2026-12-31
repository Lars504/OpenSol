"""describe <physics type>.solvers: the solver roles of one physics type, what Automatic picks and when, and the solver
types with the back ends each role takes; all of it read from the registry (SolverRole, SolverType, solver_misfit)."""
import json

from ..solvers.roles import GRID_KINDS, SOLVER_ROLES, TENSOR_GRID_KINDS, solver_misfit
from .schema import fill_defaults

_BACK_END_RULE = 'sparse_direct back_end / arpack_shift_invert factorization auto: '   # start of a note of the chapter

_GRID_TEXTS = {'line': 'the line of a 1D model', 'tensor_3d': 'a 3D tensor mesh'}   # kinds that are no MeshSpec.kind
_GRID_DIMENSIONS = {'line': 1, 'tensor': 2, 'tensor_3d': 3}


def role_solver_types(registry, physics_type, role) -> dict:
    """{solver type: {'grids': [kinds it fits], 'choices': {setting: [values the role takes]}}} of a role."""
    solver_role = physics_type.solver_roles[role]
    studies = solver_role.studies or physics_type.supported_studies
    grids = [grid for grid in GRID_KINDS
             if (grid in physics_type.grids or (grid in TENSOR_GRID_KINDS and 'tensor' in physics_type.grids))
             and _GRID_DIMENSIONS.get(grid, physics_type.dimensions[0]) in physics_type.dimensions]
    found = {}
    for solver_type in registry.solver_types():
        settings = {param.name: param for param in solver_type.params}
        limited = [name for name in dict.fromkeys((*solver_role.setting_choices, *solver_type.opt_in_settings))
                   if name in settings]
        taken = {name: solver_role.setting_choices[name][0] for name in limited if name in solver_role.setting_choices}
        if 'precision' in settings:   # any that both take
            taken['precision'] = next((name for name in solver_role.precisions if name in solver_type.precisions), None)
        values = {**fill_defaults(solver_type.params, {}), **taken}

        def fitting_grids(changed):
            return [grid for grid in grids if any(
                not solver_misfit(solver_type, {**values, **changed}, physics_type, role, study, backend, grid)
                for study in studies for backend in physics_type.backends)]

        fitted = fitting_grids({})
        if fitted:
            found[solver_type.name] = {'grids': fitted, 'choices': {
                name: [choice for choice in settings[name].choices if fitting_grids({name: choice})]
                for name in limited}}
    return found


def role_lines(name, roles, notes) -> list:
    """Markdown lines of describe <name>.solvers: roles = the chapter's physics_roles entry of the type, {} without one;
    notes = the chapter's."""
    if not roles:
        return [f'`{name}` hands no numerical job to a solver node: its solver has its own settings (describe {name}).']
    lines = []
    for role, entry in roles.items():
        only = f"; only in studies {', '.join(entry['studies'])}" if entry['studies'] else ''
        lines += [f"- `{role}` - {SOLVER_ROLES[role]}: operator {entry['operator']}, precisions "
                  f"{', '.join(entry['precisions'])}{only}",
                  f'  - Automatic (the role left out): {_automatic_text(entry)}']
        if entry['auto_back_end_by_grid']:
            by_grid = _by_place(entry['auto_back_end_by_grid'].items())
            lines.append(f"  - Its back end 'auto' is, on the gpu with nvmath-python: {by_grid}; else as said below")
        lines.append(f"  - Takes: {'; '.join(_type_text(kind, item) for kind, item in entry['solver_types'].items())}")
    first, item = next(((role, entry) for role, entry in roles.items() if entry['solver_types']), (None, None))
    if first is not None:
        node = {'name': 'my_solver', 'type': next(iter(item['solver_types'])), 'settings': {}}
        lines.append(f'- To choose: "solvers": [{json.dumps(node)}] in the model and "solvers": '
                     f'{json.dumps({first: "my_solver"})} in the physics; describe <solver type> has its settings.')
    rule = next(note for note in notes if note.startswith(_BACK_END_RULE))   # a renamed note fails here, not silently
    if any(kind in entry['solver_types'] for entry in roles.values() for kind in ('sparse_direct',
                                                                                 'arpack_shift_invert')):
        lines.append(f'- {rule}')
    return lines


def _automatic_text(entry) -> str:
    """What Automatic resolves to, the first that holds (SolverRole.automatic)."""
    cases = [f'{_choice_text(choice)} in a {key}' for key, choice in entry['automatic_by_study'].items()]
    if entry['automatic_by_grid']:
        cases.append(_by_place((grid, _choice_text(choice)) for grid, choice in entry['automatic_by_grid'].items()))
    cases += [f'{_choice_text(choice)} on the {backend}' for backend, choice in entry['automatic_by_backend'].items()]
    return '; else '.join([*cases, _choice_text({'type': entry['automatic'], 'settings': entry['automatic_settings']})])


def _by_place(pairs) -> str:
    """'cudss on tensor and triangles, cudss_mixed on tetrahedra' of (grid kind, what) pairs."""
    grids = {}
    for grid, what in pairs:
        grids.setdefault(what, []).append(_GRID_TEXTS.get(grid, grid))
    return ', '.join(f"{what} on {' / '.join(places)}" for what, places in grids.items())


def _choice_text(choice) -> str:
    settings = ', '.join(f'{name} {value}' for name, value in choice['settings'].items())
    return f"`{choice['type']}`{f' ({settings})' if settings else ''}"


def _type_text(name, item) -> str:
    choices = [f"{setting} {' | '.join(map(str, values))}" for setting, values in item['choices'].items() if values]
    grids = [grid for grid in item['grids'] if 'tensor' not in item['grids'] or grid not in _GRID_TEXTS]
    taken = f" ({', '.join(choices)})" if choices else ''
    return f"`{name}` on {' / '.join(_GRID_TEXTS.get(grid, grid) for grid in grids)}{taken}"
