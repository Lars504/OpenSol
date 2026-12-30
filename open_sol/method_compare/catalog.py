"""The solver boxes of a model and the choices each of them has, read from the registry: every solver type that fills
the box's role with every combination of its choice settings, kept where `roles.solver_misfit` admits it for this
physics, study, mesh kind and backend. What is not installed here stays listed with the reason. CPU, GUI-thread safe
unless ask_device."""
import itertools
from dataclasses import dataclass

from ..core.run_times import solver_step
from ..model.expressions import evaluate_parameters
from ..model.schema import (expected_auto_choice, fill_defaults, known_physics, resolved_solvers, solver_backend,
                            solver_grid)
from ..solvers.roles import SOLVER_ROLES, resolved_precision, solver_misfit, unavailable_reason

PIVOTING = 'pivoting'   # sparse_direct.PIVOTING: a setting of host SuperLU, its other limits compared only when named
SUPERLU = ('scipy_splu', 'superlu')
LIBRARY_SETTINGS = ('back_end', 'factorization', 'coarse_back_end')   # each names a library for sparse factorisations
AUTOMATIC = 'auto'
_PROPER = ('Intel', 'MUMPS', 'GPU', 'Jacobi')   # keep their capital inside a text


@dataclass(frozen=True)
class Box:
    """One solver job of the model, a box of the solve flow: key, physics, role, title, what fills it now (label as in
    Choice, text) and whether that comes from Automatic."""
    key: str
    physics: str
    role: str
    title: str
    in_use: str
    in_use_text: str
    automatic: bool
    size_decides: bool = False   # its library is chosen by the size of the system during the run: in_use is a guess


@dataclass(frozen=True)
class Choice:
    """One way to fill a box on one backend. label: short name, what --choices matches; text: the words of the settings
    form; settings: those of the solver node to add; reason: why it cannot run here ('' when it can); on_request: run
    only when --choices names it."""
    label: str
    text: str
    solver_type: str
    settings: dict
    backend: str
    precision: str
    in_use: bool = False
    reason: str = ''
    on_request: bool = False

    @property
    def row(self) -> str:
        return row_of(self.label, self.backend)


def row_of(label, backend) -> str:
    """Name of a choice where both backends are listed: the graphics card is named, the processor is not."""
    return label if backend == 'cpu' else f'{label} @{backend}'


def choice_names(solver_type) -> tuple:
    return tuple(param.name for param in solver_type.params if param.kind == 'choice')


def _label_names(type_name, values) -> tuple:
    """Settings the short label of a type names, in order; other choice settings are added where they are not at their
    default."""
    if type_name == 'sparse_direct':
        return ('back_end',)
    if type_name == 'arpack_shift_invert':
        return ('factorization',)
    if type_name in ('pcg', 'block_eigen'):
        return ('precision', 'preconditioner')
    return ('precision',) if 'precision' in values else ()


def label_of(solver_type, values) -> str:
    """'sparse_direct:mumps', 'pcg:double/multigrid', 'banded', 'explicit_kernels:single/spectrum_precision=mixed'."""
    names = _label_names(solver_type.name, values)
    label = f"{solver_type.name}:{'/'.join(str(values[name]) for name in names)}" if names else solver_type.name
    defaults = {param.name: param.default for param in solver_type.params}
    return label + ''.join(f'/{name}={values[name]}' for name in choice_names(solver_type)
                           if name not in names and values[name] != defaults[name])


def text_of(solver_type, values) -> str:
    """The solver and its choice settings in the words of the settings form."""
    parts = [solver_type.label]
    for param in solver_type.params:
        if param.kind == 'choice' and (param.name in _label_names(solver_type.name, values)
                                       or values[param.name] != param.default):
            parts.append(dict(param.choice_labels).get(values[param.name], str(values[param.name])))
    return ', '.join([parts[0], *(part if part.startswith(_PROPER) else part[:1].lower() + part[1:]
                                  for part in parts[1:])])


def _runs_as(values, solver_role, backend, grid) -> dict:
    """values with an 'auto' library setting replaced by what it is expected to run as here, and a pivoting that changes
    nothing (another library, or the default limit by choice) by 'auto'."""
    expected = expected_auto_choice(values, solver_role, backend, grid)
    values = values if expected is None else {**values, expected[0]: expected[1]}
    if values.get('coarse_back_end') == AUTOMATIC:
        from ..solvers.nedelec_krylov import coarse_back_end
        values = {**values, 'coarse_back_end': coarse_back_end(AUTOMATIC, backend)}
    if PIVOTING in values and not _pivots(values):
        values = {**values, PIVOTING: AUTOMATIC}
    return values


def _pivots(values) -> bool:
    """Whether these values ask host SuperLU for another pivot limit than its default."""
    return (values.get(PIVOTING, AUTOMATIC) not in (AUTOMATIC, 'fast')
            and any(values.get(name) in SUPERLU for name in LIBRARY_SETTINGS))


def _size_decides(values, backend) -> bool:
    """Whether a library setting still 'auto' may become PARDISO by the size of the system (processor only)."""
    from ..solvers.host_direct import host_direct_available
    return (backend == 'cpu' and any(values.get(name) == AUTOMATIC for name in ('back_end', 'factorization'))
            and host_direct_available('pardiso'))


def solver_boxes(spec, registry, parameters=None) -> list:
    """The Boxes of the model whose solver can be chosen, in model order; ValueError where a solver node is wrong."""
    parameters = evaluate_parameters(spec.parameters) if parameters is None else parameters
    boxes = []
    for physics_spec, physics_type in known_physics(spec, registry):
        backend, grid = solver_backend(spec), solver_grid(spec, physics_spec)
        for role, solver in resolved_solvers(spec, registry, physics_spec, spec.study.type, parameters).items():
            values = _runs_as(solver.values, physics_type.solver_roles[role], backend, grid)
            boxes.append(Box(solver_step(physics_spec.name, role), physics_spec.name, role,
                             f'{physics_spec.name}: {SOLVER_ROLES[role].lower()}', label_of(solver.solver_type, values),
                             text_of(solver.solver_type, values), solver.node is None,
                             _size_decides(solver.values, backend)))
    return boxes


def find_box(spec, registry, key, parameters=None) -> Box:
    boxes = solver_boxes(spec, registry, parameters)
    for box in boxes:
        if box.key == key:
            return box
    raise ValueError(f"the model has no solver step '{key}' in this study; it has "
                     + (', '.join(box.key for box in boxes) or 'none: nothing to choose'))


def gpu_missing(ask_device=True) -> str:
    """Why nothing can run on the graphics card here ('': it can). ask_device False: no driver call, what a thread
    asked before counts."""
    from ..core.backend import cupy_installed, gpu_available
    if not cupy_installed():
        return 'cupy is not installed'
    if not ask_device and not gpu_available.cache_info().currsize:
        return ''
    return '' if gpu_available() else 'no graphics card answers'


def box_choices(spec, registry, box, backends=None, parameters=None, ask_device=True) -> tuple:
    """([Choice], [{'label', 'backend', 'reason'}] not offered) of a Box on the backends (None: the model's own). The
    settings that are no choice (tolerances, iteration limits) stay those of the model where it uses the same solver
    type; else they are the defaults of the type. 'auto' is no choice of its own: it runs as one of the others."""
    parameters = evaluate_parameters(spec.parameters) if parameters is None else parameters
    own_backend = solver_backend(spec)
    physics_spec = spec.physics_by_name(box.physics)
    physics_type, grid = registry.physics_type(physics_spec.type), solver_grid(spec, physics_spec)
    used = resolved_solvers(spec, registry, physics_spec, spec.study.type, parameters)[box.role]
    node = next((node for node in spec.solvers if node.name == used.node), None)
    used_type = used.solver_type.name
    kept = dict(node.settings) if node is not None else {
        param.name: used.values[param.name] for param in used.solver_type.params if param.kind != 'choice'}
    choices, not_offered = [], []
    for backend in (own_backend,) if backends is None else backends:
        no_device = gpu_missing(ask_device) if backend == 'gpu' else ''
        for solver_type in registry.solver_types():
            if box.role not in solver_type.roles:
                continue
            varied = [param for param in solver_type.params if param.kind == 'choice']
            for combination in itertools.product(*(param.choices for param in varied)):
                chosen = dict(zip((param.name for param in varied), combination))
                if any(chosen.get(name) == AUTOMATIC for name in LIBRARY_SETTINGS) or (
                        chosen.get(PIVOTING, AUTOMATIC) != AUTOMATIC and not _pivots(chosen)):
                    continue
                settings = {**(kept if solver_type.name == used_type else {}), **chosen}
                values = {**fill_defaults(solver_type.params, {}), **chosen}
                label = label_of(solver_type, values)
                misfit = solver_misfit(solver_type, values, physics_type, box.role, spec.study.type, backend, grid)
                if misfit:
                    not_offered.append({'label': label, 'text': text_of(solver_type, values), 'backend': backend,
                                        'reason': misfit})
                    continue
                in_use = backend == own_backend and label == box.in_use
                choices.append(Choice(label, text_of(solver_type, values), solver_type.name, settings, backend,
                                      _precision(solver_type, values), in_use,
                                      no_device or unavailable_reason(solver_type, values, backend),
                                      _pivots(chosen) and not in_use))
    choices.sort(key=lambda choice: (not choice.in_use, bool(choice.reason), choice.backend != own_backend))
    return choices, not_offered


def _precision(solver_type, values) -> str:
    """The precision a choice computes in, also where the name of its library holds it."""
    if any(str(values.get(name, '')).endswith('_mixed') for name in LIBRARY_SETTINGS):
        return 'mixed'
    return resolved_precision(solver_type, values)
