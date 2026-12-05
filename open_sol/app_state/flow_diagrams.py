"""Small teaching pictures of the solve flow (MethodStep.diagram / SolveMethod.diagram): a toy mesh, a stencil, a
matrix pattern, an iteration. Each is an SVG string drawn from its parameters and the model's own numbers, so the
picture shows this model's case ('5 x 5 of your 100 x 10 cells', 'bandwidth 10'). Browser only (the Qt solve flow
shows the texts and equations without pictures). Qt-free, pure Python.

Contract of a diagram function (registered with @diagram(name, description)):
- called as fn(params, context): params = the 'key=value' pairs of the spec (strings), context = the model's numbers
  the solve flow knows (model.solve_flow mesh_context / physics_context, SolveFlow.context_of: a physics' boxes get
  its physics context, mesh and materials boxes their mesh's). A key it lacks is simply absent: draw the generic
  case. Numbers only the physics knows (unknowns per field, element order, components) go in the spec's params,
  which the estimator writes with the same resolved values as its texts ('sparsity:unknowns=12000,stencil=fem').
  Context keys:
    dimension      1 | 2 | 3 (the model)
    mesh_kind      'tensor' (rectangular cells) | 'triangles' | 'tetrahedra'
    nx ny nz       tensor: cells per axis inside the window (no padding; nz in 3D only)
    dx dy dz       tensor: the smallest window cell size per axis [m]
    x_widths ...   tensor: the cell widths from the low corner per axis: the padding_<axis> layer cells, then up to 16 [m]
    padding_x ...  tensor: padding / absorbing cells at the low side per axis
    cells          tensor: every cell, padding included; element meshes: the element count
    elements nodes edges faces   element meshes: counts (corner nodes; faces in 3D)
    h_min h_max    element meshes: smallest / largest element size [m]
    dt             tensor meshes of time-stepped physics: the grid's stable (Courant) time step [s]
    backend        'gpu' | 'cpu'
    study          the study type name ('stationary', 'time_dependent', 'frequency_domain', ...)
    duration       time_dependent: the simulated time [s]; steps: duration / dt rounded up (with dt)
    frequencies    frequency studies: the number of frequency / wavelength points
    wanted         eigen studies: the eigenpairs asked for
    iterations     optimization: the iteration limit
    tolerance      the tolerance of the physics' first solver job that has one (or of its nonlinear solve)
    residuals      after a run, when the summary records one: the residual of each round (nonlinear_solve)
    measured_steps measured_iterations measured_solves estimated_solves
                   after a run, on a solve-method step's card only: the counts the run measured for the step's
                   run-time items (time_check, by TimeItem.unit 'step' / 'iteration' / 'solve'; estimated_solves:
                   the estimate's solves when the run counts no solves) - draw them as measured
- returns one `<svg viewBox="0 0 W H" ...>` element, W <= 360, H <= 220, no width/height attributes (the page
  scales it), text >= 10 units, no scripts, no external references. Colours only through the page's CSS variables:
  var(--ink) var(--ink-2) var(--ink-3) var(--rule) var(--panel) var(--panel-2) var(--accent) and the four diagram
  colours var(--dg-1) .. var(--dg-4) (app.css defines them for light and dark), so the picture follows the theme.
- deterministic: the same params and context give the same SVG (the chart is cached).
- a spec naming no registered diagram, or bad params, raises ValueError (fail loudly; the selftest walks every
  diagram every solve method names).

The functions live in one module per family, imported by `_load` (add a module to FAMILY_MODULES): this one holds the
registry and the general pictures (meshes, stencils, matrices, linear solvers, time stepping)."""
import importlib

FAMILY_MODULES = ('flow_diagrams_general', 'flow_diagrams_waves', 'flow_diagrams_continuum')
_REGISTRY = {}      # name -> (function, description)
_loaded = False


def diagram(name, description):
    """Decorator registering fn(params, context) -> SVG string as diagram `name`."""
    def register(fn):
        if name in _REGISTRY:
            raise ValueError(f"flow diagram '{name}' registered twice ({_REGISTRY[name][0].__module__} and "
                             f'{fn.__module__})')
        _REGISTRY[name] = (fn, description)
        return fn
    return register


def _load():
    global _loaded
    if not _loaded:
        for module in FAMILY_MODULES:
            importlib.import_module(f'.{module}', __package__)
        _loaded = True


def diagrams() -> dict:
    """name -> description of every registered diagram."""
    _load()
    return {name: description for name, (_fn, description) in sorted(_REGISTRY.items())}


def parse_spec(spec) -> tuple:
    """'name' or 'name:key=value,key=value' -> (name, {key: value}); ValueError for a malformed spec."""
    name, _, rest = str(spec).partition(':')
    params = {}
    for part in filter(None, (item.strip() for item in rest.split(','))):
        key, sep, value = part.partition('=')
        if not sep or not key.strip():
            raise ValueError(f"flow diagram spec '{spec}': '{part}' is no key=value pair")
        params[key.strip()] = value.strip()
    if not name.strip():
        raise ValueError(f"flow diagram spec '{spec}' names no diagram")
    return name.strip(), params


def render(spec, context=None) -> str:
    """SVG of a diagram spec for the model numbers in `context`; ValueError for an unknown diagram."""
    _load()
    name, params = parse_spec(spec)
    if name not in _REGISTRY:
        raise ValueError(f"unknown flow diagram '{name}' (app_state.flow_diagrams: {', '.join(sorted(_REGISTRY))})")
    svg = _REGISTRY[name][0](params, dict(context or {}))
    if not isinstance(svg, str) or not svg.lstrip().startswith('<svg'):
        raise ValueError(f"flow diagram '{name}' returned no <svg> element")
    return svg
