"""What one comparison runs: a model loaded with its parameters, the sizes it is run at (as written, a finer mesh, or
the values of one parameter), and the model of each choice with that solver assigned to the box."""
import copy
from dataclasses import dataclass
from pathlib import Path

from ..io.results_io import json_safe
from ..model.schema import TENSOR_MESH, solver_backend
from ..model.spec import SolverSpec

MODELS_DIR = Path(__file__).resolve().parent / 'models'


@dataclass(frozen=True)
class Size:
    """One column of a comparison. kind: 'written', 'refine' (value: the factor all mesh lengths are divided by) or
    'scan' (value: the expression of the parameter `name`)."""
    kind: str = 'written'
    value: object = None
    name: str = ''

    @property
    def label(self) -> str:
        if self.kind == 'refine':
            return f'mesh x{self.value:g}'
        return f'{self.name} = {self.value}' if self.kind == 'scan' else 'as written'


def model_path(name) -> Path:
    """The model file of a path, or of the name of one of the package's own models (models/*.json)."""
    path = Path(name)
    if path.suffix.lower() == '.json' or path.exists():
        return path
    own = MODELS_DIR / f'{name}.json'
    if own.is_file():
        return own
    raise FileNotFoundError(f"no model file '{name}' (models of the comparison itself: "
                            f"{', '.join(sorted(item.stem for item in MODELS_DIR.glob('*.json')))})")


def sizes_of(refine=(), scan=None) -> list:
    """[Size] of --refine factors or a --scan (name, values), in increasing factor; [as written] without either."""
    if refine and scan:
        raise ValueError('--refine and --scan both change the size of the model: give one of them')
    if scan:
        name, values = scan
        if len(set(values)) != len(values) or not values:
            raise ValueError(f'--scan {name}: give different values')
        return [Size('scan', value, name) for value in values]
    factors = sorted({float(factor) for factor in refine})
    if any(not factor > 0.0 for factor in factors):
        raise ValueError(f'--refine factors must be > 0, got {factors}')
    return [Size() if factor == 1.0 else Size('refine', factor) for factor in factors] or [Size()]


def set_parameters(spec, parameters) -> None:
    """Set the expressions {name: str | number} of the model; ValueError for a name it does not have."""
    known = [parameter.name for parameter in spec.parameters]
    unknown = [name for name in parameters if name not in known]
    if unknown:
        raise ValueError(f"no parameter named {', '.join(map(repr, unknown))}; the model has: "
                         f"{', '.join(known) or 'none'}")
    for name, value in parameters.items():
        spec.parameter(name).expression = value if isinstance(value, str) else repr(float(value))


def spec_at(spec, size):
    """A copy of the model at a Size."""
    sized = copy.deepcopy(spec)
    if size.kind == 'scan':
        set_parameters(sized, {size.name: size.value})
    elif size.kind == 'refine':
        refine_meshes(sized, size.value)
    return sized


def _over(value, factor):
    """A length (number, expression or None) divided by factor."""
    if value is None:
        return None
    return f'({value}) / {factor!r}' if isinstance(value, str) else value / factor


def _count(value, factor):
    """A count (number or expression) times factor, a whole number."""
    return f'floor(({value}) * {factor!r} + 0.5)' if isinstance(value, str) else max(int(round(value * factor)), 1)


def _between(low, high, fraction):
    if isinstance(low, str) or isinstance(high, str):
        return f'({low}) * {1.0 - fraction!r} + ({high}) * {fraction!r}'
    return low * (1.0 - fraction) + high * fraction


def refine_meshes(spec, factor) -> None:
    """Divide every length that sets a cell size by factor on every mesh the study uses, in place. The growth ratios,
    the margins and the thickness of boundary layers stay; ValueError for a mesh that has no such length."""
    factor = float(factor)
    for mesh in spec.used_meshes():
        if mesh.mode == 'auto' and mesh.dx is None:
            if mesh.wavelength_min is None and mesh.points_per_wavelength is None:
                raise ValueError(f"mesh '{mesh.name}' is automatic without a cell size, so nothing in it can be made "
                                 "finer: give it a cell size, or compare over a parameter (--scan)")
            if mesh.points_per_wavelength is None:
                raise ValueError(f"mesh '{mesh.name}' is automatic: set its points per wavelength to compare on finer "
                                 'meshes')
            points = mesh.points_per_wavelength
            mesh.points_per_wavelength = f'({points}) * {factor!r}' if isinstance(points, str) else points * factor
        mesh.dx, mesh.h_min, mesh.outer_dx = (_over(value, factor) for value in (mesh.dx, mesh.h_min, mesh.outer_dx))
        if mesh.kind != TENSOR_MESH:
            mesh.curvature_factor = _over(mesh.curvature_factor, factor)
            if isinstance(mesh.polar_segments, str) or mesh.polar_segments > 0:
                mesh.polar_segments = _count(mesh.polar_segments, factor)
        for item in mesh.refinements:
            item.dx, item.dx_x, item.dx_y, item.dx_z = (_over(value, factor)
                                                        for value in (item.dx, item.dx_x, item.dx_y, item.dx_z))
        for axis in mesh.axes:
            _refine_axis(mesh, axis, factor)
        mesh.size_points = [[*point[:-1], _over(point[-1], factor)] for point in mesh.size_points]
        for face in mesh.face_sizes:
            face.size = _over(face.size, factor)
        for layer in mesh.boundary_layers:   # the same total thickness in more rows
            growth = layer.growth
            layer.first, layer.layers = _over(layer.first, factor), _count(layer.layers, factor)
            layer.growth = (f'({growth}) ** {1.0 / factor!r}' if isinstance(growth, str) else growth ** (1.0 / factor))


def _refine_axis(mesh, axis, factor) -> None:
    for band in axis.bands:
        band.dx = _over(band.dx, factor)
    for segment in axis.segments:
        segment.cells = _count(segment.cells, factor)
    if axis.edges:
        if factor != int(factor):
            raise ValueError(f"mesh '{mesh.name}' lists the cell edges of its {axis.axis} axis: only whole factors can "
                             f'refine it, not {factor:g}')
        parts = int(factor)
        axis.edges = [_between(low, high, step / parts) if step else low
                      for low, high in zip(axis.edges[:-1], axis.edges[1:]) for step in range(parts)] + axis.edges[-1:]


def assign_choice(spec, box, choice) -> str:
    """Give the box of the model a new solver node with the settings of the choice and the model its backend, in place;
    the name of the node."""
    taken = {node.name for node in spec.solvers}
    name, index = choice.solver_type, 1
    while name in taken:
        index += 1
        name = f'{choice.solver_type}_{index}'
    spec.solvers.append(SolverSpec(name, choice.solver_type, dict(choice.settings)))
    spec.physics_by_name(box.physics).solvers[box.role] = name
    if solver_backend(spec) != choice.backend:
        spec.solver_defaults.backend = choice.backend
    return name


def mesh_sizes(summary) -> dict:
    """{'cells' of rectangular meshes and 'elements' of the others, summed over the meshes of a run} (summary.json
    'meshes'); the unknowns of a solver grow in proportion to them."""
    counts = {}
    for mesh in summary.get('meshes') or ():
        for name in ('elements', 'cells'):
            if isinstance(mesh.get(name), int):
                counts[name] = counts.get(name, 0) + mesh[name]
                break
    return json_safe(counts)
