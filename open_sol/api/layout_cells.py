"""Layout cells simulated from a script: layout_cell_model (a gdsfactory / kfactory / KLayout cell and a process stack
-> the em_fdtd_3d model of its S matrix, CPU only), simulate_cell (that model run -> SParameters at its ports) and
layout_lines_model (a vertical cut through a layout -> the R, L, G, C model of the metal lines it crosses)."""
import warnings

from ..io.fab_import import read_layout
from ..io.layout_tools import read_cell
from ..io.model_io import save_model
from ..model.fab_layout import Layout
from ..model.layout_cell import CellModel, cell_model
from ..model.layout_lines import LayoutLines, lines_model
from .common import _as_process_stack
from .run_pipeline import RunError, run


def layout_cell_model(cell, stack, ports=None, port_type='optical', port_layer=None, top_cell=None,
                      **options) -> CellModel:
    """The 3D FDTD model of a layout cell, without running it: .spec is a ModelSpec (check(model.spec) gives issues,
    mesh, memory and run-time estimates; save / run it like any other), .ports, .layers and .notes say what was built,
    .sparameters(results) reads the S matrix of a run. cell: a gdsfactory Component, a kfactory cell, a klayout.db Cell
    or Layout, or a fab file path; ports, port_type, port_layer and top_cell: io.layout_tools.read_cell (a cell without
    ports needs a table); stack: a ProcessStack, dict or stack file (model.process_stack); options: the keywords of
    model.layout_cell.cell_model (wavelength, n_wavelengths, modes, margin, window_layers, mesh, ...)."""
    stack = _as_process_stack(stack)
    layout, chosen, absorbed = read_cell(cell, ports=ports, port_type=port_type, port_layer=port_layer,
                                         top_cell=top_cell)
    return cell_model(layout, chosen, stack, absorbed=absorbed, **options)


def simulate_cell(cell, stack=None, out_dir=None, backend=None, progress=None, max_wall_time=None, **options):
    """core.sparameters.SParameters of a layout cell: s (f, n, n) complex over frequency [Hz], ports named as in the
    cell, power-normalised, phases referred to the cell's port positions in exp(+j omega t). cell: a layout cell with a
    stack and the options of layout_cell_model, or the CellModel that function returned (then without them). One 3D FDTD
    pulse per port and mode, blocking, on this thread; out_dir, backend, progress and max_wall_time as in run. The
    model's notes and the warnings of the run come as a RuntimeWarning each. RunError when the run did not complete. For
    fields as well: run model.spec yourself and take model.sparameters(results)."""
    if isinstance(cell, CellModel):
        if stack is not None or options:
            raise ValueError('simulate_cell: a CellModel is built already: leave out '
                             + ', '.join((['stack'] if stack is not None else []) + sorted(options)))
        model = cell
    else:
        if stack is None:
            raise ValueError('simulate_cell needs the process stack (materials and heights of the layout layers)')
        model = layout_cell_model(cell, stack, **options)
        if model.notes:
            warnings.warn('layout cell: ' + '; '.join(model.notes), RuntimeWarning, stacklevel=2)
    with run(model.spec, out_dir=out_dir, backend=backend, progress=progress, max_wall_time=max_wall_time,
             raise_on_failure=False) as results:
        if results.status != 'completed':
            message = results.summary().get('message') or 'see the log of the run'
            raise RunError(f'layout cell: the run ended as {results.status}: {message}', '')
        run_warnings = results.summary().get('warnings')
        if run_warnings:   # the Results that hold them end here
            warnings.warn('layout cell: ' + '; '.join(run_warnings), RuntimeWarning, stacklevel=2)
        return model.sparameters(results)


def layout_lines_model(layout, stack, start, end, ground, unit=None, cell=None, tolerance=None, out=None,
                       **options) -> LayoutLines:
    """The line parameters of the interconnect a layout shows along a vertical cut, as a model: .spec (check, save or
    run it like any other; its result 'currents' / 'line_parameters' holds R, L, G and C per length over frequency),
    .conductors (name, role, layers, position), .layers and .notes. layout: a fab file or list of files (unit, cell,
    tolerance as import_layout) or an in-memory model.fab_layout.Layout; stack: a ProcessStack, dict or stack file with
    sigma_dc of the metals and eps_dc of the insulators (lines show the width that its bias, sidewall_angle and blur
    leave them); start, end (x, y) [m] of the layout: the cut, perpendicular to the lines; ground: the return
    conductor, one name or several, of conductors, stack layers or window sides ('y_lo': a perfect conductor). options:
    floating, margin, mesh, unlisted, title and the parameters of the line_parameters feature
    (model.layout_lines.lines_model). out: the model is also saved there."""
    if not isinstance(layout, Layout):
        layout, _ = read_layout(layout, unit=unit, cell=cell, tolerance=tolerance)
    elif unit is not None or cell is not None or tolerance is not None:
        raise ValueError('layout_lines_model: unit, cell and tolerance are for files')
    model = lines_model(layout, _as_process_stack(stack), start, end, ground, **options)
    if out is not None:
        save_model(model.spec, out)
    return model
