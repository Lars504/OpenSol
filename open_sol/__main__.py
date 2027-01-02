"""Command line python -m open_sol describe | check | profile | run | compare | app | show | circuit |
selftest | times | mesh-study | export | import-layout | check-layout; every command leaves a file (app --list and compare
--list only print).
Exit codes: 0 success, 1 model errors / run not completed / selftest not passed, 2 usage errors (incl. missing files),
NO_MEMORY_EXIT (check, run, app): too little free memory at that moment is the only reason, a later try can pass."""
import argparse
import json
import os
import re
import sys
import textwrap
import time
from pathlib import Path

from . import IMPORT_STARTED, __version__, api
from .api.app import APP_RESULT_FILE
from .api.common import apply_parameters
from .api.layout_check import read_rules
from .api.circuit_page import save_circuit_figures, write_circuit_page
from .api.photonic_circuits import RESULT_FILE, VARIATION_FILE, save_circuit_failure
from .api.run_page import RUN_PAGE_ENDING
from .core import host_memory
from .core.run_times import LEVELS as TIMING_LEVELS
from .io.model_io import is_circuit_file
from .io.results_io import json_safe, load_summary, write_json
from .io.run_status import ENDED as RUN_ENDED
from .io.run_status import read_run_status, run_status_lines
from .model.describe import SELFTEST_ABOUT, SHORT_VIEW_CHARS, UnknownTopicError, package_source, reference_files
from .model.estimation import value_with_error
from .model.expressions import error_message, evaluate_parameters, follow_on_groups, follow_on_text
from .model.layout_rules import RULES, rule_of_text, violation_text
from .model.parameter_study import GRID, LIST, SAMPLING_METHODS, run_label, yield_text
from .model.process_stack import UNLISTED_CHOICES
from .model.result_views import count_text
from .model.schema import get_registry
from .model.shape_starts import starts_table
from .model.structure_index import CONVENTIONS_PATH, STRUCTURE_INDEX_PATH, structure_index_text
from .model.study import cells_text
from .viz.common import plane_text

NO_MEMORY_EXIT = 3
_MAX_ISSUE_LINES = 30
_MAX_ERROR_LINES = 10
_MAX_RUN_LINES = 20   # of a parameter study; parameter_study.csv has all
_MAX_CIRCUIT_RUN_LINES = 40   # of a circuit variation; circuit_variation.json has all
_MAX_VIOLATION_LINES = 10   # per layout rule; the report file has all
_OUTLINE_KEYS = ('title', 'description', 'parameters', 'domain', 'geometry', 'selections', 'materials', 'physics',
                 'couplings', 'meshes', 'solvers', 'solver_defaults', 'study', 'derived_values', 'analytic_curves',
                 'derived_curves', 'app')


def main(argv=None) -> int:
    """Parse argv (default sys.argv[1:]), run one command and return its exit code."""
    _configure_streams()
    parser = _build_parser()
    started = IMPORT_STARTED if argv is None else time.perf_counter()   # argv: a call within a program
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:   # argparse: usage error (2) or --help (0)
        return 0 if exc.code is None else int(exc.code)
    args.started = started
    try:
        return args.handler(args)
    except OSError as exc:   # missing / unreadable input file or unwritable output
        print(f'open_sol: {exc}', file=sys.stderr)
        return 2


def _build_parser():
    parser = argparse.ArgumentParser(
        prog='python -m open_sol',
        description='open_sol headless interface: every command writes its report next to the model (or to --out).')
    commands = parser.add_subparsers(dest='command', required=True, metavar='command')

    describe_parser = commands.add_parser('describe', help='API reference generated from the registry: a topic, a '
                                                           'name inside one, or a search for words')
    describe_parser.add_argument('topic', nargs='*',
                                 help="one topic, e.g. 'spec', 'em_fdtd_ez', 'em_fdtd_ez.flux_monitor', 'examples'; a "
                                      "name inside the topics, e.g. 'flux_monitor' or 'heat.convection.h'; a Python "
                                      "tool for scripts, e.g. KerrResonator or open_sol.circuit; several "
                                      "names, e.g. heat superfluid_film.trap_table, to see each; or words to "
                                      "search every text for, e.g. vortex trap light (no quotes needed); 'examples' "
                                      "among the words: only example models")
    target = describe_parser.add_mutually_exclusive_group()
    target.add_argument('--out', metavar='FILE', help='write the text to FILE (UTF-8, LF line ends)')
    target.add_argument('--update-reference', action='store_true',
                        help=f'write the full text into {api.API_REFERENCE_PATH.name} in the package '
                             'folder (a local copy, not in git) and, '
                             f'in a repository checkout, {STRUCTURE_INDEX_PATH.name}')
    target.add_argument('--update-index', action='store_true',
                        help=f'rewrite only {STRUCTURE_INDEX_PATH.name}, the module index of a repository checkout')
    length = describe_parser.add_mutually_exclusive_group()
    length.add_argument('--brief', action='store_true',
                        help='a short view: one line per part of the topic (no topic: one line per topic; a search for '
                             f'examples: every hit). A text over {SHORT_VIEW_CHARS // 1000} kB comes so '
                             'unless --full or --out is given')
    length.add_argument('--full', action='store_true', help='the whole text, however long')
    describe_parser.add_argument('--search', action='store_true',
                                 help='search for the words even where they are topics or names')
    describe_parser.add_argument('--json', action='store_true', help='structured JSON instead of markdown text')
    describe_parser.set_defaults(handler=_describe)

    check_parser = commands.add_parser('check', help='CPU-only validation, mesh and step estimate -> check.json')
    check_parser.add_argument('model', help='model JSON file, or a photonic circuit file')
    check_parser.add_argument('--out', metavar='DIR', help='report directory (default <model dir>/<model stem>_out)')
    _add_set_argument(check_parser)
    check_parser.add_argument('--max-wall-time', type=float, metavar='S',
                              help='warn when the estimated run time exceeds S seconds')
    check_parser.add_argument('--json', action='store_true', help='print the report as JSON')
    check_parser.set_defaults(handler=_check)

    profile_parser = commands.add_parser('profile', help='measure this machine for the run-time estimates -> '
                                                         'time_profiles/time_profile_<backend>.json')
    profile_parser.add_argument('--backend', choices=('gpu', 'cpu'),
                                help='backend to measure (default: every available backend, cpu and gpu when a '
                                     'CUDA device answers)')
    profile_parser.add_argument('--quick', action='store_true', help='coarser curves in ~10 s instead of ~30 s')
    profile_parser.set_defaults(handler=_profile)

    run_parser = commands.add_parser('run', help='build and run a model -> summary.json, log.txt, results.npz, '
                                                 'model.json, figures/, a web page (--html)')
    run_parser.add_argument('model', nargs='?', help='model JSON file (or --module)')
    run_parser.add_argument('--module', metavar='NAME',
                            help="instead of a model: every example of a module (a folder of examples/, 'all', or a "
                                 "pattern as 'heat/slab*') once, each in a program of its own, to renew its times in "
                                 'the run history; nothing passes or fails. How many and how long is said first; the '
                                 'same command goes on where it was stopped')
    run_parser.add_argument('--out', metavar='DIR', help='report directory (default <model dir>/<model stem>_out; with --module '
                                                          './<module>_run_out)')
    run_parser.add_argument('--figures', action='store_true',
                            help='write figures/*.png: <key>.png per saved field and feature result, '
                                 'derived_<plot>.png, <result>_vs_<column>.png (table curves), curve_<name>.png '
                                 '(line curves), scene_3d.png (3D models: objects and the first saved field on '
                                 'x, y, z cut planes)')
    run_parser.add_argument('--html', metavar='FILE', nargs='?', const='',
                            help='write one self-contained web page of the whole run: description, errors and '
                                 'warnings, a picture to turn, colour and animate (the vibration modes of an '
                                 'eigenfrequency study, a helium film, else the first stored field, with a choice of '
                                 'the values of a sweep), the curves, and the derived values of every case with '
                                 'references and limits; default <out>/<model stem>_page.html (a page of another '
                                 'field: show DIR --html --what NAME)')
    run_parser.add_argument('--max-wall-time', type=float, metavar='S',
                            help='stop after S seconds of wall time (status timeout, partial results); with --module '
                                 'each example (default 600)')
    run_parser.add_argument('--no-arrays', action='store_true', help='do not write results.npz')
    run_parser.add_argument('--timing', choices=TIMING_LEVELS, default='basic',
                            help="what summary 'run_times' measures: basic (the seconds of every step of the solve "
                                 'flow), split (exact on the graphics card too, but slower) or functions (a table of '
                                 'the program functions per step and of the whole run: slower)')
    run_parser.add_argument('--jobs', metavar='N', type=_jobs,
                            help='run the cases of a parameter study or sweep in parallel on the cpu, each in a process '
                                 'of its own: a number, or auto = as many as the cores and the free memory allow. '
                                 'Results and files are the same as one after another (the default: the log says when '
                                 'auto would save much time). Cases that need the one before, and the graphics card, '
                                 'stay one after another')
    _add_set_argument(run_parser)
    run_parser.add_argument('--no-history', action='store_true',
                            help='do not add this run to the run history (times --history)')
    _add_series_arguments(run_parser, 'start a long series')
    run_parser.add_argument('--json', action='store_true', help='print summary.json on stdout (progress on stderr); with '
                                                                '--module the run history of its examples')
    run_parser.set_defaults(handler=_run)

    _add_compare_parser(commands)

    app_parser = commands.add_parser('app', help="run the app a model declares (its 'app' inputs and outputs) -> "
                                                 'app_result.json and app/<output>.png, or with --html a web page '
                                                 'over a grid of input values')
    app_parser.add_argument('model', help='model JSON file with an app section')
    app_parser.add_argument('--out', metavar='DIR', help='run directory (default <model dir>/<model stem>_app)')
    app_parser.add_argument('--set', action='append', default=[], metavar='NAME=EXPR', dest='values',
                            type=_override_pair,
                            help='value of an app input (repeatable; a number or an expression of the model '
                                 'parameters, within the input range), e.g. --set V_frac=0.5')
    app_parser.add_argument('--html', metavar='FILE', nargs='?', const='',
                            help='instead of one run: run the grid of --points values per input over [min, max] and '
                                 'write a self-contained page with a control per input (default '
                                 '<out>/<model stem>_app.html; runs in <out>/runs)')
    app_parser.add_argument('--points', type=int, metavar='N',
                            help='with --html: grid values per input (default 5; at most 64 runs in all)')
    app_parser.add_argument('--max-wall-time', type=float, metavar='S', help='stop each run after S seconds')
    app_parser.add_argument('--backend', choices=('auto', 'gpu', 'cpu'),
                            help="override the model's solver_defaults.backend (where the runs compute)")
    app_parser.add_argument('--list', action='store_true',
                            help='print the app inputs (default, range, unit) and outputs and exit, no run')
    app_parser.add_argument('--json', action='store_true', help='print the app record as JSON (progress on stderr)')
    app_parser.set_defaults(handler=_app)

    show_parser = commands.add_parser('show', help='outline of a model file or summary of a results directory '
                                                   '-> show.json')
    show_parser.add_argument('path', help='model JSON file, or results directory (holding summary.json)')
    show_parser.add_argument('--out', metavar='DIR', help='show.json directory (default <model dir>/<model stem>_out '
                                                          'for a model, the directory itself for results)')
    show_parser.add_argument('--figures', action='store_true',
                             help='results directory: load results.npz and regenerate <out>/figures/*.png (else only '
                                  'summary.json is read); a sweep also gets its sweep_*.png overlays. 3D model '
                                  'file: write <out>/figures/scene_3d.png (perspective picture of the objects, no '
                                  'run); a 3D results directory also gets scene_3d.png with the saved cut planes')
    show_parser.add_argument('--html', metavar='FILE', nargs='?', const='',
                             help='results directory: load results.npz and write a self-contained web page '
                                  '(Results.export_html): of the whole run as run --html does, '
                                  '<out>/<model stem>_page.html, or of --what alone, <out>/<model stem>_<what>.html '
                                  '(<model stem>_film.html of a helium film, <model stem>_modes.html for mode shapes)')
    show_parser.add_argument('--what', metavar='NAME',
                             help='with --html: a page of this alone: a field (physics.component or a unique component: its snapshots as '
                                  'frames, 3D on its saved cut planes), a dft_fields result (intensity per '
                                  'frequency) or a mode_shapes result (animated mode shapes beside the band '
                                  'diagram) or a film_view result (a helium film with its waves, vortices and '
                                  'thickness) or a result of curves or a table (also sweep_derived, '
                                  'parameter_study and the like: curves over the table of values, with CSV)')
    show_parser.add_argument('--run', metavar='NAME',
                             help='results directory of a parameter study: --figures (into <out>/figures/<NAME>) and '
                                  '--html with --what FIELD show this run, by its name or 0-based number')
    show_parser.add_argument('--fields', metavar='LIST',
                             help="with --html of a mode_shapes result: the kept fields the page colours by besides "
                                  "the displacement, comma-separated stress / strain, or 'none' (default every "
                                  'kept one: the mode_shapes feature setting fields)')
    show_parser.add_argument('--samples', metavar='N', type=int,
                             help='with --html of a 3D field on tetrahedra: refuse unless its saved cut planes have N '
                                  'points along the longest side of the window. A saved run holds only the points it '
                                  'was run with: set cut_samples of the study and run again for finer ones')
    show_parser.add_argument('--no-geometry', action='store_true',
                             help='with --html: leave the model objects (outlines on the maps / cut planes, 3D '
                                  'edges and surfaces) off the field page')
    show_parser.add_argument('--series', metavar='NAME',
                             help='with --figures: draw only this series of xy results and of the sweep result '
                                  'overlays (e.g. fraction_positive of a mode monitor)')
    show_parser.add_argument('--vectors', choices=('streamlines', 'arrows'),
                             help='with --figures: draw streamlines or arrows of the in-plane vector (e.g. B_x, B_y '
                                  'beside B_abs) over every 2D field figure that has one')
    show_parser.add_argument('--times', choices=('csv', 'json'),
                             help='results directory: print where the time of the run went, by step of the solve flow, '
                                  'and write it to run_times.csv / run_times.json there')
    _add_set_argument(show_parser)
    show_parser.add_argument('--json', action='store_true', help='print show.json')
    show_parser.set_defaults(handler=_show)

    circuit_parser = commands.add_parser('circuit', help='run a photonic circuit file: spectrum or data link -> '
                                                         'circuit_result.json, circuit_result.npz')
    circuit_parser.add_argument('circuit', help='circuit JSON file')
    circuit_parser.add_argument('--analysis', choices=('spectrum', 'link'), help="default: the file's own")
    circuit_parser.add_argument('--out', metavar='DIR', help="default '<circuit dir>/<circuit stem>_out'")
    circuit_parser.add_argument('--json', action='store_true', help='print the numbers of the result as JSON')
    circuit_parser.add_argument('--variation', action='store_true',
                                help="the runs of the file's 'variation', random chips, corners, a grid or a list of "
                                     'values -> circuit_variation.json, circuit_variation.npz')
    circuit_parser.add_argument('--samples', type=int, metavar='N', help="with --variation: instead of the file's")
    circuit_parser.add_argument('--seed', type=int, metavar='K', help="with --variation: instead of the file's")
    circuit_parser.add_argument('--figures', action='store_true',
                                help='write PNGs of the eye diagrams and curves into <out>/figures')
    circuit_parser.add_argument('--html', nargs='?', const='', metavar='PATH',
                                help='write a self-contained web page of the result: eye diagrams, error rate over the '
                                     'sampling time, signals, spectra, numbers and warnings; with --variation the measures '
                                     "over the parameters or their spread (default '<out>/<circuit stem>_page.html')")
    circuit_parser.set_defaults(handler=_circuit)

    selftest_parser = commands.add_parser(
        'selftest', help='checks of the program itself, not of a model: built-in checks and analytic validation cases '
                         '-> selftest_report_<subset>.json', description=SELFTEST_ABOUT)
    selftest_parser.add_argument('names', nargs='*', metavar='NAME',
                                 help='cases to run, heavy or not, built-in checks only when named (default the built-in '
                                      'checks and the non-heavy cases)')
    subset_group = selftest_parser.add_mutually_exclusive_group()
    subset_group.add_argument('--heavy', action='store_true',
                              help='run only the heavy registered cases (>= 5 s each) instead of the non-heavy ones')
    subset_group.add_argument('--all', action='store_true',
                              help='run everything (unchanged passing ones reused unless --reset): every registered '
                                   'case, heavy or not (gpu runs and variants with a '
                                   'usable GPU), then the --examples run -> the light and heavy reports + '
                                   'selftest_report_analytic.json')
    subset_group.add_argument('--examples', action='store_true',
                              help='instead: run every examples/**/*.json with a reference or analytic curve once, on '
                                   'its own backend (NAMEs: only these, relative path or stem) -> '
                                   'selftest_report_analytic.json')
    selftest_parser.add_argument('--out', metavar='DIR', default='selftest_out',
                                 help='report directory (default ./selftest_out); its selftest_cache.json lets a case '
                                      'or example that passed reuse its record while the code it ran is unchanged')
    selftest_parser.add_argument('--reset', action='store_true',
                                 help='rerun every selected case / example, also unchanged ones that passed (named '
                                      'ones always rerun); refreshes their cache entries')
    selftest_parser.add_argument('--timing', choices=TIMING_LEVELS, default='basic',
                                 help='how closely the runs are timed, as for run; the times of every run go to '
                                      'selftest_times.jsonl, which the command times reads')
    selftest_parser.add_argument('--all-examples', action='store_true',
                                 help='with --all or --examples: then also run the examples without a reference, for '
                                      'their times (neither passed nor failed); how many and how long is said first')
    selftest_parser.add_argument('--json', action='store_true', help='print the report as JSON (case lines on stderr)')
    selftest_parser.add_argument('--list', action='store_true', help='list the case names and exit')
    selftest_parser.set_defaults(handler=_selftest)

    times_parser = commands.add_parser(
        'times', help='where the time of the runs of a self-test went, most to gain first -> times.json, times.csv, '
                      'times.html')
    times_parser.add_argument('report', nargs='?', default='selftest_out', metavar='FOLDER',
                              help='report folder of selftest (default ./selftest_out), or any folder with results '
                                   'folders of runs in it')
    times_parser.add_argument('--history', nargs='?', const='', metavar='MODEL',
                              help='instead of a folder: the first, the previous and the current run of a model (a model '
                                   "file, an example as heat/slab.json, a self-test as case/run), of a --module, or "
                                   'without either of everything that ran on this machine, per solver -> history.json, '
                                   'history.csv, history.html in --out (default ./history_out)')
    times_parser.add_argument('--module', metavar='NAME',
                              help='with --history: the examples of a folder of examples/, and the self-tests and own '
                                   'models of its physics')
    times_parser.add_argument('--new-first', action='store_true',
                              help='with --history: the last completed runs shown are the first ones from now on')
    times_parser.add_argument('--against', metavar='FOLDER',
                              help='an earlier report folder to compare with (default: the measurement before the last '
                                   'one, when the file has one)')
    times_parser.add_argument('--only', choices=('selftests', 'examples'),
                              help='only the runs of the self-tests, or only the examples')
    times_parser.add_argument('--min-run', type=float, default=1.0, metavar='S',
                              help='runs shorter than S seconds count as one sum, not in the tables (default 1)')
    times_parser.add_argument('--top', type=int, default=30, metavar='N',
                              help='rows of the tables of single runs (default 30)')
    times_parser.add_argument('--out', metavar='DIR', help='folder of the files (default: the report folder)')
    times_parser.add_argument('--json', action='store_true', help='print times.json (history.json) on stdout instead of the '
                                                                  'tables')
    times_parser.set_defaults(handler=_times)

    mesh_study_parser = commands.add_parser(
        'mesh-study', help='Mesh study: runs, records, gate report -> '
                           '<out>/mesh_study_report.json')
    mesh_study_parser.add_argument('parts', nargs='*', metavar='PART',
                                   help='per_physics, audit, prototypes (CPU), accuracy, pcg, line_block (GPU), '
                                        'analyse (default: all, in this order)')
    mesh_study_parser.add_argument('--out', metavar='DIR', default='mesh_study_out',
                                   help='study directory: records/, runs/, tables/, figures/ (default ./mesh_study_out)')
    mesh_study_parser.add_argument('--case', nargs='+', default=[], metavar='CASE',
                                   help='only these cases (accuracy: rib disk strip_heater disc_heater coax; pcg: '
                                        'strip_heater disc_heater polar_annulus; line_block); other parts skip')
    mesh_study_parser.add_argument('--fine', action='store_true', help='add the slowest accuracy / line_block variants')
    rerun_group = mesh_study_parser.add_mutually_exclusive_group()
    rerun_group.add_argument('--force', action='store_true', help='re-run variants already recorded')
    rerun_group.add_argument('--retry-failed', action='store_true', help='re-run recorded variants that did not complete')
    mesh_study_parser.add_argument('--max-cells', type=float, default=2e7, metavar='N',
                                   help='skip variants with more cells (default 2e7; not recorded)')
    mesh_study_parser.add_argument('--max-wall-time', type=float, metavar='S', help='stop each run after S seconds')
    mesh_study_parser.set_defaults(handler=_mesh_study)

    export_parser = commands.add_parser(
        'export', help='fabrication file of the model geometry by the FILE suffix: .gds (GDSII), .dxf (DXF R12), '
                       '.svg, .gbr (Gerber, one file per layer), .stl (binary STL, one file per layer)')
    export_parser.add_argument('model', help='model JSON file')
    export_parser.add_argument('file', help='file to write (.gds, .dxf, .svg, .gbr or .stl)')
    export_parser.add_argument('--layers', choices=('material', 'object'), default='material',
                               help="'material' (default): each material's painted region, the paint order applied; "
                                    "'object': each top-level domain object as drawn")
    export_parser.add_argument('--z', type=float, metavar='Z',
                               help='plane formats of a 3D model: height of the cut [m] (required there)')
    export_parser.add_argument('--thickness', type=float, metavar='T',
                               help='STL of a 2D model: extrusion height [m] (required there)')
    export_parser.add_argument('--unit', type=float, metavar='M',
                               help='length of one file unit [m] (default 1e-6: micrometres; Gerber: millimetres)')
    export_parser.add_argument('--tolerance', type=float, metavar='M',
                               help='chord error of curved outlines [m] (default: the GDS database unit, 1e-6 for '
                                    'Gerber, unit / 1000 otherwise)')
    export_parser.add_argument('--background', action='store_true',
                               help="also export the background material (selection 'all': the simulated window)")
    export_parser.add_argument('--no-unfold', action='store_true',
                               help='keep the half a mirror plane cuts off (default: add its mirror image)')
    export_parser.add_argument('--clip', action='store_true', help='cut the layers to the simulated window')
    export_parser.add_argument('--layer', action='append', default=[], metavar='NAME=N[/D]', dest='layer_numbers',
                               type=_layer_number_pair,
                               help='GDS layer number (and datatype) of a layer (repeatable; others numbered 1, 2, '
                                    '... in paint order)')
    export_parser.add_argument('--design', metavar='RUN_DIR',
                               help='plane formats: also export the finished design of every design_region and '
                                    'shape_region of this saved optimization run as the layer PHYSICS.FEATURE '
                                    '(material layers leave its region out)')
    export_parser.add_argument('--cell', default='TOP', help='GDS structure name (default TOP)')
    export_parser.add_argument('--set', action='append', default=[], metavar='NAME=EXPR', dest='overrides',
                               type=_override_pair,
                               help='override a model parameter expression (repeatable), e.g. --set w=450e-9')
    export_parser.add_argument('--json', action='store_true', help='print the result as JSON')
    export_parser.set_defaults(handler=_export)

    import_parser = commands.add_parser(
        'import-layout', help='model geometry from fabrication files: .gds (layers named LAYER/DATATYPE), .dxf, .svg '
                              '(top-level groups), .gbr / .ger (Gerber, one layer per file), .stl (one solid per file)')
    import_parser.add_argument('files', nargs='+', help='files to import (layers of the same name are merged)')
    import_parser.add_argument('--out', required=True, help='model JSON file to write')
    import_parser.add_argument('--model', help='model JSON file to add the layout to (default: a new model sized '
                                               'around it)')
    import_parser.add_argument('--material', action='append', default=[], metavar='LAYER=NAME', dest='materials',
                               type=_layer_material_pair,
                               help="material of a layer (repeatable; LAYER= leaves the layer out; default the layer "
                                    "name as an identifier, '1/0' -> L1_0)")
    import_parser.add_argument('--stack', action='append', default=[], metavar='LAYER=Z0:Z1', type=_layer_stack_pair,
                               help='z interval [m] of a plane layer in a 3D model (repeatable; required for each '
                                    'plane layer there; makes a new model 3D)')
    import_parser.add_argument('--sidewall', action='append', default=[], metavar='LAYER=DEG', dest='sidewalls',
                               type=_layer_angle_pair,
                               help='wall tilt [deg from the vertical] of a plane layer in a 3D model (repeatable; '
                                    'positive = narrower toward the top, drawn size at the bottom)')
    import_parser.add_argument('--process-stack', metavar='FILE',
                               help='process stack file (JSON: material, height, thickness, sidewall angle per layer, '
                                    'films, etched regions) that builds the 3D model alone: no --material, --stack, '
                                    '--sidewall, --slices')
    import_parser.add_argument('--unlisted', choices=UNLISTED_CHOICES, default='warn',
                               help='layout layers the process stack does not name: a note (default), nothing, or a '
                                    'refusal')
    import_parser.add_argument('--offset', type=_offset_values, metavar='DX,DY[,DZ]',
                               help='move the layout [m] (default: a new model puts its lower corner at the margin, '
                                    'a given model keeps the file coordinates)')
    import_parser.add_argument('--margin', type=float, metavar='M',
                               help='new model: space around the layout [m] (default a tenth of its largest extent)')
    import_parser.add_argument('--slices', type=int, metavar='N',
                               help='STL solids with slanted or curved faces: z steps of their staircase')
    import_parser.add_argument('--unit', type=float, metavar='M',
                               help='length of one DXF / SVG / STL file unit [m] (overrides the file; GDS and Gerber '
                                    'carry theirs)')
    import_parser.add_argument('--cell', help='GDS top cell (default: the one cell no other references)')
    import_parser.add_argument('--tolerance', type=float, metavar='M',
                               help='chord error of curves [m] (default: the GDS database unit, 1e-6 for Gerber, '
                                    'unit / 1000 otherwise)')
    import_parser.add_argument('--title', default='Imported layout', help='title of a new model')
    import_parser.add_argument('--json', action='store_true', help='print the result (without the model) as JSON')
    import_parser.set_defaults(handler=_import_layout)

    rules_parser = commands.add_parser(
        'check-layout', formatter_class=argparse.RawDescriptionHelpFormatter,
        help='design rules (width, gap, separation, enclosure, area, angle) of layout files -> '
             '<file stem>_layout_check.json; exit 1 when a rule is broken',
        description='Checks the exact outlines of .gds, .dxf, .svg or .gbr / .ger files. It does not replace the check '
                    "with the foundry's own rule deck.\n\nRules (minimum in SI units):\n"
                    + '\n'.join(textwrap.fill(f'{name} [{unit}]: {text}', 100, initial_indent='  ',
                                              subsequent_indent='    ') for name, (_, unit, text) in RULES.items()))
    rules_parser.add_argument('files', nargs='+', help='layout files (layers of the same name are merged)')
    rules_parser.add_argument('--rule', action='append', default=[], metavar='RULE:LAYER[,OTHER]=MINIMUM',
                              dest='layout_rules', type=_layout_rule,
                              help='a rule (repeatable), e.g. --rule gap:1/0=2e-7 --rule enclosure:2/0,1/0=1e-7 (layer '
                                   '2/0 inside 1/0)')
    rules_parser.add_argument('--rules', metavar='FILE',
                              help='JSON file with a list of rules {"rule", "layer", "minimum", "other"}, in addition '
                                   'to --rule')
    rules_parser.add_argument('--slack', type=float, metavar='M',
                              help='a length passes down to its minimum less this [m] (default 1e-12: equal passes; '
                                   'about 1.5 grid steps also let slanted and curved outlines pass whose points were '
                                   'rounded to the grid)')
    rules_parser.add_argument('--unit', type=float, metavar='M',
                              help='length of one DXF / SVG file unit [m] (overrides the file; GDS and Gerber carry '
                                   'theirs)')
    rules_parser.add_argument('--cell', help='GDS top cell (default: the one cell no other references)')
    rules_parser.add_argument('--tolerance', type=float, metavar='M',
                              help='chord error of curves [m] (default as for import-layout)')
    rules_parser.add_argument('--out', metavar='FILE',
                              help='report to write (default <first file stem>_layout_check.json beside the first '
                                   'file)')
    rules_parser.add_argument('--json', action='store_true', help='print the report as JSON')
    rules_parser.set_defaults(handler=_check_layout)
    return parser


def _add_compare_parser(commands):
    parser = commands.add_parser(
        'compare', help='which solver is fastest for this model: runs it with every choice of one step, one after the '
                        'other -> compare.json, compare.csv, compare.html')
    parser.add_argument('model', nargs='?', help='model JSON file (or --module)')
    parser.add_argument('--module', metavar='NAME',
                        help="instead of a model: every example of a module (a folder of examples/, 'all', or a pattern "
                             "as 'heat/slab*') that has the step, e.g. --step heat:linear (physics type and role) or "
                             'linear (the role in every physics) -> also series.csv, series.html over all of them; the '
                             'same command goes on where it was stopped')
    parser.add_argument('--step', metavar='KEY',
                        help='solver step to compare, e.g. solver:heat:linear; without it the steps of the model (the '
                             'module) are listed, or with --against the one that took longest there is taken')
    parser.add_argument('--list', action='store_true', help='print the choices of the step (or of every step), no run')
    parser.add_argument('--choices', nargs='+', default=[], metavar='NAME',
                        help="only these choices, as --list names them; * stands for any text, e.g. 'pcg:*'. The model "
                             'as written always runs')
    parser.add_argument('--backends', nargs='+', choices=('cpu', 'gpu'), metavar='cpu|gpu',
                        help="where the choices compute (default: as the model); 'cpu gpu' compares both")
    parser.add_argument('--precision', nargs='+', default=[], choices=('single', 'double', 'mixed', 'half_storage'),
                        metavar='P', help='only choices that compute in single / double / mixed / half_storage')
    size = parser.add_mutually_exclusive_group()
    size.add_argument('--refine', nargs='+', type=float, default=[], metavar='F',
                      help='run on meshes with every cell size divided by F, e.g. 1 2 4; three or more show how time '
                           'and memory grow')
    parser.add_argument('--all-sizes', action='store_true',
                        help='with --refine: run a choice on the finer meshes too after it failed, did not converge or '
                             'was much slower on one')
    size.add_argument('--scan', type=_scan_values, metavar='NAME=V1,V2', help='run at these values of a parameter')
    parser.add_argument('--repeat', type=int, default=1, metavar='N',
                        help='runs per case after the first, slower one (default 1); times are their median')
    parser.add_argument('--timeout', type=float, default=600.0, metavar='S',
                        help='stop a case after S seconds (default 600). A case that takes over 5 times as long as the '
                             'fastest one, and over 30 s, is stopped too')
    parser.add_argument('--against', metavar='DIR',
                        help='results directory of a run, or the folder of an earlier comparison, to show beside the '
                             'cases')
    parser.add_argument('--checkout', metavar='FOLDER',
                        help='folder of another open_sol version: run the model as written (or the --choices) in both '
                             'and compare the versions')
    parser.add_argument('--timing', choices=TIMING_LEVELS, default='basic', help='as for run')
    parser.add_argument('--set', action='append', default=[], metavar='NAME=EXPR', dest='overrides',
                        type=_override_pair, help='override a model parameter expression (repeatable)')
    _add_series_arguments(parser, 'start a long series (many cases, or a long estimate)')
    parser.add_argument('--out', metavar='DIR', help='report directory (default <model dir>/<model stem>_compare; with '
                                                     '--module ./<module>_compare_out)')
    parser.add_argument('--json', action='store_true', help='print compare.json on stdout (progress on stderr)')
    parser.set_defaults(handler=_compare)


def _add_series_arguments(parser, yes):
    parser.add_argument('--yes', action='store_true', help=yes)
    parser.add_argument('--reset', action='store_true',
                        help='with --module: run also what is done already with the same model and program')


def _scan_values(text):
    """argparse type of --scan NAME=V1,V2: (name, (expressions...)); commas inside brackets do not separate."""
    name, values = _override_pair(text)
    parts, depth = [''], 0
    for char in values:
        depth += (char in '([') - (char in ')]')
        if char == ',' and depth == 0:
            parts.append('')
        else:
            parts[-1] += char
    parts = tuple(part.strip() for part in parts)
    if not all(parts):
        raise argparse.ArgumentTypeError(f'expected NAME=V1,V2,..., got {text!r}')
    return name, parts


def _add_set_argument(parser):
    parser.add_argument('--set', action='append', default=[], metavar='NAME=EXPR', dest='overrides',
                        type=_override_pair, help='override a model parameter expression (repeatable), e.g. --set P_in=2e3')
    parser.add_argument('--backend', choices=('auto', 'gpu', 'cpu'),
                        help="override the model's solver_defaults.backend (where the run computes)")


def _override_pair(text):
    """argparse type of --set NAME=EXPR: (name, expression); a malformed one is a usage error (exit 2)."""
    name, equals, expression = text.partition('=')
    if not equals or not name.strip() or not expression.strip():
        raise argparse.ArgumentTypeError(f'--set takes NAME=EXPR, got {text!r}')
    return name.strip(), expression.strip()


def _layer_number_pair(text):
    """argparse type of --layer NAME=N[/D]: (name, (number, datatype)); a malformed one is a usage error (exit 2)."""
    name, equals, value = text.rpartition('=')
    match = re.fullmatch(r'\s*(\d+)\s*(?:/\s*(\d+)\s*)?', value)
    if not equals or not name.strip() or match is None:
        raise argparse.ArgumentTypeError(f'--layer takes NAME=NUMBER or NAME=NUMBER/DATATYPE, got {text!r}')
    return name.strip(), (int(match.group(1)), int(match.group(2) or 0))


def _layer_material_pair(text):
    """argparse type of --material LAYER=NAME: (layer, name or None for an empty NAME)."""
    layer, equals, name = text.rpartition('=')
    if not equals or not layer.strip():
        raise argparse.ArgumentTypeError(f'--material takes LAYER=NAME (LAYER= leaves the layer out), got {text!r}')
    return layer.strip(), name.strip() or None


def _layer_stack_pair(text):
    """argparse type of --stack LAYER=Z0:Z1: (layer, (z0, z1))."""
    layer, equals, value = text.rpartition('=')
    parts = value.split(':')
    try:
        interval = tuple(float(part) for part in parts)
    except ValueError:
        interval = ()
    if not equals or not layer.strip() or len(interval) != 2:
        raise argparse.ArgumentTypeError(f'--stack takes LAYER=Z0:Z1 (metres), got {text!r}')
    return layer.strip(), interval


def _layer_angle_pair(text):
    """argparse type of --sidewall LAYER=DEG: (layer, angle)."""
    layer, equals, value = text.rpartition('=')
    try:
        angle = float(value)
    except ValueError:
        angle = None
    if not equals or not layer.strip() or angle is None:
        raise argparse.ArgumentTypeError(f'--sidewall takes LAYER=DEG (degrees from the vertical), got {text!r}')
    return layer.strip(), angle


def _layout_rule(text):
    """argparse type of --rule RULE:LAYER[,OTHER]=MINIMUM: a model.layout_rules.LayoutRule."""
    try:
        return rule_of_text(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _offset_values(text):
    """argparse type of --offset DX,DY[,DZ]."""
    try:
        values = tuple(float(part) for part in text.split(','))
    except ValueError:
        values = ()
    if len(values) not in (2, 3):
        raise argparse.ArgumentTypeError(f'--offset takes DX,DY or DX,DY,DZ (metres), got {text!r}')
    return values


# ---- commands ----
def _describe(args):
    """describe: markdown (or --json) to stdout, to --out FILE, or into api_reference.md (+ structure_index.md in
    a checkout) (--update-reference), or that index alone (--update-index). Long texts come
    short on stdout, whole with --full and in files. Nothing found: exit 2, the closest on stderr (--json: their record
    on stdout too)."""
    topic = ' '.join(args.topic) if args.topic else None
    update = args.update_reference or args.update_index
    if update and (topic is not None or args.json or args.brief or args.search):
        return _usage_error('--update-reference and --update-index write whole files: they take no topic, --brief, '
                            '--search or --json')
    if args.update_index and not CONVENTIONS_PATH.is_file():
        return _usage_error('--update-index: this package is no repository checkout, it has no module index')
    if args.search and topic is None:
        return _usage_error('--search needs the words to search for')
    if args.brief and args.json:
        return _usage_error('--brief is a text view, --json gives the whole structure: choose one')
    try:
        if update:
            texts = {} if args.update_index else {api.API_REFERENCE_PATH.parent / name: text for name, text
                                                  in reference_files(source=package_source()).items()}
            if CONVENTIONS_PATH.is_file():   # the module index lives beside structure_conventions.md
                texts[STRUCTURE_INDEX_PATH] = structure_index_text()
        elif args.json:
            text = json.dumps(json_safe(api.describe(topic, as_dict=True, search=args.search)), indent=2) + '\n'
        else:
            whole = args.full or args.out is not None
            text = api.describe(topic, brief=args.brief or (False if whole else None), search=args.search)
    except UnknownTopicError as exc:   # other errors propagate with a traceback (exit 1)
        if args.json and exc.record is not None:
            print(json.dumps(exc.record, indent=2))
        return _usage_error(str(exc))
    except RuntimeError as exc:   # describe's documentation check: help text missing or extra in the registry tables
        print(f'open_sol describe: {exc}', file=sys.stderr)
        return 1
    if not (update or args.out is not None):
        sys.stdout.write(text)
        return 0
    if not update:
        texts = {Path(args.out): text}
    for target, target_text in texts.items():
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(target_text, encoding='utf-8', newline='\n')
        print(f'wrote {target}')
    return 0


def _check(args):
    """check: CPU-only report -> <out>/check.json; exit 1 on model errors, NO_MEMORY_EXIT when too little free memory is
    every one of them."""
    overrides = dict(args.overrides)   # --set pairs, the last one wins
    model_path = Path(args.model)
    out_dir = _default_out(model_path, args.out)
    if model_path.is_file() and is_circuit_file(model_path):
        given = [name for name, value in (('--set', overrides), ('--backend', args.backend),
                                          ('--max-wall-time', args.max_wall_time)) if value]
        if given:
            return _usage_error(f"{', '.join(given)}: for a model file, {model_path} is a photonic circuit file")
        return _check_circuit(model_path, out_dir, args.json)
    report = api.check(model_path, out_dir=out_dir, parameters=overrides, host_budget=host_memory.available_bytes(),
                       backend=args.backend, max_wall_time=args.max_wall_time)
    if args.json:
        _print_json(report)
    else:
        for line in _check_lines(report, model_path):
            print(line)
        print(f"report: {out_dir / 'check.json'}")
    errors = [issue for issue in report['issues'] if issue['level'] == 'error']
    if errors and all(issue.get('memory_shortage') for issue in errors):
        return NO_MEMORY_EXIT
    return 1 if errors else 0


def _check_circuit(path, out_dir, as_json):
    """check of a photonic circuit file, with its variation where it has one; report and exit as _check."""
    try:
        circuit = api.load_circuit(path)
        report = api.check_circuit(circuit, with_variation=circuit.variation is not None)
    except ValueError as exc:                                                  # not the structure of a circuit
        report = {'ok': False, 'analysis': None, 'issues': [
            {'level': 'error', 'path': ['circuit'], 'place': 'circuit', 'message': str(exc)}]}
    report.update({f'n_{level}s': sum(issue['level'] == level for issue in report['issues'])
                   for level in ('error', 'warning', 'info')})
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / 'check.json', report)
    if as_json:
        _print_json(report)
    else:
        about = f"photonic circuit, {report['analysis']}" if report['analysis'] else 'photonic circuit'
        if report.get('runs'):
            about += f", {report['runs']} runs with --variation"
        print(f"check {path}: {report['n_errors']} errors, {report['n_warnings']} warnings, {report['n_infos']} infos; "
              f'{about}')
        for line in _issue_lines([{**issue, 'node': issue['place']} for issue in report['issues']]):
            print(line)
        print(f"report: {out_dir / 'check.json'}")
    return 0 if report['ok'] else 1


def _profile(args):
    """profile: run the machine benchmarks of the run-time estimate and store the profile of the backend, or of every
    available backend without --backend (exit 0)."""
    from .core.backend import gpu_available
    backends = [args.backend] if args.backend else ['cpu'] + (['gpu'] if gpu_available() else [])
    for backend in backends:
        print(f'profiling {backend}:')
        record = api.profile_machine(backend, quick=args.quick, progress=lambda text: print(f'  {text}'))
        print(record['text'])
        print(f"wrote {record['path']}")
    from .solvers.host_direct import slow_blas_text
    if slow_blas_text():
        print(f'warning: {slow_blas_text()}')
    return 0


def _jobs(text):
    """argparse type of --jobs: 'auto' or a whole number >= 1."""
    if text == 'auto':
        return text
    if not text.isdecimal() or int(text) < 1:
        raise argparse.ArgumentTypeError(f"{text!r} is neither a whole number >= 1 nor 'auto'")
    return int(text)


def _run(args):
    """run: blocking api.run with progress lines; the Results is closed before exiting (exit 0 only if completed,
    NO_MEMORY_EXIT when only too little free memory stopped it)."""
    if args.max_wall_time is not None and not args.max_wall_time > 0.0:
        return _usage_error(f'--max-wall-time must be > 0 s, got {args.max_wall_time:g}')
    if (args.model is None) == (args.module is None):
        return _usage_error('name a model file or a --module')
    if args.module is not None:
        return _run_module(args)
    overrides = dict(args.overrides)   # --set pairs, the last one wins
    model_path = Path(args.model)
    if model_path.is_file() and is_circuit_file(model_path):
        return _usage_error(f'{model_path} is a photonic circuit file: python -m open_sol circuit {model_path} runs it '
                            '(--variation: its sweep, corners or random chips; --html: a page of the result)')
    out_dir = _default_out(model_path, args.out)
    stream = sys.stderr if args.json else sys.stdout
    run_started = time.perf_counter()
    try:
        results = api.run(model_path, out_dir=out_dir, max_wall_time=args.max_wall_time,
                          progress=api.ProgressPrinter(stream), figures=args.figures, save_arrays=not args.no_arrays,
                          parameters=overrides, backend=args.backend,
                          html=args.html is not None and (args.html or True), raise_on_failure=False,
                          timing=args.timing, history=not args.no_history, jobs=args.jobs)
    except KeyboardInterrupt:   # api.run has closed the session and written its minimal report
        print(f'interrupted; the partial report is in {out_dir}', file=sys.stderr)
        return 1
    try:
        summary = results.summary()
        if args.json:
            _print_json(summary)
        print(f'run {model_path}', file=stream)
        for line in _summary_lines(summary):
            print(f'  {line}', file=stream)
        print(_total_time_text(args.started, run_started, summary.get('wall_time')), file=stream)
        if args.timing != 'basic':
            from .method_compare.report import largest_steps
            print(f"most time: {'; '.join(largest_steps(summary)) or 'not measured'}", file=stream)
        print(f'report: {out_dir}', file=stream)
        hint = results.arrays_hint()
        if hint:
            print(f'arrays: {hint}', file=stream)
        pages = (summary.get('files') or {}).get('pages') or []
        for page in pages:
            print(f'web page: {out_dir / page}', file=stream)   # a page outside out_dir is listed absolute
        hint = '' if args.html is not None or results.status == 'failed' else results.page_hint(model_path)
        if hint:
            print(f'web page: {hint}', file=stream)
        if args.html is not None and not pages:
            print('open_sol: no web page, see the warnings above', file=sys.stderr)
            return 1
    finally:
        n_log_lines = len(results.log)
        results.close(copy_to_host=False)   # the process exits; nothing reads a host copy
        for line in results.log[n_log_lines:]:   # close-time warnings (also appended to log.txt)
            print(line, file=sys.stderr)
    if results.status == 'completed':
        return 0
    return NO_MEMORY_EXIT if summary.get('memory_shortage') else 1


def _run_module(args):
    """run --module: the examples of a module once each -> their lines and the history of them. Exit 0 when every one
    completed, 1 otherwise, 2 for usage errors."""
    from .method_compare.module_series import RunSeries, default_folder
    from .times_report import history_output
    given = [name for name, value in (('--figures', args.figures), ('--html', args.html is not None), ('--set', args.overrides),
                                      ('--jobs', args.jobs), ('--no-history', args.no_history)) if value]
    if given:
        return _usage_error(f"{', '.join(given)}: for a single model, not for --module")
    stream = sys.stderr if args.json else sys.stdout
    out_dir = Path(args.out) if args.out else default_folder(args.module, 'run')
    try:
        series = RunSeries(args.module, out_dir, args.max_wall_time, args.timing, args.backend, args.reset)
    except ValueError as exc:
        return _usage_error(error_message(exc))
    status = _run_series(series, args.yes, stream)
    if status == 2:
        return 2
    result = series.result()
    if args.json:
        _print_json(result)
    print(f'\n{history_output.text(result, len(series.entries))}', file=stream)
    print(f'report: {out_dir}', file=stream)
    return 1 if series.failed() else status


def _run_series(series, agreed, stream):
    """The plan of a module_series.Series, then its runs -> 0, 1 interrupted, 2 not started (it needs --yes)."""
    def tell(line):
        print(line, file=stream, flush=True)
    for line in series.plan_lines():
        tell(line)
    if series.long_reason() and not agreed:
        return _usage_error(f'this is a long series ({series.long_reason()}): add --yes to start it, or name a part of the '
                            'module')
    try:
        series.run(tell)
    except KeyboardInterrupt:
        print(f'interrupted; what was done is in {series.out_dir}, the same command goes on from there', file=sys.stderr)
        return 1
    return 0


def _compare_module(args):
    """compare --module: one kind of solver step over the examples of a module; exit as compare."""
    from .method_compare.module_series import CompareSeries, default_folder, listed_steps
    given = [name for name, value in (('--set', args.overrides), ('--scan', args.scan), ('--against', args.against)) if value]
    if given:
        return _usage_error(f"{', '.join(given)}: for a single model, not for --module")
    stream = sys.stderr if args.json else sys.stdout
    try:
        if args.step is None:
            for line in listed_steps(args.module, args.backends):
                print(line, file=stream)
            return 0
        out_dir = Path(args.out) if args.out else default_folder(args.module, 'compare')
        series = CompareSeries(args.module, args.step, _compare_settings(args), out_dir, args.reset)
    except ValueError as exc:
        return _usage_error(error_message(exc))
    if args.list:
        for line in series.plan_lines():
            print(line, file=stream)
        return 0
    status = _run_series(series, args.yes, stream)
    if status == 2:
        return 2
    paths = series.write()
    if args.json:
        _print_json(series.record)
    print('\n' + '\n'.join(series.lines()), file=stream)
    print(f"written: {', '.join(map(str, paths))}", file=stream)
    broken = [case for case in series.case_rows() if case['method'] == 'as written' and not case['ended']]
    return 1 if broken else status


def _compare_settings(args):
    from .method_compare.runner import Settings
    from .method_compare.targets import sizes_of
    return Settings(backends=args.backends and tuple(dict.fromkeys(args.backends)), choices=tuple(args.choices),
                    precisions=tuple(args.precision), sizes=tuple(sizes_of(args.refine, args.scan)),
                    repeats=args.repeat, timeout=args.timeout, timing=args.timing, checkout=args.checkout,
                    against=args.against, all_sizes=args.all_sizes)


def _compare(args):
    """compare: the choices of one solver step -> compare.json / .csv / .html; --list prints them only. Exit 0 when
    every case that started ended and the model as written ran, 1 otherwise, 2 for usage errors."""
    from .io.model_io import load_model
    from .method_compare import report
    from .method_compare.catalog import box_choices, solver_boxes
    from .method_compare.runner import Comparison, largest_box
    from .method_compare.targets import model_path, set_parameters
    if (args.model is None) == (args.module is None):
        return _usage_error('name a model file or a --module')
    if args.module is not None:
        return _compare_module(args)
    stream = sys.stderr if args.json else sys.stdout
    path = model_path(args.model)
    try:
        spec = load_model(path)
        set_parameters(spec, dict(args.overrides))
        registry = get_registry()
        boxes = solver_boxes(spec, registry)
        step = args.step
        if step is None and args.against is not None:
            largest = largest_box(args.against, boxes)
            if largest is None:
                return _usage_error(f'the run in {args.against} did not time the solver steps: name one with --step')
            step = largest.key
        if step is None:
            print(f'solver steps of {path}:' if boxes else f'{path} has no solver step to choose for', file=stream)
            for box in boxes:
                n_ready = sum(1 for choice in box_choices(spec, registry, box, args.backends)[0] if not choice.reason)
                print(f"  {box.key:<30} {box.title}; in use: {box.in_use}{' (Automatic)' if box.automatic else ''}; "
                      f"{n_ready} choice{'s' if n_ready != 1 else ''}", file=stream)
            if boxes and not args.list:
                print('name one with --step to compare its choices', file=stream)
            return 0
        settings = _compare_settings(args)
        shown = {}

        def show_changes(comparison):
            for case in comparison.record['cases']:
                if case['status'] not in ('planned', shown.get(case['number'])) and case['status'] != 'refused':
                    shown[case['number']] = case['status']
                    print(f'  {report.case_line(comparison.record, case)}', file=stream, flush=True)

        comparison = Comparison(spec, step, settings, registry, str(path), on_change=show_changes, model_file=path)
    except ValueError as exc:
        return _usage_error(error_message(exc))
    planned = comparison.planned
    for line in report.choice_lines(comparison.record) if args.list else ():
        print(line, file=stream)
    for line in report.plan_lines(comparison.record, planned, comparison.estimated_seconds()):
        print(line, file=stream)
    if args.list:
        if args.json:
            _print_json(comparison.record)
        return 0
    if comparison.long_reason() and not args.yes:
        return _usage_error(f'this is a long series ({comparison.long_reason()}): add --yes to start it, or name fewer '
                            '--choices, sizes or --backends')
    out_dir = Path(args.out) if args.out else (path.parent if Path(args.model) == path else Path()) / (
        f'{path.stem}_compare')
    status = 0
    try:
        comparison.run(out_dir)
    except KeyboardInterrupt:
        print('interrupted; the report has the cases that were done', file=sys.stderr)
        status = 1
    except ValueError as exc:
        return _usage_error(error_message(exc))
    for line in report.lines(comparison.record):
        print(line, file=stream)
    if args.json:
        _print_json(comparison.record)
    print(f'report: {out_dir}', file=stream)
    if (out_dir / report.PAGE_FILE).is_file():
        print(f'web page: {out_dir / report.PAGE_FILE}', file=stream)
    failed = [case for case in comparison.record['cases'] if case['baseline'] and case['status'] not in (
        'ok', 'not_converged')]
    return 1 if failed else status


def _app(args):
    """app: one run of the model's app at the --set input values (app_result.json), --html a page over the input grid,
    --list the inputs and outputs only. Exit 0 when every run completed with every output, 1 for an invalid model, a
    run that did not complete or a failing output, 2 for usage errors (no app, unknown input, value out of range)."""
    from .model.app import DEFAULT_GRID_POINTS, app_grid, app_values, input_label, output_label, require_app
    if args.max_wall_time is not None and not args.max_wall_time > 0.0:
        return _usage_error(f'--max-wall-time must be > 0 s, got {args.max_wall_time:g}')
    if args.points is not None and args.html is None:
        return _usage_error('--points applies with --html only')
    if args.html is not None and args.values:
        return _usage_error('--set applies to a single run, not to --html (the page runs the input grid)')
    model_path = Path(args.model)
    try:
        spec = api.load(model_path)
    except ValueError as exc:
        print(f'open_sol: invalid model {model_path}: {error_message(exc)}', file=sys.stderr)
        return 1
    values = dict(args.values)   # --set pairs, the last one wins
    try:
        app = require_app(spec)
        inputs = app_values(spec, values)   # usage errors before any run
        grid = app_grid(spec, args.points or DEFAULT_GRID_POINTS) if args.html is not None else None
    except ValueError as exc:
        return _usage_error(error_message(exc))
    stream = sys.stderr if args.json else sys.stdout
    if args.list:
        listing = {'inputs': [{'parameter': item.parameter, 'label': input_label(item),
                               'default': inputs[item.parameter], 'min': item.min, 'max': item.max, 'unit': item.unit}
                              for item in app.inputs],
                   'outputs': [{'name': item.name, 'kind': item.kind, 'source': item.source,
                                'label': output_label(item)} for item in app.outputs]}
        if args.json:
            _print_json(listing)
        for item in listing['inputs']:
            unit = f" {item['unit']}" if item['unit'] else ''
            print(f"input {item['parameter']} = {_number(item['default'])}{unit} in [{_number(item['min'])}, "
                  f"{_number(item['max'])}] ({item['label']})", file=stream)
        for item in listing['outputs']:
            print(f"output {item['name']}: {item['kind']} of {item['source']} ({item['label']})", file=stream)
        return 0
    out_dir = Path(args.out) if args.out else model_path.parent / f'{model_path.stem}_app'
    try:
        if args.html is None:
            record = api.run_app(spec, out_dir, values, progress=api.ProgressPrinter(stream), backend=args.backend,
                                 max_wall_time=args.max_wall_time)
        else:
            page_path = Path(args.html) if args.html else out_dir / f'{model_path.stem}_app.html'
            report = api.app_page(spec, page_path, points=args.points or DEFAULT_GRID_POINTS,
                                  out_dir=out_dir / 'runs', progress=lambda text: print(text, file=stream),
                                  backend=args.backend, max_wall_time=args.max_wall_time)
    except KeyboardInterrupt:
        print(f'interrupted; the partial runs are in {out_dir}', file=sys.stderr)
        return 1
    if args.html is not None:
        if args.json:
            _print_json(report)
        for index, record in enumerate(report['runs']):
            for name, message in record['errors'].items():
                print(f'run {index}: {name}: {message}', file=stream)
        print(f"{len(grid[1])} runs, {report['n_failed']} with errors; page: {report['path']}", file=stream)
        return 0 if report['n_failed'] == 0 else 1
    if args.json:
        _print_json(record)
    print(f"app {record['title']}: {record['status']}", file=stream)
    print('  inputs: ' + ', '.join(f'{name} = {_number(value)}' for name, value in record['inputs'].items()),
          file=stream)
    for name, entry in record['values'].items():
        unit = f" {entry['unit']}" if entry['unit'] else ''
        reference = '' if entry['reference'] is None else f" (reference {_number(entry['reference'])})"
        print(f"  {entry['label']} = {_number(entry['value'])}{unit}{reference}", file=stream)
    for name, entry in record['images'].items():
        print(f"  {entry['label']}: {entry['path']}", file=stream)
    for name, message in record['errors'].items():
        print(f'  error {name}: {message}', file=stream)
    print(f'report: {out_dir / APP_RESULT_FILE}', file=stream)
    if record['memory_shortage']:
        return NO_MEMORY_EXIT
    return 0 if record['status'] == 'completed' and not record['errors'] else 1


def _show(args):
    """show: summary of a results directory or outline of a model file -> show.json."""
    path = Path(args.path)
    if not path.exists():
        print(f'open_sol: no such file or directory: {path}', file=sys.stderr)
        return 2
    overrides = dict(args.overrides)   # --set pairs, the last one wins
    if (args.what is not None or args.no_geometry or args.fields is not None
            or args.samples is not None) and args.html is None:
        print('open_sol: --what, --fields, --samples and --no-geometry apply with --html only', file=sys.stderr)
        return 2
    if args.run is not None and not (args.figures or args.what is not None):
        return _usage_error('--run applies with --figures, or with --html and --what')
    if args.times is not None and (not path.is_dir() or args.json):
        return _usage_error('--times applies to a results directory, without --json')
    if path.is_dir():
        if args.times is not None:
            return _show_times(path, args)
        if overrides:
            print('--set applies to model files only', file=sys.stderr)
        return _show_results(path, args)
    if args.html is not None:
        print('open_sol: --html applies to results directories only (run the model first)', file=sys.stderr)
        return 2
    return _show_model(path, args, overrides)


def _show_times(path, args):
    """show --times: the times of a stored run on stdout and in run_times.csv / .json; exit 1 when it has none."""
    from .method_compare.report import run_times_csv, run_times_json
    try:
        text = (run_times_csv if args.times == 'csv' else run_times_json)(load_summary(path))
    except ValueError as exc:
        print(f'open_sol: {exc}', file=sys.stderr)
        return 1
    file = (Path(args.out) if args.out else path) / f'run_times.{args.times}'
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(text, encoding='utf-8', newline='')
    sys.stdout.write(text)
    print(f'report: {file}', file=sys.stderr)
    return 0


def _show_results(path, args):
    stream = sys.stderr if args.json else sys.stdout
    out_dir = Path(args.out) if args.out else path
    run_status = read_run_status(path)
    if run_status is not None:   # a run under way, or one that the system stopped
        print(f'results {path}', file=stream)
        for line in run_status_lines(run_status):
            print(f'  {line}', file=stream)
        if not run_status['earlier_results']:
            _write_show_report(out_dir, _show_report('results', path, None, None, run_status), args.json, stream)
            return 1 if run_status['state'] == RUN_ENDED else 0
    try:   # results.npz and model.json are read only to draw figures
        results = api.Results.load(path) if args.figures or args.html is not None else None
        summary = results.summary() if results is not None else load_summary(path)
    except OSError:   # no summary.json (not a results directory) or unreadable: exit 2 in main
        raise
    except Exception as exc:   # corrupt report files (e.g. a truncated results.npz): show.json says so
        error_text = f'{type(exc).__name__}: {error_message(exc)}'
        print(f'open_sol: cannot load the results in {path}: {error_text}', file=sys.stderr)
        _write_show_report(out_dir, _show_report('results', path, None, None, {'error': error_text}), args.json,
                           stream)
        return 1
    print(f"{'results' if run_status is None else 'earlier results in'} {path}", file=stream)
    for line in _summary_lines(summary):
        print(f'  {line}', file=stream)
    shown, folder, run = results, out_dir / 'figures', None
    if args.run is not None:
        try:
            labels = results.parameter_study()['table']['label']
            run = results.run_index(int(args.run) if args.run.isdecimal() and args.run not in labels else args.run)
            shown = results.run_results(run)
        except (IndexError, KeyError, ValueError) as exc:
            print(f'open_sol: {error_message(exc)}', file=sys.stderr)
            return 1
        run_name = re.sub(r'[^\w.+=-]+', '_', labels[run])
        folder /= run_name
    if args.figures:   # the figures of api.run(figures=True); --series only where the result has it
        for name, draw in shown._figure_jobs(args.series, vectors=args.vectors):
            _write_figure(name, draw, folder / f'{name}.png', stream)
    status = 0
    if args.html is not None:
        try:
            html_path = Path(args.html or out_dir / results.page_file_name(args.what))
            if run is not None and not args.html:
                html_path = html_path.with_stem(f'{html_path.stem}_{run_name}')
            fields = None if args.fields is None else [name.strip() for name in args.fields.split(',')
                                                        if name.strip() and name.strip() != 'none']
            web_page = results.export_html(html_path, args.what, geometry=not args.no_geometry, fields=fields,
                                           samples=args.samples, run=run)
            print(f'  web page {web_page}', file=stream)
        except (OSError, ValueError, KeyError) as exc:
            print(f'open_sol: no web page: {error_message(exc)}', file=sys.stderr)
            status = 1
    _write_show_report(out_dir, _show_report('results', path, None, None, summary), args.json, stream)
    return status


def _show_model(path, args, overrides):
    stream = sys.stderr if args.json else sys.stdout
    check_report = api.check(path, parameters=overrides, host_budget=host_memory.available_bytes(),
                             backend=args.backend)
    try:
        spec = api.load(path)
    except ValueError:   # invalid content: the check report holds the message
        spec = None
    if spec is not None:
        try:
            apply_parameters(spec, overrides)
        except KeyError:   # unknown name: the check report holds the issue; the outline shows the file as is
            pass
    outline = None if spec is None else _model_outline(spec)
    counts = {key: check_report[key] for key in ('n_errors', 'n_warnings', 'n_infos')}
    print(f'model {path}', file=stream)
    for line in [] if outline is None else _outline_lines(outline):
        print(f'  {line}', file=stream)
    print(f"check: {counts['n_errors']} errors, {counts['n_warnings']} warnings, {counts['n_infos']} infos",
          file=stream)
    for line in _issue_lines(check_report['issues']):
        print(f'  {line}', file=stream)
    out_dir = _default_out(path, args.out)
    if args.figures and spec is not None and spec.domain.size_z is not None:
        _write_figure('scene_3d', lambda target: api.scene_figure(spec, target), out_dir / 'figures' / 'scene_3d.png',
                      stream)
    elif args.figures:
        print('--figures applies to results directories and 3D model files only', file=sys.stderr)
    _write_show_report(out_dir, _show_report('model', path, outline, counts, None), args.json, stream)
    return 0 if spec is not None else 1


def _write_figure(name, draw, target, stream):
    """draw(target), then 'wrote <target>' or why it was not written (never raises: the other figures go on)."""
    try:
        draw(target)
    except Exception as exc:   # report it and go on with the other figures
        Path(target).unlink(missing_ok=True)   # an earlier picture would pass as this one
        print(f'  figure {name} not written: {type(exc).__name__}: {error_message(exc)}', file=stream)
    else:
        print(f'  wrote {target}', file=stream)


def _runs_progress(period=2.0):
    """progress(done, total) that prints at most every `period` s, with the time left as measured so far."""
    start = last = time.perf_counter()

    def progress(done, total):
        nonlocal last
        now = time.perf_counter()
        if now - last >= period and done < total:
            last = now
            print(f'  {done} of {total} runs, about {(now - start) * (total - done) / done:.0f} s left',
                  file=sys.stderr)
    return progress


def _print_variation(report):
    """Message, then per measure its spread, yield and largest sensitivity, then a line per chosen run."""
    print(report['message'])
    for name, record in report['statistics'].items():
        unit = report['units'][name]
        if not record['n']:
            print(f'  {name}: no run has it')
            continue
        text = f"  {name}: {record['min']:.6g} .. {record['max']:.6g} {unit}".rstrip()
        if record.get('std') is not None:
            text += f", mean {record['mean']:.6g}, standard deviation {record['std']:.3g}"
        limits = ((report['yield'] or {}).get('results') or {}).get(name)
        if limits is not None:
            text += f'; within limits {yield_text(limits)}'
        fitted = ((report['sensitivity'] or {}).get(name) or {}).get('coefficients')
        if fitted:
            strongest = max(fitted, key=lambda key: abs(fitted[key]['standardised']))
            text += f"; strongest: {strongest} ({fitted[strongest]['standardised']:+.2f})"
        print(text)
    for line in _chosen_run_lines(report, _MAX_CIRCUIT_RUN_LINES, VARIATION_FILE):
        print(f'  {line}')


def _circuit(args):
    """circuit: run a photonic circuit file; exit 1 when it cannot run, with every problem listed (--html: on the page
    too)."""
    path = Path(args.circuit)
    if not path.is_file():
        return _usage_error(f'no such circuit file: {path}')
    if not args.variation and (args.samples is not None or args.seed is not None):
        return _usage_error('--samples and --seed belong to --variation')
    out_dir = _default_out(path, args.out)
    page = None if args.html is None else Path(args.html) if args.html else out_dir / f'{path.stem}_{RUN_PAGE_ENDING}.html'
    try:
        circuit = api.load_circuit(path)
        result = (api.run_circuit_variation(circuit, args.analysis, args.samples, args.seed, _runs_progress())
                  if args.variation else api.run_circuit(circuit, args.analysis))
    except ValueError as exc:
        if not hasattr(exc, 'issues'):                                        # no circuit file
            print(f'open_sol circuit: {exc}', file=sys.stderr)
            return 1
        record = save_circuit_failure(exc, args.analysis or circuit.analysis.type, out_dir,
                                      VARIATION_FILE if args.variation else RESULT_FILE)
        if args.json:
            _print_json(record)
        print('\n'.join(_issue_lines([{**issue, 'node': issue['place']} for issue in record['issues']])),
              file=sys.stderr)
        if page is not None:
            print(f'web page: {write_circuit_page(path, exc, page)}', file=sys.stderr)
        return 1
    paths = api.save_circuit_result(result, out_dir)
    if args.figures:
        paths += save_circuit_figures(result, out_dir / 'figures')
    if page is not None:
        page = write_circuit_page(path, result, page)
    if args.json:
        print(paths[0].read_text(encoding='utf-8'))
        return 0
    data = result.to_dict()
    for line in _issue_lines([{**issue, 'node': issue['place']} for issue in data['issues']]):
        print(line)
    if 'variation' in data:
        _print_variation(data['variation'])
    for laser in data.get('lasers', ()):
        back = 'no light' if laser['feedback'] is None else f"{laser['feedback']:.1f} dB"
        print(f"{laser['name']}: {laser['emitted_power']:.4g} W sent, {back} comes back")
    for port in data.get('external_ports', ()):
        print(f"{port['name']}: {port['mean_power']:.4g} W")
    for receiver in data.get('receivers', ()):
        rate = '' if receiver['log10_ber'] is None else f", bit error rate 10^{receiver['log10_ber']:.2f}"
        sign = ', inverted' if receiver['levels'] and receiver['levels']['inverted'] else ''
        print(f"{receiver['name']}: {receiver['mean_power']:.4g} W{rate}{sign}")
    if 'ports' in data:
        print(f"S matrix between {', '.join(data['ports'])} at {data['wavelength'].size} wavelengths")
    print('written: ' + ', '.join(str(item) for item in paths))
    if page is not None:
        print(f'web page: {page}')
    return 0


def _selftest(args):
    """selftest: SELFTEST_ABOUT, a cached-count line per phase, two lines per run case (start, result), then 'N/M
    passed'; exit 1 unless every case passed."""
    print(f'{SELFTEST_ABOUT}\n', file=sys.stderr if args.json else sys.stdout, flush=True)
    if args.all_examples and not (args.examples or args.all):
        return _usage_error('--all-examples goes with --all or --examples')
    if args.examples:
        return _selftest_examples(args)
    if args.list:
        print('built-in (run first, except in a named run that does not name them):')
        for name in api.BUILTIN_SELFTESTS:
            print(f'  {name}')
        print('registered:')
        for case in get_registry().selftests():
            print(f"  {case.name}  {case.label}{'  (heavy)' if case.heavy else ''}")
        return 0
    out_dir = Path(args.out)
    stream = sys.stderr if args.json else sys.stdout
    heavy = True if args.heavy else None if args.all else False
    if args.all and args.names:
        return _usage_error('--all runs everything; give NAMEs without --all')
    if args.all or args.heavy:
        _print_profile_state(stream)
    try:
        report = api.selftest(out_dir=out_dir, names=args.names or None, heavy=heavy, reset=args.reset,
                              timing=args.timing, all_examples=args.all_examples,
                              progress=lambda record: _print_selftest_record(record, stream))
    except KeyError as exc:   # unknown case name, raised before any case runs
        return _usage_error(error_message(exc))
    except KeyboardInterrupt as interrupt:   # api.selftest has written the partial report
        _print_interrupted_counts(getattr(interrupt, 'partial_report', None))
        print(f"interrupted; the partial report is in {out_dir}", file=sys.stderr)
        return 1
    if args.json:
        _print_json(report)
    files = ', '.join(str(out_dir / name) for name in report['report_files'])
    print(f"{report['n_passed']}/{report['n_cases']} passed ({report['subset']} cases, {report['n_skipped']} "
          f"registered cases not run, {report['n_reused']} unchanged since passing: reused, --reset reruns them)",
          file=stream)
    if 'examples' in report:
        print(f"examples: {_examples_counts_text(report['examples'])}", file=stream)
    print(f'report: {files}', file=stream)
    _print_times_hint(report, out_dir, stream)
    return 0 if report['passed'] else 1


def _print_profile_state(stream):
    """Says before a long self-test that its runs cannot be held against an estimate, or only against an old one."""
    from .core.backend import gpu_available
    from .model.time_estimate import profile_state
    for backend in ('cpu', 'gpu') if gpu_available() else ('cpu',):
        state = profile_state(backend)
        if state != 'current':
            effect = ('the runs are kept without estimate and without the size of their systems' if state == 'missing'
                      else 'the estimates are those of an earlier version or library')
            print(f'machine profile of the {backend}: {state}; {effect}. To renew it, stop this and run '
                  f'python -m open_sol profile --backend {backend}', file=stream, flush=True)


def _print_times_hint(report, out_dir, stream):
    if report['times_file'] is not None:
        print(f"times of the runs: {report['times_file']} (where they went: python -m open_sol times "
              f'{_quoted(out_dir)})', file=stream)


def _quoted(path):
    text = str(path)
    return f'"{text}"' if ' ' in text else text


def _selftest_examples(args):
    """selftest --examples: the cached count, two lines per example run (start, result), then the counts; exit 1 on a
    failed or erroring example."""
    if args.list:
        print('use --examples without --list: the examples are run, not listed', file=sys.stderr)
        return 2
    out_dir = Path(args.out)
    stream = sys.stderr if args.json else sys.stdout
    if not args.names:
        _print_profile_state(stream)
    try:
        report = api.selftest_examples(out_dir=out_dir, names=args.names or None, reset=args.reset,
                                       timing=args.timing, all_examples=args.all_examples,
                                       progress=lambda record: _print_selftest_record(record, stream))
    except KeyError as exc:   # unknown example name, raised before any example runs
        return _usage_error(error_message(exc))
    except KeyboardInterrupt as interrupt:   # api.selftest_examples has written the partial report
        _print_interrupted_counts(getattr(interrupt, 'partial_report', None))
        print(f'interrupted; the partial report is in {out_dir}', file=sys.stderr)
        return 1
    if args.json:
        _print_json(report)
    print(f"{_examples_counts_text(report)}; report: {out_dir / report['report_files'][0]}", file=stream)
    _print_times_hint(report, out_dir, stream)
    return 0 if report['passed'] else 1


def _times(args):
    """times: the tables over the runs of a self-test -> times.json / .csv / .html; exit 2 without any run."""
    from .times_report import output, records, tables
    if args.history is not None:
        return _times_history(args)
    if args.module is not None or args.new_first:
        return _usage_error('--module and --new-first apply with --history only')
    times = records.read(args.report)
    against = None if args.against is None else records.read(args.against)
    report = tables.build(times, only=args.only and args.only[:-1], min_run=args.min_run, top=args.top, against=against)
    if not report['overview']['runs']:
        return _usage_error(f"no completed run in {times.path} ({report['overview']['not_completed']} did not complete)")
    folder = Path(args.out) if args.out else times.path if times.path.is_dir() else times.path.parent
    folder.mkdir(parents=True, exist_ok=True)
    paths = output.write(folder, report, times)
    if args.json:
        _print_json(report)
    else:
        print(output.text(report))
    print(f"\nwritten: {', '.join(str(path) for path in paths)}", file=sys.stderr if args.json else sys.stdout)
    return 0


def _times_history(args):
    """times --history: first, previous and current run -> history.json / .csv / .html; exit 2 without any run."""
    from .times_report import history, history_output, history_store
    if args.history and args.module is not None:
        return _usage_error('name one model or a --module')
    try:
        result = history.query(args.history or None, args.module)
    except ValueError as exc:   # a name of several models
        return _usage_error(error_message(exc))
    if not result['models']:
        return _usage_error(' '.join(result['notes']))
    if args.new_first:
        for series in (series for entry in result['models'] for series in entry['series']):
            done = [run for run in (series['current'], series['previous']) if run and run['status'] == history_store.COMPLETED]
            if done:
                history_store.declare_first(done[0]['id'])
        result = history.query(args.history or None, args.module)
    paths = history_output.write(Path(args.out or 'history_out'), result)
    if args.json:
        _print_json(history.shared(result))
    else:
        print(history_output.text(result, args.top))
    print(f"\nwritten: {', '.join(str(path) for path in paths)}", file=sys.stderr if args.json else sys.stdout)
    return 0


def _print_interrupted_counts(report):
    """Passed / failed / error counts of the tests finished before an interrupt (stderr); nothing without a report."""
    if report is None:
        return
    if 'n_cases' in report:   # api.selftest (an 'all' run may hold the examples finished so far too)
        print(f"interrupted after {report['n_cases']} cases: {report['n_passed']} passed, {report['n_failed']} "
              f"failed, {report['n_error']} errors", file=sys.stderr)
        if 'examples' in report:
            print(f"examples: {_examples_counts_text(report['examples'])}", file=sys.stderr)
    else:   # api.selftest_examples
        print(f'interrupted: {_examples_counts_text(report)}', file=sys.stderr)


def _examples_counts_text(counts):
    """'N/M examples passed, ... reused' of an analytic report (or its counts in a selftest --all report)."""
    not_run_here = (f"{counts['n_skipped_backend']} gpu examples not run: no usable GPU; "
                    if counts['n_skipped_backend'] else '')
    return (f"{counts['n_passed']}/{counts['n_examples']} examples passed, {counts['n_failed']} failed, "
            f"{counts['n_error']} errors, {counts['n_no_tolerance']} without a tolerance ({not_run_here}"
            f"{counts['n_reused']} unchanged: reused)"
            + (f"; {counts['n_no_reference']} without a reference run for their times" if counts['n_no_reference']
               else ''))


def _mesh_study(args):
    """mesh-study: the named parts (default all) -> <out>/records, tables, figures, mesh_study_report.json; exit 1 when
    a part raised (its traceback is printed, the other parts still ran)."""
    from . import mesh_study   # imports api and every study part: only this command needs it
    unknown = [part for part in args.parts if part not in mesh_study.PARTS]
    if unknown:
        return _usage_error(f"unknown mesh-study part {', '.join(unknown)}; parts: {', '.join(mesh_study.PARTS)}")
    if args.max_wall_time is not None and not args.max_wall_time > 0.0:
        return _usage_error(f'--max-wall-time must be > 0 s, got {args.max_wall_time:g}')
    options = mesh_study.StudyOptions(out_dir=Path(args.out), force=args.force, retry_failed=args.retry_failed,
                                      fine=args.fine, cases=tuple(args.case), max_cells=args.max_cells,
                                      max_wall_time=args.max_wall_time)
    try:
        failed = mesh_study.run_study(args.parts, options)
    except KeyboardInterrupt:   # every finished run is already a record line
        print(f'interrupted; the records so far are in {options.records_dir} (re-run to resume)', file=sys.stderr)
        return 1
    if failed:
        print(f"mesh study: part(s) {', '.join(failed)} raised (tracebacks above)", file=sys.stderr)
    return 1 if failed else 0


# ---- output helpers ----
_RESULT_INDENT = '      '   # second line of a test (its result), under the start line
_colour_streams = {}   # stream -> whether it shows ANSI colours (decided once per stream)


def _red(text, stream):
    """text in red (ANSI) when stream is a colour terminal; unchanged for files, pipes and with NO_COLOR set."""
    if stream not in _colour_streams:
        _colour_streams[stream] = _ansi_colour_on(stream)
    return f'\x1b[31m{text}\x1b[0m' if _colour_streams[stream] else text


def _ansi_colour_on(stream):
    """Whether stream takes ANSI colours; a Windows console is switched to virtual-terminal mode first."""
    if os.environ.get('NO_COLOR') or not getattr(stream, 'isatty', lambda: False)():
        return False
    if sys.platform != 'win32':
        return True
    if stream not in (sys.stdout, sys.stderr):
        return False
    import ctypes
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.GetStdHandle(-11 if stream is sys.stdout else -12)   # STD_OUTPUT_HANDLE / STD_ERROR_HANDLE
    mode = ctypes.c_uint32()
    if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
        return False
    return bool(kernel32.SetConsoleMode(handle, mode.value | 0x0004))   # ENABLE_VIRTUAL_TERMINAL_PROCESSING


def _print_example(record, stream):
    """'PASS|FAIL|ERROR|NOTOL  worst error / tolerance R  [flags]  (time split)  vram D  counts D (item)' plus a
    failure message."""
    if record['status'] == 'no_reference':
        ended = '' if record['run_status'] == 'completed' else f"  did not complete: {record['message']}"
        print(f'{_RESULT_INDENT}TIMED ({_time_split_text(record)}){_deviations_text(record)}{ended}', file=stream,
              flush=True)
        return
    tag = {'passed': 'PASS', 'failed': 'FAIL', 'no_tolerance': 'NOTOL'}.get(record['status'], 'ERROR')
    flags = f"  [{', '.join(record['flags'])}]" if record['flags'] else ''
    status_text = f"{tag:5} worst error / tolerance {_two_digits(record['worst_ratio'])}{flags}"
    if tag in ('FAIL', 'ERROR'):
        status_text = _red(status_text, stream)
    print(f"{_RESULT_INDENT}{status_text}  ({_time_split_text(record)}){_deviations_text(record)}", file=stream,
          flush=True)
    if record['status'] in ('failed', 'error') and record['message']:
        print(f"{_RESULT_INDENT * 2}{_red(record['message'], stream)}", file=stream, flush=True)


def _print_selftest_record(record, stream):
    """api.selftest / selftest_examples progress: a 'begin' / 'start' / 'skipped' event, an example record or a case
    record."""
    if 'event' in record:
        _print_event(record, stream)
    else:
        (_print_example if 'example' in record else _print_case)(record, stream)


def _print_event(event, stream):
    """'begin': '<phase>: N to run, M cached'; 'start': 'i/n  ~T left  name  (last T, estimate low - high)';
    'skipped': 'SKIP reason'."""
    if event['event'] == 'no_reference':
        estimate = f"{event['n_estimated']} of them estimated: " if event['n_estimated'] < event['n_run'] else ''
        text = (f"{event['n_run']} examples without a reference will run last, for their times: {estimate}"
                f"{_duration(event['seconds_guess'])} in all ({_duration(event['seconds_low'])} - "
                f"{_duration(event['seconds_high'])})" if event['n_estimated'] else
                f"{event['n_run']} examples without a reference will run last, for their times (no estimate)")
    elif event['event'] == 'begin':
        text = (f"{event['phase']}: {event['n_run']} to run, {event['n_reused']} cached (unchanged since their last "
                'run; --reset reruns them)')
    elif event['event'] == 'start':
        untimed = f" + {event['n_untimed']} untimed" if event['n_untimed'] else ''
        last = 'never timed' if event['last_wall_time'] is None else _duration(event['last_wall_time'])
        text = (f"{event['index']}/{event['n_total']}  ~{_duration(event['remaining'])} left{untimed}  "
                f"{event['name']}  (last {last}{_estimate_before_text(event.get('time_estimate'))})")
    else:
        text = f"{_RESULT_INDENT}SKIP  {event['message']}"
    print(text, file=stream, flush=True)


def _estimate_before_text(estimate):
    """', estimate low - high' (the span of the guessed counts; one value when every count is exact) of a 'start'
    event's time_estimate ('+' when part of the work has no recipe, 'partly' when some runs could not be estimated);
    ', no estimate' without a usable machine profile; ' (outdated gpu profile)' appended when priced on an out-of-date
    one; '' without runs."""
    if estimate is None:
        return ''
    if not estimate['n_estimated']:
        message = estimate['message']
        reason = ('' if 'profile' not in message else ' (no machine profile)' if 'no machine profile' in message
                  else ' (machine profile unreadable)')
        return ', no estimate' + reason
    low, high = estimate['seconds_low'], estimate['seconds_high']
    span = _duration(low) if low == high else f'{_duration(low)} - {_duration(high)}'
    extra = '+' if estimate['not_estimated'] else ''
    partly = ' partly' if estimate['n_estimated'] < estimate['n_runs'] else ''
    return f", estimate{partly} {span}{extra}{estimate.get('outdated', '')}"


def _time_split_text(record):
    """'9.3 s: build 6.1 [est 5.0], study 1.5 [est 2.1], output 1.4 [est 1.1], other 0.3' of a finished case /
    example record (study estimate at the runs' measured counts; no [est] without one); 'wall s' without a split."""
    split = (record.get('time_estimate') or {}).get('split')
    if split is None:
        return f"{record['wall_time']:.1f} s"
    parts = []
    for phase in ('build', 'study', 'output', 'other'):
        estimate = split[phase]['estimate']
        parts.append(f"{phase} {split[phase]['seconds']:.1f}" + ('' if estimate is None else f' [est {estimate:.1f}]'))
    return f"{split['total']:.1f} s: " + ', '.join(parts)


def _deviations_text(record):
    """'  vram -40% max 1200 MB  counts +200% (CG iterations)': the worst measured / estimated - 1 of the GPU memory (-
    the estimate books too much, + more held), its largest measured part and the worst solver count; each when measured."""
    vram, counts = record.get('vram_deviation'), record.get('count_deviation')
    text = ''
    if vram is not None:
        text = f'  vram {vram:+.0%}'
        max_bytes = record.get('vram_max_bytes')
        if max_bytes is not None:
            max_megabytes = max_bytes / 2 ** 20
            text += f' max {max_megabytes:.1f} MB' if max_megabytes < 1.0 else f' max {max_megabytes:.0f} MB'
    if counts is not None:
        item = record.get('count_item')
        text += f'  counts {counts:+.0%}' + ('' if item is None else f' ({item})')
    return text


def _duration(seconds):
    """'12.3 s', '4 min 05 s' or '1 h 02 min'."""
    if seconds < 60.0:
        return f'{seconds:.1f} s'
    minutes, rest = divmod(int(round(seconds)), 60)
    if minutes < 60:
        return f'{minutes} min {rest:02d} s'
    hours, minutes = divmod(minutes, 60)
    return f'{hours} h {minutes:02d} min'


def _print_case(record, stream):
    """'PASS|FAIL  error E <= / > tolerance T  (time split)  vram D  counts D (item)' or 'ERROR  (time split) ...', plus
    the message of a case that did not pass."""
    status = record['status']
    tag = {'passed': 'PASS', 'failed': 'FAIL'}.get(status, 'ERROR')
    comparison = ''
    if tag != 'ERROR':
        error, tolerance = record['error'], record['tolerance']
        if error is not None and tolerance is not None:   # a failure for another reason (recipe, deviation) passes here
            relation = '<=' if error <= tolerance else '>'
        else:
            relation = '<=' if status == 'passed' else '>'
        comparison = f" error {_number(record['error'])} {relation} tolerance {_two_digits(record['tolerance'])}"
    status_text = _red(f'{tag:5}{comparison}', stream) if tag != 'PASS' else f'{tag:5}{comparison}'
    print(f"{_RESULT_INDENT}{status_text}  ({_time_split_text(record)}){_deviations_text(record)}",
          file=stream, flush=True)
    if record['message']:
        message = _red(record['message'], stream) if tag != 'PASS' else record['message']
        print(f"{_RESULT_INDENT * 2}{message}", file=stream, flush=True)


def _check_lines(report, model_path):
    """'check <file>: N errors, M warnings, K infos; mesh ...' then the first issues."""
    messages = [issue['message'] for issue in report['issues']]
    following = sum(len(followers) for _, followers in follow_on_groups(messages))
    counts = (f"{report['n_errors']} errors{f' ({following} of them follow from others)' if following else ''}, "
              f"{report['n_warnings']} warnings, {report['n_infos']} infos")
    mesh, study = report['mesh'], report['study'] or {}
    if mesh is None:
        mesh_text = f"mesh not estimated ({report['mesh_error'] or 'see the issues'})"
    else:
        mesh_text = (f"mesh {cells_text(mesh['nx'], mesh['ny'], mesh.get('nz'), mesh['n_cells'])}"
                     if mesh.get('nx') is not None else f"mesh ~{mesh['n_cells']:,} {mesh.get('kind') or 'elements'}")
        if len(report.get('meshes') or []) > 1:
            mesh_text += f" (mesh '{mesh['name']}'; {len(report['meshes'])} meshes)"
        if study.get('dt_estimate') is not None:
            mesh_text += f", dt {study['dt_estimate']:.3g} s"
        if study.get('total_steps') is not None:
            mesh_text += f", ~{study['total_steps']:,} steps"
    if study.get('n_wavelengths') is not None:   # frequency_domain study
        mesh_text += f", {study['n_wavelengths']} wavelengths"
    return [f'check {model_path}: {counts}; {mesh_text}', *_issue_lines(report['issues'])]


def _summary_lines(summary):
    """Readable lines of a run summary (the minimal fallback form included)."""
    message = summary.get('message')
    lines = [f"status {summary.get('status')}" + (f': {message}' if message else '')]
    if summary.get('wall_time') is not None:
        study_text = (f"; study alone {_time_text(summary['study_seconds'])}"
                      if summary.get('study_seconds') is not None else '')
        lines.append(f"time of the run {_time_text(summary['wall_time'])} (model, build and study, without start-up, "
                     f'figures and files{study_text})')
    build = summary.get('build')
    if build:
        dt_text = '' if build.get('dt') is None else f"dt {_number(build['dt'])} s, "   # time-stepped physics only
        lines.append(f"mesh {cells_text(build['nx'], build['ny'], build.get('nz'), build['n_cells'])}, "
                     f"{dt_text}built in {_number(build['build_seconds'])} s")
    references, errors = summary.get('derived_reference') or {}, summary.get('derived_error') or {}
    units = {name: f' {unit}' for name, unit in (summary.get('derived_units') or {}).items()}

    def value_line(name, value, references, errors):
        comparison = ('' if name not in references else ' (reference not available)'
                      if _number(references[name]) == 'nan' else
                      f' (reference {_number(references[name])}, relative error {_number(errors.get(name))})')
        return f"{name} = {_number(value)}{units.get(name, '')}{comparison}"
    lines += [value_line(name, value, references, errors) for name, value in (summary.get('derived') or {}).items()]
    lines += _fit_lines(summary.get('estimation')) + _shape_search_lines(summary)
    for name, record in (summary.get('curve_error') or {}).items():
        lines.append(f'curve {name}: {_curve_error_text(record)}')
    for name, record in (summary.get('derived_curves') or {}).items():
        state = f"error: {record['error']}" if 'error' in record else f"{len(record.get('x') or [])} points"
        lines.append(f"derived curve {name} (plot {record.get('plot')}): {state}")
    sweep = summary.get('sweep')
    if sweep:
        lines.append(f"sweep {sweep['parameter']}: " + ', '.join(_number(value) for value in sweep['values']))
        for name, values in sweep['derived'].items():
            lines.append(f'  {name}: ' + ', '.join(_number(value) for value in values) + units.get(name, ''))
            for label, key in (('reference', 'reference'), ('relative error', 'error')):
                table = sweep.get(key) or {}
                if name in table:
                    lines.append(f'  {name} {label}: ' + ', '.join(_number(value) for value in table[name]))
        for name, records in (sweep.get('curve_error') or {}).items():
            lines.append(f'  curve {name} max relative error: '
                         + ', '.join(_number(record.get('max')) for record in records))
    across = summary.get('across_sweep')
    if across and across['derived']:
        lines.append(f"across the sweep of {across['parameter']}:")
        lines += ['  ' + value_line(name, value, across.get('reference') or {}, across.get('error') or {})
                  for name, value in across['derived'].items()]
    parameter_study = summary.get('parameter_study')
    if parameter_study:
        lines.append(f"parameter study ({parameter_study['method']}): {parameter_study['message']}")
        for name, record in parameter_study['statistics'].items():
            lines.append(f'  {name}: ' + ', '.join(f'{key} {_number(record[key])}' for key in (
                'mean', 'std', 'min', 'max') if record.get(key) is not None) + units.get(name, ''))
        lines += [f'  {line}' for line in _chosen_run_lines(parameter_study)]
    for kind, digests in (('field', summary.get('fields')), ('result', summary.get('results'))):
        for key, digest in (digests or {}).items():
            text = _field_text(digest) if kind == 'field' and digest.get('region') else _digest_text(digest)
            lines.append(f'{kind} {key}: {text}')
    for key, record in (summary.get('results_not_applicable') or {}).items():
        lines.append(f"result {key}: not applicable in this study (filled by {' or '.join(record['filled_by'])})"
                     + (f". {record['effect']}" if record.get('effect') else ''))
    warnings, errors = summary.get('warnings') or [], summary.get('errors') or []
    lines.append(f"{count_text(len(warnings), 'warning')}, {count_text(len(errors), 'error')}")
    untold = [text for text in errors if text not in (message or '')]   # the status line has the message
    lines.extend(f'error: {text}' for text in untold[:_MAX_ERROR_LINES])
    told = '\n'.join([message or '', *untold[:_MAX_ERROR_LINES]])
    lines.extend(_issue_lines(summary.get('issues') or [], told))
    files = summary.get('files') or {}
    written = [name for key, value in files.items() if key != 'figures' and value
               for name in (value if isinstance(value, list) else [value])]   # pages / exports are lists
    figures = files.get('figures') or []
    if written or figures:
        lines.append('files: ' + ', '.join(written + ([f'{len(figures)} figures'] if figures else [])))
    return lines


def _fit_lines(report):
    """How a parameter estimation ended, 'k = 14.584 +- 0.017' per fitted parameter (the value alone where there is no
    standard error) and the note on them."""
    if not report:
        return []
    errors = report.get('standard_errors') or {}
    lines = [f"fit ({report['method'].replace('_', ' ')}): {report['stop_reason'].replace('_', ' ')} after "
             f"{report['evaluations']} evaluations, cost {_number(report['cost'])} (start "
             f"{_number(report['cost_initial'])})"]
    lines += [f'  {name} = {value_with_error(value, errors.get(name))}' for name, value in report['fitted'].items()]
    if errors:
        origin = ('from the given uncertainties' if report['absolute_sigma'] else
                  'scaled by the scatter of the residuals')
        lines.append(f'  (+- one standard deviation, {origin})')
    return lines + ([f"  note: {report['statistics_note']}"] if report.get('statistics_note') else [])


def _shape_search_lines(summary):
    """J of an optimization study, its shape parameters on a bound and the starts of a shape search."""
    record = summary.get('optimization')
    if not record:
        return []
    last = ', last sweep value' if summary.get('sweep') else ''
    lines = [f"optimization{last}: J {_number(record['objective_initial'])} -> {_number(record['objective_final'])} in "
             f"{record['iterations']} iterations, {record['evaluations']} evaluations"]
    if record.get('at_bounds'):
        lines.append('  on a bound: ' + ', '.join(f'{name} ({side})' for name, side in record['at_bounds'].items()))
    table = starts_table(record)
    if table:
        heading, columns, rows = table
        lines.append(f"  {heading[0].lower()}{heading[1:]}: {' | '.join(columns)}")
        lines += ['    ' + ' | '.join(cell if isinstance(cell, str) else _number(cell) for cell in row)
                  for row in rows[:_MAX_RUN_LINES]]
        if len(rows) > _MAX_RUN_LINES:
            lines.append(f'    and {len(rows) - _MAX_RUN_LINES} more starts: summary.json, optimization, starts')
    return lines


def _chosen_run_lines(report, most=_MAX_RUN_LINES, file='parameter_study.csv'):
    """'<name or values>: <derived value> = ... (over <limit>), ...; within all limits' of the first runs of a parameter
    study whose runs somebody chose (corners, grid, list; random samples have their statistics). file: has them all."""
    if report['method'] in SAMPLING_METHODS:
        return []
    table, limits = report['table'], (report.get('yield') or {}).get('results') or {}
    states = (report.get('self_heating') or {}).get('states') or ()            # of a photonic circuit

    def value_text(name, value):
        text, record = f'{name} = {_number(value)}', limits.get(name) or {}
        for side, word, sign in (('lower', 'under', -1.0), ('upper', 'over', 1.0)):
            if isinstance(value, (int, float)) and record.get(side) is not None and sign * (value - record[side]) > 0.0:
                text += f' ({word} {_number(record[side])})'
        return text

    lines = []
    for index, (label, status) in enumerate(zip(table['label'][:most], table['status'])):
        label = run_label(report, index) if table['kind'][index] in (GRID, LIST) else label
        texts = [value_text(name, values[index]) for name, values in table['derived'].items()]
        lines.append(f"{label}: {', '.join(texts)}" + ('' if status == 'completed' else f'; {status}')
                     + ('; within all limits' if table['within_limits'][index] else '')
                     + (f'; {states[index]} thermal states' if states and (states[index] or 0) > 1 else ''))
    left = len(table['label']) - most
    return lines + ([f'and {left} more runs: {file}'] if left > 0 else [])


def _time_text(seconds):
    """'0.049 s', '8.0 s' or, from a minute on, as _duration."""
    return f'{seconds:.2g} s' if seconds < 1.0 else _duration(seconds)


def _total_time_text(started, run_started, run_seconds):
    """'time in all 19.6 s: ...' of the run command until now: the start of the program (its imports), the run (summary
    wall_time, which a failed report does not have) and what followed it."""
    now = time.perf_counter()
    start_up, after = run_started - started, now - run_started
    parts = [f'start-up {_time_text(start_up)}']
    if run_seconds is not None:
        parts.append(f'run {_time_text(run_seconds)}')
        after -= run_seconds
    parts.append(f"{'figures' if run_seconds is not None else 'run, figures'} and files {_time_text(max(after, 0.0))}")
    return f"time in all {_time_text(now - started)}: {', '.join(parts)}"


def _curve_error_text(record):
    """'max relative error M, rms R over N points' of a curve_error record, or why it was not compared."""
    if not record.get('n_points'):
        return f"not compared ({record.get('note') or 'no finite points'})"
    return (f"max relative error {_number(record.get('max'))}, rms {_number(record.get('rms'))} over "
            f"{record['n_points']} points{'; ' + record['note'] if record.get('note') else ''}")


def _digest_text(digest):
    """Scalar entries of a field / result digest; just the error when it failed."""
    if 'error' in digest:
        return f"error: {digest['error']}"
    if digest.get('normalised'):
        digest = {**digest, 'unit': _unit_text(digest)}
    return ', '.join(f'{key} {_number(value)}' for key, value in digest.items()
                     if key not in ('kind', 'physics', 'component', 'label', 'normalised', 'temperature')
                     and (key, value) != ('unit', '1') and not isinstance(value, (list, dict)))


def _unit_text(digest):
    """'m'; of a mode shape 'm at peak |u| = 1 m (a mode shape, no amplitude)'."""
    unit = '' if digest['unit'] == '1' else digest['unit']
    if not digest.get('normalised'):
        return unit
    return f"{unit} at {digest['normalised']} (a mode shape, no amplitude)".lstrip()


def _field_text(digest):
    """Line of a field digest with a 'region': the range over the whole field first, then what its picture shows."""
    region, plane, pictures = digest['region'], digest.get('plane'), digest.get('pictures') or []
    place = ', '.join(_number(value) for value in region['abs_max_at'])
    unit = _unit_text(digest)
    whole = (f"{f'unit {unit}, ' if unit else ''}min {_number(region['min'])}, max {_number(region['max'])}, "
             f"largest at ({place}) m "
             f"(all {region['where']} of the {'mesh' if region['cut_outside'] is None else 'field'})")
    picture = 'picture' if plane is None else f'cut {plane[0]} = {_number(plane[1])} m'
    if region['cut_outside']:
        shown = 'lies outside the field, no values there'
    elif digest['abs_max'] == 0.0 and region['abs_max'] > 0.0:
        shown = 'shows 0 everywhere, not the field'
    else:
        shown = ', '.join(f'{key} {_number(digest[key])}' for key in ('min', 'max', 'mean', 'n_nonfinite'))
    others = [entry['plane'] for entry in pictures if not entry['outside'] and entry['plane'] != plane]
    beside = [entry['plane'] for entry in pictures if entry['outside']]
    for text, planes in (('figures at', others), ('no values on the cuts' if beside[1:] else 'no values on the cut',
                                                  beside)):
        if planes:
            shown += f"; {text} {', '.join(plane_text(plane) for plane in planes)}"
    return f"{whole}; {picture}: {shown}; time {_number(digest['time'])}, time_label {digest['time_label']}"


def _issue_lines(issues, told=''):
    """'[level] node: message' of the first 30 issue records that the text `told` does not hold; those that only follow
    from a failed parameter are a count behind it (the report has them all)."""
    lines = []
    for cause, followers in follow_on_groups([issue['message'] for issue in issues]):
        issue = issues[cause]
        if told and f"{issue['node']}: {issue['message']}" in told:
            continue
        lines.append(f"[{issue['level']}] {issue['node']}: {issue['message']}")
        if followers:
            lines.append(f"    {follow_on_text(len(followers), [issues[index]['node'] for index in followers])}; "
                         'each is in the report')
    if len(lines) > _MAX_ISSUE_LINES:
        lines[_MAX_ISSUE_LINES:] = [f'... {len(lines) - _MAX_ISSUE_LINES} more lines in the report']
    return lines


def _model_outline(spec):
    """show.json outline: the spec's JSON content (version left out) with each parameter's evaluated value."""
    plain = spec.to_dict()
    values = evaluate_parameters(spec.parameters, errors={})
    for parameter in plain['parameters']:
        parameter['value'] = values.get(parameter['name'])
    return {key: plain[key] for key in _OUTLINE_KEYS}


def _outline_lines(outline):
    """Readable lines of a model outline."""
    lines = [f"title: {outline['title']}"]
    if outline['description']:
        lines.append(f"description: {outline['description']}")
    for parameter in outline['parameters']:
        value = '' if parameter['value'] is None else f" (= {_number(parameter['value'])})"
        lines.append(f"parameter {parameter['name']} = {parameter['expression']}{value}")
    lines.append(f"domain: {outline['domain']['size_x']} x {outline['domain']['size_y']} m")
    for item in outline['geometry']:
        lines.append(f"geometry {item['name']} ({item['kind']}): {item['params']}")
    for item in outline['selections']:
        lines.append(f"selection {item['name']} ({item['kind']}): {_names_text(item['entities'])}")
    for item in outline['materials']:
        library = '' if item['library'] is None else f" [{item['library']}]"
        properties = f" {item['properties']}" if item['properties'] else ''
        lines.append(f"material {item['name']}{library} on {_names_text(item['selection'])}{properties}")
    for physics in outline['physics']:
        solvers = f", solvers {physics['solvers']}" if physics['solvers'] else ''
        lines.append(f"physics {physics['name']} ({physics['type']}, every {physics['every']}): "
                     f"settings {physics['settings']}{solvers}")
        for feature in physics['features']:
            disabled = '' if feature['enabled'] else ' [disabled]'
            lines.append(f"  feature {feature['name']} ({feature['type']}) on {_names_text(feature['selection'])}"
                         f"{disabled}: {feature['params']}")
    for coupling in outline['couplings']:
        disabled = '' if coupling['enabled'] else ' [disabled]'
        lines.append(f"coupling {coupling['name']} ({coupling['type']}): {coupling['source']} -> "
                     f"{coupling['target']}{disabled} {coupling['params']}")
    for mesh in outline['meshes']:
        refinements = f", {len(mesh['refinements'])} refinements" if mesh['refinements'] else ''
        lines.append(f"mesh {mesh['name']} ({mesh['kind']}): {mesh['mode']}, dx {mesh['dx']}{refinements}")
    for solver in outline['solvers']:
        lines.append(f"solver {solver['name']} ({solver['type']}): {solver['settings']}")
    if outline['solver_defaults']['backend'] != 'auto':
        lines.append(f"solver backend: {outline['solver_defaults']['backend']}")
    if outline['solver_defaults'].get('precision', 'auto') != 'auto':
        lines.append(f"solver precision: {outline['solver_defaults']['precision']}")
    study, sweep = outline['study'], outline['study']['sweep']
    if sweep is None:
        sweep_text = ''
    elif sweep.get('spacing', 'list') == 'list':
        sweep_text = f"; sweep {sweep['parameter']} over {len(sweep['values'])} values"
    else:
        sweep_text = (f"; sweep {sweep['parameter']} {sweep['lower']} .. {sweep['upper']}, {sweep['count']} "
                      f"{sweep['spacing']} values")
    if study.get('parameter_study'):
        varied = ', '.join(item['name'] for item in study['parameter_study']['parameters'])
        sweep_text += f"{' in every run of a' if sweep else ';'} parameter study {study['parameter_study']['method']} over {varied}"
    lines.append(f"study: {study['type']} {study['settings']}{sweep_text}")
    for derived in outline['derived_values']:
        over = (f"result {derived['source']}" if derived['source'] is not None
                else _names_text(derived['selection']) or 'the window')
        at = f" at {derived['at']}" if derived['operation'] == 'at' else ''
        reference = '' if derived['reference'] is None else f", reference {derived['reference']}"
        if derived.get('tolerance') is not None:
            reference += f", tolerance {derived['tolerance']}"
        lines.append(f"derived {derived['name']} = {derived['operation']}({derived['expression']}){at} over "
                     f"{over}{reference}")
    for curve in outline['analytic_curves']:
        cut = ''.join(f", {key} {curve[key]}" for key in ('plane', 'snapshot') if curve.get(key) is not None)
        series = ', '.join(f"{key} {curve[key]}" for key in ('x_column', 'series') if curve.get(key))
        where = (f" of {curve['field']} along {curve['line']}{cut}" if curve['target'] == 'line'
                 else f' ({series})' if series else '')
        tolerance = '' if curve.get('tolerance') is None else f" (tolerance {curve['tolerance']})"
        lines.append(f"analytic curve {curve['name']} on {curve['target']}{where}: {curve['expression']}{tolerance}")
    for curve in outline['derived_curves']:
        inputs = ', '.join(f'{alias} = {reference}' for alias, reference in curve['inputs'].items())
        lines.append(f"derived curve {curve['name']} in plot {curve['plot'] or curve['name']}: {curve['expression']} "
                     f"with {inputs}")
    app = outline.get('app')
    if app is not None:
        inputs = ', '.join(f"{item['parameter']} [{_number(item['min'])}, {_number(item['max'])}]"
                           for item in app['inputs'])
        outputs = ', '.join(f"{item['name']} ({item['kind']} {item['source']})" for item in app['outputs'])
        lines.append(f"app: inputs {inputs or 'none'}; outputs {outputs or 'none'} (python -m open_sol app)")
    return lines


def _names_text(names):
    return ', '.join(str(name) for name in names)


def _show_report(kind, path, outline, check_counts, summary):
    """show.json content (decisions: kind 'model' | 'results')."""
    return {'open_sol_version': __version__, 'kind': kind, 'path': str(path), 'outline': outline,
            'check': check_counts, 'summary': summary}


def _write_show_report(out_dir, report, as_json, stream):
    report_path = out_dir / 'show.json'
    write_json(report_path, report)
    if as_json:
        _print_json(report)
    print(f'report: {report_path}', file=stream)


def _default_out(model_path, out):
    """--out, else '<model dir>/<model stem>_out'."""
    return Path(out) if out else model_path.parent / f'{model_path.stem}_out'


def _two_digits(value):
    """Two significant digits of a tolerance or error / tolerance ratio ('0.0018'); None -> 'n/a', strings unchanged."""
    if value is None:
        return 'n/a'
    if isinstance(value, (int, float)):
        return f'{float(value):.2g}'
    return str(value)


def _number(value):
    """Compact text of a report value (None -> 'n/a'; digest strings such as 'nan' unchanged)."""
    if value is None:
        return 'n/a'
    if isinstance(value, float):
        return f'{value:.6g}'
    return str(value)


def _export(args):
    """export: write the fab file(s) of the model geometry; exit 1 when the model or an option does not fit."""
    model_path = Path(args.model)
    if not model_path.is_file():
        return _usage_error(f'no such model file: {model_path}')
    try:
        result = api.export_layout(model_path, args.file, parameters=dict(args.overrides), layers=args.layers,
                                   z=args.z, thickness=args.thickness, unit=args.unit, tolerance=args.tolerance,
                                   background=args.background, unfold=not args.no_unfold, clip=args.clip,
                                   layer_numbers=dict(args.layer_numbers), cell=args.cell, design=args.design)
    except (ValueError, KeyError, TypeError, FileNotFoundError) as exc:   # model, parameter, run or option errors
        print(f'open_sol export: {error_message(exc)}', file=sys.stderr)
        return 1
    if args.json:
        _print_json(result)
        return 0
    for record in result['layers']:
        number = record.get('gds_layer')
        layer_text = f'  GDS {number[0]}/{number[1]}' if number else ''
        print(f"{record['layer']}: {record['items']} items{layer_text} -> {record['file']}")
    for note in result['notes']:
        print(f'note: {note}')
    return 0


def _import_layout(args):
    """import-layout: a model with the geometry of fab files; exit 1 when a file or an option does not fit."""
    model_path = None if args.model is None else Path(args.model)
    if model_path is not None and not model_path.is_file():
        return _usage_error(f'no such model file: {model_path}')
    missing = [name for name in args.files if not Path(name).is_file()]
    if missing:
        return _usage_error(f"no such file: {', '.join(missing)}")
    if args.process_stack is not None and not Path(args.process_stack).is_file():
        return _usage_error(f'no such process stack file: {args.process_stack}')
    try:
        result = api.import_layout(args.files, model=model_path, out=args.out, materials=dict(args.materials),
                                   stack=dict(args.stack), unit=args.unit, cell=args.cell, offset=args.offset,
                                   margin=args.margin, slices=args.slices, tolerance=args.tolerance, title=args.title,
                                   sidewalls=dict(args.sidewalls), process_stack=args.process_stack,
                                   unlisted=args.unlisted)
    except (ValueError, KeyError, TypeError) as exc:   # file, model or option errors
        print(f'open_sol import-layout: {error_message(exc)}', file=sys.stderr)
        return 1
    if args.json:
        _print_json({key: value for key, value in result.items() if key != 'model'})
        return 0
    for record in result['layers']:
        heights = (f", z {record['z0']:g} to {record['z1']:g} m, walls {record['sidewall_angle']:g} deg"
                   if 'z0' in record else '')
        print(f"{record['layer']} -> material {record['material']}: {record['objects']} objects{heights} "
              f"({record['file'] or 'film'})")
    for note in result['notes']:
        print(f'note: {note}')
    print(f"model written to {result['file']}")
    return 0


def _check_layout(args):
    """check-layout: design rules of layout files; exit 1 when one is broken or cannot be checked."""
    missing = [name for name in [*args.files, *([args.rules] if args.rules else [])] if not Path(name).is_file()]
    if missing:
        return _usage_error(f"no such file: {', '.join(missing)}")
    if not args.layout_rules and not args.rules:
        return _usage_error('give the rules to check: --rule (repeatable) or --rules FILE')
    first = Path(args.files[0])
    target = first.with_name(f'{first.stem}_layout_check.json') if args.out is None else Path(args.out)
    try:
        rules = args.layout_rules + (read_rules(args.rules) if args.rules else [])
        result = api.check_layout(args.files, rules, unit=args.unit, cell=args.cell, tolerance=args.tolerance,
                                  slack=args.slack)
    except ValueError as exc:   # file, rule or option errors
        print(f'open_sol check-layout: {error_message(exc)}', file=sys.stderr)
        return 1
    result = {'files': args.files, **result}
    write_json(target, result)
    if args.json:
        _print_json(result)
        return 0 if result['passed'] else 1
    for index, (rule, record) in enumerate(zip(rules, result['rules'])):
        broken = [entry for entry in result['violations'] if entry['index'] == index]
        print(f"{rule.text} at least {rule.minimum:g} {rule.unit}: "
              + ('ok' if record['passed'] else f'{len(broken)} violations'))
        for entry in broken[:_MAX_VIOLATION_LINES]:
            print(f'  {violation_text(entry)}')
        if len(broken) > _MAX_VIOLATION_LINES:
            print(f'  ... {len(broken) - _MAX_VIOLATION_LINES} more in the report')
    if result['unchecked_layers']:
        print(f"layers without a rule: {', '.join(result['unchecked_layers'])}")
    for note in result['notes']:
        print(f'note: {note}')
    print(f"{'passed' if result['passed'] else 'not passed'}: {result['n_violations']} violations of {len(rules)} "
          f'rules; report written to {target}')
    return 0 if result['passed'] else 1


def _print_json(data):
    print(json.dumps(json_safe(data), indent=2))


def _usage_error(message):
    print(f'open_sol: error: {message}', file=sys.stderr)
    return 2


def _configure_streams():
    """stdout / stderr escape characters the console cannot encode instead of raising."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, 'reconfigure', None)
        if reconfigure is not None:
            try:
                reconfigure(errors='backslashreplace')
            except ValueError:   # a detached or replaced stream: keep it as it is
                pass


if __name__ == '__main__':
    sys.exit(main())
