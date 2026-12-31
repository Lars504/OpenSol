"""Texts and tables of the measured times in the solve flow (model.flow_times), as app_state.flow_view and flow_story show
them in both GUIs: the time of a box and its share of the wall time, the boxes by time, the phases of a box beside their
estimate, the passes of a sweep, the function tables of a run with timing 'functions' and what the solvers recorded.
HTML: every name of the model or of a function escaped; bars (span.bar) show in the browser only, the numbers beside
them say the same. Qt-free."""
import html
from dataclasses import replace

from ..core import run_times
from ..core.gpu_memory import format_bytes
from ..core.time_estimate import format_seconds
from ..model.flow_times import NOT_COVERED_LIMIT, percent, phase_estimates, rough_seconds, seconds_range

MAX_PASS_BARS = 24        # passes listed one by one; of more, the slowest ones
MAX_FUNCTION_ROWS = 15    # of a box's function table
NOT_TIMED = 'no time recorded'
_FUNCTION_TITLES = {run_times.NOT_COVERED: 'Functions of the time in no box',
                    run_times.WHOLE_RUN: 'Functions of the whole run'}
_BIG_SHARE = 0.10         # boxes from this share of the wall time on are listed first (where_html)
QUEUED_TEXT = 'time to start the work on the graphics card, not to do it: the card works on while the program goes on'
_CLOCK_TEXTS = {'exact': '', 'synced': 'with the wait until the graphics card was done', 'queued': QUEUED_TEXT}
_LEVEL_TEXTS = {
    'basic': '',
    'split': 'Measured in detail: the program waited for the graphics card after every step, so the parts are exact and '
             'the whole run is slower than usual.',
    'functions': 'Measured with a function table: keeping it costs time of its own, most in loops of many short steps, '
                 'so compare these times with each other and not with another run.'}
MEASURE_TEXT = 'No estimates of time: the speed of this computer has not been measured yet.'
MEASURE_AGAIN_TEXT = 'The estimates of time rest on an old measurement of this computer (other library versions).'
MEASURE_BUTTON = 'Measure this computer once (about 10 s) for estimates'
MEASURE_AGAIN_BUTTON = 'Measure this computer again (about 10 s)'
_PROCESSOR_HEADER = ('<th class="number" title="Of all threads of the program together: well below the time it waited, '
                     'above it several threads worked at once.">Processor time</th>')
RANGE_TEXT = ('An estimate of time is a rough guess, not a measurement: the brackets give the range it is good to.')

# what the solvers count, in plain words (summary 'solvers' counters); any other counter shows by its own name
COUNTER_LABELS = {
    'back_end': 'Library that did the factorisation', 'factorizations': 'Factorisations',
    'factor_seconds': 'Time in factorisations', 'factorize_seconds': 'Time to prepare the preconditioner',
    'solve_seconds': 'Time in solves', 'solves': 'Solves', 'recycled_solves': 'Solves that reused an older factorisation',
    'gmres_iterations': 'Iterations (GMRES) of those solves', 'cg_iterations': 'Iterations (conjugate gradients)',
    'unconverged_solves': 'Solves that did not reach the tolerance', 'refinements': 'Residual refreshes in double precision',
    'host_factor_bytes': 'Size of the factorisation in main memory', 'reused_orderings': 'Orderings used again',
    'auto_fallbacks': 'Times Automatic switched to another library',
    'auto_decided_unknowns': 'Unknowns by which Automatic chose the library', 'bandwidth': 'Bandwidth of the matrix',
    'cudss_plans': 'Plans made (cuDSS)', 'cudss_reused_orderings': 'Orderings used again (cuDSS)',
    'cudss_plan_seconds': 'Time in plans (cuDSS)',
    'cudss_factor_device_bytes': 'Size of the factorisation on the graphics card (cuDSS)',
    'cudss_permanent_bytes': 'Graphics card memory it keeps (cuDSS)', 'cudss_peak_bytes': 'Graphics card memory at its '
    'peak (cuDSS)', 'cudss_lu_entries': 'Stored numbers in the factorisation (cuDSS)',
    'cudss_refinement_steps': 'Refinement steps (cuDSS)',
    'cudss_single_residual': 'Residual of the single precision factorisation (cuDSS)',
    'cudss_symmetric_factors': 'Symmetric factorisations (cuDSS)',
    'cudss_double_fallbacks': 'Factorisations repeated in double precision (cuDSS)',
    'host_direct_analyses': 'Orderings made (PARDISO, MUMPS)',
    'host_direct_reused_analyses': 'Orderings used again (PARDISO, MUMPS)',
    'host_direct_peak_bytes': 'Main memory at its peak (PARDISO, MUMPS)',
    'host_direct_lu_entries': 'Stored numbers in the factorisation (PARDISO, MUMPS)',
    'host_direct_symmetric_factors': 'Symmetric factorisations (PARDISO, MUMPS)',
    'host_direct_refinement_steps': 'Refinement steps (PARDISO, MUMPS)',
    'host_direct_single_residual': 'Residual of the single precision factorisation (PARDISO, MUMPS)',
    'host_direct_double_fallbacks': 'Factorisations repeated in double precision (PARDISO, MUMPS)',
    'host_direct_threads': 'Processor threads (PARDISO, MUMPS)',
    'host_direct_factor_flops': 'Arithmetic operations of a factorisation (MUMPS)',
    'eigen_solves': 'Eigenvalue searches', 'eigen_factorizations': 'Factorisations',
    'operator_applications': 'Solves with the factorisation during the search',
    'eigen_unconverged': 'Eigenvalues that did not reach the tolerance', 'eigen_seconds': 'Time in searches',
    'eigen_factor_seconds': 'Time in factorisations', 'eigen_reused_orderings': 'Orderings used again',
    'eigen_single_basis_polished': 'Searches in single precision, polished in double',
    'eigen_single_basis_unpolished': 'Searches in single precision, not polished',
    'eigen_auto_fallbacks': 'Times Automatic switched to another library',
    'eigen_factor_device_bytes': 'Size of the factorisation on the graphics card',
    'eigen_permanent_bytes': 'Graphics card memory it keeps', 'eigen_lu_entries': 'Stored numbers in the factorisation',
    'eigen_refinement_steps': 'Refinement steps',
    'eigen_double_fallbacks': 'Factorisations repeated in double precision', 'eigen_cudss_plans': 'Plans made (cuDSS)',
    'eigen_cudss_reused_orderings': 'Orderings used again (cuDSS)', 'eigen_cudss_plan_seconds': 'Time in plans (cuDSS)',
    'eigen_factor_symmetric': 'Symmetric factorisation',
    'eigen_host_direct_analyses': 'Orderings made (PARDISO, MUMPS)',
    'eigen_host_direct_threads': 'Processor threads (PARDISO, MUMPS)',
    'eigen_factor_flops': 'Arithmetic operations of a factorisation (MUMPS)', 'eigen_iterations': 'Iterations',
    'eigen_single_iterations': 'Iterations in single precision', 'eigen_double_iterations': 'Iterations in double '
    'precision', 'mass_applications': 'Products with the mass matrix',
    'preconditioner_applications': 'Uses of the preconditioner', 'eigen_dense_solves': 'Small dense eigen solves',
    'eigen_block_size': 'Vectors worked on together', 'eigen_last_residual': 'Last residual',
    'multigrid_setups': 'Multigrid set-ups', 'multigrid_aggregations': 'Groupings of unknowns (multigrid)',
    'multigrid_levels': 'Multigrid levels', 'multigrid_device_bytes': 'Memory of the coarse levels',
    'multigrid_entries_per_unknown': 'Stored numbers per unknown, all levels',
    'multigrid_operator_complexity': 'Size of all levels / size of the finest',
    'multigrid_jacobi_binds': 'Times the simple (Jacobi) preconditioner ran instead',
    'multigrid_jacobi_fallbacks': 'Fallbacks to the simple (Jacobi) preconditioner',
    'multigrid_lagged_binds': 'Set-ups skipped, the older levels kept',
    'multigrid_lagged_fallbacks': 'Set-ups made after all as the older levels no longer fitted',
    'multigrid_coarsest_eigh': 'Coarsest systems solved by eigenvalues',
    'multigrid_cycle_graphs': 'Multigrid cycles recorded for the graphics card',
    'multigrid_aggregation_seconds': 'Last set-up: grouping of unknowns',
    'multigrid_products_seconds': 'Last set-up: coarse matrices', 'multigrid_coarsest_seconds': 'Last set-up: coarsest '
    'level', 'multigrid_setup_seconds': 'Time in multigrid set-ups',
    'batches': 'Batches', 'shifts': 'Frequencies solved', 'shift_seconds': 'Time in solves',
    'refinement_sweeps': 'Refinement sweeps', 'rejected_shifts': 'Frequencies solved again another way',
    'kept_factors': 'Factorisations kept', 'factor_solves': 'Solves with a kept factorisation',
    'rejected_factor_solves': 'Of those, solved again another way', 'worst_accepted_residual': 'Largest accepted residual',
    'newton_iterations': 'Newton steps', 'nonlinear_runs': 'Nonlinear solves', 'nonlinear_iterations': 'Nonlinear '
    'iterations', 'nonlinear_unconverged': 'Nonlinear solves that did not converge',
    'nonlinear_backtracks': 'Shortened Newton steps', 'line_search_steps': 'Shortened Newton steps',
    'line_search_evaluations': 'Trials of a step length', 'continuation_steps': 'Steps up to the full load',
    'cold_starts': 'Starts from nothing', 'rejected_predictions': 'Rejected first guesses',
    'chord_steps': 'Newton steps with an older factorisation', 'assemblies': 'Matrix assemblies',
    'assembly_seconds': 'Time in matrix assemblies', 'motion_iterations': 'Iterations of the motion',
    'kept_preconditioner_solves': 'Solves with a kept preconditioner',
    'kept_preconditioner_fallbacks': 'Kept preconditioners made anew',
    'kept_factor_cg_iterations': 'Iterations with a kept factorisation', 'harmonic_solves': 'Harmonic solves',
    'bias_solves': 'Static solves', 'frequency_solves': 'Frequencies solved', 'traces': 'Particle runs',
    'trace_seconds': 'Time in particle runs', 'particles': 'Particles'}
_LIBRARIES = {'scipy_splu': 'SuperLU (scipy)', 'superlu': 'SuperLU (scipy)', 'cudss': 'cuDSS (NVIDIA)',
              'cudss_single': 'cuDSS (NVIDIA), single precision', 'pardiso': 'PARDISO', 'mumps': 'MUMPS',
              'pardiso_mixed': 'PARDISO, single precision', 'mumps_mixed': 'MUMPS, single precision',
              'auto': 'Automatic'}
_YES_NO = ('eigen_factor_symmetric',)

e = html.escape


# ---- numbers ----
def range_text(low, guess, high) -> str:
    """'0.17 s (0.06 s - 0.5 s)'."""
    return f'{format_seconds(guess)} ({rough_seconds(low)} - {rough_seconds(high)})'


def estimate_text(flow, entries) -> str:
    """The estimated seconds of TimeEntries over the whole run with their range."""
    return range_text(*seconds_range(entries, flow.price_band))


def joined(names) -> str:
    return ' and '.join(filter(None, (', '.join(names[:-1]), names[-1] if names else '')))


def time_line(flow, step) -> str:
    """The measured time of a box in its chart line: '0.24 s (12 %)', per step of a time loop too; what stepped it
    together with others; 'not timed' without either."""
    run = flow.run
    if step.measured_seconds:
        text = f'{format_seconds(step.measured_seconds)} ({percent(run.share(step.measured_seconds))})'
        tick = run.per_tick(step)
        if tick is not None and tick[1] == 'step':
            text += f'  ·  {format_seconds(tick[0])} per step'
        return text
    if step.shared_time is not None:
        return (f'{format_seconds(step.shared_time.seconds)} ({percent(run.share(step.shared_time.seconds))}) stepped '
                'together')
    if step.kind == 'solver' and step.key.endswith(':stepper'):   # an explicit solver is the physics' own loop
        return "timed at the physics' own box"
    return NOT_TIMED


def bar_html(share, kind='mea') -> str:
    return (f'<span class="track"><span class="bar {kind}" '
            f'style="width:{100.0 * min(max(share, 0.0), 1.0):.1f}%"></span></span>')


def _shared_names(shared) -> str:
    return joined([f"'{name}'" for name in shared.physics])


def status_html(flow) -> str:
    """What a reader must know before the times: the run failed or was stopped, or was timed in another way."""
    run = flow.run
    if run is None:
        return ''
    parts = []
    if run.status == 'failed':
        parts.append(f'<p class="warn"><b>This run failed</b> after {format_seconds(run.wall_seconds)}: {e(run.message)}<br>'
                     'The times below show where the time went until then.</p>')
    elif run.status == 'cancelled':
        parts.append(f'<p class="warn"><b>This run was stopped</b> after {format_seconds(run.wall_seconds)}. The times '
                     'below show where the time went until then.</p>')
    if _LEVEL_TEXTS.get(run.level):
        parts.append(f'<p class="note">{e(_LEVEL_TEXTS[run.level])}</p>')
    return ''.join(parts)


# ---- the whole run ----
def where_html(flow, short=False) -> str:
    """The boxes by measured time, a bar each: their sum with the time in no box is the wall time. short: the large
    ones, the others as one row."""
    run = flow.run
    if run is None:
        return ''
    rows = [(step.measured_seconds, step.title, _box_words(step), step.key)
            for step in flow.steps if step.measured_seconds is not None]
    rows += [(shared.seconds, f'{joined(list(shared.physics))}, stepped together',
              'one loop: its steps are too short to be told apart', '') for shared in run.shared]
    rows.sort(key=lambda row: -row[0])
    if short:
        kept = max(sum(1 for row in rows if run.share(row[0]) >= _BIG_SHARE), 3)
        others = rows[kept:]
        rows = rows[:kept]
        if len(others) == 1:
            rows += others
        elif others:
            rows.append((sum(row[0] for row in others), f'{len(others)} other boxes',
                         f'the largest: {others[0][1]}, {format_seconds(others[0][0])}', ''))
    rows.append((run.record['not_covered_seconds'], 'In no box', 'time the clocks do not cover', None))
    cells = []
    for seconds, title, small, key in rows:
        share = run.share(seconds)
        warn = key is None and share > NOT_COVERED_LIMIT
        warned = ' class="warn"' if warn else ''
        data = f' data-key="{e(key)}" title="Show this box"' if key else ''
        cells.append(f'<tr{warned}{data}><td><b>{e(title)}</b><br><span class="small">{e(small)}'
                     + ('; more than a tenth of the run: the boxes do not tell the whole story' if warn else '')
                     + f'</span></td><td class="number measured">{format_seconds(seconds)}</td>'
                     f'<td class="number">{percent(share)}</td><td class="bars">{bar_html(share, "time")}</td></tr>')
    header = '<tr><th width="45%">Box</th><th class="number">Time</th><th class="number">Share</th><th width="25%"></th></tr>'
    return ('<h4>Where the time went</h4><table class="items where" width="100%" cellspacing="0">' + header
            + ''.join(cells) + f'<tr><td><b>Whole run</b></td><td class="number measured">'
            f'<b>{format_seconds(run.wall_seconds)}</b></td><td class="number">100 %</td><td></td></tr></table>')


def _box_words(step) -> str:
    """What a box is, beside its title in a list of boxes: its largest phase when it has several."""
    text = step.subtitle
    if len(step.timed_phases) > 1:
        name, record = max(step.timed_phases, key=lambda item: item[1]['seconds'])
        text += f'{" · " if text else ""}mostly {name}, {format_seconds(record["seconds"])}'
    return text


def run_facts_html(flow) -> str:
    """The computer, the first-call share and the repeats of the run."""
    run = flow.run
    if run is None:
        return ''
    lines = []
    machine = run.record.get('machine')
    if machine:
        named = [str(machine[name]) for name in ('cpu', 'gpu') if machine.get(name)]
        threads = f"{machine['threads']} thread{'s' if machine['threads'] != 1 else ''}" if machine.get('threads') else ''
        lines.append('Measured on: ' + ', '.join(filter(None, (*named, threads))) + '.')
    imports = (run.record.get('first_call') or {}).get('imports_seconds') or 0.0
    if run.share(imports) >= 0.01:
        lines.append(f'{format_seconds(imports)} of it was the first loading of program parts: the next run in this '
                     'program does not pay it again.')
    host = run.host_memory
    if host is not None:
        lines.append(f"The whole program held at most {format_bytes(host['peak_bytes'])} of main memory, "
                     f"{format_bytes(host['peak_bytes'] - host['baseline_bytes'])} more than before the run.")
    parts = [f'<p class="note">{e(" ".join(lines))}</p>'] if lines else []
    repeats = run.record.get('repeats') or ()
    if repeats:
        rows = ''.join(f'<tr><td>Run {index + 1}{" (first of the program)" if entry["cold"] else ""}</td>'
                       f'<td class="number measured">{format_seconds(entry["wall_seconds"])}</td></tr>'
                       for index, entry in enumerate(repeats))
        parts.append('<h4>The run repeated</h4><table class="items" cellspacing="0"><tr><th>Run</th><th class="number">Wall time</th>'
                     f'</tr>{rows}</table>')
    return ''.join(parts)


def passes_html(flow, step=None) -> str:
    """The passes of a repeated study (sweep values, levels, sectors), a bar each: the time of the box `step` in each,
    None: of the whole pass with its largest box."""
    run = flow.run
    passes = run.pass_seconds(None if step is None else step.key) if run is not None else ()
    if step is not None:   # a box of a build that later passes kept works in the first one only
        passes = tuple(entry for entry in passes if entry[2] > 0.0)
    if len(passes) < (1 if step is None else 2):
        return ''
    noun = flow.repeat_noun or 'pass'
    each = [seconds / runs for _label, runs, seconds in passes]
    order = range(len(passes))
    note = ''
    if len(passes) > MAX_PASS_BARS:
        order = sorted(order, key=lambda index: -each[index])[:MAX_PASS_BARS]
        middle = sorted(each)[len(each) // 2]
        note = (f'<p class="note">The {MAX_PASS_BARS} slowest of {sum(runs for _label, runs, _seconds in passes)}. '
                f'Fastest {format_seconds(min(each))}, middle {format_seconds(middle)}, slowest '
                f'{format_seconds(max(each))}.</p>')
    titles = {box.key: box.title + (f' ({box.subtitle})' if box.kind == 'solver' and box.subtitle else '')
              for box in flow.steps} if step is None else {}
    largest = max(each)
    rows = []
    for index in order:
        label, runs, seconds = passes[index]
        text = e(label) + (f' ({runs} runs, each)' if runs > 1 else '')
        extra = ''
        if step is None:
            entry = run.record['passes'][index]   # of the whole pass: none left out
            top = max(entry['steps'], key=entry['steps'].get, default=None)
            what = '' if top is None else (f'{titles.get(top, top)}, '
                                           f"{format_seconds(entry['steps'][top] / runs)}")
            extra = f'<td>{e(what)}</td><td>{"kept" if entry["reused_build"] else "built"}</td>'
        rows.append(f'<tr><td>{text}</td><td class="number measured">{format_seconds(each[index])}</td>'
                    f'<td class="bars">{bar_html(each[index] / largest if largest else 0.0, "time")}</td>{extra}</tr>')
    header = (f'<tr><th>{e(noun.capitalize())}</th><th class="number">Time</th><th width="30%"></th>'
              + ('<th>Slowest box</th><th>Model</th>' if step is None else '') + '</tr>')
    return (f'<h4>Time of every {e(noun)}</h4>{note}<table class="items" width="100%" cellspacing="0">' + header
            + ''.join(rows) + '</table>')


# ---- one box ----
def phases_html(flow, step) -> str:
    """The timed phases of a box (calls, seconds, per call), beside the estimate of the work each does and the memory
    change of the build stage of the same name."""
    run = flow.run
    if run is None:
        return ''
    parts = []
    if step.shared_time is not None and (step.kind == 'physics_work' or not step.timed_phases):
        shared = step.shared_time
        parts.append(f'<p>{e(_shared_names(shared))} are stepped together in one loop: '
                     f'<span class="measured">{format_seconds(shared.seconds)}</span> '
                     f'({percent(run.share(shared.seconds))} of the run). Its steps are too short to tell the physics '
                     'apart; the time is shown at each of them and counted once.</p>')
        if not step.timed_phases:
            step = _with_phases(step, shared.phases)
    if not step.timed_phases:
        parts.append('<p class="note">Not timed: nothing of this run was booked at this box.</p>')
        return '<h4>Measured time</h4>' + ''.join(parts)
    estimates, untimed = phase_estimates(step, compare=run.level != 'functions')
    changes = {stage.owner: stage.bytes for stage in step.measured_stages if stage.bytes is not None}
    total = sum(record['seconds'] for _name, record in step.timed_phases)
    has_estimate = any(name is not None for name in estimates)
    has_memory = any(name in changes for name, _record in step.timed_phases)
    processor = [record.get('cpu_seconds') for _name, record in step.timed_phases]
    has_processor = None not in processor   # above 'basic'

    def row(name, record, estimate, small='', bold=False):
        mark = (lambda text: f'<b>{text}</b>') if bold else (lambda text: text)
        cells = (f'<td>{mark(e(name))}' + (f'<br><span class="small">{e(small)}</span>' if small else '') + '</td>'
                 f'<td class="number measured">{mark(format_seconds(record["seconds"]))}</td>')
        calls = record.get('calls')
        cells += (f'<td class="number">{calls:,}</td><td class="number">'
                  f'{format_seconds(record["seconds"] / calls) if calls else "—"}</td>' if calls is not None
                  else '<td></td><td></td>')
        if has_processor:
            cells += f'<td class="number measured">{mark(format_seconds(record["cpu_seconds"]))}</td>'
        cells += f'<td class="bars">{bar_html(record["seconds"] / total if total else 0.0, "time")}</td>'
        if has_estimate:
            cells += f'<td>{_phase_estimate_text(flow, estimate)}</td>'
        if has_memory:
            change = changes.get(name)
            cells += f'<td class="number measured">{"" if change is None or bold else _change_text(change)}</td>'
        return f'<tr>{cells}</tr>'

    rows = []
    for name, record in sorted(step.timed_phases, key=lambda item: -item[1]['seconds']):
        small = [_CLOCK_TEXTS[record['clock']]]
        if step.kind == 'solver' and record['build_seconds'] > 0.0:
            small.append('done while the model was built' if record['build_seconds'] >= 0.999 * record['seconds'] else
                         f'{format_seconds(record["build_seconds"])} of it while the model was built')
        if record.get('wait_seconds'):
            small.append(f'{format_seconds(record["wait_seconds"])} of it waiting for the graphics card')
        rows.append(row(name, record, estimates.get(name), '; '.join(filter(None, small))))
    if len(step.timed_phases) > 1:
        rows.append(row('Whole box', {'seconds': total, 'cpu_seconds': sum(processor) if has_processor else None},
                        estimates.get(None), bold=True))
    header = ('<tr><th>Work</th><th class="number">Time</th><th class="number">Calls</th>'
              '<th class="number">Per call</th>' + (_PROCESSOR_HEADER if has_processor else '')
              + '<th width="15%"></th>'
              + ('<th>Estimated</th>' if has_estimate else '') + ('<th>Memory change</th>' if has_memory else '') + '</tr>')
    share = run.share(step.measured_seconds) if step.measured_seconds is not None else None
    told = f' ({format_seconds(total)}' + (f', {percent(share)} of the run)' if share is not None else ')')
    parts.append('<table class="items" width="100%" cellspacing="0">' + header + ''.join(rows) + '</table>')
    whole = estimates.get(None)
    if whole is not None:   # items of a box that is no solver's: against the whole box
        parts.append(f'<p>Estimated for the whole box: {_phase_estimate_text(flow, whole)}</p>')
    tick = run.per_tick(step)
    if tick is not None:
        parts.append(f'<p>{format_seconds(tick[0])} per {e(tick[1])} of the study ({run.ticks:,} in all).</p>')
    if step.kind == 'setup':
        solver_work = [(box, sum(record['build_seconds'] for _name, record in box.timed_phases)) for box in flow.steps
                       if box.kind == 'solver' and box.key.split(':')[1] == step.key.split(':', 1)[1]]
        solver_work = [(box, seconds) for box, seconds in solver_work if seconds > 0.0]
        if solver_work:
            parts.append('<p>Without the solver work done during the build, which is in the solver\'s own box: '
                         + '; '.join(f"{format_seconds(seconds)} at '{e(box.title)}'" for box, seconds in solver_work)
                         + '.</p>')
    if untimed:
        parts.append(f'<p class="note">Estimated work without a clock of its own: '
                     f'{e(", ".join(entry.label for entry in untimed))}: {estimate_text(flow, untimed)}.</p>')
    return f'<h4>Measured time{told}</h4>' + ''.join(parts)


def _with_phases(step, phases):
    """The study box of a physics in a shared loop with the loop's phases as its own (none of its estimates)."""
    return replace(step, timed_phases=phases, time=(), measured_stages=(), kind='physics_work')


def _change_text(size) -> str:
    return f'{format_bytes(-size)} freed' if size < 0 else format_bytes(size)


def _phase_estimate_text(flow, estimate) -> str:
    """Estimate of a phase with its range; how the measured time compares at the counts of the run, red outside the
    band an estimate is good to."""
    if estimate is None:
        return ''
    text = e(estimate_text(flow, estimate.entries))
    if estimate.ratio is not None:
        word = f'measured {estimate.ratio:.2g} times the estimate for the counts of this run'
        if len(estimate.covers) == 2:   # model.flow_times.phase_estimates: a search with its solves
            word = f'{estimate.covers[0]} and {estimate.covers[1]} together: {word}'
        text += f'<br><span class="small{" off" if estimate.off else ""}">{word}</span>'
    return text


def counters_html(step) -> str:
    """'Recorded by the solver': every counter it kept, the known ones in plain words; those that stayed at zero in one
    line."""
    if not step.counters:
        return ''
    rows, zero = [], []
    for name, value in step.counters:
        label = counter_label(name)
        if value is None or (isinstance(value, (int, float)) and not value and name not in _YES_NO):
            zero.append(label)
        else:
            rows.append(f'<tr><td>{e(label)}</td><td class="number">{e(counter_text(name, value))}</td></tr>')
    who = 'the solver' if step.kind == 'solver' else 'the physics'
    text = f'<h4>Recorded by {who}</h4>'
    if rows:
        text += f'<table class="items" cellspacing="0"><tr><th>What</th><th>In this run</th></tr>{"".join(rows)}</table>'
    if zero:
        text += f'<p class="note">None of these: {e(", ".join(zero))}.</p>'
    return text


def counter_label(name) -> str:
    if name in COUNTER_LABELS:
        return COUNTER_LABELS[name]
    if name.startswith('coarse_'):
        return f'Coarse solver: {counter_label(name[len("coarse_"):])}'
    if name.startswith('sub_step_'):
        return f'Smaller time steps: {name[len("sub_step_"):].replace("_", " ")}'
    return name.replace('_', ' ')


def counter_text(name, value) -> str:
    if name in _YES_NO or isinstance(value, bool):
        return 'yes' if value else 'no'
    if name.endswith('back_end'):
        return _LIBRARIES.get(str(value), str(value))
    if not isinstance(value, (int, float)):
        return str(value)
    if name.endswith('_seconds'):
        return format_seconds(value)
    if name.endswith('_bytes'):
        return format_bytes(int(value))
    return f'{value:,}' if isinstance(value, int) else f'{value:.4g}'


def functions_html(flow, key) -> str:
    """The function table of a box (run_times.NOT_COVERED: of the time in no box, WHOLE_RUN: of all together) of a run
    with timing 'functions', and of what in it waits for the graphics card or copies, each with its largest callers."""
    table = flow.run.functions_of(key) if flow.run is not None else None
    if not table:
        return ''

    def rows_html(rows):
        cells = ''.join(f'<tr><td><code>{e(name)}</code><br><span class="small">{e(where) or "built in"}'
                        f'{_callers_text(cumulative, *callers)}</span></td>'
                        f'<td class="number">{calls:,}</td><td class="number measured">{format_seconds(own)}</td>'
                        f'<td class="number measured">{format_seconds(cumulative)}</td></tr>'
                        for where, name, calls, own, cumulative, *callers in rows[:MAX_FUNCTION_ROWS])
        return ('<table class="items" width="100%" cellspacing="0"><tr><th width="50%">Function</th>'
                f'<th class="number">Calls</th><th class="number">Its own time</th><th class="number">With what it calls</th></tr>{cells}</table>')
    title = _FUNCTION_TITLES.get(key, 'Functions of this box')
    parts = [f'<h4>{title}</h4><p class="note">Those with the most time of their own first, at most {MAX_FUNCTION_ROWS}; '
             'Save times keeps the longer list.</p>', rows_html(table['rows'])]
    if table.get('mismatch_seconds') is not None:
        parts.insert(1, f'<p><b class="off">This table is wrong: its times add up to '
                        f'{format_seconds(abs(table["mismatch_seconds"]))} '
                        f'{"more" if table["mismatch_seconds"] > 0.0 else "less"} than the clock measured here.</b>'
                        '</p>')
    if table['syncs']:
        parts += ['<p>Waits for the graphics card and copies to and from it:</p>', rows_html(table['syncs'])]
    return ''.join(parts)


def _callers_text(cumulative, callers=()) -> str:
    """'; called by solve (solvers/pcg.py:1085) 80%, ...' (share of the time of the function with what it calls)."""
    if not callers or not cumulative:
        return ''
    return '; called by ' + ', '.join(f'<code>{e(name)}</code>' + (f' ({e(where)})' if where else '')
                                      + f' {percent(min(seconds / cumulative, 1.0))}'
                                      for where, name, _calls, seconds in callers)


# ---- offers (the browser's buttons) ----
def measure_offer(flow, profile_state) -> dict | None:
    """{text, button} of the offer to measure this computer for time estimates: profile_state 'missing' or 'outdated'
    (model.time_estimate.profile_state), None when the estimates are priced on a current measurement."""
    if profile_state == 'missing':
        return {'text': MEASURE_TEXT, 'button': MEASURE_BUTTON}
    if profile_state == 'outdated' and flow.price_band != 1.0:
        return {'text': MEASURE_AGAIN_TEXT, 'button': MEASURE_AGAIN_BUTTON}
    return None
