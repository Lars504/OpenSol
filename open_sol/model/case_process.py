"""The program of a helper process of model.parallel_cases: computes one case of a study after another as it is told
over its standard input and sends each back over its standard output (pickled tuples), until that input ends."""
import os
import pickle
import queue
import sys
import threading
import time
import traceback

_STATE_PERIOD = 0.5   # s between two messages on the memory and progress of the case


class _Line:
    """The two pipes to the study; whatever else this process prints goes to its error output."""

    def __init__(self):
        self._input, self._output = os.fdopen(os.dup(0), 'rb'), os.fdopen(os.dup(1), 'wb')
        os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
        os.dup2(2, 1)
        self._writing = threading.Lock()

    def read(self):
        return pickle.load(self._input)

    def send(self, *message):
        data = pickle.dumps(message, protocol=pickle.HIGHEST_PROTOCOL)
        with self._writing:
            self._output.write(data)
            self._output.flush()


def main():
    line = _Line()
    _kind, spec, names, timing, host_budget = line.read()
    _offer_to_the_system()
    from .schema import get_registry
    from .study import RunControl
    registry = get_registry()
    from .parallel_cases import IndependentCases, definition_names
    if definition_names(registry) != names:
        line.send('refused', 'this program has registered definitions of its own, which another process does not know')
        return
    control = RunControl(live_results=False, keep_solutions=False, timing=timing)
    orders, go = queue.Queue(), threading.Event()

    def listen():
        from ..core.child_process import end_own_group
        while True:
            try:
                kind, *content = line.read()
            except Exception:   # the study is gone
                end_own_group()
            if kind == 'go':
                go.set()
            elif kind in ('pause', 'resume'):
                getattr(control, kind)()
            else:
                orders.put((kind, *content))
    threading.Thread(target=listen, daemon=True).start()
    code = 0
    try:
        _run(line, spec, registry, IndependentCases, control, orders, go, host_budget)
    except BaseException:
        traceback.print_exc()
        code = 1
    sys.stderr.flush()
    os._exit(code)   # the listening thread would hold up an ordinary end


def _offer_to_the_system():
    """When the memory runs out, Linux ends a helper, never the study with every result."""
    try:
        with open('/proc/self/oom_score_adj', 'w', encoding='ascii') as handle:
            handle.write('500')
    except OSError:   # another system, or not allowed
        pass


def _run(line, spec, registry, cases_type, control, orders, go, host_budget):
    from ..core import host_memory
    from ..core.iteration_log import IterationLog, activated
    from ..core.kernels import numba_available
    from ..core.memory_guard import guards_overridden
    from ..core import run_times
    from ..solvers.host_direct import host_analyses_kept
    from .builder import build as build_model
    from .meshing import element_meshes_kept
    from .parallel_cases import CaseLog, counted_bytes
    from .schema import memory_check_level
    from .study import LogEvent, build_times, no_live_output, release_session
    spec.solver_defaults.backend = 'cpu'   # as the study decided
    no_live_output(spec)
    numba_available()   # loads it, as held_threads did in the study
    cases, state = cases_type(spec, registry), {'fraction': 0.0}

    def held():
        return host_memory.current_and_peak_bytes()[0] or 0

    def tell_state():
        while True:
            time.sleep(_STATE_PERIOD)
            line.send('state', held(), state['fraction'])
    threading.Thread(target=tell_state, daemon=True).start()

    def build(model, registry=None, log=None, **options):
        def on_estimates(estimates):
            go.clear()
            line.send('memory', counted_bytes(model, estimates), held())
            go.wait()
        return build_model(model, registry=registry, log=log, on_estimates=on_estimates, host_budget=host_budget,
                           **options)

    line.send('ready')
    with element_meshes_kept():
        while True:
            kind, *content = orders.get()
            if kind == 'end':
                return
            index, = content
            state['fraction'] = 0.0
            log, builds, iterations = CaseLog(lambda fraction: state.update(fraction=fraction)), [], IterationLog()

            def on_session(session, log=log, builds=builds):
                if session is not None:
                    session.warning_log = log
                    log.next_run()
                    builds.append(build_times(session))
            with (guards_overridden(memory_check_level(spec) == 'warning',
                                    lambda text, log=log: log(LogEvent('warning', text))),
                  host_analyses_kept(), activated(iterations), run_times.recording(control.timing) as times):
                times.backend = 'cpu'
                with times.pass_(cases.label(index)):
                    sent, session = cases.compute(index, build, log, control, None, on_session)
                release_session(None, session)
            sent.log, sent.iterations, sent.passes = log.calls, iterations.records(), times.passes()
            sent.build_times = builds
            session = None
            line.send('done', sent)
            sent = None
            host_memory.return_freed_memory()


if __name__ == '__main__':
    main()
