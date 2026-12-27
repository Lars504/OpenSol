"""Worker threads of the RCWA wavelength loop: how many of them pay (cores, memory bound, work per wavelength), and the
loop that runs them with one BLAS thread each and raises the exception of the first failing index."""
# Threads, not processes: numpy's eig, inv, solve and matmul release the GIL, so only the Python calls between them
# take turns (that share limits the speed-up of small matrices: MIN_TASK_FLOPS). The calling thread is one of the
# workers: Ctrl+C reaches it between two numpy calls, and a tracer or profiler of that thread sees the solver's code.
# BLAS threads: every loaded pool is held at one thread around the loop (solvers.host_direct.limited_blas_threads), so
# they never multiply with the workers. The limit is process-wide while it lasts: BLAS work of another thread (a GUI
# or server job) runs on one thread meanwhile, slower but with the same results. Only one parallel loop runs at a time
# (_ONE_LOOP: a second caller waits), so two of them neither oversubscribe the cores, nor exceed the memory bound
# together, nor restore each other's BLAS limit.
# Per thread and shared state: np.errstate and contextvars belong to the calling thread, so each worker runs in a copy
# of its context; the warnings filters are process-wide (nothing in the loop may enter warnings.catch_warnings).
import contextvars
import os
import threading

import numpy as np

PARALLEL_BYTES = 2 ** 32       # dense matrices of all workers together (at most half of the free memory too)
# Estimates, not measured (one core at 2 - 10 Gflop/s on small complex matrices): below 2e7 flops, a few ms, the
# numpy calls of one wavelength (~1 ms of Python) and the thread starts (~0.1 ms) take much of the gain
MIN_TASK_FLOPS = 2.0e7
# What the threads of a BLAS alone gain on this mix of eig, inverses and products (the eigensolve scales poorly), from
# matrices of BLAS_GAIN_SIZE; the automatic choice is parallel only with more workers than that
BLAS_GAIN = 3.0
BLAS_GAIN_SIZE = 200

_ONE_LOOP = threading.Lock()


def available_cores() -> int:
    """Logical cores this process may run on (its CPU affinity where the OS tells it)."""
    if hasattr(os, 'sched_getaffinity'):
        return max(1, len(os.sched_getaffinity(0)))
    return os.cpu_count() or 1


def worker_count(requested, tasks, task_bytes, task_flops, matrix_size) -> int:
    """Threads for `tasks` equal tasks of task_bytes of matrices and task_flops each, on matrices of matrix_size rows.
    requested: None = automatic, else the most threads to use (an int >= 1; 1 = the serial loop). Never more than the
    tasks or than PARALLEL_BYTES (and half of the free memory) hold; automatic also takes at most the cores, and 1
    below MIN_TASK_FLOPS or where threaded BLAS alone should gain as much."""
    if requested is not None and (isinstance(requested, bool) or not isinstance(requested, (int, np.integer))
                                  or requested < 1):
        raise ValueError(f'workers must be None (automatic) or an integer >= 1, got {requested!r}')
    cores = available_cores()
    most = min(tasks, cores if requested is None else int(requested))
    if most <= 1 or (requested is None and task_flops < MIN_TASK_FLOPS):
        return 1
    from ..core.host_memory import available_bytes
    free = available_bytes()
    room = PARALLEL_BYTES if free is None else min(PARALLEL_BYTES, free // 2)
    count = max(1, min(most, int(room // max(1, task_bytes))))
    if requested is None and matrix_size >= BLAS_GAIN_SIZE and count <= min(BLAS_GAIN, 0.75 * cores):
        return 1
    return count


def run_in_order(task, count, workers, automatic=False):
    """task(index, abandoned) for every index of range(count), taken in ascending order by `workers` threads (the
    calling one included); 1 = a plain loop on the BLAS threads as they are. An exception stops the loop: no further
    index starts, a running task of a higher index may return early once abandoned() is true, the lower ones finish,
    and the exception of the lowest failing index is raised (the one the plain loop meets). automatic: run the plain
    loop when threadpoolctl controls no BLAS here (e.g. Apple Accelerate), whose threads would multiply. A task must
    not start another parallel loop (it would wait for this one)."""
    if workers > 1:
        from ..solvers.host_direct import limited_blas_threads
        with _ONE_LOOP, limited_blas_threads(1) as pools:
            if pools or not automatic:
                _Loop(task, count).run(workers)
                return
    for index in range(count):
        task(index, _never)


def _never() -> bool:
    return False


class _Loop:
    """State the workers share, changed under `lock`: the next index, the finished tasks, the lowest failing index so
    far (count: none, -1: interrupted) and its exception."""

    def __init__(self, task, count):
        self.task, self.count = task, count
        self.lock = threading.Lock()
        self.next, self.finished = 0, 0
        self.failed, self.error = count, None

    def run(self, workers):
        """Run the tasks on workers - 1 threads and the calling one; returns or raises with every thread ended."""
        threads = []
        try:
            for number in range(1, workers):
                thread = threading.Thread(target=contextvars.copy_context().run, args=(self._work,),
                                          name=f'open_sol-rcwa-{number}', daemon=True)
                thread.start()
                threads.append(thread)
            self._work()
        except BaseException:   # Ctrl+C in the calling thread, or a thread that cannot start: raised again below
            self._fail(-1, None)
            raise
        finally:
            for thread in threads:
                thread.join()
        error, self.error = self.error, None
        if error is not None:
            raise error
        if self.finished != self.count:
            raise RuntimeError(f'only {self.finished} of {self.count} wavelengths were solved: a worker thread ended')

    def _work(self):
        from ..solvers.host_direct import limited_blas_threads
        # once more per thread: the thread count of an OpenBLAS built with OpenMP belongs to the thread that sets it
        with limited_blas_threads(1):
            while (index := self._take()) is not None:
                try:
                    self.task(index, lambda: self.failed < index)
                except Exception as error:   # raised by run() when no lower index fails
                    self._fail(index, error)
                else:
                    with self.lock:
                        self.finished += 1

    def _take(self):
        """The next index, None when all are taken or one has failed."""
        with self.lock:
            if self.next >= self.failed:
                return None
            self.next += 1
            return self.next - 1

    def _fail(self, index, error):
        with self.lock:
            if index < self.failed:
                self.failed, self.error = index, error
