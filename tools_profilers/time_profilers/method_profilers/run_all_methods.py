"""Run every profiler_*.py of this folder in its own process and list where each report lies.

A failing script is logged (out/run_all_methods.log) and the rest continue; the exit code is 1 when one failed, wrote
no report or left one unfinished. Run from any folder:
python run_all_methods.py [--only SUBSTRING ...] [--quick] [--backend gpu|cpu] [--repeat N] [--timeout S]
[--out FOLDER]"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from _common import HERE, JSON_NAME, MARKDOWN_NAME, REPORT_MARKER, REPOSITORY, add_common_arguments

LOG_NAME = 'run_all_methods.log'
ERROR_LINES = 12   # last lines of a failed script's stderr shown here (all of it is in the log)


def script_command(script, options) -> list:
    """Command line of one script with the options shared by all."""
    command = [sys.executable, '-u', str(script), '--backend', options.backend, '--out', str(options.out)]
    if options.quick:
        command.append('--quick')
    if options.repeat is not None:
        command += ['--repeat', str(options.repeat)]
    return command


def report_folders(stdout) -> list:
    """Folders of the reports a script made (its REPORT_MARKER lines)."""
    return [Path(line[len(REPORT_MARKER):].strip()) for line in stdout.splitlines() if line.startswith(REPORT_MARKER)]


def run_command(command, timeout, on_line):
    """(return code, None when killed after `timeout` s; stdout; stderr) of `command` run from the repository;
    on_line sees each stdout line as it arrives."""
    from open_sol.method_compare.runner import own_group, stop_process   # on Windows a kill misses a venv's interpreter
    process = subprocess.Popen(command, cwd=REPOSITORY, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                               errors='replace', **own_group())
    stderr_lines = []
    stderr_reader = threading.Thread(target=lambda: stderr_lines.extend(process.stderr), daemon=True)
    stderr_reader.start()
    killed = threading.Event()

    def kill():
        killed.set()
        stop_process(process)
    timer = threading.Timer(timeout, kill) if timeout else None
    if timer is not None:
        timer.start()
    stdout_lines = []
    try:
        for line in process.stdout:
            stdout_lines.append(line)
            on_line(line)
        process.wait()
    finally:
        if timer is not None:
            timer.cancel()
        stop_process(process)   # of use when this script itself stops (Ctrl+C): the command goes with it
    stderr_reader.join()
    return (None if killed.is_set() else process.returncode), ''.join(stdout_lines), ''.join(stderr_lines)


def failure_text(return_code, folders, timeout):
    """Why a script counts as failed, None when it does not."""
    if return_code is None:
        return f'stopped after {timeout:g} s'
    if return_code != 0:
        return f'exit code {return_code}'
    if not folders:
        return 'wrote no report'
    unfinished = [folder.parent.name for folder in folders
                  if json.loads((folder / JSON_NAME).read_text(encoding='utf-8'))['finished'] is None]
    return f"report without finish(): {', '.join(unfinished)}" if unfinished else None


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_arguments(parser)
    parser.add_argument('--only', nargs='+', metavar='SUBSTRING', help='scripts whose name contains one of these')
    parser.add_argument('--timeout', type=float, default=None, help='seconds per script (default: no limit)')
    options = parser.parse_args(argv)
    scripts = sorted(HERE.glob('profiler_*.py'))
    for part in options.only or ():
        if not any(part in script.stem for script in scripts):
            parser.error(f"--only {part}: no such script; there are {', '.join(script.stem for script in scripts)}")
    if options.only:
        scripts = [script for script in scripts if any(part in script.stem for part in options.only)]
    if not scripts:
        parser.error(f'no profiler_*.py in {HERE}')
    # a pipe on Windows has the locale's encoding: a character outside it is replaced instead of ending the script
    os.environ.setdefault('PYTHONIOENCODING', ':replace')
    options.out.mkdir(parents=True, exist_ok=True)
    log_path = options.out / LOG_NAME
    outcomes = []
    with open(log_path, 'w', encoding='utf-8') as log:
        for index, script in enumerate(scripts):
            print(f'\n[{index + 1}/{len(scripts)}] {script.name}', flush=True)
            command = script_command(script, options)
            log.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(command)} =====\n")
            log.flush()

            def on_line(line):
                print(line, end='', flush=True)
                log.write(line)
                log.flush()
            started = time.perf_counter()
            return_code, stdout, stderr = run_command(command, options.timeout, on_line)
            seconds = time.perf_counter() - started
            folders = report_folders(stdout)
            failure = failure_text(return_code, folders, options.timeout)
            log.write(f"{stderr}\n===== {failure or 'ok'}, {seconds:.1f} s =====\n")
            log.flush()
            if failure:
                print('\n'.join(stderr.splitlines()[-ERROR_LINES:]), flush=True)
            outcomes.append((script.stem, failure, seconds, folders))
    print('\n===== reports =====')
    for stem, failure, seconds, folders in outcomes:
        print(f"{stem}: {f'FAILED ({failure})' if failure else 'ok'}, {seconds:.1f} s")
        for folder in folders:
            print(f'    {folder / MARKDOWN_NAME}')
    n_failed = sum(failure is not None for _, failure, _, _ in outcomes)
    print(f'{len(outcomes) - n_failed} of {len(outcomes)} scripts ok; log: {log_path}', flush=True)
    return 1 if n_failed else 0


if __name__ == '__main__':
    sys.exit(main())
