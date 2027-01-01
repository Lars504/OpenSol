"""Command line of the browser GUI: start the server (one model, one GPU worker per process), print its URL and open
the browser."""
import argparse
import errno
import os
import signal
import sys
import threading
import traceback
import webbrowser

from ..app_state.examples import open_start_example
from ..app_state.file_rules import copy_failed_text, copy_opened_text, copy_path_problem, empty_start_text
from ..model.expressions import error_message
from .server import WebApp, WebServer
from .windows_api import announce, withdraw

_EPILOG = ('The server listens on 127.0.0.1 only, by default, and then refuses requests whose Host or Origin is not '
           'a loopback name and POSTs that are not JSON (another web page cannot drive it). For a remote GPU machine '
           'run it there with '
           "'--port 8765 --no-browser', forward the port with 'ssh -L 8765:127.0.0.1:8765 <host>' and open "
           'http://localhost:8765/ locally. Each server process holds one model and one GPU worker (one window): File > '
           'New window starts another on a free port (forward that port too). On another --host the same checks '
           'stand, except that the Host may also be an IP address or this machine\'s name (not another DNS name), '
           'but nothing stops a program on the network that reaches the port.')


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog='python -m open_sol.web', epilog=_EPILOG,
                                     description='open_sol model editor and GPU solver in the browser')
    parser.add_argument('model', nargs='?', default=None,
                        help='model file (.json) to open; default: the last opened model (File > Open recent), else '
                             'the first example')
    parser.add_argument('--host', default='127.0.0.1',
                        help='address to listen on (default 127.0.0.1; any other address lets everyone who reaches '
                             'it open, save and run files as you)')
    parser.add_argument('--port', type=int, default=0, help='port (default 0: a free one)')
    parser.add_argument('--no-browser', action='store_true', help='print the URL only')
    # internal, from windows_api (Duplicate in new window): the copy (read as untitled, then deleted), its display
    # name and the original's source_folder, as gui.app
    parser.add_argument('--copy', default=None, help=argparse.SUPPRESS)
    parser.add_argument('--copy-name', default='another window', help=argparse.SUPPRESS)
    parser.add_argument('--copy-folder', default=None, help=argparse.SUPPRESS)
    # internal, from windows_api (New window): start from the first example, not the last opened model: two windows
    # would save over one file
    parser.add_argument('--new-window', action='store_true', help=argparse.SUPPRESS)
    # internal, from windows_api: the temp file holding this process's output, deleted at a clean exit (kept after a
    # crash, a failed start or Force quit, for its traceback)
    parser.add_argument('--window-log', default=None, help=argparse.SUPPRESS)
    arguments = parser.parse_args(sys.argv[1:] if argv is None else list(argv))
    if arguments.copy is not None:
        if arguments.model:
            parser.error('give a model file or --copy, not both')
        if copy_path_problem(arguments.copy):
            parser.error(copy_path_problem(arguments.copy))
    sys.setswitchinterval(5e-4)          # request threads get the GIL back quickly from the worker thread
    try:   # bound first: a port in use fails at once, before the worker starts and the model loads
        server = WebServer(None, arguments.host, arguments.port)
    except OSError as exc:
        in_use = exc.errno in (errno.EADDRINUSE, getattr(errno, 'WSAEADDRINUSE', None))
        parser.exit(1, f'{parser.prog}: cannot listen on {arguments.host} port {arguments.port}: '
                       f'{exc.strerror or exc}' + (' (another program or open_sol window uses it: choose another '
                                                   '--port, or --port 0 for a free one)' if in_use else '') + '\n')
    try:
        app = WebApp(arguments.model)
    except BaseException:
        server.server_close()
        raise
    server.app = app
    app.http_server = server             # windows_api: new windows on this host, Quit
    try:
        _report_uncaught(app)
        if arguments.copy is not None:
            _open_copy(app, arguments)
        elif arguments.model is None and (arguments.new_window or not _reopen_last_model(app)):
            _show_start_example(app)
        announce(app, server)
        if not server.loopback_only:
            sys.stderr.write(f'warning: listening on {arguments.host}: anyone reaching it can open, save and run '
                             'models as you\n')
        print(f'open_sol web GUI: {server.url}  (Ctrl+C stops it)', flush=True)
        if not arguments.no_browser:
            threading.Thread(target=webbrowser.open, args=(server.url,), daemon=True).start()
        _exit_on_terminate()
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        try:
            withdraw(app)
        finally:
            app.shutdown()
            server.server_close()
    if arguments.window_log is not None:   # a clean exit: its output holds no failure (stdout still writes to it)
        os.remove(arguments.window_log)
    return 0


def _exit_on_terminate():
    """SIGTERM / SIGHUP (kill, a closed terminal) end serve_forever like Ctrl+C, so the registry entry is withdrawn
    and the worker stopped instead of the process dying mid-write."""
    def stop(signum, _frame):
        raise KeyboardInterrupt(f'signal {signum}')
    for name in ('SIGTERM', 'SIGHUP'):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), stop)


def _open_copy(app, arguments):
    """Duplicate in new window's copy as an untitled model, then delete it (kept when it cannot be read)."""
    with app.doc_lock:
        try:
            app.document.new_from_file(arguments.copy, source_folder=arguments.copy_folder)
        except (OSError, ValueError, KeyError) as exc:
            message = copy_failed_text(arguments.copy_name, arguments.copy, error_message(exc))
            app.startup_errors.append(message)
            sys.stderr.write(message + '\n')
            return
    os.remove(arguments.copy)
    app.startup_notices.append(copy_opened_text(arguments.copy_name))


def _reopen_last_model(app):
    """A start without a model file opens the newest recent model as Open recent does (an example as an untitled
    copy); a failure leaves the empty model and is shown as a startup error (a missing file also leaves the list).
    False when there is no recent model."""
    recent = app.app_settings.recent_files()
    if not recent:
        return False
    try:
        notice = app._cmd_open_recent(recent[0])
    except ValueError as exc:
        message = empty_start_text(str(exc))
        app.startup_errors.append(message)
        sys.stderr.write(message + '\n')
        return True
    app.startup_notices.append(notice)
    return True


def _show_start_example(app):
    with app.doc_lock:
        failure = open_start_example(app.document)
    if failure:
        message = empty_start_text(failure)
        app.startup_errors.append(message)
        sys.stderr.write(message + '\n')


def _report_uncaught(app):
    """Uncaught exceptions (document signal handlers go to sys.excepthook, threads to threading.excepthook) also
    become `error` events: never only on a terminal nobody watches."""
    def excepthook(exc_type, exc, tb):
        app.report_error(f'{exc_type.__name__}: {exc}', ''.join(traceback.format_exception(exc_type, exc, tb)))

    def thread_excepthook(hook_args):
        if hook_args.exc_type is not SystemExit:
            excepthook(hook_args.exc_type, hook_args.exc_value, hook_args.exc_traceback)
    sys.excepthook = excepthook
    threading.excepthook = thread_excepthook
