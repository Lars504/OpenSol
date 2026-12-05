"""Run status and Save run of the browser GUI (gui.main_window's progress / memory texts, build issues and _save_run).

app.run_status (app_state.run_status.RunStatus) follows the pump's events through app.on_event hooks, in event
order on the hook thread; after each change the server sends:
  run_status {label, label_tip, overall, stage_fraction, bar_text, fields: [[key, label, text]], build_memory:
             [[stage, size]], memory: {fraction, percent, text, warning} | null, memory_tip, memory_legend,
             save_run: {enabled, reason}, build_memory_tip, build_memory_headers, bar_tip, memory_starting}
  status     {text | null, tab: 'log' | 'issues' | 'results' | null}: a status-bar message (Qt show_status; null:
             none) and the panel to raise (a study start raises Results and selects the tree's Results node)
  alert      {title, text}: a message box (Save run failed; its log line comes first)
and the RunStatus log lines as `log` events (so they also go to app.job_log, the saved run's log.txt). A build's
warnings and a failed build's issues are app.build_issues (revision, [Issue]): /api/state lists them with the
document's issues while the document is at the revision the job was requested at (MainWindow._refresh_validation).

Routes:
  GET  /api/run/status                 the run_status payload (page start / reconnect)
  GET  /api/run/folder?folder=&name=   {text}: the Save run dialog's 'Run files go to ...' line
  POST /api/run/check {folder, name}   {target, problem, occupied, question, info, title, free_name, free_target}
                                       (app_state.file_rules.check_run_folder: never into an existing non-empty
                                       folder without asking)
  GET  /api/run/save_info              {enabled, reason, folder, name}: the dialog's defaults (the model folder else
                                       the last run folder; '<model stem>_out' of the run's model file)
  POST /api/run/save {directory}       api.save_session_run on the worker (keep_if_replaced: the run of a replaced
                                       model is still saved); answers at once, the end comes as log + status events.
"""
import os
import threading
from types import SimpleNamespace

from ..app_state.document import COMPUTED_RESULTS_NODE
from ..app_state.file_rules import (EXISTING_FOLDER_INFO, EXISTING_FOLDER_TITLE, NO_RUN_TO_SAVE, check_run_folder,
                                    default_run_name, run_folder_target_text, run_saved_text)
from ..app_state.run_status import (BUILD_MEMORY_HEADERS, BUILD_MEMORY_TIP, MEMORY_STARTING, PROGRESS_BAR_TIP,
                                     RunStatus)
from ..model.schema import Issue

_JOB_LABELS = {'build': 'Building…', 'run': 'Starting…'}


class RunFollower:
    """MainWindow's run bookkeeping for one server: the RunStatus, the job's requested revision and model file."""

    def __init__(self, app):
        self.app = app
        self.status = RunStatus()
        self.running = False
        self.paused = False
        for event_type, handler in (('run_state', self._on_run_state), ('progress', self._on_progress),
                                    ('sweep_step', self._on_sweep_step), ('study_started', self._on_study_started),
                                    ('study_finished', self._on_study_finished),
                                    ('study_failed', self._on_study_failed), ('built', self._on_built),
                                    ('build_failed', self._on_build_failed), ('device', self._on_device),
                                    ('memory', self._on_memory)):
            app.on_event(event_type, handler)
        app.document.replaced.connect(self._on_replaced)   # under doc_lock, before the new model's events
        if app.pump.device is not None:                     # reported before the hooks were registered
            self.status.device(app.pump.device)
        if app.pump.last_memory_status is not None:
            self.status.memory_changed(app.pump.last_memory_status)

    # ---- the last job's request (server _cmd_build / _cmd_compute record it under doc_lock with the submit) ----
    @property
    def requested_revision(self):
        """Document revision at the last build / compute request (its build issues are listed while it holds)."""
        return self.app.job_request[0]

    @property
    def job_model_file(self):
        """Document path at the last build / compute request (Save run, its default name), not at a later Open."""
        return self.app.job_request[1]

    # ---- payload ----
    def save_run_state(self) -> dict:
        """Save run is offered for the worker's last run even after New / Open (the raw bridge, as
        MainWindow._update_run_actions: the old model's run is saved with its own model file)."""
        pump = self.app.pump
        enabled = not pump.busy and pump.results_spec is not None and pump.last_study_summary is not None
        return {'enabled': enabled, 'reason': '' if enabled else NO_RUN_TO_SAVE}

    def payload(self) -> dict:
        with self.app.doc_lock:
            data = self.status.snapshot()
            data['save_run'] = self.save_run_state()
        data.update(build_memory_tip=BUILD_MEMORY_TIP, build_memory_headers=list(BUILD_MEMORY_HEADERS),
                    bar_tip=PROGRESS_BAR_TIP, memory_starting=MEMORY_STARTING)
        return data

    def _publish(self, lines=(), status=None, tab=None):
        app = self.app
        app.broadcast('run_status', self.payload())
        for level, text in lines:
            app.broadcast('log', {'level': level, 'message': text})
        if status is not None:
            app.broadcast('status', {'text': status, 'tab': tab})

    # ---- hooks (hook thread, in event order) ----
    def _on_run_state(self, data, _job):
        app = self.app
        with app.doc_lock:
            running, paused = bool(data['running']), bool(data['paused'])
            started = running and not self.running
            if started:
                self.status.start_job(data['job'], _JOB_LABELS.get(data['job'], 'Running…'))
            elif paused != self.paused:
                self.status.paused_changed(paused, running)
            self.running, self.paused = running, paused
        self._publish()

    def _on_progress(self, data, _job):
        with self.app.doc_lock:
            self.status.progress(SimpleNamespace(**data), self.app.pump.paused)
        self._publish()

    def _on_sweep_step(self, data, _job):
        with self.app.doc_lock:
            lines = self.status.sweep_step(SimpleNamespace(**data))
        self._publish(lines)

    def _on_study_started(self, data, _job):
        """MainWindow._on_study_started: the tree's Results node selected (not for a job of a replaced model), the
        Results panel in front (a status event without text)."""
        app = self.app
        with app.doc_lock:
            self.status.study_started()
            if data['current'] and app.results_bridge().results_spec is not None:
                app.document.select(COMPUTED_RESULTS_NODE)
        self._publish()
        app.broadcast('status', {'text': None, 'tab': 'results'})

    def _on_study_finished(self, data, _job):
        with self.app.doc_lock:
            text, lines = self.status.study_finished(data['summary'])
        self._publish(lines, text)

    def _on_study_failed(self, data, _job):
        with self.app.doc_lock:
            lines = self.status.study_failed(data['error'], data['traceback'])
        if lines:
            self._publish(lines, 'Study failed: see the Messages tab', 'log')
        else:
            self._publish()

    def _on_built(self, data, _job):
        summary = data['summary']
        with self.app.doc_lock:
            lines = self.status.built(summary)
            if data['current']:   # a replaced document's build: its warnings are not this model's
                self._set_build_issues([Issue('warning', ('model',), f'build: {warning}')
                                        for warning in summary.warnings])
        self._publish(lines, 'Build complete')

    def _on_build_failed(self, data, _job):
        issues = [Issue(item['severity'], tuple(item['path']), item['message'])
                  for item in data['issues']] if data['current'] else []
        with self.app.doc_lock:
            lines = self.status.build_failed(data['error'], data['traceback'], data['build_memory'], bool(issues))
            if issues:
                self._set_build_issues(issues)
        self._publish(lines, 'Build failed', 'issues' if issues else 'log')

    def _set_build_issues(self, issues):
        self.app.build_issues = (self.requested_revision, issues)
        self.app.broadcast('issues', {})

    def _on_device(self, device, _job):
        with self.app.doc_lock:
            self.status.device(device)
        self._publish()

    def _on_memory(self, status, _job):
        with self.app.doc_lock:
            self.status.memory_changed(status)
        self._publish()

    def _on_replaced(self):
        """New / open (document signal, under doc_lock): the finished job's progress belongs to the old model (a
        running job keeps updating)."""
        if not self.app.pump.busy:
            self.status.reset('Idle')
            self._publish()


def register(app):
    with app.doc_lock:   # no pump event between reading device / memory and registering the hooks
        follower = app.run_follower = RunFollower(app)
    app.run_status = follower.status

    def status(_app, _req):
        return follower.payload()

    def folder_text(_app, req):
        return {'text': run_folder_target_text(req.query.get('folder', ''), req.query.get('name', ''))}

    def check(_app, req):
        body = _body(req, 'folder', 'name')
        checked = check_run_folder(str(body['folder']), str(body['name']))
        return {'target': checked.target, 'problem': checked.problem, 'occupied': checked.occupied,
                'question': checked.question, 'info': EXISTING_FOLDER_INFO, 'title': EXISTING_FOLDER_TITLE,
                'free_name': checked.free_name, 'free_target': checked.free_target if checked.occupied else ''}

    def save_info(_app, _req):
        with app.doc_lock:
            state = follower.save_run_state()
            path = app.document.path
            model_file = follower.job_model_file
        folder = app.app_settings.start_directory('run', path)[0]
        return {**state, 'folder': os.path.normpath(folder or os.getcwd()),
                'name': default_run_name(model_file)}

    def save(_app, req):
        directory = str(_body(req, 'directory')['directory'])
        if not os.path.isabs(directory):
            raise ValueError(f'the run folder must be an absolute path, got {directory!r}')
        if os.path.isfile(directory):
            raise ValueError(f'{directory} is a file, not a folder.')
        if not os.path.isdir(os.path.dirname(directory)):
            raise ValueError(f'{os.path.dirname(directory)} is not a folder.')
        with app.doc_lock:
            pump = app.pump
            spec, build_summary, study_summary = pump.results_spec, pump.last_build_summary, pump.last_study_summary
            if pump.busy or spec is None or study_summary is None:
                raise ValueError(NO_RUN_TO_SAVE)
            model_file = follower.job_model_file   # the run's model file, not the document opened since
            log_entries = list(app.job_log)

            def run_save(session):
                from ..api import save_session_run   # worker thread: fetches the fields and results from the session
                return save_session_run(directory, spec, session, build_summary, study_summary, log_entries,
                                        model_file)

            def saved(path):
                app.broadcast('log', {'level': 'info', 'message': run_saved_text(path)})
                app.broadcast('status', {'text': f'Saved the run to {path}', 'tab': None})
                # the run folder's parent; a settings write (file lock) never on the pump thread under doc_lock
                threading.Thread(target=app.app_settings.remember_directory, args=(path, 'run'),
                                 name='open_sol-web-remember-run', daemon=True).start()

            def failed(error):
                text = f'Could not save the run to {directory}:\n{error.message}'   # _report_file_failure
                app.broadcast('log', {'level': 'error', 'message': f"Save run failed: {text.replace(chr(10), ' ')}"})
                app.broadcast('alert', {'title': 'Save run failed', 'text': text})

            pump.call(run_save, saved, failed, keep_if_replaced=True)
        app.broadcast('status', {'text': 'Saving the run…', 'tab': None})
        return {'directory': directory}

    app.route('GET', '/api/run/status', status, exact=True)
    app.route('GET', '/api/run/folder', folder_text, exact=True)
    app.route('POST', '/api/run/check', check, exact=True)
    app.route('GET', '/api/run/save_info', save_info, exact=True)
    app.route('POST', '/api/run/save', save, exact=True)


def _body(req, *keys) -> dict:
    body = req.json
    if not isinstance(body, dict) or any(key not in body for key in keys):
        raise ValueError(f'expected a JSON object with {", ".join(keys)}')
    return body
