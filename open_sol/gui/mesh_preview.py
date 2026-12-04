"""Element meshes for display in the Qt GUI: a QObject around `app_state.mesh_store.ElementMeshStore` (the rules,
shared with the browser GUI) giving it the WorkerBridge, a QTimer for automatic previews and Qt signals. GUI thread;
work runs on the worker."""
from PySide6 import QtCore

from ..app_state.mesh_store import (AUTO_PREVIEW_DELAY_S, AUTO_PREVIEW_MAX_ELEMENTS,  # noqa: F401 (re-exported)
                                    AUTO_PREVIEW_MAX_TETRAHEDRA, ElementMeshStore as _Store, MeshDrawing)


class ElementMeshStore(QtCore.QObject):
    """Built and previewed triangle / tetrahedron meshes per mesh name (queries and requests: the shared store's);
    built meshes are fetched after every current Built / StudyFinished of the bridge."""

    changed = QtCore.Signal(str)   # mesh name whose drawings or preview state changed
    message = QtCore.Signal(str)   # status text (preview finished / failed)
    log = QtCore.Signal(str, str)  # level, Messages line (a Build mesh preview's result and stage times)

    def __init__(self, document, bridge, parent=None):
        super().__init__(parent)
        self._bridge = bridge
        timer = QtCore.QTimer(self)
        timer.setSingleShot(True)
        timer.setInterval(round(AUTO_PREVIEW_DELAY_S * 1000))
        self._store = _Store(document, bridge, timer)
        timer.timeout.connect(self._store.run_auto_previews)
        self._store.changed.connect(self.changed.emit)
        self._store.message.connect(self.message.emit)
        self._store.log.connect(self.log.emit)
        document.replaced.connect(self._store.on_document_replaced)
        bridge.built.connect(lambda _summary: self._if_current(self._store.on_built))
        bridge.build_failed.connect(lambda _failure: self._if_current(self._store.on_build_failed))
        bridge.study_finished.connect(
            lambda finished: self._if_current(lambda: self._store.on_study_finished(finished.summary)))
        bridge.study_failed.connect(lambda _message, _traceback: self._if_current(self._store.on_study_failed))
        for name in ('current_key', 'drawing', 'built_drawing', 'outdated', 'pending', 'failure', 'form_status',
                     'request_preview', 'request_auto_preview'):
            setattr(self, name, getattr(self._store, name))

    @property
    def store(self):
        """The shared app_state store (the canvas texts take it)."""
        return self._store

    def _if_current(self, handler):
        """Events of a replaced document's job are ignored (its meshes are not this document's)."""
        if self._bridge.event_is_current:
            handler()
