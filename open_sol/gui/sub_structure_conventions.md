# open_sol/gui — conventions & gotchas

The Qt GUI, being retired (`web/port_plan.md`). Its rules, texts and edits are `app_state`'s: read that sub file first,
its rules hold here too. This file keeps what is Qt's own. Read "Read always", then the sections of the files you touch
(`grep '^#'`).

## Read always
- Thread rule: GPU and session work only through `WorkerBridge.call(fn)`; what the GUI thread may call is in the
  app_state sub file "Read always".
- PySide6 is imported before pyqtgraph (`gui/__init__`), or pyqtgraph binds to another Qt.
- `app.main` sets `imageAxisOrder='col-major'` (images are `[i, j]`) and the QSettings names, format and folder that
  every bare `QSettings()` relies on.
- Defer rebuilds with `QTimer.singleShot(0)` and a pending flag, never inside a signal handler. Block an editor's
  signals before deleting it: its focus-out would commit onto the changed model.
- User edits: catch `helpers.USER_ERRORS` (`helpers.run_user_operation`) and let the refusal reach
  `MainWindow._report_refused_edit`.
- `document` signals are no Qt signals: a widget that can be deleted before the document disconnects its handlers.

## Composition (settings_panel, results, canvas and their mixins)
- SettingsPanel, ResultsPanel and ModelCanvas are each one QWidget made of plain mixins, one module per form, tab or
  layer. A mixin defines no `__init__` (its widgets and state are made in the composite's), no Qt signals and no name of
  another mixin or of the composite: a double name is silently taken from the first class.
- A mixin never imports the composite's module. Names they share live in settings_widgets, results_common,
  canvas_common.
- More windows = more processes, never more documents in one MainWindow.

## Main window and files (main_window, helpers, app)
- `MainWindow._commit_pending_edit` clears the focus before Build, Compute, saves and the discard prompt; a new action
  that reads the spec needs it too, or a half-typed edit is missing.
- Save run uses `helpers.ask_run_directory`, never a QFileDialog in save mode: that enters an existing folder typed as
  the name. Other dialogs go through `helpers.start_directory` / `remember_directory` / `ask_save_path`.
- `QMenu.clear()` keeps the submenus `addMenu` made: delete them (`deleteLater`) when a menu is rebuilt.
- The canvas button and the Field tab's button for View in browser share one handler, `MainWindow._view_in_browser`.

## Settings forms (settings_panel, forms, *_form)
- The panel rebuilds only on a node change, section 'all' or the cases of `_on_document_changed`, else it refreshes in
  place. So an edit outside 'all' that changes a form's structure must select another node or pass `rebuild`, and every
  editor that such an edit can change needs a refresher.
- The mesh form's rows depend on kind, mesher, sweep_axis and mode; `delta_s` of the mesh refinement changes the target
  choices; an axis edit of a prism relabels its params. These edits rebuild.
- z params show only in 3D or while set, so that they can be cleared.
- Markdown goes through `forms.set_markdown`, never a bare `setMarkdown`: Qt strikes single '~' through, and
  descriptions write '~0.3 %'. Plain-text readers use `forms.markdown_plain_text`.
- Tooltips go through `forms.rich_tooltip`: Qt wraps only rich text.
- Text a user may want to copy is a `hint_label` / `error_label` / `wrapped_label` or wrapped in `forms.selectable`.
- Red marks go through `forms.mark_invalid`. Combos are marked by palette, never by a style sheet colour: Qt gives that
  to the whole popup list, greyed-out entries included.
- Look for a shared wording or formatter (gui/forms, `helpers.format_duration`, app_state.tree) before writing one.

## Results and curve plots (results*, plot_view, plot_controls)
- Owners of a `ResultPlotView` (made by `ResultsPanel._plot_view`) call `request_redraw(live=)` on every data change and
  never draw themselves; a hidden view redraws when shown. A 'results' or 'all' edit redraws every result view.
- Overlays take the colour that `DrawnPlot.drawn` hands them, or one off `SERIES_COLORS`.
- `PlotPanel.apply(context)` ends every redraw.
- Derived values are shown only while `results._derived_definition` is unchanged.
- Export plot is WYSIWYG: `PlotPanel.export` hands what the screen drew (view range, SI scales, `drawn_ticks`) to
  `save_curve_figure`. Never use the pyqtgraph exporters (their lines stay thin) or a second tick formatter.
- `bridge.results_spec` without a session is None: test it before a session fetch.
- ResultsPanel calls `bridge.advance_generation()` on `replaced`: without it the old model's callbacks arrive.

## Model canvas (canvas*, preview_3d)
- The plot never changes size with the mode or its texts. A new text line goes into the scroll box below the plot
  (banner, mesh badge, legend).
- The aspect is never locked: code that needs a pixel size takes both components of `viewPixelSize()`.
- Overlays are added with `ignoreBounds=True`: the auto range and the scale bar take the bounds of the content items.
- Every scatter overlay is a `canvas_common._PassiveScatter`, or it swallows the clicks.
- A new overlay item type needs a case in `plot_controls._scene_layers`, or it is missing from the export.
- With the scale bar on (default) no axis is painted, so its `drawn_ticks` are stale: nothing may rely on them.
- Element-mesh and estimate calls for a shown sweep value take `estimates=`, else they answer for the document's values.
- Changing the view goes through `ModelCanvas.show_view`, which selects the tree node.
- In the field view the View combo and cut spin only ask ResultsPanel (`field_cut_requested`): the row keeps the shown
  cut until the fetched field arrives.
- Hover highlight goes from the panels to the canvas only, never from canvas hover.
- The tree stays SingleSelection; `ModelTree._sync_current_item` marks the multi-selected objects.
- 3D preview: field cut planes come only through `ResultsPanel.fetch_cut_planes`. Every code path that changes the shown
  session field must emit `field_view_changed`, or the preview keeps the old planes.

## App form (app_form)
- Its own process with its own WorkerBridge and no ModelDocument. The GUI thread calls only `model.app` / `app_layout`;
  outputs are made by one `bridge.call`, and it ignores bridge signals while no job of its own runs.
- Edit layout writes the whole spec back into the opened file. A main window holding the same file does not notice.
