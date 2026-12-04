History
=======

1.8.6.post29
------------

* Added ``Clear AI Annotations`` between ``Annotate Current Image`` and
  ``Approve & Next``. It removes AI-origin boxes and exits AI Pending without
  requiring approval.
* Clearing an AI-only result returns the image to Unannotated. Manual boxes
  drawn during review are retained and saved as a normal annotation, while an
  existing reviewed label is restored unchanged when no manual edits were made.
* Removed the provisional label and its per-image review metadata together so
  File List status, filtering, canvas styling, and subsequent manual saves stay
  consistent.

1.8.6.post28
------------

* Added all eight official YOLOv8s/m/l/x-World and WorldV2 checkpoints to
  Zero-shot Detection alongside Grounding DINO tiny/base. YOLO-World uses the
  requested class vocabulary through Ultralytics ``YOLOWorld.set_classes()``
  instead of merely filtering a checkpoint's existing class names.
* Added backend-specific confidence/IoU controls, CPU/GPU readiness checks,
  prompt-embedding reuse, and the same single-image and batch AI Pending review
  flow for YOLO-World.
* Put both YOLO-World and CLIP weights in a bounded labelimgx model cache,
  declared the pinned CLIP runtime explicitly, and disabled Ultralytics runtime
  auto-install so inference never modifies the active Python environment.

1.8.6.post27
------------

* Made the AI Pre-annotator Configuration dialog responsive to screen size,
  font scaling, and long model or GPU diagnostics. Wrapped content now receives
  its full height instead of being clipped by following controls.
* Added a vertically scrollable configuration area while keeping inference
  device controls and the Cancel, Batch Annotate, and Apply actions visible.
  Long hint and error rows use the full dialog width, without a horizontal
  scrollbar.

1.8.6.post26
------------

* Added an explicit CPU/GPU inference selector shared by Zero-shot Detection
  and Custom YOLO. CPU remains the default, the selected device is persisted,
  and single-image and batch workers use the same setting without silently
  falling back to another device.
* Added asynchronous, read-only NVIDIA, PyTorch CUDA, and torchvision CUDA-NMS
  checks. The dialog distinguishes detected hardware from a usable runtime,
  caches the result, offers an explicit refresh, and enables GPU only when the
  selected backend is actually ready.
* Added a copy-only GPU setup action for supported configurations. It never
  changes packages inside the running application; users close labelimgx, run
  the version-matched command, restart, and let the dialog recheck readiness.
* Bounded detector caches and evicted the inactive CPU/GPU copy of the same
  model so switching devices does not keep duplicate large weights resident.

1.8.6.post25
------------

* Enabled trusted local Ultralytics YOLO ``.pt`` detection models in Auto
  Annotate, with model browsing, immediate task/class/stride/version metadata,
  confidence and IoU thresholds, and the existing editable AI Pending review
  workflow for both current-image and batch annotation.
* Removed input size from user configuration. Custom YOLO inference reads
  checkpoint ``imgsz`` metadata when present and otherwise lets Ultralytics use
  its runtime default; filenames are never parsed for model settings.
* Mapped model outputs to YOLO dataset IDs by class name and merged the complete
  model class list into ``classes.txt`` before a batch writes its first label.
  Unknown output classes now fail safely instead of producing out-of-range IDs.
* Added a fingerprinted lazy model cache, detect-only checkpoint validation,
  actionable optional-dependency errors, and explicit trusted-checkpoint and
  Ultralytics AGPL-3.0 notices.

1.8.6.post24
------------

* Fixed ``Delete RectBox`` crashing with ``list.remove(x): x not in list``
  after switching from a selected annotation to an empty or reloaded image.
* Cleared selection, hover, copy-shadow, and visibility state whenever canvas
  contents are reset or replaced, preventing objects from leaking across
  images.
* Made rectangle deletion idempotent and side-effect free when no current
  shape exists: repeated Delete presses no longer mark the image dirty or
  remove an unrelated label-list item.

1.8.6.post23
------------

* Replaced the dense default AI outline with a custom 14-pixel dash and
  10-pixel gap, using flat segment caps so pending boxes remain clearly
  different from solid manual annotations.
* Compensated the dash pattern for pen width and canvas zoom, preserving the
  same visual spacing from 0.5x through high-magnification editing.

1.8.6.post22
------------

* Added direct resizing from all four rectangle edges. Horizontal edges move
  vertically, vertical edges move horizontally, and a small pointer offset is
  preserved so an edge does not jump when dragging begins.
* Replaced corner hand cursors with the matching diagonal resize cursors while
  keeping corner width and height edits independent. Corner and edge edits are
  constrained to the image and cannot collapse or cross the opposite handle.
* Made resize hit areas visually consistent at every zoom level and selected
  the genuinely nearest corner for small, overlapping UAV handles.
* Hardened resize state across mouse release, shape deletion, visibility
  changes, image loading, and canvas reset so stale handles cannot select a
  removed box.

1.8.6.post21
------------

* Added ``Delete Image`` directly below ``Delete RectBox`` in the left
  toolbar while retaining the existing File-menu action and shortcut.
* Added a destructive confirmation dialog whose label-file option is enabled
  by default. YOLO deletion also clears AI Pending files and only the current
  image's review metadata; shared ``classes.txt`` is never removed.
* Reworked deletion navigation and error handling so cancellation is
  side-effect free, image deletion failures preserve labels, and the nearest
  visible image is selected after a successful deletion.

1.8.6.post20
------------

* Prevented Transformers from repeatedly attempting to compile Grounding
  DINO's optional CUDA attention kernel on Windows systems where ``cl.exe``
  is unavailable. Auto annotation now selects the built-in PyTorch fallback
  without printing misleading compiler and DLL warnings.

1.8.6.post19
------------

* Moved ``Batch Annotate`` into the AI configuration dialog and reduced the
  canvas-bottom workflow to ``Annotate Current Image`` and ``Approve & Next``.
* Added an application-modal batch progress window with completed/total
  progress, current-image status, and cooperative cancellation.
* Kept the full annotation interface locked until the batch worker thread has
  actually finished, including after a cancellation request.

1.8.6.post18
------------

* Replaced the crowded Auto Annotate dock with a focused modal configuration
  dialog for classes, model, and detection thresholds.
* Added a disabled ``Custom Model`` mode placeholder for a future
  user-trained-model workflow and a purple configured-state toolbar icon.
* Consolidated annotation actions into three canvas-bottom buttons: ``Run
  Detection``, ``Batch Unannotated``, and ``Approve + Next``.
* Moved inference progress to the main status bar and made the left toolbar
  action the cancellation entry while an AI job is running.

1.8.6.post17
------------

* Distinguished AI-generated boxes with persistent purple dashed styling,
  while manual corrections retain their class colors and solid outlines.
* Moved Auto Annotate out of the Analysis menu into a separate bottom toolbar
  group with a dedicated AI icon.
* Fixed strict PyQt5 crashes when fractional coordinates reached canvas
  ``drawLine`` and ``drawRect`` overloads, and preserved fractional pan
  deltas through the scroll signal.
* Preserved the existing ``classes.txt`` ID order before single-image AI
  saves, and locked manual writes/navigation while a batch worker is active.

1.8.6.post16
------------

* Replaced per-box proposal approval with directly editable AI-pending boxes.
* Added dashed pending-box styling that persists across reloads.
* Approving the image now saves all human corrections and makes boxes solid.

1.8.6.post15
------------

* Added batch zero-shot annotation with persistent AI-pending review state.
* Added an AI Pending file-list filter and explicit review/next controls.
* Added an optional approve, save, and next action for single-image detection.

1.8.6 (2021-10-10)
------------------

* Display box width and height


1.8.5 (2021-04-11)
------------------

* Merged a couple of PRs
* Fixed issues
* Support CreateML format


1.8.4 (2020-11-04)
------------------

* Merged a couple of PRs
* Fixed issues

1.8.2 (2018-12-02)
------------------

* Fix pip depolyment issue


1.8.1 (2018-12-02)
------------------

* Fix issues
* Support zh-Tw strings


1.8.0 (2018-10-21)
------------------

* Support drawing sqaure rect
* Add item single click slot
* Fix issues

1.7.0 (2018-05-18)
------------------

* Support YOLO
* Fix minor issues


1.6.1 (2018-04-17)
------------------

* Fix issue

1.6.0 (2018-01-29)
------------------

* Add more pre-defined labels
* Show cursor pose in status bar
* Fix minor issues

1.5.2 (2017-10-24)
------------------

* Assign different colors to different lablels

1.5.1 (2017-9-27)
------------------

* Show a autosaving dialog

1.5.0 (2017-9-14)
------------------

* Fix the issues
* Add feature: Draw a box easier


1.4.3 (2017-08-09)
------------------

* Refactor setting
* Fix the issues


1.4.0 (2017-07-07)
------------------

* Add feature: auto saving
* Add feature: single class mode
* Fix the issues

1.3.4 (2017-07-07)
------------------

* Fix issues and improve zoom-in

1.3.3 (2017-05-31)
------------------

* Fix issues

1.3.2 (2017-05-18)
------------------

* Fix issues


1.3.1 (2017-05-11)
------------------

* Fix issues

1.3.0 (2017-04-22)
------------------

* Fix issues
* Add difficult tag
* Create new files for pypi

1.2.3 (2017-04-22)
------------------

* Fix issues

1.2.2 (2017-01-09)
------------------

* Fix issues
