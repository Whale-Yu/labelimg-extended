LabelImg Extended
=================

LabelImg Extended is a general-purpose, community-maintained customization of
LabelImg. It keeps the original annotation formats while adding workflow and
usability improvements that are useful across different computer-vision
projects.

Current extensions
------------------

* Display each bounding box's pixel ``x``, ``y``, ``w``, ``h`` and ``area`` in
  the right-hand label list.
* Update the displayed geometry live when a box is moved or resized.
* Mark a reviewed YOLO image as ``No Object`` from the left toolbar or with the
  ``Space`` shortcut. The marker creates an empty label without rewriting
  ``classes.txt`` and displays a prominent status badge on the canvas.
* Persistently distinguish ``Unlabeled``, object counts, and
  ``Confirmed no object`` in the right-hand panel.
* Keep the application open when a YOLO class ID is missing from
  ``classes.txt``. The original numeric ID is preserved as a placeholder and a
  visible warning is shown instead of crashing.
* Show read-only annotation check marks in the file list, together with an
  active ``position/filtered-total`` summary. Filter the list by all,
  annotated, ``AI Pending``, or unannotated images; changing the filter opens
  its first image and previous/next navigation follows the active filter.
* Manage YOLO classes in a separate right-hand ``Classes Manage`` dock above
  ``Box Labels``. Each class row has a ``...`` menu for transferring its boxes
  or deleting the class after its box count reaches zero. Every operation
  creates a recoverable backup.
* Add new classes inline with ``ADD``. Zero-box classes remain visible as
  ``0 (empty)``, and the class-name column stretches with the dock width.
* Keep the active image centered in the visible ``File List`` area while
  navigating, including when an annotation-status filter is active.
* Open a non-blocking ``Dataset Analysis`` page from the top-level
  ``Analysis`` menu. The first YOLO-detection report separates missing labels
  from confirmed-negative empty labels and summarizes class balance, box
  geometry, image sizes, and data-quality issues.
* Detect objects on the current image with a zero-shot model (Grounding DINO)
  from the dedicated ``Auto Annotate`` action at the bottom of the left
  toolbar (``Ctrl+Shift+Z``). Configure it in a compact dialog; its icon
  turns purple while configured. Detections immediately become editable
  purple boxes with long, widely spaced dashes: move, resize, delete or
  supplement them, then approve the corrected image as a whole.
* Batch-detect every unannotated image and persist the results as ``AI
  Pending``. A separate review sidecar keeps provisional labels out of the
  reviewed count until a human explicitly confirms each image.

Dataset analysis
----------------

Choose ``Analysis > Dataset Analysis`` (``Ctrl+Shift+I``) after opening an
image directory in YOLO mode. Analysis runs outside the interface thread and
can be cancelled. The overview reports images, present/missing labels,
confirmed negatives, boxes, classes, density, orphan labels, and issue count.
Additional tabs show per-class distribution, normalized and pixel box
statistics, resolution distribution, and details for unreadable files,
malformed rows, invalid class IDs, duplicate boxes, out-of-bounds boxes,
duplicate image basenames, and orphan labels.

The report reads files from disk. If the current annotation has unsaved
changes, LabelImg Extended asks for it to be saved before opening the page.
This initial implementation intentionally covers YOLO object detection only;
it does not infer model quality or recommend train/validation splits without
explicit split information.

Auto annotate (zero-shot and custom YOLO)
-----------------------------------------

The dedicated ``Auto Annotate`` action at the bottom of the left toolbar
(``Ctrl+Shift+Z``) opens a modal configuration dialog. ``Zero-shot Detection``
accepts comma-separated class prompts and ten open-vocabulary choices: Grounding
DINO tiny/base plus YOLOv8s/m/l/x-World and WorldV2. Grounding DINO exposes box
and text thresholds; YOLO-World exposes confidence and NMS IoU thresholds.
``Custom YOLO Model`` accepts a trusted local Ultralytics detection ``.pt``
checkpoint plus confidence and IoU thresholds. Selecting a checkpoint
immediately validates it and displays its task, classes, stride, and recorded
training size. The toolbar icon turns purple while a configuration is active;
reopen the dialog to edit or disable it.

Both modes expose the same ``Inference device`` selector. CPU is always the
default, including on machines with a GPU; choosing GPU is explicit and is
remembered for later sessions. The dialog checks NVIDIA hardware, PyTorch CUDA,
and (for Custom YOLO and YOLO-World) torchvision's CUDA NMS separately. Finding
a graphics card therefore does not incorrectly imply that the Python runtime is ready.
An unavailable GPU option is disabled rather than silently falling back during
inference. Detection runs in the background the first time the dialog opens,
then the result is cached; use ``Refresh`` to recheck without making the
configuration window unresponsive.

Input size is intentionally not a user setting. When a checkpoint contains an
``imgsz`` override, that metadata is used and aligned to the model stride; if
it is absent, the installed Ultralytics runtime chooses its default. Source
images may still have arbitrary dimensions: Ultralytics letterboxes them for
inference and maps boxes back to original-image pixels. LabelImg Extended does
not infer input size from the checkpoint filename.

The same dialog contains ``Batch Annotate`` for processing every unlabeled
image with the displayed settings. It asks for confirmation after calculating
the exact scope and never overwrites an existing annotation. For the current
image, the canvas bottom contains ``Annotate Current Image``, ``Clear AI
Annotations``, and ``Approve & Next``. The middle action removes AI-origin
boxes and exits AI Pending: an AI-only result becomes Unannotated, while manual
boxes drawn during review are kept as a normal annotation. If AI was rerun over
an existing reviewed label and no manual edits were made, that reviewed label
is restored unchanged.

Single-image progress is shown briefly in the main status bar. A batch uses an
application-modal progress window showing completed/total images and the
current file, so the annotation interface cannot be changed until the worker
has finished. ``Cancel Batch`` requests cooperative cancellation and keeps the
window locked until the current inference exits safely.

The Grounding DINO path ports the zero-shot pre-annotation of
`VisioFirm <https://github.com/OschAI/VisioFirm>`_, but loads the model through
HuggingFace ``transformers`` so it installs with plain pip and also works on
CPU. The YOLO-World path follows Ultralytics' open-vocabulary API and calls
``YOLOWorld.set_classes()`` with the requested classes before prediction; it
does not merely filter the checkpoint's original class-name table.
On Windows, labelimgx automatically uses Transformers' built-in PyTorch
attention implementation when the optional MSVC compiler is unavailable, so
the first AI run does not emit harmless custom-kernel build warnings.

``Delete Image`` is available below ``Delete RectBox`` in the left toolbar
(``Ctrl+Shift+D``). A confirmation dialog selects synchronized deletion of the
active-format label file by default. For YOLO, this includes an AI Pending
label and its per-image review record, but never the shared ``classes.txt``.

Because zero-shot detection can produce false positives and misses, detected
boxes immediately enter the normal canvas editor in ``AI Pending`` state.
AI-generated boxes use a dedicated purple outline with long, widely spaced
dashes whose on-screen rhythm stays stable while zooming. Drag or resize
inaccurate boxes, delete false positives, and draw missing boxes with the
standard annotation tools; manually added boxes retain their normal class
color and solid outline. Box provenance and edits are persisted, so switching
images or restarting the app does not discard the visual distinction or work.

Rectangles can be resized from either their corners or edges. Corner handles
use diagonal resize cursors and adjust width and height independently; the top
and bottom edges adjust only height, while the left and right edges adjust only
width. Resize hit areas remain the same visual size at every zoom level, which
also makes small-object editing more predictable.

Before a single-image AI result is saved, an existing ``classes.txt`` is
reloaded as the authoritative class-ID order. If non-empty YOLO labels exist
without ``classes.txt``, auto annotation stops rather than guessing a mapping.

``Approve & Next`` saves the corrected image, promotes it to a reviewed YOLO
label, and opens the next image in the active filter. Review is intentionally
image-level rather than a second per-box checkbox workflow. Approval clears
the AI-pending provenance and restores every box to its normal class color and
solid outline.

When AI is rerun on an already reviewed image, its last reviewed ``.txt`` is
kept as the training-ready version while the new edit is pending. Approval
atomically replaces it; an interruption during re-review therefore does not
destroy the previous reviewed annotation.

``Batch Annotate`` runs the same detector over every image that has no label
file. It never overwrites an existing annotation. Each provisional
result is stored as ``<image>.txt.labelimgx-pending`` plus an entry in
``.labelimgx-review.json`` beside ``classes.txt``. YOLO training scanners do
not see the pending extension. This includes empty AI results: an empty result
is *not* treated as a confirmed negative until a human reviews it. Use the
``AI Pending`` file-list filter, inspect/edit each image, then choose
``Approve & Next``. Approval atomically promotes the pending file to the
normal YOLO ``.txt`` path.

While a batch is running, the modal progress window blocks the entire
annotation interface to prevent concurrent dataset changes. Cancelling waits
for the current inference to exit; the interface is restored only after the
worker thread has finished.

The optional dependencies are not installed with the base app. For Grounding
DINO zero-shot detection, install the tested detector dependency set with::

    python -m pip install torch "transformers==4.41.2" pillow

For trusted local Ultralytics YOLO models, install::

    python -m pip install "ultralytics>=8.3.185,<9"

or, from a source checkout::

    python -m pip install ".[custom-yolo]"

For the eight official YOLO-World choices, install from a source checkout with::

    python -m pip install ".[yolo-world]"

This extra pins the Ultralytics CLIP fork and therefore needs Git plus access to
GitHub. To install Grounding DINO, Custom YOLO, and YOLO-World together, use::

    python -m pip install ".[all-auto-annotate]"

``torch`` and ``torchvision`` must target the same CPU/CUDA backend. If a CUDA
torch is already installed, install its matching torchvision build from the
PyTorch package index before installing Ultralytics; the default PyPI
torchvision wheel may be CPU-only. Use the selector at https://pytorch.org/ for
the pair appropriate to the machine.

When a supported NVIDIA configuration is detected but its Python runtime is
not ready, the Auto Annotate dialog can copy a matching setup command. This is
deliberately not an in-app installer: replacing PyTorch while its DLLs are
loaded can corrupt the running environment. Close labelimgx, review and run
the copied command in the same Python environment, restart the app, then open
the dialog again. If a safe wheel combination cannot be inferred, follow the
linked official PyTorch selector instead of forcing an unverified package.

The first Grounding DINO run downloads its weights (~700 MB for ``tiny``) from
the HuggingFace hub. If huggingface.co is hard to reach, set
``HF_ENDPOINT=https://hf-mirror.com`` before starting the app. A selected
YOLO-World checkpoint downloads about 25--148 MiB; the first custom vocabulary
also downloads one shared CLIP ViT-B/32 weight of about 338 MiB. Trying all
eight World checkpoints uses about 623 MiB plus CLIP, roughly 961 MiB total.
World and CLIP files are stored outside the dataset in the labelimgx model
cache; set ``LABELIMGX_MODEL_CACHE`` to override that cache directory.

Without these packages the app works normally and its status message explains
what to install when detection is requested. Inference explicitly disables
Ultralytics' runtime auto-installer, so dependencies are never changed inside a
running labelimgx process. A PyTorch ``.pt`` checkpoint uses pickle
deserialization and can execute code while loading, so only select files from a
trusted source. Ultralytics and its CLIP fork are optional AGPL-3.0
dependencies; see ``THIRD_PARTY_NOTICES.rst`` before distributing a combined
installation.

YOLO class management
---------------------

The inline ``Classes Manage`` dock operates only on the current YOLO label
directory and its ``classes.txt``; it does not open a separate dialog and is
independent from the current-image ``Box Labels`` dock.
Transferring A to B changes matching box IDs but keeps both class rows, so A
becomes empty. Deleting an empty class is a separate explicit operation;
because removing a row shifts later YOLO IDs, all affected label files are
renumbered automatically. Choosing an action from a row's ``...`` menu prepares
it; an inline confirmation button performs the write. Results and errors are
also shown in the same dock.

AI-pending files also participate in class box counts, transfer, backup, and
renumbering so class management cannot invalidate boxes that still await
review.

``Classes Manage`` and ``File List`` use distinct colored title bars so their
dataset-level roles remain visually separate from ``Box Labels``.

Changes are blocked when malformed rows or class IDs outside ``classes.txt``
are found. Backups are stored beside the label directory in
``<label-directory>.labelimg_class_backups`` so recursive training-data scans
cannot mistake backup ``.txt`` files for active annotations.

Confirmed negative images
-------------------------

In YOLO mode, use the ``No Object (Space)`` button when the current image contains
none of the target classes. The button creates a zero-byte ``.txt`` label. When
the image is opened again, the button remains checked and the right-hand panel
shows ``Status: Confirmed no object``. Press ``Space`` again to remove the marker.

The action is disabled when bounding boxes exist or when the current format is
not YOLO. It does not create a ``background`` class.

Install from GitHub
-------------------

.. code:: shell

    python -m pip uninstall -y labelImg
    python -m pip install "git+https://github.com/Whale-Yu/labelimg-extended.git@main"
    labelimgx

For reproducible installations, prefer a release tag such as ``v1.8.6.post29``
instead of ``main`` once the tag has been published.

To install the tagged app and Custom YOLO runtime together (after installing a
matching torch/torchvision pair), use::

    python -m pip install "labelimg-extended[custom-yolo] @ git+https://github.com/Whale-Yu/labelimg-extended.git@v1.8.6.post29"

To install the tagged app with all auto-annotation backends, use::

    python -m pip install "labelimg-extended[all-auto-annotate] @ git+https://github.com/Whale-Yu/labelimg-extended.git@v1.8.6.post29"

The project is based on the archived `HumanSignal/labelImg
<https://github.com/HumanSignal/labelImg>`_ repository and retains its MIT
license and attribution.

The zero-shot auto-annotation workflow is adapted from `VisioFirm
<https://github.com/OschAI/VisioFirm>`_, by Safouane El Ghazouali, under the
Apache License 2.0. See ``THIRD_PARTY_NOTICES.rst`` and
``licenses/VisioFirm-Apache-2.0.txt`` for attribution and license terms.

Original LabelImg documentation
-------------------------------

.. image:: https://img.shields.io/badge/lang-en-blue.svg
        :target: https://github.com/tzutalin/labelImg/blob/master/README.zh.rst

.. image:: https://img.shields.io/badge/lang-zh-green.svg
        :target: https://github.com/tzutalin/labelImg/blob/master/readme/README.zh.rst

.. image:: https://img.shields.io/badge/lang-zh--TW-green.svg
    :target: (https://github.com/jonatasemidio/multilanguage-readme-pattern/blob/master/README.pt-br.md

LabelImg is a graphical image annotation tool.

It is written in Python and uses Qt for its graphical interface.

Annotations are saved as XML files in PASCAL VOC format, the format used
by `ImageNet <http://www.image-net.org/>`__.  Besides, it also supports YOLO and CreateML formats.

.. image:: https://raw.githubusercontent.com/tzutalin/labelImg/master/demo/demo3.jpg
     :alt: Demo Image

.. image:: https://raw.githubusercontent.com/tzutalin/labelImg/master/demo/demo.jpg
     :alt: Demo Image

`Watch a demo video <https://youtu.be/p0nR2YsCY_U>`__

Installation
------------------

Get from PyPI but only python3.0 or above
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
This is the simplest (one-command) install method on modern Linux distributions such as Ubuntu and Fedora.

.. code:: shell

    pip3 install labelImg
    labelImg
    labelImg [IMAGE_PATH] [PRE-DEFINED CLASS FILE]


Build from source
~~~~~~~~~~~~~~~~~

Linux/Ubuntu/Mac requires at least `Python
2.6 <https://www.python.org/getit/>`__ and has been tested with `PyQt
4.8 <https://www.riverbankcomputing.com/software/pyqt/intro>`__. However, `Python
3 or above <https://www.python.org/getit/>`__ and  `PyQt5 <https://pypi.org/project/PyQt5/>`__ are strongly recommended.


Ubuntu Linux
^^^^^^^^^^^^

Python 3 + Qt5

.. code:: shell

    sudo apt-get install pyqt5-dev-tools
    sudo pip3 install -r requirements/requirements-linux-python3.txt
    make qt5py3
    python3 labelImg.py
    python3 labelImg.py [IMAGE_PATH] [PRE-DEFINED CLASS FILE]

macOS
^^^^^

Python 3 + Qt5

.. code:: shell

    brew install qt  # Install qt-5.x.x by Homebrew
    brew install libxml2

    or using pip

    pip3 install pyqt5 lxml # Install qt and lxml by pip

    make qt5py3
    python3 labelImg.py
    python3 labelImg.py [IMAGE_PATH] [PRE-DEFINED CLASS FILE]


Python 3 Virtualenv (Recommended)

Virtualenv can avoid a lot of the QT / Python version issues

.. code:: shell

    brew install python3
    pip3 install pipenv
    pipenv run pip install pyqt5==5.15.2 lxml
    pipenv run make qt5py3
    pipenv run python3 labelImg.py
    [Optional] rm -rf build dist; python setup.py py2app -A;mv "dist/labelImg.app" /Applications

Note: The Last command gives you a nice .app file with a new SVG Icon in your /Applications folder. You can consider using the script: build-tools/build-for-macos.sh


Windows
^^^^^^^

Install `Python <https://www.python.org/downloads/windows/>`__,
`PyQt5 <https://www.riverbankcomputing.com/software/pyqt/download5>`__
and `install lxml <http://lxml.de/installation.html>`__.

Open cmd and go to the `labelImg <#labelimg>`__ directory

.. code:: shell

    pyrcc4 -o libs/resources.py resources.qrc
    For pyqt5, pyrcc5 -o libs/resources.py resources.qrc

    python labelImg.py
    python labelImg.py [IMAGE_PATH] [PRE-DEFINED CLASS FILE]

Windows + Anaconda
^^^^^^^^^^^^^^^^^^

Download and install `Anaconda <https://www.anaconda.com/download/#download>`__ (Python 3+)

Open the Anaconda Prompt and go to the `labelImg <#labelimg>`__ directory

.. code:: shell

    conda install pyqt=5
    conda install -c anaconda lxml
    pyrcc5 -o libs/resources.py resources.qrc
    python labelImg.py
    python labelImg.py [IMAGE_PATH] [PRE-DEFINED CLASS FILE]

Use Docker
~~~~~~~~~~~~~~~~~
.. code:: shell

    docker run -it \
    --user $(id -u) \
    -e DISPLAY=unix$DISPLAY \
    --workdir=$(pwd) \
    --volume="/home/$USER:/home/$USER" \
    --volume="/etc/group:/etc/group:ro" \
    --volume="/etc/passwd:/etc/passwd:ro" \
    --volume="/etc/shadow:/etc/shadow:ro" \
    --volume="/etc/sudoers.d:/etc/sudoers.d:ro" \
    -v /tmp/.X11-unix:/tmp/.X11-unix \
    tzutalin/py2qt4

    make qt4py2;./labelImg.py

You can pull the image which has all of the installed and required dependencies. `Watch a demo video <https://youtu.be/nw1GexJzbCI>`__


Usage
-----

Steps (PascalVOC)
~~~~~~~~~~~~~~~~~

1. Build and launch using the instructions above.
2. Click 'Change default saved annotation folder' in Menu/File
3. Click 'Open Dir'
4. Click 'Create RectBox'
5. Click and release left mouse to select a region to annotate the rect
   box
6. You can use right mouse to drag the rect box to copy or move it

The annotation will be saved to the folder you specify.

You can refer to the below hotkeys to speed up your workflow.

Steps (YOLO)
~~~~~~~~~~~~

1. In ``data/predefined_classes.txt`` define the list of classes that will be used for your training.

2. Build and launch using the instructions above.

3. Right below "Save" button in the toolbar, click "PascalVOC" button to switch to YOLO format.

4. You may use Open/OpenDIR to process single or multiple images. When finished with a single image, click save.

A txt file of YOLO format will be saved in the same folder as your image with same name. A file named "classes.txt" is saved to that folder too. "classes.txt" defines the list of class names that your YOLO label refers to.

Note:

- Your label list shall not change in the middle of processing a list of images. When you save an image, classes.txt will also get updated, while previous annotations will not be updated.

- You shouldn't use "default class" function when saving to YOLO format, it will not be referred.

- When saving as YOLO format, "difficult" flag is discarded.

Create pre-defined classes
~~~~~~~~~~~~~~~~~~~~~~~~~~

You can edit the
`data/predefined\_classes.txt <https://github.com/tzutalin/labelImg/blob/master/data/predefined_classes.txt>`__
to load pre-defined classes

Hotkeys
~~~~~~~

+--------------------+--------------------------------------------+
| Ctrl + u           | Load all of the images from a directory    |
+--------------------+--------------------------------------------+
| Ctrl + r           | Change the default annotation target dir   |
+--------------------+--------------------------------------------+
| Ctrl + s           | Save                                       |
+--------------------+--------------------------------------------+
| Ctrl + d           | Copy the current label and rect box        |
+--------------------+--------------------------------------------+
| Ctrl + Shift + d   | Delete the current image                   |
+--------------------+--------------------------------------------+
| Space              | Flag the current image as verified         |
+--------------------+--------------------------------------------+
| w                  | Create a rect box                          |
+--------------------+--------------------------------------------+
| d                  | Next image                                 |
+--------------------+--------------------------------------------+
| a                  | Previous image                             |
+--------------------+--------------------------------------------+
| del                | Delete the selected rect box               |
+--------------------+--------------------------------------------+
| Ctrl++             | Zoom in                                    |
+--------------------+--------------------------------------------+
| Ctrl--             | Zoom out                                   |
+--------------------+--------------------------------------------+
| ↑→↓←               | Keyboard arrows to move selected rect box  |
+--------------------+--------------------------------------------+

**Verify Image:**

When pressing space, the user can flag the image as verified, a green background will appear.
This is used when creating a dataset automatically, the user can then through all the pictures and flag them instead of annotate them.

**Difficult:**

The difficult field is set to 1 indicates that the object has been annotated as "difficult", for example, an object which is clearly visible but difficult to recognize without substantial use of context.
According to your deep neural network implementation, you can include or exclude difficult objects during training.

How to reset the settings
~~~~~~~~~~~~~~~~~~~~~~~~~

In case there are issues with loading the classes, you can either:

1. From the top menu of the labelimg click on Menu/File/Reset All
2. Remove the `.labelImgSettings.pkl` from your home directory. In Linux and Mac you can do:
    `rm ~/.labelImgSettings.pkl`


How to contribute
~~~~~~~~~~~~~~~~~

Send a pull request

License
~~~~~~~
`Free software: MIT license <https://github.com/tzutalin/labelImg/blob/master/LICENSE>`_

Citation: Tzutalin. LabelImg. Git code (2015). https://github.com/tzutalin/labelImg

Related and additional tools
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

1. `ImageNet Utils <https://github.com/tzutalin/ImageNet_Utils>`__ to
   download image, create a label text for machine learning, etc
2. `Use Docker to run labelImg <https://hub.docker.com/r/tzutalin/py2qt4>`__
3. `Generating the PASCAL VOC TFRecord files <https://github.com/tensorflow/models/blob/4f32535fe7040bb1e429ad0e3c948a492a89482d/research/object_detection/g3doc/preparing_inputs.md#generating-the-pascal-voc-tfrecord-files>`__
4. `App Icon based on Icon by Nick Roach (GPL) <https://www.elegantthemes.com/>`__
5. `Setup python development in vscode <https://tzutalin.blogspot.com/2019/04/set-up-visual-studio-code-for-python-in.html>`__
6. `The link of this project on iHub platform <https://code.ihub.org.cn/projects/260/repository/labelImg>`__
7. `Convert annotation files to CSV format or format for Google Cloud AutoML <https://github.com/tzutalin/labelImg/tree/master/tools>`__



Stargazers over time
~~~~~~~~~~~~~~~~~~~~

.. image:: https://starchart.cc/tzutalin/labelImg.svg

