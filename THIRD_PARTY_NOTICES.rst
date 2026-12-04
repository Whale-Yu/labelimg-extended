Third-party notices
===================

VisioFirm
---------

The zero-shot pre-annotation workflow in LabelImg Extended is adapted from
VisioFirm (https://github.com/OschAI/VisioFirm), authored by Safouane El
Ghazouali and distributed under the Apache License, Version 2.0.

The adaptation uses Hugging Face Transformers instead of VisioFirm's compiled
GroundingDINO integration and adds a LabelImg-specific manual approval layer.
The Apache License text is included in
``licenses/VisioFirm-Apache-2.0.txt``.

Ultralytics
-----------

The optional custom-YOLO and YOLO-World backends interoperate with the
separately installed ``ultralytics`` Python package. Ultralytics is distributed
under the GNU Affero General Public License v3.0 (AGPL-3.0); it is not bundled
with LabelImg Extended's base installation. Official YOLO-World checkpoint
files are downloaded on demand rather than included in the application wheel.

Ultralytics CLIP
----------------

YOLO-World custom vocabularies use the separately installed Ultralytics CLIP
fork (https://github.com/ultralytics/CLIP), pinned to commit
``7ffa84b3bfa40c42ecc1c77147a855e69cb2dd40``. That project declares the
AGPL-3.0 license. Its ViT-B/32 weight is downloaded on demand and is not bundled
with LabelImg Extended.

Original YOLO-World project
---------------------------

The checkpoints exposed by the Ultralytics integration originate from the
AILab-CVC YOLO-World project (https://github.com/AILab-CVC/YOLO-World), which
declares the GNU General Public License v3.0 (GPL-3.0). Users distributing or
providing a network service that combines any of these optional components are
responsible for checking and satisfying all applicable license terms.
