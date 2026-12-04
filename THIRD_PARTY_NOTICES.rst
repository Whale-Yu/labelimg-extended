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

The optional custom-YOLO backend interoperates with the separately installed
``ultralytics`` Python package to load trusted local detection checkpoints.
Ultralytics is distributed under the GNU Affero General Public License v3.0
(AGPL-3.0); it is not bundled with LabelImg Extended's base installation.
Users distributing or providing a network service that combines these
components are responsible for satisfying the applicable license terms.
