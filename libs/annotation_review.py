# -*- coding: utf-8 -*-
"""Persistent review state for batch-generated YOLO annotations.

YOLO label files have no standard field that can distinguish an AI proposal
from a human-reviewed annotation.  Keep that workflow-only information in a
small sidecar file next to ``classes.txt`` instead of changing the YOLO format.
"""

import json
import os
import tempfile
from datetime import datetime


STATE_FILENAME = '.labelimgx-review.json'
STATE_VERSION = 1
PENDING_SUFFIX = '.labelimgx-pending'


def _state_path(label_dir):
    return os.path.join(os.path.abspath(label_dir), STATE_FILENAME)


def _annotation_key(annotation_path):
    return os.path.basename(os.path.abspath(annotation_path))


def pending_annotation_path(annotation_path):
    return os.path.abspath(annotation_path) + PENDING_SUFFIX


def load_review_state(label_dir):
    empty = {'version': STATE_VERSION, 'pending': {}}
    if not label_dir:
        return empty
    path = _state_path(label_dir)
    if not os.path.isfile(path):
        return empty
    try:
        with open(path, 'r', encoding='utf-8') as stream:
            data = json.load(stream)
    except (OSError, ValueError, TypeError):
        # A corrupt workflow sidecar must never make the label files unusable.
        return empty
    pending = data.get('pending', {}) if isinstance(data, dict) else {}
    if not isinstance(pending, dict):
        pending = {}
    return {'version': STATE_VERSION, 'pending': pending}


def save_review_state(label_dir, state):
    if not os.path.isdir(label_dir):
        os.makedirs(label_dir)
    path = _state_path(label_dir)
    payload = {
        'version': STATE_VERSION,
        'pending': dict(state.get('pending', {})),
    }
    file_descriptor, temporary_path = tempfile.mkstemp(
        prefix='.labelimgx-review-', suffix='.tmp', dir=label_dir)
    try:
        with os.fdopen(file_descriptor, 'w', encoding='utf-8') as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2,
                      sort_keys=True)
            stream.write('\n')
        os.replace(temporary_path, path)
    except Exception:
        try:
            os.remove(temporary_path)
        except OSError:
            pass
        raise


def is_pending(annotation_path):
    # The pending extension is the source of truth. The JSON sidecar enriches
    # the workflow with provenance, but corruption there must not hide labels.
    return bool(annotation_path and os.path.isfile(
        pending_annotation_path(annotation_path)))


def pending_details(annotation_path):
    """Return a defensive copy of one pending annotation's metadata.

    The review sidecar is optional workflow state and may have been edited by
    hand or written by an older LabelImg Extended release.  Treat malformed
    per-image records as absent instead of letting them break label loading.
    """
    if not annotation_path:
        return {}
    label_dir = os.path.dirname(os.path.abspath(annotation_path))
    state = load_review_state(label_dir)
    record = state.get('pending', {}).get(
        _annotation_key(annotation_path), {})
    if not isinstance(record, dict):
        return {}
    return dict(record)


def mark_pending(annotation_path, details=None):
    label_dir = os.path.dirname(os.path.abspath(annotation_path))
    state = load_review_state(label_dir)
    # Callers normally pass a dict, but workflow metadata must never be able
    # to crash annotation saving merely because an unexpected value arrived.
    record = dict(details) if isinstance(details, dict) else {}
    record['updated_at'] = datetime.now().astimezone().isoformat(
        timespec='seconds')
    state['pending'][_annotation_key(annotation_path)] = record
    save_review_state(label_dir, state)


def mark_reviewed(annotation_path):
    if not annotation_path:
        return False
    label_dir = os.path.dirname(os.path.abspath(annotation_path))
    state = load_review_state(label_dir)
    key = _annotation_key(annotation_path)
    pending_path = pending_annotation_path(annotation_path)
    if not os.path.isfile(pending_path):
        return False
    # Promote the label first. If the process exits before the sidecar update,
    # the absence of the pending file still makes the annotation reviewed.
    os.replace(pending_path, annotation_path)
    if key in state['pending']:
        del state['pending'][key]
        try:
            save_review_state(label_dir, state)
        except OSError:
            # Promotion already succeeded and the stale record is harmless;
            # is_pending() deliberately follows the actual pending file.
            pass
    return True


def discard_pending(annotation_path):
    """Delete one provisional label and forget its optional review metadata."""
    if not annotation_path:
        return False
    pending_path = pending_annotation_path(annotation_path)
    try:
        os.remove(pending_path)
    except FileNotFoundError:
        return False
    # The pending extension is the source of truth. Once it is gone, stale
    # optional metadata cannot keep the image in AI Pending state.
    try:
        remove_pending_record(annotation_path)
    except OSError:
        pass
    return True


def remove_pending_record(annotation_path):
    """Forget one annotation's review metadata without touching labels.

    The review JSON is shared by every image in a label directory, so image
    deletion must remove only the matching entry.  When the final entry is
    removed, the now-empty sidecar is deleted as well.
    """
    if not annotation_path:
        return False
    label_dir = os.path.dirname(os.path.abspath(annotation_path))
    state_path = _state_path(label_dir)
    if not os.path.isfile(state_path):
        return False
    state = load_review_state(label_dir)
    key = _annotation_key(annotation_path)
    if key not in state['pending']:
        return False
    del state['pending'][key]
    if state['pending']:
        save_review_state(label_dir, state)
    else:
        try:
            os.remove(state_path)
        except FileNotFoundError:
            pass
    return True
