"""One malformed metadata file must not prevent other saved sessions from being listed."""
from __future__ import annotations

import json

import pytest

from freehand import session


@pytest.mark.parametrize("bad", [None, [], "broken", 42])
def test_invalid_session_record_is_skipped_without_hiding_healthy_sessions(tmp_path, bad):
    healthy = session.create(tmp_path, interactive=True)
    session.set_title(healthy, "Healthy")
    (healthy / "messages.json").write_text('[{"time": 1, "text": "hello"}]')
    broken = session.sessions_dir() / "broken"
    broken.mkdir()
    (broken / "session.json").write_text(json.dumps(bad))
    assert [item["id"] for item in session.all_sessions()] == [healthy.name]


@pytest.mark.parametrize("bad", [None, [], "broken", 42])
def test_invalid_runtime_metadata_keeps_the_session_available(tmp_path, bad):
    saved = session.create(tmp_path, interactive=True)
    session.set_title(saved, "Saved")
    (saved / "messages.json").write_text('[{"time": 1, "text": "hello"}]')
    (saved / ".state").mkdir(exist_ok=True)
    (saved / ".state" / "meta.json").write_text(json.dumps(bad))
    item = session.info(saved)
    assert item["title"] == "Saved"
    assert item["meta"] == {}
    assert item["has_messages"] is True
