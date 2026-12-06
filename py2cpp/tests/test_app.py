"""The web interface, operated headless with Streamlit's test runner (no API calls: a scripted reply stands in)."""

import shutil
import time
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import config
import discover
import prune
import record
import translate

pytestmark = pytest.mark.skipif(shutil.which("g++") is None, reason="g++ not installed")
APP = str(Path(__file__).parent.parent / "app.py")
CODE = (Path(__file__).parent / "cpp" / "template.cpp").read_text()


def test_closing_the_page_does_not_stop_a_paid_conversion(tmp_path, monkeypatch):
    """Streamlit stops a page's script when its browser disconnects; the conversion runs in its own thread, so a
    reply that is already paid for is still tested and saved (problem found in the first live run, 24 Nov)."""
    project = tmp_path / "project"
    project.mkdir()
    shutil.copy(config.CPP_DIR / "target_template.py", project / "target.py")
    discover.discover(str(project))
    prune.prune(str(project), tokens=False)
    record.record(str(project))

    def slow_reply(*args, **kwargs):
        time.sleep(4)
        return {"text": f"```cpp\n{CODE}\n```", "content": [], "stop_reason": "end_turn", "served_by": "fake",
                "seconds": 0.0, "cost_usd": 0.0,
                "usage": {"input_tokens": 1, "output_tokens": 1, "cache_write_tokens": 0, "cache_read_tokens": 0}}

    monkeypatch.setattr(translate, "ask", slow_reply)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-used")
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.radio[0].set_value("My own folder").run()
    at.text_input(key="folder").set_value(str(project)).run()
    convert = next(b for b in at.button if b.label == "Convert to C++")
    at.default_timeout = 1
    with pytest.raises(RuntimeError, match="timed out"):  # the page stops while the reply is still pending
        convert.click().run()

    work = config.work_dir(str(project))
    for _ in range(60):
        reports = list(work.glob("*_P/report.json"))
        if reports:
            break
        time.sleep(0.5)
    assert reports and '"status": "accepted"' in reports[0].read_text()
    assert (project / config.OUTPUT / "accepted" / "prog.cpp").exists()


def test_claude_drafts_target_py_from_the_users_code(tmp_path, monkeypatch):
    """A folder with only the user's module: the second option of step 1 shows the prompt, which the user edits and
    sends; Claude's target.py is checked, saved and then analysed like any other project."""
    from test_prepare import STATS, good_draft
    (tmp_path / "stats.py").write_text(STATS)
    sent = []

    def ask(messages, *args, **kwargs):
        sent.append(messages[0]["content"])
        return {"text": f"```python\n{good_draft()}```", "content": "", "cost_usd": 0.0}

    monkeypatch.setattr(translate, "ask", ask)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-used")
    monkeypatch.setattr(prune, "count_tokens", lambda text: None)  # no network in tests
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.radio[0].set_value("My own folder").run()
    at.text_input(key="folder").set_value(str(tmp_path)).run()
    assert [s.value for s in at.selectbox if s.label == "Function to convert"] == ["running_mean"]
    next(b for b in at.button if b.label == "Draft target.py with Claude").click().run()
    assert not at.exception and not sent and not (tmp_path / "target.py").exists()  # only shown, nothing sent
    prompt = at.text_area[0]
    assert "def running_mean" in prompt.value and "def holdout_inputs" in prompt.value
    edited = prompt.value + "\nThe inputs x are daily temperatures between -30 and 40.\n"
    prompt.set_value(edited).run()
    next(b for b in at.button if b.label == "Send to Claude").click().run()
    assert not at.exception and sent == [edited] and (tmp_path / "target.py").exists()
    assert (tmp_path / config.OUTPUT / "work" / "prepare_prompt.txt").read_text() == edited
    assert any("Claude wrote target.py" in s.value for s in at.success)
    next(b for b in at.button if b.label == "Analyse").click().run()
    assert not at.exception and any(m.label.startswith("Code sent to Claude") for m in at.metric)
