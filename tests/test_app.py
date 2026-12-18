"""Smoke test: the Streamlit app renders and a full approve cycle works through the UI."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def test_app_renders_and_approves():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert at.title[0].value == "Campus Coverage Copilot"

    at.chat_input[0].set_value("Improve coverage in the north-east").run()
    assert not at.exception
    cp = at.session_state.cp
    assert len(cp.pending) == 1
    pid = next(iter(cp.pending))

    at.button(key=f"ok_{pid}").click().run()
    assert not at.exception
    assert not at.session_state.cp.pending
    assert len(at.session_state.cp.network.sites) == 4

    at.button(key="quick3").click().run()     # "Set S2 to 48 dBm" -> blocked, no crash
    assert not at.exception
