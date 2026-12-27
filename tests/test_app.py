"""Open every dashboard page without a browser and fail on any error."""

import pytest
from streamlit.testing.v1 import AppTest

from payguard.agent import AgentAnswer, Lookup
from payguard.config import ARTIFACTS_DIR, ROOT
from payguard.llm import LimitReached

PAGES = ["overview", "investigate", "agent", "network", "score", "performance", "data_training"]


def open_page(name: str) -> AppTest:
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    if name != "overview":
        app.switch_page(f"views/{name}.py").run()
    assert not app.exception, app.exception
    return app


@pytest.mark.parametrize("name", PAGES)
def test_page_opens(bundle, name):
    app = open_page(name)
    assert app.title, "the page has no title"
    assert not app.error


def test_ask_the_assistant(bundle):
    app = open_page("investigate")
    app.button(key="ask-0").click().run()
    assert not app.exception
    assert any("raised the fraud odds" in m.value for m in app.markdown)


def test_search_without_a_match(bundle):
    app = open_page("investigate")
    app.text_input[0].set_value("TX-9999999").run()
    assert not app.exception
    assert "No scored payments match" in app.info[0].value


def test_examples_change_the_score(bundle):
    app = open_page("score")
    before = app.subheader[0].value
    app.button[1].click().run()  # Everyday purchase
    assert not app.exception
    assert app.subheader[0].value != before
    assert app.subheader[0].value.endswith("low")


def test_threshold_slider(bundle):
    app = open_page("performance")
    app.slider[0].set_value(0.9).run()
    assert not app.exception


def test_app_without_a_model(bundle):
    marker = ARTIFACTS_DIR / "metadata.json"
    hidden = marker.with_suffix(".hidden")
    marker.rename(hidden)
    try:
        app = open_page("overview")
        assert app.title[0].value == "No trained model yet"
        assert not open_page("data_training").exception
    finally:
        hidden.rename(marker)


def test_agent_page_without_a_key(bundle):
    app = open_page("agent")
    assert "needs a free Gemini key" in app.info[0].value
    assert not app.chat_input


def test_agent_page_answers(bundle, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    asked = []

    def ask(self, question, on_lookup=None):
        asked.append(question)
        if len(asked) == 3:
            raise LimitReached("The free limit is used up.")
        lookup = Lookup("run_sql", {"query": "SELECT 1"}, {"columns": ["n"], "rows": [[91]]})
        on_lookup(lookup)
        return AgentAnswer("There are **91**.", [lookup], ["777"])

    monkeypatch.setattr("payguard.agent.Agent.ask", ask)
    app = open_page("agent")
    app.button(key="example-0").click().run()
    assert not app.exception
    assert any("There are **91**." in m.value for m in app.markdown)
    assert "777" in app.warning[0].value
    app.chat_input[0].set_value("And how many in Review?").run()
    assert not app.exception and asked[1] == "And how many in Review?"
    # A failed question shows the reason and keeps the earlier answers.
    app.chat_input[0].set_value("One more").run()
    assert "used up" in app.error[0].value
    assert sum("There are **91**." in m.value for m in app.markdown) == 2


def test_question_from_an_open_case(bundle, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    asked = []
    monkeypatch.setattr("payguard.agent.Agent.ask", lambda self, question, on_lookup=None:
                        asked.append(question) or AgentAnswer("Fine."))
    app = open_page("investigate")
    button = next(b for b in app.button if "Gemini agent" in b.label)
    button.click().run()
    assert not app.exception
    assert len(asked) == 1 and asked[0].startswith("How risky is TX-")
