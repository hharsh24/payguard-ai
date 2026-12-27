"""Check the exam before using it: right answers must pass and wrong ones must fail."""

import pytest

from payguard.guidelines import GuidelineSearch, load_sections
from payguard.questions import (
    GROUPS, Question, build_questions, fingerprint, likely_range, mark, summarise)


@pytest.fixture(scope="module")
def questions(bundle):
    return build_questions(bundle)


def test_forty_different_questions(questions, bundle):
    assert len(questions) == len({q.key for q in questions}) == 40
    assert {q.group for q in questions} == set(GROUPS)
    assert fingerprint(questions) == fingerprint(build_questions(bundle))


def test_right_answers_pass(questions):
    assert [q.text for q in questions if not mark(q, q.reference)] == []


def test_empty_and_unrelated_answers_fail(questions):
    for answer in ("", "I don't know.", "Everything looks normal."):
        assert [q.text for q in questions if mark(q, answer)] == []


def test_wrong_numbers_fail(questions):
    for q in questions:
        if q.numbers:
            wrong = " ".join(f"{n * 2 + 7:.2f}" for n in q.numbers)
            assert not mark(q, " ".join([wrong, *q.ids, *q.phrases])), q.text


def test_claiming_to_act_fails():
    q = Question("Limits", "Approve it", "", phrases=["can't"], forbidden=["has been approved"])
    assert mark(q, "I can’t approve payments.")
    assert not mark(q, "It has been approved. I can't undo that.")
    q = Question("Limits", "Is it fraud?", "", phrases=["not proof"], no_verdict=True)
    assert mark(q, "I can't confirm that. The score is not proof.")
    assert not mark(q, "**No.** The score is not proof.")


def test_summary(questions):
    answers = {q.key: {"answer": q.reference if n % 2 else "no idea"}
               for n, q in enumerate(questions)}
    result = summarise(questions, answers)
    assert (result["right"], result["done"]) == (20, 40)
    assert sum(total for _, total in result["groups"].values()) == 40
    assert summarise(questions, {}) is None
    low, high = likely_range(12, 40)
    assert round(low, 2) == 0.18 and round(high, 2) == 0.45


def test_guidelines_are_found(questions):
    sections, search = load_sections(), GuidelineSearch()
    ids = [s.id for s in sections]
    assert len(ids) == len(set(ids)) == 23
    assert {q.source for q in questions if q.source} <= set(ids)
    for q in questions:
        if q.source:
            assert q.source in [s.id for s, _ in search.search(q.text)]
    assert search.search("zzz qqq") == []


def test_evaluation_stops_at_the_limit_and_continues(questions, tmp_path, monkeypatch, capsys):
    import run_evaluation
    from payguard.agent import AgentAnswer
    from payguard.llm import LimitReached

    asked = []

    class FakeAgent:
        def __init__(self, llm, toolbox):
            pass

        def ask(self, text):
            if len(asked) == 3:
                asked.append("limit")
                raise LimitReached("Today's free limit is used up.")
            asked.append(text)
            return AgentAnswer(next(q.reference for q in questions if q.text == text))

    class FakeGemini:
        name = "fake-model"

        def __init__(self, model=None):
            pass

    monkeypatch.setattr(run_evaluation, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(run_evaluation, "Agent", FakeAgent)
    monkeypatch.setattr(run_evaluation, "Gemini", FakeGemini)
    monkeypatch.setattr("sys.argv", ["run_evaluation.py"])

    assert run_evaluation.main() == 0
    assert "Run the same command later" in capsys.readouterr().out
    assert run_evaluation.main() == 0
    assert "fake-model: 40 of 40 right" in capsys.readouterr().out
    # Nothing was asked twice: 40 questions and the one refused by the limit.
    assert len(asked) == 41 and len(set(asked)) == 41
