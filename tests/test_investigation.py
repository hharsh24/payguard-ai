import pytest

from payguard import graph
from payguard.assistant import SUGGESTED_QUESTIONS, Assistant, build_case
from payguard.config import REVIEW_SCORE


@pytest.fixture(scope="module")
def assistant(bundle, top_alert):
    return Assistant(bundle, build_case(bundle, top_alert))


def test_groups_are_linked_by_flagged_payments_only(bundle):
    groups = graph.suspicious_groups(bundle.scored)
    assert groups, "the generator plants mule groups, so some should be found"
    for group in groups:
        assert group["accounts"] == len(group["members"]) >= 3
        assert group["hub"] in group["members"]
    values = [group["value"] for group in groups]
    assert values == sorted(values, reverse=True)


def test_recipient_signals(bundle):
    table = graph.recipient_signals(bundle.scored)
    assert table["passed_on"].between(0, 1).all()
    moves = graph.account_payments(bundle.scored)
    row = table.iloc[0]
    mine = moves[moves["nameDest"] == row["account"]]
    assert row["senders"] == mine["nameOrig"].nunique()
    assert row["flagged_in"] == (mine["risk_score"] >= REVIEW_SCORE).sum()


def test_neighbourhood_is_limited_and_contains_the_account(bundle, top_alert):
    payments = graph.neighbourhood(bundle.scored, top_alert["nameDest"], hops=3, max_accounts=15)
    network = graph.build_graph(payments)
    assert top_alert["nameDest"] in network
    assert len(network) <= 15
    assert graph.neighbourhood(bundle.scored, "C000").empty


@pytest.mark.parametrize("question", SUGGESTED_QUESTIONS)
def test_suggested_questions_have_real_answers(assistant, question):
    answer = assistant.answer(question)
    assert "I don't have an answer" not in answer
    assert "nan" not in answer.lower().split()


def test_questions_reach_the_right_topic(assistant):
    assert assistant.answer("Why was this flagged?") == assistant.why()
    assert assistant.answer("tell me about the receiver") == assistant.about_recipient()
    assert assistant.answer("Is this real data?") == assistant.about_data()
    assert assistant.answer("how accurate is the model") == assistant.about_model()
    assert assistant.answer("is this actually fraud?") == assistant.about_label()
    assert "I don't have an answer" in assistant.answer("purple elephants")
    assert assistant.answer("   ") == assistant.help()


def test_answers_use_saved_numbers(bundle, assistant):
    metrics = bundle.metadata["metrics"]["XGBoost"]
    assert f"missed {metrics['fn']:,} frauds" in assistant.about_model()


def test_lookups(bundle, assistant, top_alert):
    other = bundle.scored[bundle.scored["transaction_id"] != top_alert["transaction_id"]].iloc[0]
    assert other["transaction_id"] in assistant.answer(f"what about {other['transaction_id']}?")
    assert "not in the test period" in assistant.answer("TX-0000001")
    assert "can't find" in assistant.answer("C1")
    assert assistant.answer(top_alert["nameOrig"]) == assistant.about_sender()


def test_case_notes_cover_every_section(assistant, top_alert):
    notes = assistant.case_notes()
    for text in (top_alert["transaction_id"], "Sender", "Recipient", "next steps", "synthetic"):
        assert text in notes


def test_every_kind_of_payment_can_be_opened(bundle):
    for _, tx in bundle.scored.groupby(["type", "band"]).head(1).iterrows():
        assert Assistant(bundle, build_case(bundle, tx)).case_notes()
