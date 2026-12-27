"""The agent, tested with the real Gemini package against a small fake server on this computer."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from payguard.agent import Agent, Toolbox, unverified_facts
from payguard.database import run_query
from payguard.llm import Gemini, LimitReached, LLMError


@pytest.fixture(scope="module")
def toolbox(bundle):
    return Toolbox(bundle)


@pytest.fixture
def server(monkeypatch):
    """Sends the prepared (status, body) replies in order and records every request."""
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    replies, requests = [], []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            status, body = replies.pop(0)
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    http = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    llm = Gemini(base_url=f"http://127.0.0.1:{http.server_port}", sleep=lambda seconds: None)
    yield llm, replies, requests
    http.shutdown()
    http.server_close()


def reply(*steps, status="completed"):
    return 200, {"id": "v1_x", "object": "interaction", "model": "m", "status": status,
                 "created": "2026-12-27T10:00:00Z", "updated": "2026-12-27T10:00:00Z",
                 "steps": list(steps), "usage": {"total_input_tokens": 10,
                                                 "total_output_tokens": 5, "total_tokens": 15}}


def call(name, **arguments):
    return {"type": "function_call", "id": "call_1", "name": name, "arguments": arguments,
            "signature": "c2ln"}


def says(text):
    return {"type": "model_output", "content": [{"type": "text", "text": text}]}


def test_agent_looks_up_and_answers(server, toolbox, top_alert):
    llm, replies, requests = server
    tx = top_alert["transaction_id"]
    replies += [reply(call("get_payment", transaction_id=tx), status="requires_action"),
                reply(says(f"{tx} has a score of {top_alert['risk_score']:.0f}, not 7777."))]
    answer = Agent(llm, toolbox).ask(f"How risky is {tx}?")
    assert answer.finished and answer.lookups[0].result["transaction_id"] == tx
    assert answer.unverified == ["7777"]
    # The model's own step goes back unchanged, followed by the tool result.
    sent = requests[1]["input"]
    assert sent[1]["signature"] == "c2ln" and sent[2]["call_id"] == "call_1"
    assert requests[0]["store"] is False


def test_agent_gives_up_after_too_many_rounds(server, toolbox):
    llm, replies, _ = server
    replies += [reply(call("run_sql", query="SELECT 1"), status="requires_action")] * 3
    agent = Agent(llm, toolbox, max_rounds=3)
    assert not agent.ask("Loop").finished and agent.history == []


def test_limits_and_bad_keys_are_explained(server, toolbox):
    llm, replies, requests = server
    busy = (429, {"error": {"code": 429, "message": "Try later"}})
    replies += [busy, reply(says("Done"))]
    assert Agent(llm, toolbox).ask("Hi").text == "Done" and len(requests) == 2
    replies += [(429, {"error": {"code": 429, "message": "RequestsPerDay"}})]
    with pytest.raises(LimitReached):
        Agent(llm, toolbox).ask("Hi")
    replies += [(503, {"error": {"code": 503, "message": "High demand"}})] * 4
    with pytest.raises(LLMError, match="very busy"):
        Agent(llm, toolbox).ask("Hi")
    replies += [(400, {"error": {"code": 400, "message": "API key not valid"}})]
    with pytest.raises(LLMError, match="did not accept"):
        Agent(llm, toolbox).ask("Hi")


def test_no_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(LLMError, match="no Gemini key"):
        Gemini()


@pytest.mark.parametrize("sql", ["DROP TABLE payments", "DELETE FROM scores", "PRAGMA user_version",
                                 "ATTACH 'x.db' AS x", "UPDATE scores SET risk_score = 0"])
def test_database_can_only_be_read(toolbox, sql):
    assert "error" in run_query(sql, toolbox.database)
    assert run_query("SELECT COUNT(*) FROM scores", toolbox.database)["rows"][0][0] > 0


def test_agent_never_sees_the_labels(toolbox, top_alert):
    assert "error" in toolbox.run_sql("SELECT isFraud FROM payments")
    seen = json.dumps([toolbox.get_payment(top_alert["transaction_id"]),
                       toolbox.get_account(top_alert["nameDest"])], default=str)
    assert "isFraud" not in seen and "fraudPattern" not in seen and "fraud_share" not in seen


def test_unverified_facts():
    evidence = ['{"id": "TX-0087381", "amount": 237865.81, "share": 0.98}']
    assert unverified_facts("TX-0087381 moved 237,866, which is 98%.", evidence) == []
    assert unverified_facts("TX-0087 moved 555.", evidence) == ["TX-0087", "555"]
