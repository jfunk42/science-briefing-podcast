import json
import socket
import sys
from unittest.mock import MagicMock, Mock

import pytest

from scripts import evaluate_generation as replay


@pytest.fixture
def offline(monkeypatch):
    network = Mock(side_effect=AssertionError("Offline replay attempted network access."))
    monkeypatch.setattr(socket, "getaddrinfo", network)
    monkeypatch.setattr(socket.socket, "connect", network)
    monkeypatch.setattr(socket.socket, "connect_ex", network)
    for key in ("LANGSMITH_API_KEY", "LANGCHAIN_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    yield
    network.assert_not_called()


def test_replay_preserves_validation_retries_and_skips_quiz_after_script_failure(offline):
    report = replay.compare(replay.load_fixture())
    cases = report["cases"]
    retry = cases["script-retry"]["baseline"]["script"]
    assert [attempt["accepted"] for attempt in retry["attempts"]] == [False, True]
    assert retry["attempts"][0]["fixture_tokens"] is None
    assert retry["checks"] == {"citations_approved": True, "both_voices": True, "approved_trends": True}
    assert cases["quiz-citation"]["baseline"]["quiz"]["checks"]["citations_approved"] is False
    assert "quiz" not in cases["script-rejected"]["baseline"]
    assert report["totals"]["delta"] == {
        "script_accepted": 1,
        "quiz_accepted": 2,
        "quiz_skipped": -1,
        "retries": -1,
        "validation_failures": -2,
        "quiz_citation_failures": -1,
    }


def test_langsmith_local_matches_plain_report_without_network(offline, monkeypatch):
    pytest.importorskip("langsmith")
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    fixture = replay.load_fixture()
    plain = replay.compare(fixture)
    evaluated = replay.compare(fixture, use_langsmith=True)
    assert evaluated["totals"] == plain["totals"]
    assert {key: case["delta"] for key, case in evaluated["cases"].items()} == {
        key: case["delta"] for key, case in plain["cases"].items()
    }


@pytest.mark.parametrize(("args", "has_key"), [
    ([], True),
    (["--upload-synthetic"], True),
    (["--project", "synthetic-demo"], True),
    (["--upload-synthetic", "--project", "synthetic-demo"], False),
])
def test_hosted_upload_requires_explicit_flag_project_and_key(args, has_key, offline, monkeypatch, capsys):
    connection = Mock()
    monkeypatch.setattr(replay, "HTTPSConnection", connection)
    if has_key:
        monkeypatch.setenv("LANGSMITH_API_KEY", "test-only-key")
    monkeypatch.setattr(sys, "argv", ["evaluate_generation", *args])
    if args:
        with pytest.raises(SystemExit, match="2"):
            replay.main()
    else:
        replay.main()
        assert json.loads(capsys.readouterr().out)["totals"]["baseline"]["script_accepted"] == 3
    connection.assert_not_called()


def test_hosted_upload_sends_only_allowlisted_fields(offline, monkeypatch, capsys):
    connection = MagicMock()
    connection.getresponse.return_value.__enter__.return_value.status = 201
    factory = Mock(return_value=connection)
    monkeypatch.setattr(replay, "HTTPSConnection", factory)
    monkeypatch.setenv("LANGSMITH_API_KEY", "test-only-key")
    monkeypatch.setenv("LANGCHAIN_METADATA", "should-not-be-sent")
    monkeypatch.setattr(sys, "argv", ["evaluate_generation", "--upload-synthetic", "--project", "synthetic-demo"])

    replay.main()

    report = json.loads(capsys.readouterr().out)
    factory.assert_called_once_with("api.smith.langchain.com", timeout=30)
    assert connection.request.call_count == 2 * len(report["cases"])
    for request in connection.request.call_args_list:
        method, path, payload, headers = request.args
        assert (method, path, headers) == ("POST", "/runs", {
            "Content-Type": "application/json", "x-api-key": "test-only-key",
        })
        body = json.loads(payload)
        assert set(body) == {"id", "name", "run_type", "session_name", "start_time", "end_time", "inputs", "outputs"}
        assert body["session_name"] == "synthetic-demo"
        assert set(body["inputs"]) == {"case_id", "variant", "fixture_version", "evaluator_version"}
        assert body["inputs"]["case_id"] in report["cases"]
        assert body["inputs"]["variant"] in report["totals"] and body["inputs"]["variant"] != "delta"
        assert set(body["outputs"]) == {
            "script_accepted", "quiz_accepted", "quiz_skipped", "retries",
            "validation_failures", "quiz_citation_failures",
        }
        assert all(type(value) is int for value in body["outputs"].values())
        assert "test-only-key" not in payload and "should-not-be-sent" not in payload
    connection.close.assert_called_once_with()
