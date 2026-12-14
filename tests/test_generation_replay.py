import json
import socket
import sys
from functools import partial
from unittest.mock import MagicMock, Mock

import pytest
from google.genai import models
from tenacity import Retrying

from scripts import evaluate_generation as replay
from science_briefing_podcast import cli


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
    assert [attempt["accepted"] for attempt in retry["attempts"] if attempt["step"] == "outline"] == [False, True]
    assert retry["attempts"][0]["fixture_tokens"] is None
    assert retry["checks"] == {"citations_approved": True, "both_voices": True, "approved_trends": True}
    assert cases["quiz-citation"]["baseline"]["quiz"]["checks"]["citations_approved"] is False
    assert "quiz" not in cases["script-rejected"]["baseline"]
    assert report["totals"]["delta"] == {
        "script_accepted": 1,
        "quiz_accepted": 2,
        "quiz_skipped": -1,
        "retries": -2,
        "validation_failures": -2,
        "quiz_citation_failures": -1,
    }


def test_script_graph_uses_selected_evidence_and_publishes_only_verified_dialogue(offline, monkeypatch):
    fixture = replay.load_fixture()
    outline = fixture["outline"]
    candidates = [*fixture["candidates"],
                  {"title": "Unselected", "description": "Do not use.", "url": "https://example.test/other"}]
    usage = cli.GeminiUsage()
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setattr(cli, "active_gemini_usage", usage)
    monkeypatch.setattr("langchain_core.runnables.retry.Retrying", partial(Retrying, sleep=lambda _: None))
    steps = []
    beat_two_calls = 0
    grounding_calls = 0

    def generate(_client, *, model, contents, config):
        nonlocal beat_two_calls, grounding_calls
        assert model.removeprefix("models/") == "gemini-3.5-flash"
        assert config.response_mime_type == "application/json"
        data = json.loads(contents[-1].parts[0].text)
        schema = config.response_json_schema["title"]
        steps.append(schema)
        if schema == "EpisodeOutline":
            assert data == {"shortlist": candidates, "allowed_trends": fixture["trends"]}
            if len(steps) == 1:
                return replay.generation_response({
                    **outline,
                    "description": "An unlisted trend.",
                    "trend_terms": ["unlisted trend"],
                })
            return replay.generation_response(outline)
        assert data["selected_rss"] == fixture["candidates"]
        if schema == "DraftSegment":
            index = len(data["previous_summaries"])
            assert data["previous_summaries"] == [beat["title"] for beat in outline["beats"][:index]]
            draft = replay.draft_beat(data["beat"])
            if index == 0:
                host, counterpoint = draft["turns"]
                _, last = host["text"].split(" ", 1)
                draft["turns"] = [{**host, "text": "Unsupported"}, counterpoint, {**host, "text": last}]
            elif index == 1:
                beat_two_calls += 1
                if beat_two_calls == 1:
                    raise RuntimeError("Temporary transport failure")
                if beat_two_calls == 3:
                    draft["turns"].reverse()
            else:
                draft["turns"].reverse()
            return replay.generation_response(draft)

        assert schema == "GroundedScript"
        assert len(data["draft"]) == 9
        assert data["draft"][0]["text"] == "Unsupported"
        grounding_calls += 1
        if grounding_calls == 1:
            return replay.generation_response({
                "turns": data["draft"][:2],
                "host_takeaway": data["host_takeaway"],
                "counterpoint_takeaway": data["counterpoint_takeaway"],
            })
        data["draft"][0]["text"] = "[Music]\nCirculation [sound cue]"
        return replay.generation_response({
            "turns": data["draft"],
            "host_takeaway": "Verified circulation.",
            "counterpoint_takeaway": data["counterpoint_takeaway"],
        })

    monkeypatch.setattr(models.Models, "generate_content", generate)
    episode, transcript = cli.write_script("replay", candidates, fixture["trends"])

    assert steps == ["EpisodeOutline"] * 2 + ["DraftSegment"] * 6 + ["GroundedScript"] * 2
    assert episode == {**{key: value for key, value in outline.items() if key != "beats"},
                       "sources": fixture["candidates"], "host_takeaway": "Verified circulation."}
    assert "Unsupported" not in transcript and "[" not in transcript
    turns = cli.speaker_segments(transcript)
    assert [speaker for speaker, _ in turns] == ["HOST", "COUNTERPOINT"] * 4 + ["HOST"]
    assert sum(len(text.split()) for _, text in turns) == 2600
    assert usage.requests_by_model == {"gemini-3.5-flash": 10}
    assert (usage.prompt_tokens, usage.output_tokens, usage.cached_tokens, usage.total_tokens) == (1080, 720, 180, 1800)


@pytest.mark.parametrize(("changes", "message"), [
    ({"description": "A Water Tank model."}, "exact selected trend phrase"),
    ({"sources": ["https://example.test/tank"] * 2}, "must be distinct"),
    ({"beats": [{**beat, "target_words": 100} for beat in replay.load_fixture()["outline"]["beats"]]}, "beat targets"),
])
def test_outline_rejects_invalid_model_output(changes, message):
    with pytest.raises(ValueError, match=message):
        cli.EpisodeOutline.model_validate({**replay.load_fixture()["outline"], **changes})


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
