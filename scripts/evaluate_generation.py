"""Replay bundled synthetic script and quiz responses without running the publisher."""

from __future__ import annotations

import argparse
from contextlib import closing, redirect_stdout
from datetime import datetime, timezone
from functools import partial
from http.client import HTTPSConnection
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch
from uuid import NAMESPACE_URL, uuid4, uuid5

from google.genai import models, types
from langsmith import tracing_context
from tenacity import Retrying

from science_briefing_podcast import cli

FIXTURE = Path(__file__).resolve().parents[1] / "tests/fixtures/generation_replay_v3.json"
EVALUATOR_VERSION = 3
VARIANTS = ("baseline", "candidate")


def load_fixture() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def quiz_responses(fixture: dict) -> dict[str, dict]:
    quiz = json.dumps(fixture["quiz"])
    review_url = fixture["candidates"][1]["url"]
    texts = {
        "valid_quiz": quiz,
        "invalid_citation": quiz.replace(review_url, "https://example.test/unapproved"),
    }
    return {
        name: {
            "steps": [{"content": [{"type": "text", "text": text}]}],
            "usage_metadata": {"input_token_count": 120, "output_token_count": 80},
        }
        for name, text in texts.items()
    }


def draft_beat(beat: dict) -> dict:
    def sample(speaker: str, words: int) -> str:
        return " ".join(f"{speaker}{beat['title'].split()[0]}{index}" for index in range(words))

    words = beat["target_words"] // 2
    return {
        "turns": [
            {"speaker": "HOST", "text": sample("host", words)},
            {"speaker": "COUNTERPOINT", "text": sample("counterpoint", beat["target_words"] - words)},
        ],
        "summary": beat["title"],
    }


def crossref_response(fixture: dict) -> bytes:
    return json.dumps({"message": {"items": fixture["research_results"]}}).encode()


def generation_response(payload: dict, *, with_tokens: bool = True) -> types.GenerateContentResponse:
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(parts=[types.Part(text=json.dumps(payload))]))],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=120, candidates_token_count=80, cached_content_token_count=20, total_token_count=200,
        ) if with_tokens else None,
    )


def quiz_citations_approved(payload: object, source_urls: set[str]) -> bool | None:
    if not isinstance(payload, dict) or not isinstance(payload.get("questions"), list):
        return None
    citations = []
    for question in payload["questions"]:
        if not isinstance(question, dict) or not isinstance(question.get("choices"), list):
            return None
        for choice in question["choices"]:
            if isinstance(choice, dict) and choice.get("correct") is True:
                source = choice.get("source")
                url = source.get("url") if isinstance(source, dict) else None
                citations.append(isinstance(url, str) and url in source_urls)
    return all(citations) if citations else None


def replay(case: dict, fixture: dict) -> dict:
    prerecorded = quiz_responses(fixture)
    stages = {}
    outline_attempts = iter(case["script"])
    quiz_attempts = iter(case["quiz"])
    attempts: list[dict] = []
    checks = {}
    quiz_validator = cli.quiz_payload_is_valid

    def record(step, model, input_tokens, output_tokens):
        repeated = bool(attempts and attempts[-1]["step"] == step)
        if attempts:
            attempts[-1]["accepted"] = not repeated
        attempts.append({
            "step": step,
            "model": model,
            "attempt": attempts[-1]["attempt"] + 1 if repeated else 1,
            "fixture_tokens": {"input": input_tokens, "output": output_tokens} if input_tokens is not None else None,
            "accepted": None,
        })

    def structured_exchange(_client, *, model, contents, config):
        data = json.loads(contents[-1].parts[0].text)
        schema = config.response_json_schema["title"]
        if schema == "EpisodeOutline":
            name = next(outline_attempts, None)
            if name not in {"invalid_outline", "valid_outline"}:
                raise RuntimeError("Missing or unknown replay response for outline.")
            step, valid = "outline", name == "valid_outline"
            outline = fixture["outline"]
            payload = outline if valid else {**outline, "sources": ["https://example.test/unapproved", outline["sources"][1]]}
        elif schema == "DraftSegment":
            step, valid = f"beat-{len(data['previous_summaries']) + 1}", True
            payload = draft_beat(data["beat"])
        elif schema == "GroundedScript":
            step, valid = "grounding", True
            payload = {key: data[key] for key in ("host_takeaway", "counterpoint_takeaway")}
            payload["turns"] = data["draft"]
            payload["research_source_urls"] = [paper["url"] for paper in data["research_papers"][:1]]
        else:
            raise RuntimeError(f"Unknown replay schema: {schema}.")
        response = generation_response(payload, with_tokens=valid)
        usage = response.usage_metadata
        record(step, model.removeprefix("models/"),
               usage.prompt_token_count if usage else None, usage.candidates_token_count if usage else None)
        return response

    def quiz_exchange(_key, model, _payload, timeout=180):
        name = next(quiz_attempts, None)
        if name not in prerecorded:
            raise RuntimeError("Missing or unknown replay response for quiz.")
        response = prerecorded[name]
        usage = response["usage_metadata"]
        record("quiz", model, usage["input_token_count"], usage["output_token_count"])
        return response

    def validate_quiz(payload, source_urls):
        accepted = quiz_validator(payload, source_urls)
        checks["citations_approved"] = quiz_citations_approved(payload, source_urls)
        return accepted

    def finish_stage(stage, result, started, remaining):
        if next(remaining, None) is not None or not attempts:
            raise RuntimeError(f"Replay did not consume exactly the expected responses for {stage}.")
        attempts[-1]["accepted"] = result is not None
        stages[stage] = {
            "outcome": "accepted" if result is not None else "validation_failed",
            "retries": sum(attempt["attempt"] > 1 for attempt in attempts),
            "replay_latency_ms": round((perf_counter() - started) * 1000, 3),
            "attempts": attempts.copy(),
            "checks": checks.copy(),
        }

    started = perf_counter()
    with (
        patch.object(cli, "fetch", return_value=crossref_response(fixture)),
        patch.object(models.Models, "generate_content", structured_exchange),
        patch("langchain_core.runnables.retry.Retrying", partial(Retrying, sleep=lambda _: None)),
    ):
        try:
            episode = cli.write_script("replay", fixture["candidates"], fixture["trends"])
        except ValueError:
            if not attempts or attempts[-1]["step"] != "outline" or attempts[-1]["fixture_tokens"] is not None:
                raise
            episode = None
    if episode is None:
        finish_stage("script", None, started, outline_attempts)
        if case["quiz"]:
            raise RuntimeError("Quiz responses were configured for a rejected script.")
        return stages

    topic, transcript = episode
    approved = {candidate["url"] for candidate in fixture["candidates"][:20]} | {
        f"https://doi.org/{item['DOI']}" for item in fixture["research_results"]
    }
    checks.update({
        "citations_approved": all(source["url"] in approved for source in topic["sources"]),
        "both_voices": {voice for voice, _ in cli.speaker_segments(transcript)}
        == {cli.HOST_SPEAKER, cli.COUNTERPOINT_SPEAKER},
        "approved_trends": set(topic["trend_terms"]).issubset(fixture["trends"]),
    })
    finish_stage("script", episode, started, outline_attempts)

    attempts.clear()
    checks.clear()
    started = perf_counter()
    with (
        patch.object(cli, "gemini_interaction", quiz_exchange),
        patch.object(cli, "quiz_payload_is_valid", validate_quiz),
    ):
        try:
            quiz = cli.write_quiz("replay", topic, transcript, "2000-01-01")
        except ValueError:
            if checks.get("citations_approved") is not False:
                raise
            quiz = None
    finish_stage("quiz", quiz, started, quiz_attempts)
    return stages


def summarize(stages: dict) -> dict[str, int]:
    return {
        "script_accepted": int(stages["script"]["outcome"] == "accepted"),
        "quiz_accepted": int(stages.get("quiz", {}).get("outcome") == "accepted"),
        "quiz_skipped": int("quiz" not in stages),
        "retries": sum(stage["retries"] for stage in stages.values()),
        "validation_failures": sum(stage["outcome"] == "validation_failed" for stage in stages.values()),
        "quiz_citation_failures": int(stages.get("quiz", {}).get("checks", {}).get("citations_approved") is False),
    }


def evaluate_local(fixture: dict, variant: str, *, use_langsmith: bool) -> dict:
    cases = fixture["variants"][variant]
    if not use_langsmith:
        return {case_id: replay(case, fixture) for case_id, case in cases.items()}

    from langsmith import Client
    from langsmith.evaluation import evaluate
    from langsmith.schemas import Example, LangSmithInfo
    from requests import Session

    class OfflineSession(Session):
        def send(self, request, **kwargs):
            raise RuntimeError("Local evaluation cannot make HTTP requests.")

    examples = [
        Example(id=uuid5(NAMESPACE_URL, f"podcast-replay/{fixture['version']}/{case_id}"),
                inputs={"case_id": case_id})
        for case_id in cases
    ]

    def accepted(outputs: dict) -> int | None:
        if not outputs:
            return None
        scores = summarize(outputs)
        return scores["script_accepted"] * scores["quiz_accepted"]

    with OfflineSession() as session, redirect_stdout(sys.stderr):
        session.trust_env = False
        client = Client(
            api_url="http://offline.invalid", api_key="offline", session=session,
            auto_batch_tracing=False, otel_enabled=False, info=LangSmithInfo(),
        )
        with tracing_context(enabled=False, client=client):
            result = evaluate(
                lambda inputs: replay(cases[inputs["case_id"]], fixture),
                data=examples,
                evaluators=[accepted],
                client=client,
                max_concurrency=0,
                upload_results=False,
            )
            rows = {}
            for row in result:
                run = row["run"]
                case_id = row["example"].inputs["case_id"]
                scores = row["evaluation_results"]["results"]
                if run.error or not run.outputs or len(scores) != 1 or scores[0].score is None:
                    raise RuntimeError(f"Local evaluation failed for {case_id}.")
                rows[case_id] = run.outputs
            return rows


def compare(fixture: dict, *, use_langsmith: bool = False) -> dict:
    baseline, candidate = (evaluate_local(fixture, variant, use_langsmith=use_langsmith) for variant in VARIANTS)
    if baseline.keys() != candidate.keys():
        raise ValueError("Baseline and candidate must use identical case IDs.")
    cases = {}
    total_keys = (*VARIANTS, "delta")
    totals: dict[str, dict[str, int]] = {key: {} for key in total_keys}
    for case_id in baseline:
        before, after = summarize(baseline[case_id]), summarize(candidate[case_id])
        delta = {key: after[key] - before[key] for key in before}
        cases[case_id] = {"baseline": baseline[case_id], "candidate": candidate[case_id], "delta": delta}
        for variant, metrics in zip(total_keys, (before, after, delta)):
            for key, value in metrics.items():
                totals[variant][key] = totals[variant].get(key, 0) + value
    return {"fixture_version": fixture["version"], "evaluator_version": EVALUATOR_VERSION,
            "cases": cases, "totals": totals}


def upload_synthetic(report: dict, project: str, api_key: str) -> None:
    # The SDK's create_run adds runtime and environment metadata automatically.
    with closing(HTTPSConnection("api.smith.langchain.com", timeout=30)) as connection:
        for case_id, case in report["cases"].items():
            for variant in VARIANTS:
                now = datetime.now(timezone.utc).isoformat()
                body = {
                    "id": str(uuid4()),
                    "name": "science-briefing-synthetic-replay",
                    "run_type": "chain",
                    "session_name": project,
                    "start_time": now,
                    "end_time": now,
                    "inputs": {
                        "case_id": case_id,
                        "variant": variant,
                        "fixture_version": report["fixture_version"],
                        "evaluator_version": EVALUATOR_VERSION,
                    },
                    "outputs": summarize(case[variant]),
                }
                connection.request("POST", "/runs", json.dumps(body), {
                    "Content-Type": "application/json",
                    "x-api-key": api_key,
                })
                with connection.getresponse() as response:
                    if not 200 <= response.status < 300:
                        raise RuntimeError(f"LangSmith rejected the synthetic upload (HTTP {response.status}).")
                    response.read()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--langsmith-local", action="store_true", help="Use LangSmith offline without uploads.")
    mode.add_argument("--upload-synthetic", action="store_true", help="Send only bundled synthetic metrics to LangSmith.")
    parser.add_argument("--project", help="Explicit hosted LangSmith project for the synthetic demo.")
    args = parser.parse_args()
    if args.upload_synthetic and (not args.project or not os.environ.get("LANGSMITH_API_KEY")):
        parser.error("--upload-synthetic requires --project and LANGSMITH_API_KEY.")
    if args.project and not args.upload_synthetic:
        parser.error("--project requires --upload-synthetic.")

    report = compare(load_fixture(), use_langsmith=args.langsmith_local)
    if args.upload_synthetic:
        upload_synthetic(report, args.project, os.environ["LANGSMITH_API_KEY"])
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
