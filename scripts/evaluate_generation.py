"""Replay bundled synthetic script and quiz responses without running the publisher."""

from __future__ import annotations

import argparse
from contextlib import closing, redirect_stdout
from datetime import datetime, timezone
from http.client import HTTPSConnection
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch
from uuid import NAMESPACE_URL, uuid4, uuid5

from science_briefing_podcast import cli

FIXTURE = Path(__file__).resolve().parents[1] / "tests/fixtures/generation_replay_v1.json"
EVALUATOR_VERSION = 1
VARIANTS = ("baseline", "candidate")


def load_fixture() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def responses(fixture: dict) -> dict[str, dict]:
    script, quiz = fixture["script"], json.dumps(fixture["quiz"])
    review_url = fixture["candidates"][1]["url"]
    texts = {
        "valid_script": script,
        "invalid_script": "TITLE: Missing transcript and metadata",
        "valid_quiz": quiz,
        "invalid_citation": quiz.replace(review_url, "https://example.test/unapproved"),
    }
    return {
        name: {
            "steps": [{"content": [{"type": "text", "text": text}]}],
            **(
                {"usage_metadata": {"input_token_count": 120, "output_token_count": 80}}
                if name != "invalid_script" else {}
            ),
        }
        for name, text in texts.items()
    }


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
    prerecorded = responses(fixture)
    stages = {}
    parser, quiz_validator = cli.parse_episode_output, cli.quiz_payload_is_valid

    def run_stage(stage, generate):
        attempts = []
        remaining = iter(case[stage])
        checks = {}

        def exchange(_key, model, _payload, timeout=180):
            response_name = next(remaining, None)
            if response_name is None:
                raise RuntimeError(f"Missing replay response for {stage} attempt {len(attempts) + 1}.")
            response = prerecorded[response_name]
            usage = cli.GeminiUsage()
            usage.record(model, response)
            attempts.append({
                "model": model,
                "attempt": len(attempts) + 1,
                "fixture_tokens": (
                    {"input": usage.prompt_tokens, "output": usage.output_tokens}
                    if usage.received_usage_metadata else None
                ),
                "accepted": None,
            })
            return response

        def parse(output, candidates, allowed_trend_terms=None):
            result = parser(output, candidates, allowed_trend_terms)
            attempts[-1]["accepted"] = result is not None
            if result:
                episode, transcript = result
                shortlisted = {candidate["url"] for candidate in candidates[:20]}
                checks.update({
                    "citations_approved": all(source["url"] in shortlisted for source in episode["sources"]),
                    "both_voices": {voice for voice, _ in cli.speaker_segments(transcript)}
                    == {cli.HOST_SPEAKER, cli.COUNTERPOINT_SPEAKER},
                    "approved_trends": set(episode["trend_terms"]).issubset(allowed_trend_terms or ()),
                })
            return result

        def validate_quiz(payload, source_urls):
            accepted = quiz_validator(payload, source_urls)
            attempts[-1]["accepted"] = accepted
            checks["citations_approved"] = quiz_citations_approved(payload, source_urls)
            return accepted

        started = perf_counter()
        with (
            patch.object(cli, "gemini_interaction", exchange),
            patch.object(cli, "parse_episode_output", parse),
            patch.object(cli, "quiz_payload_is_valid", validate_quiz),
        ):
            try:
                result = generate()
            except ValueError:
                if not attempts or any(attempt["accepted"] is not False for attempt in attempts):
                    raise
                result = None
        if next(remaining, None) is not None:
            raise RuntimeError(f"Unused replay response for {stage}.")
        stages[stage] = {
            "outcome": "accepted" if result is not None else "validation_failed",
            "retries": max(0, len(attempts) - 1),
            "replay_latency_ms": round((perf_counter() - started) * 1000, 3),
            "attempts": attempts,
            "checks": checks,
        }
        return result

    episode = run_stage("script", lambda: cli.write_script("replay", fixture["candidates"], fixture["trends"]))
    if episode is not None:
        topic, transcript = episode
        run_stage("quiz", lambda: cli.write_quiz("replay", topic, transcript, "2000-01-01"))
    elif case["quiz"]:
        raise RuntimeError("Quiz responses were configured for a rejected script.")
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

    from langsmith import Client, tracing_context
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
