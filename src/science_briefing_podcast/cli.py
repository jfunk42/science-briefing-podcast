"""Create science podcast episodes from recent RSS discoveries."""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import json
import os
import sqlite3
import sys
import urllib.parse
import urllib.error
import urllib.request
import wave
import xml.etree.ElementTree as ET
from pathlib import Path

FEEDS = (
    ("NASA", "https://www.nasa.gov/rss/dyn/breaking_news.rss"),
    ("ScienceDaily", "https://www.sciencedaily.com/rss/top/science.xml"),
)
WORDS_FOR_TWENTY_MINUTES = 2_600


def fetch(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    data: bytes | None = None,
    timeout: int = 30,
) -> bytes:
    request = urllib.request.Request(
        url,
        data=data,
        headers={"User-Agent": "science-briefing-podcast/0.1", **(headers or {})},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read()
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {error.code} from {url}: {detail}") from error


def recent_candidates(history: sqlite3.Connection) -> list[dict[str, str]]:
    seen = {row[0] for row in history.execute("SELECT url FROM topics")}
    candidates = []
    for source, url in FEEDS:
        root = ET.fromstring(fetch(url))
        for item in root.findall(".//item"):
            title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            description = (item.findtext("description") or "").strip()
            if title and link and link not in seen:
                candidates.append(
                    {"source": source, "title": title, "url": link, "description": description}
                )
    return candidates


def gemini_interaction(api_key: str, model: str, payload: dict, timeout: int = 180) -> dict:
    request_url = "https://generativelanguage.googleapis.com/v1beta/interactions"
    body = json.dumps({"model": model, **payload}).encode()
    response = fetch(
        request_url,
        headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
        data=body,
        timeout=timeout,
    )
    return json.loads(response)


def interaction_text(response: dict) -> str:
    return "\n".join(
        item["text"]
        for step in response.get("steps", [])
        for item in step.get("content", [])
        if "text" in item
    ).strip()


def interaction_audio(response: dict) -> str:
    if response.get("output_audio", {}).get("data"):
        return response["output_audio"]["data"]
    for step in response.get("steps", []):
        for item in step.get("content", []):
            audio = item.get("inline_data") or item.get("inlineData")
            if audio and audio.get("data"):
                return audio["data"]
            if item.get("data"):
                return item["data"]
    raise ValueError("Gemini response did not contain audio.")


def write_script(api_key: str, candidates: list[dict[str, str]]) -> tuple[dict[str, str], str]:
    shortlist = json.dumps(candidates[:20], indent=2)
    prompt = f"""Choose one compelling, recent science discovery from this RSS shortlist.
Do not choose a topic that is not present. Return a podcast transcript of about
{WORDS_FOR_TWENTY_MINUTES} words, with a concise title on the first line prefixed
`TITLE:` and a source URL on the second line prefixed `SOURCE:`. Be accurate,
explain uncertainty, and do not invent findings or citations.

{shortlist}"""
    output = interaction_text(gemini_interaction(api_key, "gemini-3.5-flash", {"input": prompt}))
    lines = output.splitlines()
    title = next((line.removeprefix("TITLE:").strip() for line in lines if line.startswith("TITLE:")), "")
    source = next((line.removeprefix("SOURCE:").strip() for line in lines if line.startswith("SOURCE:")), "")
    if not title or not source:
        raise ValueError("Gemini response must begin with TITLE: and SOURCE: lines.")
    transcript = "\n".join(line for line in lines if not line.startswith(("TITLE:", "SOURCE:"))).strip()
    return {"title": title, "url": source}, transcript


def transcript_chunks(transcript: str, maximum_characters: int = 3_000) -> list[str]:
    chunks, current = [], ""
    for paragraph in transcript.splitlines():
        if len(current) + len(paragraph) + 1 > maximum_characters and current:
            chunks.append(current.strip())
            current = ""
        current = f"{current}\n{paragraph}".strip()
    if current:
        chunks.append(current)
    return chunks


def write_wav(api_key: str, transcript: str, destination: Path) -> None:
    with wave.open(str(destination), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(24000)
        for index, chunk in enumerate(transcript_chunks(transcript), start=1):
            print(f"Synthesizing audio segment {index}...")
            response = gemini_interaction(
                api_key,
                "gemini-3.1-flash-tts-preview",
                {
                    "input": f"Read this as an engaging, clear science podcast host:\n\n{chunk}",
                    "response_format": {"type": "audio"},
                    "generation_config": {"speech_config": [{"voice": "Kore"}]},
                },
                timeout=300,
            )
            output.writeframes(base64.b64decode(interaction_audio(response)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="List eligible discoveries without Gemini.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("output"))
    args = parser.parse_args()
    args.data_dir.mkdir(parents=True, exist_ok=True)
    history = sqlite3.connect(args.data_dir / "history.sqlite3")
    history.execute("CREATE TABLE IF NOT EXISTS topics (url TEXT PRIMARY KEY, title TEXT, created_at TEXT)")
    candidates = recent_candidates(history)
    if not candidates:
        raise SystemExit("No new science discoveries found.")
    if args.dry_run:
        print(json.dumps(candidates[:10], indent=2))
        return
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise SystemExit("Set GEMINI_API_KEY or run with --dry-run.")
    topic, transcript = write_script(api_key, candidates)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stamp = dt.date.today().isoformat()
    (args.output_dir / f"{stamp}.txt").write_text(transcript)
    write_wav(api_key, transcript, args.output_dir / f"{stamp}.wav")
    history.execute("INSERT INTO topics VALUES (?, ?, ?)", (topic["url"], topic["title"], stamp))
    history.commit()
    print(f"Created {args.output_dir / f'{stamp}.wav'} for {topic['title']}")


if __name__ == "__main__":
    main()
