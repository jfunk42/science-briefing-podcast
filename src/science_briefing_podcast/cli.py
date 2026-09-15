"""Create science podcast episodes from recent RSS discoveries."""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import json
import os
import sqlite3
import subprocess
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
INTRODUCTION = """Feel free to skip this 30-second intro. This podcast is an AI-generated
summary of recent science discoveries, created to help you explore ideas worth your attention.
It is not a substitute for the original reporting or scientific papers. If a topic interests you,
please read the articles linked in the show notes, compare sources, and follow the work of the
scientists themselves. That is the best way to get truly informed. Now, let's begin."""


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
    seen_urls = {row[0] for row in history.execute("SELECT url FROM topics")}
    seen_titles = {row[0].casefold() for row in history.execute("SELECT title FROM topics")}
    candidates = []
    for source, url in FEEDS:
        root = ET.fromstring(fetch(url))
        for item in root.findall(".//item"):
            title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            description = (item.findtext("description") or "").strip()
            if title and link and link not in seen_urls and title.casefold() not in seen_titles:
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


def write_show_notes(topic: dict[str, str], destination: Path) -> None:
    source = f"- [{topic['url']}]({topic['url']})" if topic["url"] else (
        "The original source URL was not retained for this first test episode."
    )
    destination.write_text(
        f"""# {topic["title"]}

## Source

{source}

## About this episode

This episode is an AI-generated summary of a recent science discovery. Read the linked source
articles and related scientific work to become fully informed.
"""
    )


def append_topic_log(topic: dict[str, str], created_at: str, destination: Path) -> None:
    if not destination.exists():
        destination.write_text("# Used podcast topics\n\n")
    with destination.open("a") as topic_log:
        source = f" ([source]({topic['url']}))" if topic["url"] else ""
        topic_log.write(f"- {created_at}: {topic['title']}{source}\n")


def mix_episode(music: Path, introduction: Path, narration: Path, destination: Path) -> None:
    command = [
        "ffmpeg", "-y", "-stream_loop", "-1", "-i", str(music), "-i", str(introduction),
        "-i", str(narration), "-filter_complex",
        "[0:a]aformat=sample_rates=24000:channel_layouts=mono,asplit=2[intro_source][outro_source];"
        "[intro_source]atrim=duration=30,volume=0.18,afade=t=out:st=27:d=3[intro_music];"
        "[1:a]aformat=sample_rates=24000:channel_layouts=mono,atrim=duration=30,apad=whole_dur=30[intro_voice];"
        "[intro_music][intro_voice]amix=inputs=2:duration=first[intro];"
        "[outro_source]atrim=duration=15,volume=0.18,afade=t=out:st=12:d=3[outro];"
        "[2:a]aformat=sample_rates=24000:channel_layouts=mono[narration];"
        "[intro][narration][outro]concat=n=3:v=0:a=1[a]",
        "-map", "[a]", str(destination),
    ]
    subprocess.run(command, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="List eligible discoveries without Gemini.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("output"))
    parser.add_argument("--music", type=Path, default=Path.home() / "Downloads/Street_Corner_Science.mp3")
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
    narration = args.output_dir / f"{stamp}-narration.wav"
    introduction = args.output_dir / f"{stamp}-intro.wav"
    write_wav(api_key, INTRODUCTION, introduction)
    write_wav(api_key, transcript, narration)
    mix_episode(args.music, introduction, narration, args.output_dir / f"{stamp}.wav")
    write_show_notes(topic, args.output_dir / f"{stamp}-show-notes.md")
    history.execute("INSERT INTO topics VALUES (?, ?, ?)", (topic["url"], topic["title"], stamp))
    history.commit()
    append_topic_log(topic, stamp, args.data_dir / "topics.md")
    print(f"Created {args.output_dir / f'{stamp}.wav'} for {topic['title']}")


if __name__ == "__main__":
    main()
