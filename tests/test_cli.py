import datetime as dt
import base64
from email.message import EmailMessage
from pathlib import Path
import sqlite3
import subprocess
import struct
import wave
import xml.etree.ElementTree as ET

import pytest

from science_briefing_podcast.cli import (
    CHUNK_CROSSFADE_SECONDS,
    COUNTERPOINT_SPEAKER,
    COUNTERPOINT_TTS_VOICE,
    GeminiUsage,
    INTRODUCTION,
    IMAGE_GENERATION_ATTEMPTS,
    LOUDNESS_FILTER,
    MINIMUM_SOURCES,
    PODCAST_NAME,
    QUIZ_PAGE_URL,
    TTS_GENERATION_ATTEMPTS,
    TTS_MAXIMUM_CHARACTERS,
    TTS_TIMEOUT_SECONDS,
    TTS_VOICE,
    WORDS_FOR_TWENTY_MINUTES,
    crossfade_pcm_segments,
    episode_stamp,
    glossary_for_transcript,
    interaction_image,
    links_in_show_notes,
    mix_episode,
    parse_episode_output,
    parse_json_header,
    podcast_duration,
    publish_podcast_episode,
    publish_repository_files,
    publish_site_episode,
    quiz_payload_is_valid,
    quiz_url,
    reference_narration,
    relevant_trend_terms,
    recent_candidates,
    remove_production_cues,
    r2_object_key,
    send_episode_email,
    submit_sitemap_to_google,
    speaker_segments,
    closing_segments,
    tts_input,
    transcript_chunks,
    transcript_url,
    update_quiz_catalog,
    update_sitemap,
    update_transcript_archive,
    update_rss_feed,
    upload_to_r2,
    write_episode_art,
    write_cover_image,
    write_show_notes,
    write_wav,
    png_dimensions,
)


def test_twenty_minute_target_is_reasonable():
    assert WORDS_FOR_TWENTY_MINUTES == 2600


@pytest.mark.parametrize(
    "feed",
    [
        b"""<rss><channel><item><title>RSS 2.0 discovery</title><link>https://example.test/rss-2</link>
        <description>RSS 2.0 description</description></item></channel></rss>""",
        b"""<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
        xmlns="http://purl.org/rss/1.0/"><item rdf:about="https://example.test/rss-1">
        <title>RSS 1.0 discovery</title><link>https://example.test/rss-1</link>
        <description>RSS 1.0 description</description></item></rdf:RDF>""",
    ],
)
def test_recent_candidates_supports_rss_2_and_namespaced_rss_1_feeds(monkeypatch, tmp_path, feed):
    monkeypatch.setattr("science_briefing_podcast.cli.FEEDS", (("Test source", "https://example.test/feed"),))
    monkeypatch.setattr("science_briefing_podcast.cli.fetch", lambda _: feed)
    history = sqlite3.connect(tmp_path / "history.db")
    history.execute("CREATE TABLE topics (url TEXT, title TEXT)")

    candidates = recent_candidates(history)

    assert candidates == [
        {
            "source": "Test source",
            "title": "RSS 2.0 discovery" if b"RSS 2.0" in feed else "RSS 1.0 discovery",
            "url": "https://example.test/rss-2" if b"RSS 2.0" in feed else "https://example.test/rss-1",
            "description": "RSS 2.0 description" if b"RSS 2.0" in feed else "RSS 1.0 description",
        }
    ]


def test_recent_candidates_reports_malformed_feed_context(monkeypatch, tmp_path):
    url = "https://example.test/broken-feed"
    monkeypatch.setattr("science_briefing_podcast.cli.FEEDS", (("Broken source", url),))
    monkeypatch.setattr(
        "science_briefing_podcast.cli.fetch",
        lambda _: b"<rss>\n<channel>\n<item>unescaped & character</item>\n</channel>\n</rss>",
    )
    history = sqlite3.connect(tmp_path / "history.db")
    history.execute("CREATE TABLE topics (url TEXT, title TEXT)")

    with pytest.raises(RuntimeError) as error:
        recent_candidates(history)

    message = str(error.value)
    assert "Invalid XML from Broken source feed" in message
    assert url in message
    assert "received 68 bytes" in message
    assert "unescaped & character" in message
    assert isinstance(error.value.__cause__, ET.ParseError)


def test_recent_candidates_skips_malformed_feed_when_another_feed_succeeds(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "science_briefing_podcast.cli.FEEDS",
        (
            ("Broken source", "https://example.test/broken-feed"),
            ("Working source", "https://example.test/working-feed"),
        ),
    )
    monkeypatch.setattr(
        "science_briefing_podcast.cli.fetch",
        lambda url: (
            b"<rss><channel><item>unescaped & character</item></channel></rss>"
            if "broken" in url
            else b"""<rss><channel><item><title>Working discovery</title>
            <link>https://example.test/working-discovery</link></item></channel></rss>"""
        ),
    )
    history = sqlite3.connect(tmp_path / "history.db")
    history.execute("CREATE TABLE topics (url TEXT, title TEXT)")

    candidates = recent_candidates(history)

    assert candidates == [
        {
            "source": "Working source",
            "title": "Working discovery",
            "url": "https://example.test/working-discovery",
            "description": "",
        }
    ]


def test_episode_stamp_includes_the_24_hour():
    assert episode_stamp(dt.datetime(2026, 9, 19, 14, 37)) == "2026-09-19-14"


def test_introduction_brands_the_podcast():
    assert PODCAST_NAME == "jFunk42 Science Brief"
    assert PODCAST_NAME in INTRODUCTION
    assert "30-second intro" in INTRODUCTION


def test_interaction_image_and_square_dimensions():
    image = b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\rIHDR" + struct.pack(">II", 512, 512)

    assert interaction_image({"output_image": {"data": base64.b64encode(image).decode()}})
    assert interaction_image({"steps": [{"content": [{"data": base64.b64encode(image).decode()}]}]})
    assert png_dimensions(image) == (512, 512)


def test_write_episode_art_writes_square_png(tmp_path, monkeypatch):
    image = b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\rIHDR" + struct.pack(">II", 1024, 1024)
    monkeypatch.setattr(
        "science_briefing_podcast.cli.gemini_interaction",
        lambda *_: {"output_image": {"data": base64.b64encode(image).decode()}},
    )
    destination = tmp_path / "cover.png"

    write_episode_art(
        "api-key",
        {
            "title": "A scientific discovery",
            "concepts": ["The first concept"],
            "sources": [{"title": "Source", "url": "https://example.test/source"}],
        },
        destination,
    )

    assert destination.read_bytes() == image


def test_write_cover_image_converts_gemini_jpeg_to_png(tmp_path, monkeypatch):
    png = b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\rIHDR" + struct.pack(">II", 512, 512)
    destination = tmp_path / "cover.png"

    def convert(command, check):
        assert command[:4] == ["ffmpeg", "-y", "-i", str(tmp_path / "cover.source.jpg")]
        assert check
        Path(command[-1]).write_bytes(png)

    monkeypatch.setattr("science_briefing_podcast.cli.subprocess.run", convert)

    write_cover_image(b"\xff\xd8Gemini JPEG", destination)

    assert destination.read_bytes() == png
    assert not (tmp_path / "cover.source.jpg").exists()


def test_write_episode_art_retries_incomplete_response(tmp_path, monkeypatch):
    image = b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\rIHDR" + struct.pack(">II", 512, 512)
    responses = iter(
        [
            {"steps": [{"type": "analysis"}]},
            {"output_image": {"data": base64.b64encode(image).decode()}},
        ]
    )
    monkeypatch.setattr(
        "science_briefing_podcast.cli.gemini_interaction",
        lambda *_: next(responses),
    )
    destination = tmp_path / "cover.png"

    write_episode_art(
        "api-key",
        {"title": "A discovery", "concepts": [], "sources": []},
        destination,
    )

    assert IMAGE_GENERATION_ATTEMPTS > 1
    assert destination.read_bytes() == image


def test_remove_production_cues_preserves_spoken_narration():
    transcript = """[Theme music fades in]

Welcome to the episode.
**[Transition music]**
Here is the discovery."""

    assert remove_production_cues(transcript) == "Welcome to the episode.\nHere is the discovery."


def test_tts_input_contains_only_spoken_narration():
    prompt = tts_input("  Spoken narration.  ")

    assert prompt == "Spoken narration."


def test_tts_voice_and_mastering_target_are_fixed():
    assert TTS_VOICE == "Kore"
    assert COUNTERPOINT_TTS_VOICE == "Puck"
    assert LOUDNESS_FILTER == "loudnorm=I=-16:LRA=7:TP=-1.5"


def test_reference_narration_lists_selected_source_titles():
    references = reference_narration(
        [
            {"title": "A NASA discovery", "source": "NASA", "url": "https://example.test/nasa"},
            {"title": "A laboratory result", "source": "ScienceDaily", "url": "https://example.test/lab"},
        ]
    )

    assert references == (
        "For references, please see the episode show notes: A NASA discovery from NASA; "
        "A laboratory result from ScienceDaily."
    )


def test_transcript_chunks_split_at_the_last_sentence_boundary_within_the_limit():
    transcript = "One short sentence. Another short sentence. Final sentence."

    chunks = transcript_chunks(transcript, maximum_characters=45)

    assert chunks == ["One short sentence. Another short sentence.", "Final sentence."]
    assert all(len(chunk) <= 45 for chunk in chunks)


def test_transcript_chunks_bounds_a_single_long_paragraph():
    transcript = "word " * 1_000

    chunks = transcript_chunks(transcript, maximum_characters=100)

    assert len(chunks) > 1
    assert all(len(chunk) <= 100 for chunk in chunks)
    assert " ".join(chunks).split() == transcript.split()


def test_transcript_chunks_rejects_non_positive_limits():
    with pytest.raises(ValueError, match="must be positive"):
        transcript_chunks("content", maximum_characters=0)


def test_relevant_trend_terms_require_specific_overlap_with_science_sources():
    candidates = [{
        "title": "Neurodiversity diagnosis research",
        "description": "Researchers examine genetics and autism diagnosis.",
    }]

    assert relevant_trend_terms(candidates, ["neurodiversity diagnosis", "braves vs marlins"]) == [
        "neurodiversity diagnosis"
    ]


def test_speaker_segments_preserve_turns_for_separate_voice_rendering():
    transcript = """HOST: The evidence supports a measured conclusion.
COUNTERPOINT: The sample size limits how far that conclusion can travel.
HOST: More studies can test the result."""

    assert speaker_segments(transcript) == [
        ("HOST", "The evidence supports a measured conclusion."),
        (
            COUNTERPOINT_SPEAKER,
            "The sample size limits how far that conclusion can travel.",
        ),
        ("HOST", "More studies can test the result."),
    ]


def test_write_wav_appends_original_length_segments_without_normalizing(tmp_path, monkeypatch):
    music = tmp_path / "buffer.mp3"
    music.write_bytes(b"music")
    destination = tmp_path / "narration.wav"
    calls = []
    pcm = (1_000).to_bytes(2, "little", signed=True) * 100

    def synthesize(api_key, model, payload, timeout):
        calls.append((api_key, model, payload, timeout))
        return {"output_audio": {"data": base64.b64encode(pcm).decode()}}

    monkeypatch.setattr("science_briefing_podcast.cli.gemini_interaction", synthesize)
    transcript = "word " * TTS_MAXIMUM_CHARACTERS
    write_wav("api-key", transcript, destination, music)

    assert len(calls) > 1
    assert all(call[1] == "gemini-3.1-flash-tts-preview" for call in calls)
    assert all(call[3] == TTS_TIMEOUT_SECONDS for call in calls)
    assert all(len(call[2]["input"]) <= TTS_MAXIMUM_CHARACTERS for call in calls)
    assert all("Read this as" not in call[2]["input"] for call in calls)
    with wave.open(str(destination)) as output:
        assert output.getframerate() == 24000


def test_write_wav_retries_transient_gemini_400_without_segmenting(tmp_path, monkeypatch):
    music = tmp_path / "buffer.mp3"
    music.write_bytes(b"music")
    destination = tmp_path / "narration.wav"
    pcm = (1_000).to_bytes(2, "little", signed=True) * 100
    responses = iter(
        [
            RuntimeError(
                "HTTP 400 from https://generativelanguage.googleapis.com/v1beta/interactions: invalid_request"
            ),
            {"output_audio": {"data": base64.b64encode(pcm).decode()}},
        ]
    )
    calls = []

    def synthesize(*args, **kwargs):
        calls.append((args, kwargs))
        response = next(responses)
        if isinstance(response, Exception):
            raise response
        return response

    monkeypatch.setattr("science_briefing_podcast.cli.gemini_interaction", synthesize)
    monkeypatch.setattr("science_briefing_podcast.cli.normalize_wav", lambda _: None)
    monkeypatch.setattr("science_briefing_podcast.cli.time.sleep", lambda _: None)

    write_wav("api-key", "Complete narration.", destination, music)

    assert TTS_GENERATION_ATTEMPTS > 1
    assert len(calls) == 2
    assert all(call[0][2]["input"].endswith("Complete narration.") for call in calls)


def test_write_wav_retries_incomplete_gemini_audio_response(tmp_path, monkeypatch):
    music = tmp_path / "buffer.mp3"
    music.write_bytes(b"music")
    destination = tmp_path / "narration.wav"
    pcm = (1_000).to_bytes(2, "little", signed=True) * 100
    responses = iter(
        [
            {"steps": [{"type": "model_output"}]},
            {"output_audio": {"data": base64.b64encode(pcm).decode()}},
        ]
    )
    calls = []

    def synthesize(*args, **kwargs):
        calls.append((args, kwargs))
        return next(responses)

    monkeypatch.setattr("science_briefing_podcast.cli.gemini_interaction", synthesize)
    monkeypatch.setattr("science_briefing_podcast.cli.normalize_wav", lambda _: None)
    monkeypatch.setattr("science_briefing_podcast.cli.time.sleep", lambda _: None)

    write_wav("api-key", "Complete narration.", destination, music)

    assert len(calls) == 2
    assert all(call[0][2]["input"].endswith("Complete narration.") for call in calls)


def test_parse_json_header_reads_multi_source_metadata():
    lines = [
        "SOURCES: [\"https://example.test/one\", \"https://example.test/two\"]",
        "CONCEPTS: [\"One concept\", \"Another concept\"]",
    ]

    assert parse_json_header(lines, "SOURCES:") == [
        "https://example.test/one",
        "https://example.test/two",
    ]
    assert len(parse_json_header(lines, "SOURCES:")) >= MINIMUM_SOURCES
    assert parse_json_header(lines, "CONCEPTS:") == ["One concept", "Another concept"]


def test_parse_episode_output_accepts_bold_headers_and_multiline_json():
    candidates = [
        {"title": "First source", "url": "https://example.test/one"},
        {"title": "Second source", "url": "https://example.test/two"},
    ]
    output = """**TITLE:** A formatted response
**SOURCES:**
[
  "https://example.test/one",
  "https://example.test/two"
]
**CONCEPTS:** ["One", "Two", "Three"]
**GLOSSARY:**
[
  {"term": "Term one", "definition": "Definition one."},
  {"term": "Term two", "definition": "Definition two."},
  {"term": "Term three", "definition": "Definition three."}
]
**DESCRIPTION:** A careful look at a formatted response to science evidence.
**TREND_TERMS:** ["formatted response"]
**HOST_TAKEAWAY:** The selected sources support the result.
**COUNTERPOINT_TAKEAWAY:** The result needs confirmation beyond these sources.
HOST: The episode narration begins here.
COUNTERPOINT: A counterpoint checks the evidence."""

    episode, transcript = parse_episode_output(output, candidates)

    assert episode["title"] == "A formatted response"
    assert [source["url"] for source in episode["sources"]] == [
        "https://example.test/one",
        "https://example.test/two",
    ]
    assert episode["description"] == "A careful look at a formatted response to science evidence."
    assert episode["trend_terms"] == ["formatted response"]
    assert transcript == (
        "HOST: The episode narration begins here.\n"
        "COUNTERPOINT: A counterpoint checks the evidence."
    )
    assert parse_episode_output(output, candidates, allowed_trend_terms=["formatted response"])
    assert parse_episode_output(output, candidates, allowed_trend_terms=["unrelated trend"]) is None


def test_closing_segments_restate_both_arguments_then_invite_quiz():
    segments = closing_segments(
        {
            "sources": [{"title": "A source", "source": "NASA"}],
            "host_takeaway": "The measurement is a meaningful result.",
            "counterpoint_takeaway": "The result still needs replication.",
        }
    )

    assert segments[0][1].startswith("For references")
    assert segments[1] == ("HOST", "My strongest takeaway: The measurement is a meaningful result.")
    assert segments[2] == (
        COUNTERPOINT_SPEAKER,
        "My strongest qualification: The result still needs replication.",
    )
    assert QUIZ_PAGE_URL.removeprefix("https://") in segments[3][1]
    assert "member at patreon.com/jFunk42" in segments[3][1]
    assert "suggest fixes and improvements" in segments[3][1]
    assert "sponsor future topics" in segments[3][1]


def test_glossary_for_transcript_extracts_specialist_terms():
    glossary = glossary_for_transcript(
        "The protoplanetary disk showed a velocity kink while its thermal inertia changed."
    )

    assert [term for term, _ in glossary] == [
        "Protoplanetary Disk",
        "Thermal Inertia",
        "Velocity Kink",
    ]


def test_crossfade_pcm_segments_removes_the_join_without_changing_duration_excessively():
    sample_rate = 100
    first = (1_000).to_bytes(2, "little", signed=True) * sample_rate
    second = (2_000).to_bytes(2, "little", signed=True) * sample_rate

    combined = crossfade_pcm_segments([first, second], sample_rate=sample_rate)

    overlap_bytes = round(CHUNK_CROSSFADE_SECONDS * sample_rate) * 2
    assert len(combined) == len(first) + len(second) - overlap_bytes
    assert int.from_bytes(combined[len(first) - overlap_bytes:len(first) - overlap_bytes + 2], "little", signed=True) > 1_000


def test_mix_episode_plays_the_entire_requested_track_as_the_outro(tmp_path, monkeypatch):
    captured = {}
    monkeypatch.setattr(
        "science_briefing_podcast.cli.subprocess.run",
        lambda command, check: captured.setdefault("command", command),
    )
    intro_music = tmp_path / "intro-buffer.mp3"
    outro_music = tmp_path / "outro-buffer.mp3"
    references = tmp_path / "references.wav"

    mix_episode(
        intro_music,
        outro_music,
        tmp_path / "intro.wav",
        tmp_path / "narration.wav",
        references,
        tmp_path / "episode.wav",
    )

    command = captured["command"]
    filter_graph = command[command.index("-filter_complex") + 1]
    assert command.count(str(intro_music)) == 1
    assert command.count(str(outro_music)) == 1
    assert command.count(str(references)) == 1
    assert "[4:a]" in filter_graph
    assert "[outro_music][reference_voice]amix=inputs=2:duration=longest[outro]" in filter_graph


def test_write_show_notes_is_html_and_includes_quiz_link(tmp_path):
    destination = tmp_path / "episode-show-notes.html"
    episode = {
        "title": "A multi-source discovery",
        "concepts": ["How the evidence was collected", "Why the uncertainty matters"],
        "glossary": [{"term": "Spectroscopy", "definition": "Measuring light by wavelength."}],
        "sources": [
            {"title": "NASA report", "url": "https://example.test/nasa"},
            {"title": "ScienceDaily report", "url": "https://example.test/sciencedaily"},
        ],
    }

    write_show_notes(
        episode,
        destination,
        "Unused because concepts were supplied.",
        "https://jfunk42.com/podcast-quizzes/#A%20multi-source%20discovery",
    )

    notes = destination.read_text()
    assert "<!DOCTYPE html>" in notes
    assert "<h2>Concepts in this episode</h2>" in notes
    assert "<li>How the evidence was collected</li>" in notes
    assert "<h2>Glossary</h2>" in notes
    assert "<strong>Spectroscopy</strong>: Measuring light by wavelength." in notes
    assert "<h2>Sources</h2>" in notes
    assert '<a href="https://example.test/nasa">NASA report</a>' in notes
    assert "Take the episode quiz</a>" in notes


def test_quiz_payload_requires_correct_source_from_episode():
    source_urls = {"https://example.test/source"}
    payload = {
        "description": "A source-backed quiz.",
        "tags": ["science"],
        "questions": [
            {
                "question": f"Question {index}",
                "choices": [
                    {
                        "text": "Correct",
                        "correct": True,
                        "explanation": "It is supported by the source.",
                        "source": {"label": "Source", "url": "https://example.test/source"},
                    },
                    {"text": "Wrong one", "correct": False, "explanation": "This is wrong."},
                    {"text": "Wrong two", "correct": False, "explanation": "This is wrong."},
                    {"text": "Wrong three", "correct": False, "explanation": "This is wrong."},
                ],
            }
            for index in range(3)
        ],
    }

    assert quiz_payload_is_valid(payload, source_urls)
    payload["questions"][0]["choices"][0]["source"]["url"] = "https://example.test/unapproved"
    assert not quiz_payload_is_valid(payload, source_urls)


def test_update_quiz_catalog_replaces_matching_title_and_sorts_newest_first(tmp_path):
    catalog = tmp_path / "quizzes.json"
    catalog.write_text('[{"title": "Older", "publishedAt": "2026-09-17"}]')
    quiz = {
        "title": "Newer",
        "publishedAt": "2026-09-19",
        "description": "A quiz.",
        "tags": ["science"],
        "questions": [],
    }

    update_quiz_catalog(catalog, quiz)

    entries = __import__("json").loads(catalog.read_text())
    assert [entry["title"] for entry in entries] == ["Newer", "Older"]
    assert quiz_url("https://jfunk42.com/podcast-quizzes/", "A & B") == (
        "https://jfunk42.com/podcast-quizzes/#A%20%26%20B"
    )


def test_update_rss_feed_prepends_an_immutable_episode_item(tmp_path, monkeypatch):
    feed = tmp_path / "rss.xml"
    feed.write_text(
        """<rss><channel>
    <lastBuildDate>Wed, 01 Jan 2025 00:00:00 +0000</lastBuildDate>
    <item>
      <title>Older episode</title>
    </item>
  </channel></rss>
"""
    )
    audio = tmp_path / "2026-09-28-00.mp3"
    audio.write_bytes(b"MP3")
    monkeypatch.setenv("R2_ENDPOINT_URL", "https://account.r2.cloudflarestorage.com")
    monkeypatch.setenv("R2_BUCKET", "jfunk42-science-brief")
    monkeypatch.setenv("R2_PUBLIC_BASE_URL", "https://media.example.test/jfunk42-science-brief")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "access-key")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret-key")
    topic = {
        "title": "A & B",
        "description": "A source-backed summary.",
    }

    assert update_rss_feed(feed, topic, "2026-09-28-00", audio, "20:03")
    assert not update_rss_feed(feed, topic, "2026-09-28-00", audio, "20:03")

    contents = feed.read_text()
    assert "Mon, 28 Sep 2026 00:00:00 +0000" in contents
    assert contents.index("A &amp; B") < contents.index("Older episode")
    assert "jfunk42-science-brief-2026-09-28-00" in contents
    assert "episodes/2026-09-28-00.mp3" in contents
    assert "artwork/2026-09-28-00-cover.png" in contents
    assert 'length="3"' in contents


def test_publish_site_episode_updates_discovery_assets_in_one_publish_after_media(tmp_path, monkeypatch):
    repository = tmp_path / "jfunk42.com"
    quiz_catalog = repository / "podcast-quizzes/data/quizzes.json"
    feed = repository / "podcasts/science-brief/rss.xml"
    transcripts = repository / "podcasts/science-brief/transcripts"
    sitemap = repository / "sitemap.xml"
    for path, contents in (
        (quiz_catalog, "[]"),
        (feed, "<rss><channel>\n    <item>\n    </item>\n  </channel></rss>\n"),
        (transcripts / "index.html", "<ul>\n      </ul>\n"),
        (sitemap, '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n</urlset>\n'),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents)
    audio = tmp_path / "2026-10-12-01.mp3"
    cover = tmp_path / "2026-10-12-01-cover.png"
    audio.write_bytes(b"MP3")
    cover.write_bytes(b"PNG")
    topic = {"title": "A <new> discovery", "description": "A summary & context."}
    quiz = {
        "title": topic["title"],
        "publishedAt": "2026-10-12",
        "description": "A quiz.",
        "tags": ["science"],
        "questions": [],
    }
    calls = []
    monkeypatch.setattr("science_briefing_podcast.cli.ensure_clean_repository", lambda repo: calls.append("clean"))
    monkeypatch.setattr("science_briefing_podcast.cli.podcast_duration", lambda _: "20:00")
    monkeypatch.setattr(
        "science_briefing_podcast.cli.upload_to_r2",
        lambda source, key, content_type: calls.append(("upload", key, content_type)),
    )
    monkeypatch.setattr(
        "science_briefing_podcast.cli.publish_repository_files",
        lambda repo, files, message: calls.append(("publish", [path.name for path in files], message)),
    )
    monkeypatch.setenv("R2_ENDPOINT_URL", "https://account.r2.cloudflarestorage.com")
    monkeypatch.setenv("R2_BUCKET", "jfunk-podcast")
    monkeypatch.setenv("R2_PUBLIC_BASE_URL", "https://media.example.test/jfunk42-science-brief")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "access-key")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret-key")

    publish_site_episode(
        repository, quiz_catalog, feed, transcripts, sitemap, topic, "HOST: A <fact> & a finding.",
        quiz, "2026-10-12-01", audio, cover,
    )

    canonical = transcript_url("https://jfunk42.com", "2026-10-12-01")
    assert calls[:3] == [
        "clean",
        ("upload", "episodes/2026-10-12-01.mp3", "audio/mpeg"),
        ("upload", "artwork/2026-10-12-01-cover.png", "image/png"),
    ]
    assert calls[3][0] == "publish"
    assert sorted(calls[3][1]) == sorted(["quizzes.json", "rss.xml", "2026-10-12-01.html", "index.html", "sitemap.xml"])
    page = (transcripts / "2026-10-12-01.html").read_text()
    assert canonical in page
    assert "A &lt;new&gt; discovery" in page
    assert "A &lt;fact&gt; &amp; a finding." in page
    assert '<script defer src="/ga4.js"></script>' in page
    assert "Take the related quiz" in page
    assert canonical in quiz_catalog.read_text()
    assert canonical in feed.read_text()
    assert "Read the full transcript." in feed.read_text()
    assert "A &lt;new&gt; discovery" in (transcripts / "index.html").read_text()
    assert canonical in sitemap.read_text()


def test_transcript_discovery_updates_are_idempotent(tmp_path):
    archive = tmp_path / "index.html"
    sitemap = tmp_path / "sitemap.xml"
    archive.write_text("<ul>\n      </ul>\n")
    sitemap.write_text("<urlset>\n</urlset>\n")
    topic = {"title": "A discovery"}
    update_transcript_archive(archive, topic, "2026-10-12-01")
    update_transcript_archive(archive, topic, "2026-10-12-01")
    canonical = transcript_url("https://jfunk42.com", "2026-10-12-01")
    update_sitemap(sitemap, canonical)
    update_sitemap(sitemap, canonical)

    assert archive.read_text().count("2026-10-12-01.html") == 1
    assert sitemap.read_text().count(canonical) == 1


def test_submit_sitemap_to_google_uses_configured_property(tmp_path, monkeypatch):
    credentials = tmp_path / "search-console.json"
    credentials.write_text("{}")
    captured = {}

    class FakeCredentials:
        @classmethod
        def from_service_account_file(cls, path, scopes):
            captured["credentials"] = (path, scopes)
            return "credentials"

    class FakeSession:
        def __init__(self, credentials):
            captured["session_credentials"] = credentials

        def put(self, url, timeout):
            captured["request"] = (url, timeout)
            return type("Response", (), {"status_code": 204})()

    monkeypatch.setattr("science_briefing_podcast.cli.Credentials", FakeCredentials)
    monkeypatch.setattr("science_briefing_podcast.cli.AuthorizedSession", FakeSession)

    submit_sitemap_to_google(
        credentials,
        "sc-domain:jfunk42.com",
        "https://jfunk42.com/sitemap.xml",
    )

    assert captured["credentials"] == (credentials, ["https://www.googleapis.com/auth/webmasters"])
    assert captured["session_credentials"] == "credentials"
    assert captured["request"] == (
        "https://www.googleapis.com/webmasters/v3/sites/sc-domain%3Ajfunk42.com/"
        "sitemaps/https%3A%2F%2Fjfunk42.com%2Fsitemap.xml",
        30,
    )


def test_r2_upload_uses_put_and_supports_an_object_prefix(tmp_path, monkeypatch):
    source = tmp_path / "episode.mp3"
    source.write_bytes(b"MP3")
    captured = {}
    monkeypatch.setenv("R2_ENDPOINT_URL", "https://account.r2.cloudflarestorage.com")
    monkeypatch.setenv("R2_BUCKET", "jfunk-podcast")
    monkeypatch.setenv("R2_PUBLIC_BASE_URL", "https://media.example.test/jfunk42-science-brief")
    monkeypatch.setenv("R2_OBJECT_PREFIX", "jfunk42-science-brief")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "access-key")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret-key")
    monkeypatch.setattr(
        "science_briefing_podcast.cli.fetch",
        lambda url, **kwargs: captured.update(url=url, **kwargs) or b"",
    )

    key = r2_object_key("episodes/episode.mp3")
    upload_to_r2(source, key, "audio/mpeg")

    assert key == "jfunk42-science-brief/episodes/episode.mp3"
    assert captured["url"].endswith("/jfunk-podcast/jfunk42-science-brief/episodes/episode.mp3")
    assert captured["method"] == "PUT"


@pytest.mark.parametrize("pending_commit,conflict", [(False, False), (True, False), (False, True)])
def test_publish_repository_files_integrates_remote_updates(tmp_path, monkeypatch, pending_commit, conflict):
    monkeypatch.setenv("HOME", str(tmp_path))
    helper = tmp_path / ".config/github/git-credential-helper.sh"
    helper.parent.mkdir(parents=True)
    helper.write_text("#!/bin/sh\nexit 1\n")

    def git(directory, *args):
        return subprocess.run(
            ["git", "-C", str(directory), *args],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    remote = tmp_path / "remote.git"
    writer = tmp_path / "writer"
    repository = tmp_path / "publisher"
    git(tmp_path, "init", "--bare", "--initial-branch=main", str(remote))
    git(tmp_path, "clone", str(remote), str(writer))
    git(writer, "config", "user.name", "Test")
    git(writer, "config", "user.email", "test@example.test")
    (writer / "episode.xml").write_text("Initial feed\n")
    git(writer, "add", ".")
    git(writer, "commit", "-m", "Initial website")
    git(writer, "push", "origin", "main")
    git(tmp_path, "clone", str(remote), str(repository))
    git(repository, "config", "user.name", "Test")
    git(repository, "config", "user.email", "test@example.test")

    remote_file = "episode.xml" if conflict else "privacy.html"
    (writer / remote_file).write_text("Remote website update\n")
    git(writer, "add", ".")
    git(writer, "commit", "-m", "Remote update")
    git(writer, "push", "origin", "main")
    episode = repository / "episode.xml"
    episode.write_text("New episode\n")
    if pending_commit:
        git(repository, "add", ".")
        git(repository, "commit", "-m", "Previously unpushed episode")

    if conflict:
        with pytest.raises(subprocess.CalledProcessError):
            publish_repository_files(repository, [episode], "Publish episode")
        assert git(remote, "show", "main:episode.xml") == "Remote website update"
        assert git(repository, "status", "--porcelain").startswith("UU")
    else:
        publish_repository_files(repository, [episode], "Publish episode")
        assert git(remote, "show", "main:episode.xml") == "New episode"
        assert git(remote, "show", "main:privacy.html") == "Remote website update"
        assert git(repository, "status", "--porcelain") == ""
        assert git(repository, "rev-parse", "HEAD") == git(remote, "rev-parse", "main")


def test_podcast_duration_formats_minutes_and_seconds(tmp_path, monkeypatch):
    audio = tmp_path / "episode.mp3"
    audio.write_bytes(b"MP3")
    monkeypatch.setattr(
        "science_briefing_podcast.cli.subprocess.run",
        lambda *args, **kwargs: __import__("subprocess").CompletedProcess(args[0], 0, "125.6\n"),
    )

    assert podcast_duration(audio) == "2:06"


def test_publish_podcast_episode_uploads_media_before_publishing_feed(tmp_path, monkeypatch):
    repository = tmp_path / "website"
    feed = repository / "podcasts/science-brief/rss.xml"
    feed.parent.mkdir(parents=True)
    feed.write_text("<rss><channel>\n    <item>\n    </item>\n  </channel></rss>\n")
    audio = tmp_path / "2026-09-28-00.mp3"
    cover = tmp_path / "2026-09-28-00-cover.png"
    audio.write_bytes(b"MP3")
    cover.write_bytes(b"PNG")
    calls = []
    monkeypatch.setattr("science_briefing_podcast.cli.podcast_duration", lambda _: "20:00")
    monkeypatch.setattr(
        "science_briefing_podcast.cli.upload_to_r2",
        lambda source, key, content_type: calls.append(("upload", key, content_type)),
    )
    monkeypatch.setattr(
        "science_briefing_podcast.cli.update_rss_feed",
        lambda *args: calls.append(("feed",)) or True,
    )
    monkeypatch.setattr(
        "science_briefing_podcast.cli.publish_repository_file",
        lambda *args: calls.append(("publish",)),
    )

    publish_podcast_episode(
        repository,
        feed,
        {"title": "A discovery"},
        "2026-09-28-00",
        audio,
        cover,
    )

    assert calls == [
        ("upload", "episodes/2026-09-28-00.mp3", "audio/mpeg"),
        ("upload", "artwork/2026-09-28-00-cover.png", "image/png"),
        ("feed",),
        ("publish",),
    ]


def test_links_in_html_show_notes_excludes_quiz_link(tmp_path):
    notes = tmp_path / "episode-show-notes.html"
    notes.write_text(
        """<h2>Sources</h2><ul>
        <li><a href="https://example.test/source">Scientific source</a></li>
        </ul><h2>Test your knowledge</h2>
        <a href="https://jfunk42.com/podcast-quizzes/#Quiz">Take the episode quiz</a>"""
    )

    assert links_in_show_notes(notes) == [
        {"title": "Scientific source", "url": "https://example.test/source"}
    ]


def test_send_episode_email_attaches_episode_files(tmp_path, monkeypatch):
    class FakeSmtp:
        sent_message: EmailMessage | None = None

        def __init__(self, host, port, timeout):
            assert (host, port, timeout) == ("smtp.example.test", 587, 30)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def starttls(self):
            return None

        def login(self, username, password):
            assert (username, password) == ("sender@example.test", "app-password")

        def send_message(self, message):
            FakeSmtp.sent_message = message

    transcript = tmp_path / "2026-09-17.txt"
    notes = tmp_path / "2026-09-17-show-notes.html"
    audio = tmp_path / "2026-09-17.mp3"
    cover_art = tmp_path / "2026-09-17-cover.png"
    transcript.write_text("Transcript")
    notes.write_text("<h1>How Stars Form</h1>")
    audio.write_bytes(b"MP3")
    cover_art.write_bytes(b"PNG")
    monkeypatch.setenv("SMTP_HOST", "smtp.example.test")
    monkeypatch.setenv("SMTP_USERNAME", "sender@example.test")
    monkeypatch.setenv("SMTP_PASSWORD", "app-password")
    monkeypatch.setattr("science_briefing_podcast.cli.smtplib.SMTP", FakeSmtp)

    send_episode_email("jfunk42app@gmail.com", transcript, notes, audio, cover_art)

    assert FakeSmtp.sent_message["To"] == "jfunk42app@gmail.com"
    assert FakeSmtp.sent_message["Subject"] == "jFunk42 Science Brief: How Stars Form"
    assert '"How Stars Form"' in FakeSmtp.sent_message.get_body(preferencelist=("plain",)).get_content()
    attachments = list(FakeSmtp.sent_message.iter_attachments())
    assert len(attachments) == 4
    assert attachments[-1].get_filename() == "2026-09-17-cover.png"
    assert attachments[-1].get_content_type() == "image/png"


def test_gemini_usage_report_includes_api_metrics_and_copilot_status(monkeypatch):
    monkeypatch.setenv("GEMINI_INPUT_USD_PER_MILLION_TOKENS", "0.50")
    monkeypatch.setenv("GEMINI_OUTPUT_USD_PER_MILLION_TOKENS", "3")
    monkeypatch.setenv("GEMINI_TOKEN_BUDGET", "1000")
    usage = GeminiUsage()

    usage.record(
        "gemini-3.5-flash",
        {
            "usageMetadata": {
                "promptTokenCount": 100,
                "candidatesTokenCount": 200,
                "cachedContentTokenCount": 10,
                "totalTokenCount": 300,
            }
        },
    )

    report = usage.email_report()

    assert "input: 100; output: 200; cached: 10; total: 300" in report
    assert "Estimated Gemini cost: $0.0007." in report
    assert "configured run budget: 700" in report
    assert "GitHub Copilot usage: 0 tokens, $0.00" in report
