from email.message import EmailMessage

import pytest

from science_briefing_podcast.cli import (
    INTRODUCTION,
    PODCAST_NAME,
    WORDS_FOR_TWENTY_MINUTES,
    remove_production_cues,
    send_episode_email,
    tts_input,
    transcript_chunks,
)


def test_twenty_minute_target_is_reasonable():
    assert WORDS_FOR_TWENTY_MINUTES == 2600


def test_introduction_brands_the_podcast():
    assert PODCAST_NAME == "jFunk42 Science Brief"
    assert PODCAST_NAME in INTRODUCTION
    assert "30-second intro" in INTRODUCTION


def test_remove_production_cues_preserves_spoken_narration():
    transcript = """[Theme music fades in]

Welcome to the episode.
**[Transition music]**
Here is the discovery."""

    assert remove_production_cues(transcript) == "Welcome to the episode.\nHere is the discovery."


def test_tts_input_includes_podcast_prompt_and_buffer_music_context(tmp_path):
    music = tmp_path / "buffer.mp3"
    music.write_bytes(b"music")

    prompt = tts_input("Spoken narration.", music)

    assert PODCAST_NAME in prompt
    assert "buffer.mp3" in prompt
    assert "Spoken narration." in prompt


def test_transcript_chunks_bounds_a_single_long_paragraph():
    transcript = "word " * 1_000

    chunks = transcript_chunks(transcript, maximum_characters=100)

    assert len(chunks) > 1
    assert all(len(chunk) <= 100 for chunk in chunks)
    assert " ".join(chunks).split() == transcript.split()


def test_transcript_chunks_rejects_non_positive_limits():
    with pytest.raises(ValueError, match="must be positive"):
        transcript_chunks("content", maximum_characters=0)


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
    notes = tmp_path / "2026-09-17-show-notes.md"
    audio = tmp_path / "2026-09-17.mp3"
    transcript.write_text("Transcript")
    notes.write_text("Notes")
    audio.write_bytes(b"MP3")
    monkeypatch.setenv("SMTP_HOST", "smtp.example.test")
    monkeypatch.setenv("SMTP_USERNAME", "sender@example.test")
    monkeypatch.setenv("SMTP_PASSWORD", "app-password")
    monkeypatch.setattr("science_briefing_podcast.cli.smtplib.SMTP", FakeSmtp)

    send_episode_email("james.c.funk@gmail.com", transcript, notes, audio)

    assert FakeSmtp.sent_message["To"] == "james.c.funk@gmail.com"
    assert FakeSmtp.sent_message["Subject"].startswith("jFunk42 Science Brief:")
    assert len(list(FakeSmtp.sent_message.iter_attachments())) == 3
