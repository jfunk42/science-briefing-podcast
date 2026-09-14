# Science Briefing Podcast

Creates a science-news podcast transcript and WAV audio with Gemini. It records used source URLs
in SQLite so future episodes avoid repeating the same discoveries.

## Setup

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -e . pytest
science-briefing --dry-run
```

Set `GEMINI_API_KEY` only when ready for a live script and TTS run:

```bash
export GEMINI_API_KEY="..."
science-briefing
```

The first version writes a transcript and WAV file locally. Podbean publishing will be added after
its API credentials are configured and the Gemini generation is tested.
