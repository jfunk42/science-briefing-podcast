# jFunk42 Science Brief

Creates a science-news podcast transcript and audio with Gemini. Every episode begins with a
30-second AI-generated-content disclaimer, and used source URLs are recorded in SQLite so future
episodes avoid repeating the same discoveries.

## Setup

On Debian or Ubuntu, install the local runtime prerequisites first:

```bash
sudo apt update
sudo apt install python3-venv ffmpeg
```

`ffmpeg` is required only when creating a live episode. Do not copy `.venv/` from another
computer: virtual environments embed absolute interpreter paths and must be created locally.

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

## Email delivery

The CLI can email the show notes, transcript, and MP3 without storing credentials in the
repository. Configure an SMTP account through environment variables; for Gmail, use an
[app password](https://support.google.com/accounts/answer/185833) rather than the account
password.

```bash
export SMTP_HOST="smtp.gmail.com"
export SMTP_PORT="587"
export SMTP_USERNAME="your-address@gmail.com"
export SMTP_PASSWORD="your-app-password"
export EMAIL_FROM="$SMTP_USERNAME"
```

To send a new episode after it is generated:

```bash
science-briefing --email-to james.c.funk@gmail.com
```

To send the current saved episode without generating it again:

```bash
science-briefing --send-existing 2026-09-17 --email-to james.c.funk@gmail.com
```

## Scheduled delivery

`scripts/run-scheduled-episode.sh` loads the Gemini key, SMTP configuration, and music bed from
`~/.config/science-briefing-podcast/`, generates an episode, and emails its MP3, transcript, and
show notes. If any generation step fails, it emails the error details instead. The scheduler
configures this script for 2:00 AM MST (09:00 UTC) every Monday, Wednesday, Friday, and Saturday.
The TTS prompt identifies the buffer track as production context, while FFmpeg mixes the actual
buffer music under the opener and as the final outro after every episode.
