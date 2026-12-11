# jFunk42 Science Brief

## Setup and checks

- Use Python 3.10+ and create the virtual environment locally: `python3 -m venv .venv`,
  `. .venv/bin/activate`, then `python -m pip install -e . pytest requests`. The editable install
  builds the package and registers `science-briefing`; install `requests` explicitly because
  the Google Auth requests transport is imported by the CLI but not declared in `pyproject.toml`.
- Run the suite with `python -m pytest`. Run one test with
  `python -m pytest tests/test_cli.py::test_publish_site_episode_updates_discovery_assets_in_one_publish_after_media`.
  Check scheduler shell syntax with `bash -n scripts/run-scheduled-episode.sh`.
- Tests use `tmp_path` and `monkeypatch` at the Gemini, FFmpeg, Git, R2, SMTP, and Search Console
  boundaries; they do not require live credentials. `science-briefing --dry-run` is a discovery
  smoke check, not an offline or read-only check: it fetches science RSS feeds and opens or
  creates the local SQLite history. Use `--data-dir` to isolate that state. Live generation needs
  FFmpeg and a music file; the scheduled wrapper also sends mail and publishes.

## Generation pipeline

- `src/science_briefing_podcast/cli.py` contains the CLI entry point, generation, and publishing.
  Discovery excludes previously used source URLs and case-insensitive titles via
  `data/history.sqlite3`. Google Trends phrases are eligible only when they overlap the
  science shortlist. Successful generation and any requested publishing precede recording
  sources in history and appending to `data/topics.md`.
- Gemini's REST API generates the script, quiz, cover art, and speech. Keep the script prompt
  and parser in sync: metadata references at least two distinct shortlisted source URLs, and
  `HOST:` and `COUNTERPOINT:` blocks drive separate voice synthesis. The FFmpeg assembly adds
  the opening disclaimer, closes with references, both takeaways, and a quiz invitation, and
  plays the full outro track. The quiz has three four-choice questions, each with a single
  correct answer that cites a selected source.
- Use the same `YYYY-MM-DD-HH` stamp for related files in `output/`, RSS identity, and transcript
  URLs. `--send-existing` still accepts legacy date-only stamps and falls back to Markdown show
  notes if the HTML file is absent.

## Scheduled publishing

- `scripts/run-scheduled-episode.sh` is the cron entry point (09:00 UTC Monday, Wednesday, Friday,
  and Saturday). It runs the Python CLI directly, without a Copilot session, and reads local
  configuration and music from `~/.config/science-briefing-podcast/`. See `README.md` for the
  off-repo credential setup. The wrapper preflights the Search Console credential and sends a
  failure email if generation or publishing fails.
- The sibling `jfunk42.com` checkout is the static GitHub Pages site, not the media store.
  `--site-repository` requires a clean checkout, uploads the MP3 and PNG to R2 under `episodes/`
  and `artwork/`, then commits the quiz catalog, RSS feed, transcript page and archive, and
  sitemap together. The publisher pushes `main` using the configured local Git credential
  helper. Search Console submission follows the push, before the success email.
- Preserve the companion site's URL contracts: `podcast-quizzes/data/quizzes.json` replaces
  entries by exact title, and the quiz frontend decodes the title from the URL fragment.
  Its optional `transcriptUrl` must point to `https://jfunk42.com/podcasts/science-brief/transcripts/<stamp>.html`.
  `podcasts/science-brief/rss.xml` prepends new items and leaves an existing stamp-based GUID
  untouched. Keep transcript links consistent across the quiz catalog, RSS, archive, and sitemap.
