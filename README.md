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
pip install -e . pytest requests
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
science-briefing --email-to jfunk42app@gmail.com
```

To send the current saved episode without generating it again:

```bash
science-briefing --send-existing 2026-09-17-14 --email-to jfunk42app@gmail.com
```

New episodes use a 24-hour filename stamp (`YYYY-MM-DD-HH`), so multiple episodes generated on
the same day have distinct files. Existing date-only episodes can still be sent with their
original filename.

## Scheduled delivery

`scripts/run-scheduled-episode.sh` loads the Gemini key, SMTP configuration, R2 configuration, and music bed from
`~/.config/science-briefing-podcast/`, generates an episode, and emails its MP3, transcript, and
HTML show notes (`YYYY-MM-DD-HH-show-notes.html`). After both media files upload successfully, it
updates the sibling `jfunk42.com` site with the quiz catalog (including its `transcriptUrl`), an
escaped full-transcript page and archive entry, an RSS transcript link, and the sitemap. Those site
paths are committed and pushed together in one atomic site commit before the success email.
After the push, it submits `https://jfunk42.com/sitemap.xml` to the configured Google Search
Console property. Publishing refuses to run when the required Search Console credential is missing.
Publishing refuses to run when the site repository has uncommitted changes. It performs
an ordinary merge of the latest remote `main` before pushing, preserving other website updates;
merge conflicts stop publishing rather than overwriting either version. Retrying publication with
unchanged episode files still pushes any pending local episode commits. Publishing uses
`~/.config/github/git-credential-helper.sh`; the helper reads the token from
`~/.config/github/token`, neither of which is stored in this repository. If any generation or
publishing step fails, it emails the error details instead. A Gemini HTTP 402 failure additionally
states that prepayment credits are depleted and links to AI Studio billing. It also attaches a square
`YYYY-MM-DD-HH-cover.png` generated from the episode title and concepts in the podcast's
bronze-and-cosmic-blue badge style. The scheduler configures this script for 2:00 AM MST
(09:00 UTC) every Monday, Wednesday, Friday, and Saturday. FFmpeg uses the configured
`~/.config/science-briefing-podcast/Street_Corner_Science.mp3` file for the short opener and then
plays that complete track after the narration.

The scheduled job uses the repository's `.venv` when available. It runs the local Python
generator without a GitHub Copilot session, Copilot token budget, or interactive terminal.
Script generation calls Gemini through LangChain and LangGraph; quiz, cover art, and TTS
narration still call Gemini's REST API directly.

Create `~/.config/science-briefing-podcast/r2.conf` with S3-compatible Cloudflare R2 credentials:

```bash
R2_ENDPOINT_URL="https://ACCOUNT_ID.r2.cloudflarestorage.com"
R2_BUCKET="jfunk42-science-brief"
R2_PUBLIC_BASE_URL="https://podcast.jfunk42.com/jfunk42-science-brief"
AWS_ACCESS_KEY_ID="..."
AWS_SECRET_ACCESS_KEY="..."
```

The access key needs permission to write the bucket. Keep this file readable only by the scheduled
account (for example, `chmod 600 ~/.config/science-briefing-podcast/r2.conf`). If the public URL
maps a subdirectory of a shared bucket, set `R2_BUCKET` to that bucket and add
`R2_OBJECT_PREFIX`, such as `R2_BUCKET="jfunk-podcast"` and
`R2_OBJECT_PREFIX="jfunk42-science-brief"`.

Store the Google Search Console service-account JSON outside the repository at
`~/.config/jfunk42/google-search-console-service-account.json` with mode `600`. The service account
must have access to the `sc-domain:jfunk42.com` property. Set
`GOOGLE_SEARCH_CONSOLE_CREDENTIALS` or `GOOGLE_SEARCH_CONSOLE_PROPERTY` before running the scheduler
to use a different credential file or property.

## Episode format and discovery

The generator reads the current U.S. Google Trends RSS feed when selecting an episode. A trend
phrase is used in the episode description only when it has specific lexical overlap with the
source-backed science shortlist; unrelated trends are discarded rather than used as misleading
SEO language.

The script graph plans an outline from the top 20 RSS items, then uses two public Crossref
searches to find journal abstracts about methods, limitations, replications, or alternative
explanations. Search matches are leads, not evidence of disagreement. The final review
checks the dialogue against the selected RSS excerpts and relevant abstracts. It edits
only turns that need correction, preserving supported material and checking the assembled
word count rather than asking the model to rewrite the entire transcript. Only papers
cited in the verified dialogue or takeaways appear alongside the RSS sources in the show
notes. If the search is unavailable or finds no relevant papers, the episode uses RSS
evidence and explains what it cannot establish.

The curious, enthusiastic HOST explains science through plain language, analogies, and
everyday examples. The skeptical COUNTERPOINT asks hard questions, corrects real mistakes,
and explains deeper math when it clarifies the evidence. Beat summaries track what's already
been covered so each segment adds something new. The final review cuts redundant recaps
and paraphrases, and a validation check rejects repeated long sentences, excessive repeated
passages, and repeated signature lines. The final dialogue still targets about 2,600 spoken
words with alternating speaker labels. The short closing takeaways and quiz invitation remain.

## Generation evaluation

From the repository root, replay the bundled synthetic Gemini and Crossref responses without making network
requests or running the scheduler:

```bash
python -m pip install -e . requests
python -m scripts.evaluate_generation
```

For the same comparison through LangSmith's local evaluator (no API key or uploads):

```bash
python -m pip install -e '.[evaluation]' requests
python -m scripts.evaluate_generation --langsmith-local
```

The JSON report compares baseline and candidate fixtures on the same case IDs. Deltas are
candidate minus baseline. Check the outline, beat, and grounding attempts, quiz outcomes,
citation membership, speaker labels, and allowed trend terms. Tokens come from fixture
metadata; replay latency is local processing time, not Gemini latency. The synthetic grounding
response does not test whether Gemini catches unsupported claims in a live run. For a manual
quality comparison, check whether both sources support the claims, whether the script states
meaningful limits, and whether the counterpoint
tests the conclusion without suggesting false balance.

To demonstrate hosted tracing separately, configure `LANGSMITH_API_KEY` and explicitly choose a
synthetic-only LangSmith project:

```bash
python -m scripts.evaluate_generation --upload-synthetic --project science-briefing-synthetic
```

This sends bundled synthetic case identifiers and per-case validation metrics, not prompts,
transcripts, source URLs, or production traces. Neither evaluation mode changes the scheduled job.
