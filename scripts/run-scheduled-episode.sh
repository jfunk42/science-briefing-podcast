#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
config_dir="${HOME}/.config/science-briefing-podcast"
email_config="${config_dir}/email.conf"
gemini_key_file="${config_dir}/gemini_api_key"
music_file="${config_dir}/Street_Corner_Science.mp3"
log_file="$(mktemp)"

send_failure_email() {
    local status="$1"
    trap - ERR

    if [[ -r "${email_config}" ]]; then
        set -a
        # shellcheck disable=SC1090
        . "${email_config}"
        set +a

        if [[ -n "${EMAIL_TO:-}" ]]; then
            ERROR_LOG="${log_file}" ERROR_STATUS="${status}" PYTHONPATH="${project_dir}/src" \
                python3 - <<'PY'
import os
from pathlib import Path

from science_briefing_podcast.cli import PODCAST_NAME
from email.message import EmailMessage
import smtplib

detail = Path(os.environ["ERROR_LOG"]).read_text(errors="replace")[-12_000:]
message = EmailMessage()
message["Subject"] = f"{PODCAST_NAME}: scheduled generation failed"
message["From"] = os.environ.get("EMAIL_FROM", os.environ["SMTP_USERNAME"])
message["To"] = os.environ["EMAIL_TO"]
message.set_content(
    f"The scheduled episode generation failed with exit status "
    f"{os.environ['ERROR_STATUS']}.\n\nDetails:\n{detail}"
)
with smtplib.SMTP(os.environ["SMTP_HOST"], int(os.environ.get("SMTP_PORT", "587")), timeout=30) as smtp:
    smtp.starttls()
    smtp.login(os.environ["SMTP_USERNAME"], os.environ["SMTP_PASSWORD"])
    smtp.send_message(message)
PY
        fi
    fi

    rm -f "${log_file}"
    exit "${status}"
}

trap 'status=$?; send_failure_email "${status}"' ERR
trap 'rm -f "${log_file}"' EXIT

fail() {
    printf '%s\n' "$1" | tee -a "${log_file}" >&2
    send_failure_email 1
}

if [[ ! -r "${gemini_key_file}" ]]; then
    fail "Missing Gemini key file: ${gemini_key_file}"
fi
if [[ ! -r "${email_config}" ]]; then
    fail "Missing email configuration file: ${email_config}"
fi
if [[ ! -r "${music_file}" ]]; then
    fail "Missing music file: ${music_file}"
fi

set -a
# shellcheck disable=SC1090
. "${email_config}"
set +a
export GEMINI_API_KEY
GEMINI_API_KEY="$(<"${gemini_key_file}")"

cd "${project_dir}"
PYTHONPATH=src python3 -m science_briefing_podcast.cli \
    --music "${music_file}" \
    --email-to "${EMAIL_TO}" 2>&1 | tee "${log_file}"
