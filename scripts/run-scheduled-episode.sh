#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${project_dir}/.venv/bin/python"
if [[ ! -x "${python_bin}" ]]; then
    python_bin=python3
fi
podcast_site_dir="$(cd "${project_dir}/../jfunk42.com" && pwd)"
config_dir="${HOME}/.config/science-briefing-podcast"
email_config="${config_dir}/email.conf"
r2_config="${config_dir}/r2.conf"
gemini_key_file="${config_dir}/gemini_api_key"
music_file="${config_dir}/Street_Corner_Science.mp3"
outro_music_file="${music_file}"
search_console_credentials="${GOOGLE_SEARCH_CONSOLE_CREDENTIALS:-${HOME}/.config/jfunk42/google-search-console-service-account.json}"
search_console_property="${GOOGLE_SEARCH_CONSOLE_PROPERTY:-sc-domain:jfunk42.com}"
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
                "${python_bin}" - <<'PY'
import os
from pathlib import Path
import re

from science_briefing_podcast import PODCAST_NAME
from email.message import EmailMessage
import smtplib

detail = Path(os.environ["ERROR_LOG"]).read_text(errors="replace")[-12_000:]
gemini_billing_notice = ""
if re.search(r"\b(?:HTTP 402|ClientError: 402)\b", detail) and "prepayment credits are depleted" in detail:
    gemini_billing_notice = (
        "\n\nGemini billing action required: the configured project has no prepayment credits. "
        "Add credits or update billing at https://ai.studio/projects, then rerun the scheduled generator."
    )
message = EmailMessage()
message["Subject"] = f"{PODCAST_NAME}: scheduled generation failed"
message["From"] = os.environ.get("EMAIL_FROM", os.environ["SMTP_USERNAME"])
message["To"] = os.environ["EMAIL_TO"]
message.set_content(
    f"The scheduled episode generation failed with exit status "
    f"{os.environ['ERROR_STATUS']}.{gemini_billing_notice}\n\nDetails:\n{detail}"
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
if [[ ! -r "${r2_config}" ]]; then
    fail "Missing R2 configuration file: ${r2_config}"
fi
if [[ ! -r "${music_file}" ]]; then
    fail "Missing music file: ${music_file}"
fi
if [[ ! -f "${podcast_site_dir}/podcast-quizzes/data/quizzes.json" ]]; then
    fail "Missing podcast quiz catalog: ${podcast_site_dir}/podcast-quizzes/data/quizzes.json"
fi
if [[ ! -r "${search_console_credentials}" ]]; then
    fail "Missing Google Search Console credentials: ${search_console_credentials}"
fi
if ! PYTHONPATH="${project_dir}/src" "${python_bin}" -c 'import science_briefing_podcast.cli'; then
    fail "Missing or incompatible Python dependencies; install the project into its .venv."
fi

set -a
# shellcheck disable=SC1090
. "${email_config}"
. "${r2_config}"
set +a
# The scheduled generator calls Gemini; it never requires a Copilot session.
export GEMINI_API_KEY
GEMINI_API_KEY="$(<"${gemini_key_file}")"

cd "${project_dir}"
PYTHONPATH=src "${python_bin}" -m science_briefing_podcast.cli \
    --music "${music_file}" \
    --outro-music "${outro_music_file}" \
    --email-to "${EMAIL_TO}" \
    --cover-art \
    --site-repository "${podcast_site_dir}" \
    --search-console-credentials "${search_console_credentials}" \
    --search-console-property "${search_console_property}" 2>&1 | tee "${log_file}"
