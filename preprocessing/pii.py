"""PII detection and redaction using deterministic regex patterns."""
from __future__ import annotations

import re
from typing import Dict, Tuple

# Order: URLs, then Emails, then Handles, then Phones
URL_PATTERN = re.compile(r"https?://[^\s<>\"')]+", re.IGNORECASE)
EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
HANDLE_PATTERN = re.compile(r"(?<!\w)@[A-Za-z0-9_]{1,30}\b")
PHONE_PATTERN = re.compile(
    r"(?:(?<=\s)|(?<=^)|(?<=[(\[]))"
    r"(?:"
    r"\+91[\s-]?[6-9]\d{4}[\s-]?\d{5}"      # Indian +91 format
    r"|[6-9]\d{4}[\s-]?\d{5}"              # 10-digit mobile number
    r"|\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}"  # Standard US / formatted phone
    r")"
    r"(?=[.,;:!?)\]]|\s|$)"
)


def redact_pii(text: str) -> Tuple[str, Dict[str, int]]:
    """Redact URLs, emails, social handles, and phone numbers from review text.

    - Replaces with [URL], [EMAIL], [HANDLE], [PHONE] in that order.
    - Idempotent: running twice yields identical text with zero new counts.
    - Does not match dates (e.g. 2026-01-05), prices (Rs 12,999), ratings (4.5 out of 5),
      order numbers (#123456, 123456), or durations (20 hours).
    """
    if not text:
        return "", {"EMAIL": 0, "PHONE": 0, "URL": 0, "HANDLE": 0}

    # 1. URLs
    text, n_url = URL_PATTERN.subn("[URL]", text)

    # 2. Emails
    text, n_email = EMAIL_PATTERN.subn("[EMAIL]", text)

    # 3. Handles
    text, n_handle = HANDLE_PATTERN.subn("[HANDLE]", text)

    # 4. Phones
    text, n_phone = PHONE_PATTERN.subn("[PHONE]", text)

    counts = {
        "EMAIL": n_email,
        "PHONE": n_phone,
        "URL": n_url,
        "HANDLE": n_handle,
    }

    return text, counts
