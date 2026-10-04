"""Review text cleaning and whitespace normalization."""
from __future__ import annotations

import html
import re
import unicodedata
from typing import Optional

# Strip only real HTML tags: </?[a-zA-Z][^>]*>
HTML_TAG_PATTERN = re.compile(r"</?[a-zA-Z][^>]*>")
# Replace <br> and <br/> with space
BR_TAG_PATTERN = re.compile(r"(?i)<br\s*/?>")
# Non-printable control characters (excluding newline, tab, carriage return)
CONTROL_CHAR_PATTERN = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
# Collapse multiple whitespace characters into a single space
WHITESPACE_PATTERN = re.compile(r"\s+")


def clean_text(text: Optional[str]) -> str:
    """Normalize unicode, strip HTML tags/entities, remove control chars, collapse whitespace.

    - Normalizes Unicode to NFKC.
    - Strips only real HTML tags (leaves '<3' or 'price > expected' untouched).
    - Unescapes HTML entities like &amp;, &lt;, &gt;.
    - Strips non-printable control characters.
    - Collapses repeated whitespace into a single space.
    - Preserves casing, punctuation, and emojis for sentiment modeling.
    """
    if text is None:
        return ""

    s = str(text)

    # 1. Unicode normalization (NFKC)
    s = unicodedata.normalize("NFKC", s)

    # 2. Replace <br> and <br/> tags with a space
    s = BR_TAG_PATTERN.sub(" ", s)

    # 3. Strip real HTML tags
    s = HTML_TAG_PATTERN.sub(" ", s)

    # 4. Unescape HTML entities
    s = html.unescape(s)

    # 5. Remove control characters
    s = CONTROL_CHAR_PATTERN.sub("", s)

    # 6. Collapse whitespace and strip leading/trailing spaces
    s = WHITESPACE_PATTERN.sub(" ", s).strip()

    return s
