"""Output guardrail: mask personal data and remove links whose domain is not on the allow-list."""
from __future__ import annotations

import re
from urllib.parse import urlparse

ALLOWED_DOMAINS = {"zomato.com", "www.zomato.com", "help.zomato.com"}

EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
CARD = re.compile(r"(?<!\d)(?:\d{4}[ -]?){3}\d{4}(?!\d)")                 # 16 digits, optional spaces/dashes
PHONE = re.compile(r"(?<!\d)(?:\+?91[ -]?)?[6-9]\d{9}(?!\d)")             # Indian 10-digit mobile, optional +91
URL = re.compile(r"(?:https?://|www\.)[^\s<>()\"']+", re.I)


def _allowed(url: str) -> bool:
    host = urlparse(url if "://" in url else "http://" + url).hostname or ""
    return host.lower() in ALLOWED_DOMAINS


def guard_output(text: str) -> dict:
    """Return {'text', 'masked_email', 'masked_phone', 'masked_card', 'removed_links'}."""
    counts = {"masked_email": 0, "masked_phone": 0, "masked_card": 0, "removed_links": 0}

    def drop_link(m):
        url = m.group(0).rstrip(".,;:!?")
        tail = m.group(0)[len(url):]
        if _allowed(url):
            return m.group(0)
        counts["removed_links"] += 1
        return "[link removed]" + tail

    out = URL.sub(drop_link, text)
    out, counts["masked_email"] = EMAIL.subn("[email masked]", out)
    out, counts["masked_card"] = CARD.subn("[card number masked]", out)       # cards before phones (longer pattern)
    out, counts["masked_phone"] = PHONE.subn("[phone masked]", out)
    return {"text": out, **counts}
