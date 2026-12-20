"""Output guardrail: mask personal data and drop links to domains outside the allow-list."""
import re
from urllib.parse import urlparse

ALLOWED_DOMAINS = {"zomato.com", "www.zomato.com", "support.zomato.com"}

EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
CARD = re.compile(r"(?<!\d)(?:\d{4}[ -]?){3}\d{4}(?!\d)")
PHONE = re.compile(r"(?<!\d)(?:\+91[ -]?)?\d{10}(?!\d)")
URL = re.compile(r"(?:https?://|www\.)[^\s)\]>\"']+", re.I)


def _domain_ok(url):
    u = url if "://" in url else "http://" + url
    host = (urlparse(u).hostname or "").lower()
    return host in ALLOWED_DOMAINS or host.endswith(".zomato.com")


def sanitize(text):
    """Return (clean_text, list_of_actions)."""
    actions = []
    def link(m):
        if _domain_ok(m.group(0)):
            return m.group(0)
        actions.append("link_removed")
        return "[link removed]"
    out = URL.sub(link, text)
    for pat, tag, name in [(EMAIL, "[email hidden]", "email_masked"), (CARD, "[card hidden]", "card_masked"),
                           (PHONE, "[phone hidden]", "phone_masked")]:
        def rep(m, tag=tag, name=name):
            actions.append(name)
            return tag
        out = pat.sub(rep, out)
    return out, actions
