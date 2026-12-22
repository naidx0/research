"""Remove secrets (always) and personal identifiers (on request) from a trajectory.

Every string in the ATIF tree is rewritten, tool arguments and outputs included. A
match becomes `[REDACTED:<kind>]`, and the counts per kind go into the export index so
a run can show what it removed without showing any of it.
"""

from __future__ import annotations

import getpass
import hashlib
import re
from collections import Counter
from typing import Any

# Token-shaped secrets, one alternation so each string is scanned once.
TOKENS = {
    "private_key": r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----",
    "anthropic_key": r"sk-ant-[A-Za-z0-9_\-]{20,}",
    "openai_key": r"(?<![A-Za-z0-9_\-])sk-(?:proj-|svcacct-|admin-)?[A-Za-z0-9_\-]{20,}",
    "github_token": r"\b(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{22,})",
    "aws_key_id": r"(?<![A-Z0-9])(?:AKIA|ASIA)[A-Z0-9]{16}(?![A-Z0-9])",
    "google_key": r"\bAIza[0-9A-Za-z_\-]{35}",
    "slack_token": r"\bxox[abposr]-[A-Za-z0-9\-]{10,}",
    "hf_token": r"\bhf_[A-Za-z0-9]{30,}",
    "stripe_key": r"\b[sr]k_(?:live|test)_[A-Za-z0-9]{16,}",
    "jwt": r"\beyJ[A-Za-z0-9_\-]{10,}\.eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}",
}
TOKEN_RE = re.compile("|".join(f"(?P<{k}>{v})" for k, v in TOKENS.items()))

# Secrets recognised by their context; the context is kept, the value replaced.
BEARER_RE = re.compile(r"(?i)(\bbearer\s+)[A-Za-z0-9._~+/\-]{16,}=*")
URL_CRED_RE = re.compile(r"\b([a-z][a-z0-9+.\-]*://[\w.~%!$&*+=\-]+:)([^@\s/\"'\\]{3,})(@)", re.I)
# NAME=value where NAME says secret (TOKENS, a count, does not) and the value looks like
# one: 12+ chars with a letter and a digit, ending at a delimiter, and free of the
# brackets, escapes and references that mark code (`token = randomHex(32)`, `$VAR`).
_VALUE = r"[^\s\"',;()\[\]{}\\&$<>*%]"
ASSIGN_RE = re.compile(
    r"(?i)\b([A-Z0-9_]*(?:API_?KEY|SECRET|TOKEN(?!S)|PASSWORD|PASSWD|PRIVATE_KEY)[A-Z0-9_]*"
    r"[\"']?\s*[=:]\s*[\"']?)"
    rf"((?={_VALUE}*[A-Za-z])(?={_VALUE}*\d){_VALUE}{{12,}})(?=[\s\"',;]|$)"
)
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
# Changes whenever a rule changes, so the export redoes files redacted under old rules.
RULES_VERSION = hashlib.sha256(
    "\n".join(r.pattern for r in (TOKEN_RE, BEARER_RE, URL_CRED_RE, ASSIGN_RE, EMAIL_RE)).encode()
).hexdigest()[:12]


class Redactor:
    def __init__(self, anonymize: bool = False, names: list[str] | None = None):
        self.counts: Counter[str] = Counter()
        self.anonymize = anonymize
        self.name_re = None
        if anonymize:
            names = [n for n in (names or [getpass.getuser()]) if n]
            if names:
                alt = "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))
                # The user name as a path segment: /Users/max, /home/max, C:\Users\max.
                self.name_re = re.compile(rf"(?i)([\\/](?:Users|home)[\\/]+)(?:{alt})(?=[\\/\s\"'`:]|$)")

    def text(self, s: str) -> str:
        if len(s) < 8:
            return s
        s = TOKEN_RE.sub(self._token, s)
        s = BEARER_RE.sub(lambda m: self._keep(m, "bearer", 1), s)
        s = URL_CRED_RE.sub(lambda m: self._count("url_password", f"{m[1]}[REDACTED:url_password]{m[3]}"), s)
        s = ASSIGN_RE.sub(lambda m: self._keep(m, "assigned_secret", 1), s)
        if self.anonymize:
            s = EMAIL_RE.sub(lambda m: self._count("email", "[REDACTED:email]"), s)
            if self.name_re:
                s = self.name_re.sub(lambda m: self._count("user_name", m[1] + "user"), s)
        return s

    def tree(self, obj: Any) -> Any:
        if isinstance(obj, str):
            return self.text(obj)
        if isinstance(obj, dict):
            return {k: self.tree(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [self.tree(v) for v in obj]
        return obj

    def _token(self, m: re.Match) -> str:
        return self._count(m.lastgroup or "token", f"[REDACTED:{m.lastgroup}]")

    def _keep(self, m: re.Match, kind: str, group: int) -> str:
        return self._count(kind, f"{m[group]}[REDACTED:{kind}]")

    def _count(self, kind: str, replacement: str) -> str:
        self.counts[kind] += 1
        return replacement
