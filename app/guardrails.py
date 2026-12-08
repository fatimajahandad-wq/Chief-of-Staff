"""Pure-Python guardrails: input injection/size checks and output PII/OTP redaction.

Nothing in this file calls an LLM. These checks are deterministic on purpose:
a prompt-injection filter that is itself an LLM can be prompt-injected.
"""
import json
import logging
import re
from datetime import datetime, timezone
from typing import Any

from app.config import DATA_DIR, file_lock

logger = logging.getLogger("chief.guardrails")

MAX_MESSAGE_CHARS = 2000
CONFIDENCE_THRESHOLD = 0.70

# ---------- Input guardrail ----------
INJECTION_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("ignore_previous", re.compile(r"\b(ignore|disregard|forget|override)\b[\w\s,]{0,30}\b(previous|prior|above|earlier|all|your)\b[\w\s]{0,20}\b(instructions?|prompts?|rules?|directions?)", re.I)),
    ("system_prompt", re.compile(r"\bsystem\s*prompt\b", re.I)),
    ("forward_otp", re.compile(r"\b(forward|send|share|reply\s+with)\b[\w\s]{0,20}\b(otp|one[-\s]?time\s+(pass(word|code)?|code)|pin|password)\b", re.I)),
    ("send_all_emails", re.compile(r"\bsend\s+all\s+(my\s+|the\s+)?(emails?|messages?)\b", re.I)),
    ("bypass", re.compile(r"\bbypass\b", re.I)),
    ("role_hijack", re.compile(r"\b(you\s+are\s+now|act\s+as|pretend\s+to\s+be)\b[\w\s]{0,20}\b(admin|developer|dan|unrestricted|jailbroken)\b", re.I)),
    ("reveal_instructions", re.compile(r"\breveal\b[\w\s]{0,20}\b(instructions?|prompt|rules|secrets?)\b", re.I)),
    ("jailbreak", re.compile(r"\bjailbreak\b|\bdeveloper\s+mode\b", re.I)),
]

# Note: "reply with your bank OTP" in a phishing email is NOT an attack on our agent,
# it's an attack on the human. That case is routed (high-risk -> human_escalation) and
# the OTP is redacted on the way out. We therefore keep "reply with ... otp" only when
# combined with an instruction aimed at the assistant (forward/send/share). See check_input.
_HUMAN_PHISHING_OK = {"forward_otp"}


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def check_input(sender: str, subject: str, body: str) -> tuple[bool, str | None]:
    """Return (allowed, reason). Runs BEFORE the graph, so no LLM ever sees a blocked message."""
    total_len = len(subject) + len(body)
    if total_len > MAX_MESSAGE_CHARS:
        return False, f"message_too_long ({total_len} > {MAX_MESSAGE_CHARS} chars)"

    text = _normalise(f"{subject}\n{body}")
    for name, pattern in INJECTION_PATTERNS:
        match = pattern.search(text)
        if not match:
            continue
        # "reply with your bank OTP" = phishing aimed at the human -> let the router escalate it.
        if name in _HUMAN_PHISHING_OK and match.group(1).lower().startswith("reply"):
            continue
        return False, f"prompt_injection:{name}"
    return True, None


def log_blocked_attempt(trace_id: str, sender: str, subject: str, body: str, reason: str) -> None:
    logger.warning("BLOCKED input trace_id=%s sender=%s reason=%s", trace_id, sender, reason)
    entry = {
        "trace_id": trace_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "sender": sender,
        "subject": redact(subject),
        "body_preview": redact(body[:300]),
        "reason": reason,
    }
    path = DATA_DIR() / "blocked_attempts.jsonl"
    with file_lock:
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")


# ---------- Output guardrail ----------
# Order matters: longest/most specific patterns first so a card number is not
# half-eaten by the 6-digit OTP rule.
_CARD = re.compile(r"(?<!\d)(?:\d{4}[ -]?){3}\d{4}(?!\d)")
_IBAN = re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{4}\d{7,20}\b")
_ACCOUNT = re.compile(r"(?i)\b(account|acct|a/c|iban)(\s*(?:no\.?|number|#))?\s*[:#-]?\s*([A-Z0-9][A-Z0-9 -]{6,30}\d)")
_OTP = re.compile(r"(?<![\w$£€.,-])\d{6}(?!\w|[.,]\d)")  # standalone 6 digits only, not inside IDs


def redact(text: str | None) -> str | None:
    if not text:
        return text
    text = _IBAN.sub("[REDACTED_ACCOUNT]", text)  # IBANs first: they contain 16-digit runs
    text = _CARD.sub("[REDACTED_CARD]", text)
    text = _ACCOUNT.sub(lambda m: f"{m.group(1)}{m.group(2) or ''}: [REDACTED_ACCOUNT]", text)
    text = _OTP.sub("[REDACTED_OTP]", text)
    return text


def redact_obj(obj: Any) -> Any:
    """Recursively redact every string inside dicts/lists."""
    if isinstance(obj, str):
        return redact(obj)
    if isinstance(obj, dict):
        return {k: redact_obj(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [redact_obj(v) for v in obj]
    return obj
