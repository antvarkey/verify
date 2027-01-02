"""Phone alerts through ntfy.sh. Anyone who knows the topic can read them, so only model names and
outcomes are sent, and short or guessable topics are refused."""

from __future__ import annotations

import json
import os
import re
import urllib.request

TOPIC = re.compile(r"[A-Za-z0-9_-]{16,64}")


def send(title: str, text: str, topic: str | None = None) -> bool:
    """False if it could not be sent. A failed alert never stops a run."""
    topic = os.environ.get("NTFY_TOPIC", "") if topic is None else topic
    if not topic:
        return False
    if not TOPIC.fullmatch(topic):
        print("alert not sent: the topic needs 16 to 64 letters, digits, - or _", flush=True)
        return False
    body = {"topic": topic, "title": title, "message": text[:3000]}
    req = urllib.request.Request("https://ntfy.sh", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=20):  # noqa: S310 (constant https address)
            return True
    except OSError as e:
        print(f"alert not sent: {e}", flush=True)
        return False
