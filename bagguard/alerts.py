"""Sends alerts to Telegram. If no bot token is set, alerts are only logged (dry run)."""
import os

import requests


def load_env(path=None):
    """Read KEY=VALUE lines from a .env file into the environment (never committed to git)."""
    path = path or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
    if not os.path.exists(path):
        return
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


class Telegram:
    def __init__(self):
        load_env()
        self.token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
        self.chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
        self.enabled = bool(self.token and self.chat_id) and os.environ.get("BAGGUARD_NO_TELEGRAM") != "1"

    def send(self, text):
        """Returns 'sent', 'dry_run' or 'failed: ...'."""
        if not self.enabled:
            return "dry_run"
        try:
            r = requests.post(f"https://api.telegram.org/bot{self.token}/sendMessage",
                              data={"chat_id": self.chat_id, "text": text}, timeout=10)
            if r.ok:
                return "sent"
            return f"failed: {r.status_code} {r.text[:120]}"
        except Exception as e:  # network problems must never stop the counting
            return f"failed: {type(e).__name__}"
