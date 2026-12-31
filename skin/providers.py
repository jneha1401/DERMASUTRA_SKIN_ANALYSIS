"""Talking to the two hosted models, and nothing else.

One transport, two request shapes. Both are plain HTTPS with ``urllib``: no SDK,
no extra dependency, and nothing that could quietly attach a file to a request.

Keys are read from ``.env`` files that belong to other projects on this machine
(see ``paths.ENV_FILES``). They are never arguments, never printed, never
written into a report, and any error text that reaches a report has the key
scrubbed out of it first.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request

from .paths import env_files

#: Groq sits behind Cloudflare, which rejects urllib's default User-Agent with a
#: 403 (error 1010) before the request ever reaches the API. A plain client name
#: is enough; it says what the client is and nothing about who is running it.
USER_AGENT = "dermasutra-skin-analysis/0.1"

#: One attempt. The hosted free tiers answer in seconds when idle and minutes
#: when a thinking model is busy, so this is sized for the slow case.
TIMEOUT_SECONDS = 240

#: "Busy, ask again" rather than "wrong request". A 400 or a 403 is a bad
#: request or a bad key and will not fix itself, so it is never retried.
TRANSIENT_STATUSES = frozenset({429, 500, 502, 503, 504})
RETRIES = 3
RETRY_PAUSE_SECONDS = 20


class ProviderError(Exception):
    """The model could not be reached, or refused the request."""

    def __init__(self, message: str, status: int | None = None, transient: bool | None = None):
        super().__init__(message)
        self.status = status
        self.transient = bool(
            status in TRANSIENT_STATUSES if transient is None else transient
        )


# ------------------------------------------------------------------ the model


def call_groq(model: str, system: str, user: str, key: str, *, max_tokens: int) -> str:
    """OpenAI-compatible chat completion. Used for gpt-oss-120b on Groq.

    A second provider is one more function of this shape: take the four
    arguments, return the text, raise ProviderError for anything else.
    """
    body = _post(
        "https://api.groq.com/openai/v1/chat/completions",
        {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0.2,
            "max_tokens": max_tokens,
        },
        {"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        key,
    )
    choices = body.get("choices") or []
    if not choices:
        raise ProviderError("the model returned no choices")
    message = (choices[0].get("message") or {})
    text = (message.get("content") or "").strip()
    if not text:
        raise ProviderError(f"the model returned no text ({choices[0].get('finish_reason')})")
    return text


def call_groq_vision(
    model: str, system: str, user: str, key: str, *, max_tokens: int, images: tuple[str, ...]
) -> str:
    """The same endpoint, with photographs attached.

    Kept separate from `call_groq` rather than folded into it with an optional
    argument, because the difference matters: everything that reaches this
    function leaves the device as a picture of someone's face. One call site,
    one review of what it sends.

    `images` are complete data URLs. This module never opens a file or encodes
    an image itself - `review.encode_view` does that, where the downscaling can
    be seen beside it.
    """
    content: list[dict] = [{"type": "text", "text": user}]
    for data_url in images:
        content.append({"type": "image_url", "image_url": {"url": data_url}})
    body = _post(
        "https://api.groq.com/openai/v1/chat/completions",
        {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": content},
            ],
            "temperature": 0.1,
            "max_tokens": max_tokens,
        },
        {"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        key,
    )
    choices = body.get("choices") or []
    if not choices:
        raise ProviderError("the model returned no choices")
    text = ((choices[0].get("message") or {}).get("content") or "").strip()
    if not text:
        raise ProviderError(f"the model returned no text ({choices[0].get('finish_reason')})")
    return text


# ------------------------------------------------------------------ transport


#: Never wait longer than this between attempts, whatever the provider asks
#: for. A rate limit that wants four minutes is a budget that has run out, not
#: a queue that is about to clear, and somebody is waiting on the page.
MAX_RETRY_PAUSE_SECONDS = 45


def retry_pause(message: str) -> float:
    """How long to wait before trying again, in seconds.

    Groq's rate-limit replies carry the answer - "Please try again in 19.94s" -
    and it is worth reading rather than guessing. The fixed pause was too short
    for a per-minute budget and too long for a brief spike, which is how a run
    could burn all three attempts and still return nothing.
    """
    found = re.search(r"try again in\s+([\d.]+)\s*s", message, re.IGNORECASE)
    if not found:
        return RETRY_PAUSE_SECONDS
    try:
        # A second over what was asked for: waiting exactly as long as the
        # window needs lands on its edge, and lands there again next attempt.
        return min(float(found.group(1)) + 1.0, MAX_RETRY_PAUSE_SECONDS)
    except ValueError:
        return RETRY_PAUSE_SECONDS


def _post(url: str, payload: dict, headers: dict[str, str], secret: str) -> dict:
    """One POST, retried while the provider says it is busy."""
    last: ProviderError | None = None
    for attempt in range(1, RETRIES + 1):
        try:
            return _post_json(url, payload, headers, secret)
        except ProviderError as error:
            if not error.transient:
                raise
            last = error
            if attempt < RETRIES:
                time.sleep(retry_pause(str(error)))
    raise last if last else ProviderError("the provider stayed busy")


def _post_json(url: str, payload: dict, headers: dict[str, str], secret: str) -> dict:
    """The one place this project opens a socket. The seam the tests replace."""
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"User-Agent": USER_AGENT, **headers},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            raw = response.read().decode("utf-8")
    except urllib.error.HTTPError as error:
        raise ProviderError(
            scrub(f"HTTP {error.code} {_error_detail(error)}".strip(), secret),
            status=error.code,
        ) from None
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        timed_out = isinstance(error, TimeoutError) or "timed out" in str(error).lower()
        raise ProviderError(scrub(str(error), secret), transient=timed_out) from None
    try:
        body = json.loads(raw)
    except json.JSONDecodeError:
        raise ProviderError("the response was not valid JSON") from None
    if not isinstance(body, dict):
        raise ProviderError("the response was JSON but not an object")
    return body


#: Account handles that providers put in their error messages. A report may be
#: shared; an organization id in it identifies the account, so it comes out too.
_ACCOUNT_HANDLE = re.compile(r"\b(?:org|user|team|proj)_[A-Za-z0-9]{6,}", re.ASCII)


def _error_detail(error: urllib.error.HTTPError) -> str:
    """The provider's own message, not its whole error envelope.

    Both providers wrap the useful sentence in nested JSON. That envelope ends up
    in a report and in front of a reader, so only the sentence is kept.
    """
    try:
        raw = error.read().decode("utf-8", "replace")
    except Exception:                           # noqa: BLE001 - detail is a nicety
        return ""
    try:
        body = json.loads(raw)
        message = (body.get("error") or {}).get("message")
        if isinstance(message, str) and message.strip():
            return message.strip()[:220]
    except (json.JSONDecodeError, AttributeError):
        pass
    return raw.strip()[:220]


def scrub(text: str, secret: str | None) -> str:
    """No provider error reaches a report with a key or an account id in it."""
    if secret and len(secret) >= 8:
        text = text.replace(secret, "<redacted>")
    return _ACCOUNT_HANDLE.sub("<account>", text)


# ---------------------------------------------------------------- environment

_loaded = False


def env(name: str) -> str | None:
    """A variable from the process environment, or from the key files.

    The process environment always wins. The files are read once, only for
    names that are not already set, and their values are never printed.
    """
    value = os.environ.get(name)
    if value and value.strip():
        return value.strip()

    global _loaded
    if not _loaded:
        _loaded = True
        for path in env_files():
            _load_env_file(path)
    value = os.environ.get(name)
    return value.strip() if value and value.strip() else None


def reset_env_cache() -> None:
    """Forget that the key files were read. For tests, and for nothing else."""
    global _loaded
    _loaded = False


def _load_env_file(path) -> None:
    """Minimal ``KEY=value`` reader. Sets only names that are absent."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, _, value = line.partition("=")
        name = name.strip()
        value = value.strip().strip('"').strip("'")
        if name and value and name not in os.environ:
            os.environ[name] = value
