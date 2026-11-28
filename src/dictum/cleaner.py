"""Transcript cleanup. Tiers: a local model in Ollama, a warm Claude Code session, the
Anthropic API, and a regex tier that is always available. [cleanup] backend decides which
cloud path may be used ("max" = Claude Code, "api" = an API key, "local" = neither: nothing
leaves this Mac). The custom dictionary goes in the system prompt because the speech models
(Parakeet and Fluid Speech Pro) have no Whisper-style initial_prompt biasing.
"""

from __future__ import annotations

import logging
import queue
import re
import threading
import time
from typing import Any

from .config import Config, claude_extra_installed
from .maxclean import accept, build_system, dictation_message

log = logging.getLogger("dictum")

FILLER_RE = re.compile(r"\b(?:um+|uh+|erm+|hmm+)\b[,.]?\s*", re.IGNORECASE)
SPACE_RE = re.compile(r"  +")
SPACE_PUNCT_RE = re.compile(r"\s+([,.!?;:])")


MAX_FLOOR_S = 1.5   # Sonnet's least wait after a failed local try (its median reply is 1.4 s)


def hedge_after(text: str) -> float:
    """How long the local model gets alone before Sonnet is asked too. Its usual reply takes
    0.5 s, and longer text takes longer."""
    return 0.6 + len(text.split()) / 60


def max_floor(text: str) -> float:
    """Longer text takes Sonnet longer, so it keeps more of its wait."""
    return MAX_FLOOR_S + len(text.split()) / 50


def local_timeout(text: str) -> float:
    """How long the local model gets before Sonnet takes over: it writes about as many words
    as it reads, so a long dictation is allowed longer."""
    return min(4.0, 1.2 + len(text.split()) / 35)


def regex_clean(text: str) -> str:
    """Tier 0: always available, never touches the network."""
    out = FILLER_RE.sub("", text)
    out = SPACE_PUNCT_RE.sub(r"\1", out)
    out = SPACE_RE.sub(" ", out).strip()
    return out or text.strip()


def _strip_wrapping(text: str) -> str:
    """Defensive: drop preamble-style wrapping the model was told not to add."""
    out = text.strip()
    if out.startswith("```") and out.endswith("```"):
        out = out.strip("`").strip()
        if "\n" in out and out.split("\n", 1)[0].isalpha():
            out = out.split("\n", 1)[1].strip()
    if len(out) > 1 and out[0] == out[-1] == '"':
        out = out[1:-1]
    return out


class Cleaner:
    def __init__(self, config: Config, max_cleaner=None, local=None) -> None:
        self.config = config
        self.max = max_cleaner          # maxclean.MaxCleaner or None
        self.local = local              # localclean.LocalCleaner or None: tried first for fixes
        self._client = None
        self._warned_no_sdk = False
        self._tier = threading.local()   # paste mode cleans parts on another thread at the same time
        self.last_tier = "regex"
        self.last_polish_tier = ""      # which model the last fix came from, for the polish log

    @property
    def last_tier(self) -> str:
        """Which tier cleaned this thread's last text: each thread sees only its own."""
        return getattr(self._tier, "value", "regex")

    @last_tier.setter
    def last_tier(self, tier: str) -> None:
        self._tier.value = tier

    def _get_client(self):
        if self._client is None:
            key = Config.api_key()
            if not key:
                return None
            if not claude_extra_installed("anthropic"):
                if not self._warned_no_sdk:
                    self._warned_no_sdk = True
                    log.warning("cleanup=api but the Claude add-on is missing: uv sync --extra claude")
                return None
            import anthropic

            self._client = anthropic.Anthropic(api_key=key)
        return self._client

    def available(self) -> bool:
        if self.config.cleanup_backend == "max":
            return self.max is not None
        if self.config.cleanup_backend == "api":
            return Config.api_key() is not None and claude_extra_installed("anthropic")
        return self.local is not None and not getattr(self.local, "_missing", False)

    def polish(self, text: str, context: str = "", hints: str = "") -> str | None:
        """Live mode's fix (a finished sentence while talking, or the rest after release):
        the corrected text, or None. context = the text just before it. A loaded local model
        goes first; Sonnet covers it not being loaded, failing or being too slow."""
        self.last_polish_tier = ""
        if not (self.config.cleanup_enabled and self.config.live_polish):
            return None
        if self.local is not None and self.local.ready():
            out = self.local.clean(text, self.config.local_timeout_s, context=context, hints=hints)
            if out is not None:
                self.last_polish_tier = "local"
                return out
        if self.max is None:
            return None
        self.last_polish_tier = "max"
        if context or hints:
            return self.max.clean(text, self.config.polish_timeout_s, context=context, hints=hints)
        return self.max.clean(text, self.config.polish_timeout_s)

    def transform(self, selected: str, request: str) -> str | None:
        """Selected text rewritten as the user said to, or None. Local only: the warm Sonnet
        sessions are locked to the correct-don't-answer prompt."""
        if self.local is None:
            return None
        return self.local.transform(selected, request, self.config.transform_timeout_s)

    def generate(self, request: str, before: str, after: str, title: str, timeout_s: float,
                 max_tokens: int) -> str | None:
        """New text written at the cursor, or None. Local only, never a cloud model, whatever
        the cleanup backend is: the text around the cursor must not leave this Mac."""
        if self.local is None:
            return None
        return self.local.generate(request, before, after, title, timeout_s, max_tokens)

    def _race(self, text: str, extra: dict[str, str], sonnet: Any) -> tuple[str, str | None]:
        """The local model, and Sonnet as well once the local model is slow or has failed. The
        first good answer wins; the other runs out on its own and is ignored. On 2026-11-20 a
        local request that stalled cost its whole 2 s timeout before Sonnet was even asked."""
        started = time.perf_counter()
        answers: queue.Queue[tuple[str, str | None]] = queue.Queue()

        def ask(tier: str, backend: Any, wait: float) -> None:
            try:
                out = backend.clean(text, wait, **extra)
            except Exception:  # noqa: BLE001 - a backend must never take the dictation down
                out = None
            answers.put((tier, out))

        def start(tier: str, backend: Any, wait: float) -> None:
            threading.Thread(target=ask, args=(tier, backend, wait), name=f"dictum-clean-{tier}",
                             daemon=True).start()

        local_wait = local_timeout(text)
        start("local", self.local, local_wait)
        waiting, hedged = 1, sonnet is None
        deadline = started + local_wait + 1.0
        while waiting:
            now = time.perf_counter()
            until = deadline if hedged else min(deadline, started + hedge_after(text))
            try:
                tier, out = answers.get(timeout=max(0.0, until - now))
            except queue.Empty:
                if hedged:
                    break            # a backend overran its own timeout: stop waiting for it
                tier, out = "", None
            else:
                waiting -= 1
                if out:
                    return tier, out
            if not hedged:
                hedged = True
                # What the local try has used comes off Sonnet's wait, down to a floor that
                # grows with the text and never exceeds the configured timeout.
                budget = self.config.timeout_s
                wait = max(min(budget, max_floor(text)), budget - (time.perf_counter() - started))
                start("max", sonnet, wait)
                waiting += 1
                deadline = max(deadline, time.perf_counter() + wait + 1.0)
        return "", None

    def clean(self, text: str, app_name: str = "unknown", context: str = "", hints: str = "",
              private: bool = False) -> str:
        """Paste mode's cleanup. context = the text before the cursor, hints = app style and
        words on screen. private = the cursor is in a password field: nothing may leave this
        Mac, so only the local model (or the rules) may touch the text."""
        text = text.strip()
        if not text:
            return text
        if not self.config.cleanup_enabled:
            self.last_tier = "regex"
            return regex_clean(text)
        extra = {k: v for k, v in (("context", context), ("hints", hints)) if v}
        if private and self.local is not None:
            extra["quiet"] = True        # only the local model is asked: its log lines carry no length
        sonnet = self.max if self.config.cleanup_backend == "max" and not private else None
        if self.local is not None and self.local.ready():
            # The small local model first. Measured 2026-11-20 on 80 saved dictations it left
            # the same share of words wrong as Sonnet (8.95% both; 9.2% vs 9.7% on the ones with
            # a spoken self-correction) in a third of the time (0.47 s vs 1.41 s at the median).
            tier, out = self._race(text, extra, sonnet)
            if out:
                self.last_tier = tier
                return out
        elif sonnet is not None:
            out = sonnet.clean(text, self.config.timeout_s, **extra)
            if out:
                self.last_tier = "max"
                return out
        # Only when the API is the chosen backend: a key lying in the environment must not
        # turn a local-only setup into one that sends text out.
        client = self._get_client() if self.config.cleanup_backend == "api" and not private else None
        if client is None:
            self.last_tier = "regex"
            return regex_clean(text)
        try:
            # The same prompt, message shape and reply check as the Claude Code path, so what
            # was measured there holds for an API key too.
            system = [{
                "type": "text",
                "text": build_system(self.config.dictionary_terms(),
                                       instructions=self.config.cleanup_instructions()),
                "cache_control": {"type": "ephemeral"},
            }]
            resp = client.messages.create(
                model=self.config.cleanup_model,
                max_tokens=max(self.config.max_tokens, len(text) // 2 + 64),
                system=system,
                messages=[{"role": "user", "content": dictation_message(text, context, hints)}],
                timeout=self.config.timeout_s,
            )
            if resp.stop_reason == "max_tokens":
                # Truncated cleanup would silently drop the tail of the dictation;
                # fall through to the regex tier, which preserves all content.
                raise ValueError("cleanup truncated")
            out = accept(text, _strip_wrapping(resp.content[0].text))
            if not out:
                raise ValueError("empty or off-script cleanup response")
            self.last_tier = "claude"
            return out
        except Exception:  # noqa: BLE001 — any API failure degrades to regex
            self.last_tier = "regex"
            return regex_clean(text)
