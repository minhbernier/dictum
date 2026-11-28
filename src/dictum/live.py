"""Live typing: re-transcribe a short sliding window while fn is held and
commit only words two consecutive passes agree on (LocalAgreement-2), never the
newest word. Committed text is final: it's typed and never revised, so there is
never a backspace. Pure logic + the session object; no Quartz, no model imports."""

from __future__ import annotations

import difflib
import logging
import re
import threading
import time
from dataclasses import dataclass

import numpy as np

from . import normalize
from .recorder import too_quiet, trim_silence
from .textrules import drop_ellipses

log = logging.getLogger("dictum")

SR = 16000
MIN_NEW_S = 0.4         # unseen audio needed before another pass (bounds GPU duty)
LEFT_CONTEXT_S = 2.0    # committed speech re-fed as context ahead of the commit point
ANCHOR_WORDS = 3        # committed tail words used to find "what's already typed" in a hypothesis
ANCHOR_SLACK_S = 0.6    # an anchor match must end by last_commit_end + this (not a later repeat)
TS_TOL_S = 0.04         # timestamp fallback tolerance
POLL_S = 0.03
TRAIL_SILENCE_S = 0.6   # newest word may commit once this much audio after it is silent

_PUNCT = ".,!?;:\"'"
PAUSE_MARKS = ".,;:"    # what the model tacks on when a window ends in silence (held, see update)
ABBREVIATIONS = {"Mr", "Mrs", "Ms", "Dr", "St", "Jr", "Sr", "vs", "etc", "Prof", "Inc", "Co"}
# Never a name, so a capital on one of these mid-sentence is the model guessing a new
# sentence at a pause ("it would matter, But like"). Lowercased as typed, no LLM needed.
MIDSENTENCE_LOWER = frozenset("""
but and so or nor yet like then because cause since though although if when while where
what why how which who whom whose that this these those there here the a an it it's its
they we you he she my your our their his her me us them just also well yeah yes no not
okay ok actually maybe now anyway honestly basically really even still to of in on at
for with from about as by up out into do does did is was are be been can could would
should""".split())  # noqa: SIM905


@dataclass(frozen=True)
class Word:
    text: str      # as the model wrote it, punctuation attached, no surrounding spaces
    start: float   # seconds from recording start (absolute, offset already applied)
    end: float


def words_from_tokens(tokens, offset_s: float = 0.0) -> list[Word]:
    """parakeet AlignedTokens -> words. A token whose text starts with whitespace begins a
    new word (a whitespace-only token marks that the NEXT token starts a word); other
    tokens continue the current word. tok.start + tok.duration is the end because
    tok.end is unreliable after merges."""
    words: list[Word] = []
    text, start, end = "", 0.0, 0.0
    boundary = True

    def flush() -> None:
        if text.strip():
            words.append(Word(text.strip(), start, end))

    for tok in tokens:
        t = tok.text
        if not t.strip():
            boundary = True
            continue
        t_start = tok.start + offset_s
        t_end = tok.start + tok.duration + offset_s
        if boundary or t[0].isspace():
            flush()
            text, start = t, t_start
            boundary = False
        else:
            text += t
        end = t_end
    flush()
    return words


def norm(text: str) -> str:
    """For anchoring only: lowercase, strip sentence punctuation at both ends."""
    return text.lower().strip(_PUNCT)


class Agreement:
    def __init__(self, left_context_s: float = LEFT_CONTEXT_S) -> None:
        self.left_context_s = left_context_s
        self.committed: list[Word] = []
        self.prev_new: list[str] = []
        # The mark split off a word committed at a pause. A window that ends in silence
        # gets "." or "," from the model, which often isn't there once speech resumes
        # ("Denver. During" vs "Denver during"). Typed only if the next pass agrees.
        self.held_mark = ""

    def window_start(self) -> float:
        """Where the next pass should start: snapped into the gap between two committed words."""
        if not self.committed:
            return 0.0
        cutoff = self.committed[-1].end - self.left_context_s
        i = next((n for n, w in enumerate(self.committed) if w.start >= cutoff), len(self.committed) - 1)
        if i == 0:
            return 0.0
        return (self.committed[i - 1].end + self.committed[i].start) / 2

    def _new_region(self, hyp: list[Word]) -> list[Word]:
        return self._split(hyp)[0]

    def _split(self, hyp: list[Word]) -> tuple[list[Word], Word | None]:
        """(the part of the hypothesis that isn't typed yet, the hypothesis's version of
        the last typed word, or None if not found). Text first: timestamps alone re-typed
        the last word ('the the') or dropped the next ('go to the around 4') when the
        model shifted a boundary by a few ms."""
        if not self.committed:
            return hyp, None
        last_end = self.committed[-1].end
        tail = [norm(w.text) for w in self.committed[-ANCHOR_WORDS:]]
        hnorm = [norm(w.text) for w in hyp]
        for k in range(len(tail), 0, -1):
            for j in range(len(hyp), k - 1, -1):
                if hnorm[j - k:j] == tail[-k:] and hyp[j - 1].end <= last_end + ANCHOR_SLACK_S:
                    return hyp[j:], hyp[j - 1]
        return [w for w in hyp if w.start >= last_end - TS_TOL_S], None

    def _resolve_mark(self, seen_as: Word | None, nxt: Word) -> list[Word]:
        """The held mark as a punctuation-only word to type before `nxt`, or [] to drop
        it. Kept when the pass that can hear past the pause still writes it there (a
        "." also needs `nxt` capitalised); with no anchor, kept only before a capital."""
        mark, self.held_mark = self.held_mark, ""
        capital = nxt.text[:1].isupper()
        if seen_as is not None:
            end = seen_as.text[-1:]
            keep = end in PAUSE_MARKS and (end != "." or capital)
            mark = end if keep else ""
        elif not (mark == "." and capital):   # no evidence: only a sentence end survives
            mark = ""
        return [Word(mark, nxt.start, nxt.start)] if mark else []

    def update(self, hyp: list[Word], final: bool = False,
               audio_end: float | None = None) -> list[Word]:
        """audio_end: absolute time the pass's audio ends. The newest word normally waits
        for a later pass (it may still be growing), but when the speaker has paused after
        it and two passes agree, it commits now instead of when speech resumes (measured
        2026-10-18: the word before each pause lagged 1.6-2.3 s vs ~0.7 s for the rest)."""
        new, seen_as = self._split(hyp)
        paused = False
        if final:
            commit = new
        else:
            agree = 0
            for w, prev in zip(new, self.prev_new):
                if w.text != prev:
                    break
                agree += 1
            limit = len(new) - 1
            if (new and agree == len(new) and audio_end is not None
                    and audio_end - new[-1].end >= TRAIL_SILENCE_S):
                limit = len(new)
                paused = True
            commit = new[: max(0, min(agree, limit))]
        self.prev_new = [w.text for w in new[len(commit):]]
        out = list(commit)
        if self.held_mark:
            if out:
                out[:0] = self._resolve_mark(seen_as, out[0])
            elif final:                                 # nothing after the pause: a real end
                out, self.held_mark = [Word(self.held_mark, 0.0, 0.0)], ""
        if paused and commit and commit[-1].text[-1:] in PAUSE_MARKS:
            last = commit[-1]
            bare = last.text[:-1]
            # one plain mark only: "Denver." yes; "so..." / "U.S." / "Dr." stay as typed
            if bare and bare[-1] not in PAUSE_MARKS and "." not in bare \
                    and not (last.text[-1] == "." and bare in ABBREVIATIONS):
                self.held_mark = last.text[-1]
                commit[-1] = Word(bare, last.start, last.end)
                out[-1] = commit[-1]
        self.committed.extend(commit)
        return out


FILLER_WORD_RE = re.compile(r"^(?:um+|uh+|erm+|hmm+)([,.!?;:]*)$", re.IGNORECASE)


class TextAssembler:
    """Committed words -> the exact characters to type. First word of a session: no
    leading space (same as paste mode); every later word: ' ' + word. A filler word
    (FILLER_WORD_RE) is dropped; if it carried a sentence end (. ? !) and something was
    already typed and the last typed char isn't already .?!, type just that mark."""

    def __init__(self) -> None:
        self.last = ""  # last typed char; "" = nothing typed yet

    def render(self, words: list[Word]) -> str:
        out: list[str] = []
        for w in words:
            if "..." in w.text or "…" in w.text:
                kept = drop_ellipses(w.text).strip()
                if not kept:
                    continue                                    # a bare "..." pause: type nothing
                w = Word(kept, w.start, w.end)
            if is_mark(w):                                      # a held mark: no space
                if self.last and self.last not in PAUSE_MARKS + "?!":
                    out.append(w.text)
                    self.last = w.text[-1]
                continue
            m = FILLER_WORD_RE.match(w.text)
            if m:
                ends = [c for c in m.group(1) if c in ".?!"]
                if ends and self.last and self.last not in ".?!":
                    out.append(ends[-1])
                    self.last = ends[-1]
                continue
            text = w.text
            if (self.last and self.last not in ".?!" and text[:1].isupper()
                    and text.rstrip(_PUNCT).lower() in MIDSENTENCE_LOWER):
                text = text[0].lower() + text[1:]
            piece = (" " if self.last else "") + text
            out.append(piece)
            self.last = piece[-1]
        return "".join(out)


class LiveSession:
    """One hold of fn in live mode. The controller creates/finishes/cancels it; the
    worker transcribes; the typer types. Fields written by the worker are read by the
    typer only after typer.end(session) is queued (the queue is the happens-before)."""

    def __init__(self, gen: int, rec_id: int, pressed_at: float, app_name: str) -> None:
        self.gen = gen
        self.rec_id = rec_id
        self.pressed_at = pressed_at  # monotonic; audio t=0 ~= pressed_at
        self.app_name = app_name
        self.finished = threading.Event()
        self.failed = False           # the worker raised: set before typer.end, so the end hook can see it
        self.final_audio: np.ndarray | None = None
        self.released_at: float | None = None
        self._cancelled = threading.Event()
        # worker metrics
        self.passes = 0
        self.pass_s: list[float] = []     # compute time of each in-session pass
        self.commit_lags: list[float] = []
        self.final_pass_s = 0.0
        self.audio_s = 0.0
        self.too_quiet = False
        # typer metrics
        self.first_char_at: float | None = None
        self.last_char_at: float | None = None
        self.chars = 0
        self.diverted: str | None = None
        self.hidden = False  # secure input was on when the hold began (a password field)
        self.diverted_to: str | None = None  # the app that was frontmost when typing diverted
        self.full_text: list[str] = []  # every rendered chunk, typed or not (divert clipboard copy)
        # typer thread writes: exactly what this session has put on screen, polish edits
        # included (one str, reassigned whole, so other threads read a consistent copy)
        self.screen = ""
        # every fed chunk with polish edits applied: screen plus what is still queued to
        # type. Written by the worker (feed) and the typer (edits) under plan_lock.
        self.planned = ""
        self.plan_lock = threading.Lock()
        self.drained = threading.Event()   # the typer has handled this session's end
        self.release_queued = False        # the release fix was queued at the final pass
        self.focus = None                  # focus.Focus once read (its thread may still be running)
        self.raw = False                   # Shift held: type as heard, no fixes (controller thread sets it)
        self.busy = 0                      # its token in busy.py, ended when the text is final
        # polish (pipeline): screen[:polished_upto] has been through the cleaner
        self.polished_upto = 0
        self.chunk_end: int | None = None  # a while-talking fix applies edits before this offset
        self.chunk_idle = threading.Event()  # set = no while-talking fix in flight
        self.chunk_idle.set()
        self.polish_dead = False           # a fix went wrong: no more fixes this session
        self.chunk_fails = 0               # while-talking fixes that didn't land
        self.chunk_failed_cut = -1         # retry only once a sentence after this one closes

    def finish(self, audio: np.ndarray, released_at: float) -> None:
        self.final_audio = audio
        self.released_at = released_at
        self.finished.set()

    def cancel(self) -> None:
        self._cancelled.set()

    @property
    def cancelled(self) -> bool:
        return self._cancelled.is_set()


def run_session(session, *, recorder, transcriber, typer, clock=time.monotonic,
                on_pass=lambda: None, on_final=lambda s: None) -> None:
    """Worker-thread loop for one session. Never raises past its finally: typer.end(session)
    is always called. on_final(session) runs once every word has been fed, before the end
    is queued, so the release fix can start while the last words are still being typed."""
    agree, asm = Agreement(), TextAssembler()
    seen_end = 0
    try:
        while not session.cancelled and not session.finished.is_set():
            n = recorder.available(session.rec_id)
            if n - seen_end < MIN_NEW_S * SR:
                session.finished.wait(POLL_S)
                continue
            ws = agree.window_start()
            a0 = int(ws * SR)
            audio = recorder.peek(session.rec_id, a0)
            if len(audio) == 0:
                session.finished.wait(POLL_S)
                continue
            seen_end = a0 + len(audio)
            t0 = clock()
            words = transcriber.transcribe_words(audio, offset_s=ws)
            session.pass_s.append(clock() - t0)
            on_pass()
            session.passes += 1
            if session.cancelled:
                break
            _emit(session, asm, agree.update(words, audio_end=seen_end / SR), typer, clock)
        if session.finished.is_set() and not session.cancelled:
            audio = session.final_audio
            session.audio_s = len(audio) / SR
            if not agree.committed and too_quiet(trim_silence(audio)):
                session.too_quiet = True  # keeps the silent-mic (TCC) case diagnosable
            else:
                ws = agree.window_start()
                t0 = clock()
                words = transcriber.transcribe_words(audio[int(ws * SR):], offset_s=ws)
                session.final_pass_s = clock() - t0
                on_pass()
                _emit(session, asm, agree.update(words, final=True), typer, clock)
    except BaseException:
        session.failed = True
        raise
    finally:
        try:
            on_final(session)
        except Exception:
            log.exception("on_final failed")
        typer.end(session)


def is_mark(w: Word) -> bool:
    """A held pause mark re-emitted as its own word (Agreement.update)."""
    return bool(w.text) and all(c in PAUSE_MARKS for c in w.text)


def _emit(session, asm, words, typer, clock) -> None:
    now = clock()
    for w in words:
        if not is_mark(w):
            session.commit_lags.append(now - (session.pressed_at + w.end))
    raw = asm.render(words)
    if raw:
        lead = " " if raw.startswith(" ") else ""
        text = normalize.terminal_safe(raw, getattr(session, "app_name", ""))
        if text and lead and not text.startswith(" "):
            text = lead + text
    else:
        text = ""
    if text:
        session.full_text.append(text)
        typer.feed(session, text)


def wer(ref: str, hyp: str) -> float:
    """Word-level Levenshtein distance / reference length, on norm()-ed words."""
    r = [norm(w) for w in ref.split()]
    h = [norm(w) for w in hyp.split()]
    if not r:
        return 0.0 if not h else 1.0
    prev = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        cur = [i]
        for j, hw in enumerate(h, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rw != hw)))
        prev = cur
    return prev[-1] / len(r)


def lag_stats(full_words: list[Word], committed_with_times: list[tuple[str, float]],
              release_t: float | None = None) -> tuple[float, float]:
    """(p50, p95) of commit_t - full_word.end over words matched by text. With
    release_t, only words committed before release count (the final pass isn't 'live')."""
    sm = difflib.SequenceMatcher(
        a=[w.text for w in full_words], b=[t for t, _ in committed_with_times], autojunk=False)
    lags: list[float] = []
    for blk in sm.get_matching_blocks():
        for k in range(blk.size):
            commit_t = committed_with_times[blk.b + k][1]
            if release_t is None or commit_t < release_t:
                lags.append(commit_t - full_words[blk.a + k].end)
    if not lags:
        return 0.0, 0.0
    return float(np.percentile(lags, 50)), float(np.percentile(lags, 95))


def simulate(transcriber, audio: np.ndarray, *, min_new_s=MIN_NEW_S,
             left_context_s=LEFT_CONTEXT_S, clock=time.monotonic) -> dict:
    """Offline replay at real-time pace on a VIRTUAL clock (no sleeping). A pass may
    start once min_new_s of unseen audio exists and the previous pass has finished; it
    sees audio up to its start time; its compute time is measured for real. "live" is
    the TextAssembler output joined, which is exactly what would be typed."""
    agree, asm = Agreement(left_context_s), TextAssembler()
    dur = len(audio) / SR
    t = seen = 0.0
    stamped: list[tuple[str, float]] = []
    chunks: list[str] = []
    pass_s: list[float] = []
    window_s: list[float] = []

    def commit(words: list[Word], at: float) -> None:
        stamped.extend((w.text, at) for w in words if not is_mark(w))
        chunks.append(asm.render(words))

    while True:
        t = max(t, seen + min_new_s)
        if t >= dur:
            break
        ws = agree.window_start()
        seg = audio[int(ws * SR):int(t * SR)]
        c0 = clock()
        hyp = transcriber.transcribe_words(seg, ws)
        compute = clock() - c0
        pass_s.append(compute)
        window_s.append(len(seg) / SR)
        seen = t
        t += compute
        commit(agree.update(hyp, audio_end=ws + len(seg) / SR), t)

    release_t = t = max(t, dur)
    ws = agree.window_start()
    c0 = clock()
    hyp = transcriber.transcribe_words(audio[int(ws * SR):], ws)
    compute = clock() - c0
    pass_s.append(compute)
    window_s.append(len(audio) / SR - ws)
    t += compute
    commit(agree.update(hyp, final=True), t)

    full_words = transcriber.transcribe_words(audio)
    return {
        "full": " ".join(w.text for w in full_words),
        "live": "".join(chunks),
        "words": stamped,
        "full_words": full_words,
        "release_to_final_s": t - dur,
        "release_t": release_t,
        "passes": len(pass_s),
        "pass_s": pass_s,
        "window_s": window_s,
    }
