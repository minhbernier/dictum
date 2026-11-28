"""Paste mode in parts. While the key is held, the speech so far is transcribed every second
or so. Each time a finished sentence or two lie behind the speaker, they are cut off and
cleaned in the background. On release the whole recording is still transcribed in one piece,
so the words never depend on where it was cut; a part whose words that transcript repeats
exactly keeps the cleanup it already had, and only the rest is cleaned then. The same passes
give the on-screen pill its words.

Why: cleanup is most of the wait after release and grows with length (measured 2026-11-21
on the author's recordings: 0.3-0.5 s for under 10 s of speech, 1.2-1.9 s past 30 s), while
transcribing the whole recording takes 0.1-0.7 s. Replaying 37 recordings showed what a cut
must not do: transcribing the last stretch on its own changed a word in every recording that
had a cut, and a part that stopped mid-sentence lost its unfinished clause to the cleanup
model, which takes it for a false start. Hence the whole-recording transcript on release,
and cuts only at a sentence end.

A cut is made only:
  - after a sentence end the model still writes once it has heard a few words past it (a
    window that stops at a pause gets a full stop that may not be there once speech resumes);
  - where the pass before agrees on every word of the part;
  - at a real pause in the audio: the speech model's word timings run straight through a
    pause (87% of the author's sentence ends showed no gap at all), so the pause is found
    from the sound level instead;
  - never right before words that take the last sentence back ("Actually, Wednesday.").
Pure logic and the session object: no Quartz, no model imports."""

from __future__ import annotations

import logging
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from .live import ABBREVIATIONS, PAUSE_MARKS, Word
from .normalize import corrects_itself, strip_fillers
from .polish import takes_back

log = logging.getLogger("dictum")

SR = 16000
MIN_NEW_S = 0.7        # unseen audio needed before another pass
DUTY = 2.0             # ...and this many times the last pass's own time, so passes never pile up
MIN_PART_WORDS = 8     # fewer words give the cleanup model too little to go on
MIN_OPEN_WORDS = 3     # words heard past a sentence end before the cut there is trusted
# A pause: at least MIN_PAUSE_S of 20 ms frames quieter than PAUSE_RATIO x the speech level
# (the loud end of the window). On the author's recordings this found 56% of sentence ends,
# against 11% for a gap in the word timings.
PAUSE_RATIO = 0.2
MIN_PAUSE_S = 0.10
FRAME, HOP = 320, 160  # 20 ms frames every 10 ms
MAX_WINDOW_S = 30.0    # this long since the last cut with no sentence end to cut at: stop trying
CAPTION_S = 12.0       # ...and from then on, passes hear only this much, for the pill's words
GONE_GRACE_S = 5.0     # stopped but no release arrived (normally milliseconds): stop waiting
POLL_S = 0.03
WAIT_PARTS_S = 4.0     # on release, the longest the paste waits for the part being cleaned (one cleanup's time)
_CLOSERS = "\"')]"
_EDGE = "\"'()[]{}<>.,!?;:¿¡«»“”‘’—–-…*_~`"   # stripped from a word's ends before words are compared


_SIGNED = re.compile(r"^[\"'(\[{<«“‘]*([-+−–]?[$€£¥]?\.?)\d")


def word_key(token: str) -> str:
    """A word as compared between passes and transcripts: lower case, no marks around it. A
    token with no letter or digit in it ("—", "...") is not a word and keys to "". A number
    keeps its sign: "-5" is not "5"."""
    key = token.lower().strip(_EDGE)
    if not any(c.isalnum() for c in key):
        return ""
    sign = _SIGNED.match(token)
    if not sign or not sign.group(1):
        return key
    lead = sign.group(1).replace("−", "-").replace("–", "-")
    return lead + key.lstrip("+-−–$€£¥.")


@dataclass
class Part:
    raw: str                    # as heard while talking
    text: str | None = None     # cleaned; None until its cleanup has returned (or if it failed)
    tier: str = ""
    done: threading.Event = field(default_factory=threading.Event)


def ends_sentence(word: str) -> bool:
    """A word that closes a sentence: "store." "why?" 'done."' but not "Dr." "U.S." "so..."
    and not a number with a full stop ("15." is a German ordinal in "den 15. Dezember")."""
    bare = word.rstrip(_CLOSERS)
    if len(bare) < 2 or bare[-1] not in ".?!" or bare.endswith(("..", "…")):
        return False
    stem = bare[:-1]
    if stem[-1] in ".?!" + PAUSE_MARKS:
        return False
    if bare[-1] == "." and stem.isdigit():
        return False
    return not (bare[-1] == "." and ("." in stem or stem in ABBREVIATIONS or len(stem) == 1))


def _starts_sentence(word: str) -> bool:
    first = word.lstrip("\"'([¿¡")[:1]
    return first.isupper() or first.isdigit()


# The same cues in the other languages the speech model writes most (es, fr, de, pt, it).
_CORRECTS_OTHER = re.compile(
    r"\b(?:perd[oó]n|quise decir|mejor dicho|no,? espera|digo|pardon|je veux dire|plut[oô]t|"
    r"non,? attends|nein,? warte|ich meine|besser gesagt|lieber|desculpa|quer dizer|ou melhor|"
    r"n[aã]o,? espera|scusa|volevo dire|anzi|cio[eè]|no,? aspetta)\b", re.IGNORECASE)


# A sentence that opens with a bare "no" or "wait", in any of those languages, or with one after
# an interjection ("Oh wait,", "Well no,").
_OPENS_WITH_CUE = re.compile(
    r"^\W*(?:(?:oh|ah|okay|ok|well|hmm|so)[,\s]+)?"
    r"(?:no|nope|wait|non|nein|nee|n[aã]o|attends|espera|aspetta|warte)[,.!]", re.IGNORECASE)


def corrects_last(opening: str) -> bool:
    """The next words take back or restate what came just before: "Actually, Wednesday.",
    "No wait, make it three", "Uh, sorry, I meant Dave", "Oh wait, Wednesday", "Nein, am
    Mittwoch", "Perdón, quise decir...". Judged on the first few words with fillers removed, and
    on the side of caution."""
    head = " ".join(strip_fillers(opening).split()[:5])
    return (takes_back(head) or corrects_itself(head) or _CORRECTS_OTHER.search(head) is not None
            or _OPENS_WITH_CUE.match(head) is not None)


_SHORT_END = re.compile(r"^[\"'(\[]*[-+$€£¥]?[\w.,]{1,12}[.?!][\"')\]]*$")


def restarts(opening: str, min_open: int = MIN_OPEN_WORDS) -> bool:
    """The words after a sentence end belong with it: a correction, or a sentence of one or two
    words, which is usually a restatement ("...on Tuesday. Wednesday. And...", "...40 people.
    45. So..."). Nothing is cut, and no cleaned part is kept, right before such words. Used when
    cutting and on release. Unlike a cut point, here a number or letter with a full stop counts
    as a possible sentence end: missing one splits a correction, counting one only costs a cut."""
    words = strip_fillers(opening).split()
    return corrects_last(opening) or any(ends_sentence(t) or _SHORT_END.match(t) is not None
                                         for t in words[:min_open - 1])


def frame_levels(audio: np.ndarray) -> np.ndarray:
    """RMS of each 20 ms frame, every 10 ms."""
    if len(audio) < FRAME:
        return np.zeros(0, dtype=np.float32)
    n = 1 + (len(audio) - FRAME) // HOP
    idx = np.arange(FRAME)[None, :] + HOP * np.arange(n)[:, None]
    return np.sqrt(np.mean(audio[idx] ** 2, axis=1))


def pause_finder(audio: np.ndarray, offset_s: float) -> Callable[[float, float], float | None]:
    """For a pass's audio (starting offset_s into the recording): a function (lo, hi) -> the
    middle of the latest real pause between those two times, or None."""
    levels = frame_levels(audio)
    if not len(levels):
        return lambda lo, hi: None
    quiet = levels < PAUSE_RATIO * float(np.percentile(levels, 90))
    centres = offset_s + (np.arange(len(levels)) * HOP + FRAME / 2) / SR
    need = max(1, round(MIN_PAUSE_S * SR / HOP))

    def find(lo: float, hi: float) -> float | None:
        best = None
        run_start = None
        for k in range(int(np.searchsorted(centres, lo)), int(np.searchsorted(centres, hi))):
            if quiet[k]:
                run_start = k if run_start is None else run_start
                if k - run_start + 1 >= need:
                    best = (run_start, k)       # keep extending: the latest qualifying run wins
            else:
                run_start = None
        if best is None:
            return None
        return float((centres[best[0]] + centres[best[1]]) / 2)

    return find


def split_point(words: list[Word], prev: list[str], pause: Callable[[float, float], float | None], *,
                min_words: int = MIN_PART_WORDS, min_open: int = MIN_OPEN_WORDS) -> tuple[int, float] | None:
    """(index of the last word of the part to cut off now, where in the recording to cut), or
    None. words = this pass's hypothesis for everything since the last cut; prev = the pass
    before it, as text; pause(lo, hi) finds a real pause between two times."""
    texts = [w.text for w in words]
    agreed = [word_key(x) for x in prev]
    for i in range(len(words) - 1 - min_open, min_words - 2, -1):
        if not (ends_sentence(texts[i]) and _starts_sentence(texts[i + 1])):
            continue
        if len(agreed) <= i or [word_key(x) for x in texts[:i + 1]] != agreed[:i + 1]:
            continue        # the pass before heard these words differently: wait for them to settle
        opening = " ".join(texts[i + 1:i + 6])
        if len(strip_fillers(opening).split()) < min_open:
            continue        # only fillers heard past it so far: too soon to tell what comes next
        if restarts(opening, min_open):
            continue
        at = pause((words[i].start + words[i].end) / 2, words[i + 1].start + 0.02)
        if at is not None:
            return i, at
    return None


def _tokens(text: str) -> list[str]:
    return text.split()


def match_parts(whole: str, parts: list[str]) -> list[int]:
    """How far the whole-recording transcript repeats the parts word for word: the token index
    in `whole` just after each part that matches, in order, stopping at the first that does
    not. Case and punctuation around a word don't count; the words do."""
    tokens = _tokens(whole)
    keyed = [(i, k) for i, k in ((i, word_key(t)) for i, t in enumerate(tokens)) if k]
    pos = 0                       # index into keyed
    ends: list[int] = []
    for part in parts:
        want = [k for k in (word_key(t) for t in _tokens(part)) if k]
        got = [k for _i, k in keyed[pos:pos + len(want)]]
        if not want or got != want:
            break
        pos += len(want)
        ends.append(keyed[pos - 1][0] + 1)
    return ends


def rest_after(whole: str, end: int) -> str:
    """The whole-recording transcript from token `end` on, as heard (punctuation kept)."""
    return " ".join(_tokens(whole)[end:])


def plan_reuse(whole: str, raws: list[str], usable: list[bool]) -> tuple[int, str]:
    """On release: (how many leading parts keep their cleanup, the rest of `whole` to clean).
    A part is kept only if the whole-recording transcript repeats it word for word, its
    cleanup is usable, every part before it is kept, and the words after it don't restart or
    correct it (if they do, it is cleaned again together with them). The app and the replay
    in `dictum eval parts` both decide here."""
    ends = match_parts(whole, raws)
    k = 0
    while k < len(ends) and k < len(usable) and usable[k]:
        k += 1
    for j in range(1, k + 1):
        opening = rest_after(whole, ends[j - 1])
        if (opening and restarts(opening)) or (j < k and restarts(raws[j])):
            k = j - 1
            break
    return k, rest_after(whole, ends[k - 1] if k else 0)


_END_MARK = re.compile(r"[.?!…]+[\"'’”)\]]*$")


def with_end_mark(raw: str, cleaned: str) -> str:
    """A part's cleaned text with the sentence end its raw text had. The cleanup reads each part
    as a whole message, and a casual chat style says to drop the full stop at the end of a
    message, which would run the parts together ("...get milk Then maybe...")."""
    text = cleaned.rstrip()
    mark = _END_MARK.search(raw.rstrip())
    if not text or mark is None or _END_MARK.search(text) or text[-1] in ",;:—–-/":
        return text
    return text + mark.group(0).rstrip("\"'’”)]")

class PasteSession:
    """One hold of the key in paste mode. The controller thread begins and finishes it, the
    worker thread runs the passes, and its own thread cleans the parts in order."""

    def __init__(self, rec_id: int, pressed_at: float, app_name: str = "unknown",
                 focus_box: dict | None = None, *, split: bool = True) -> None:
        self.rec_id = rec_id
        self.pressed_at = pressed_at
        self.app_name = app_name            # frontmost when the key went down
        self.focus_box = focus_box if focus_box is not None else {}
        self.split = split                  # False: passes for the pill only, nothing is cut
        self.finished = threading.Event()   # released: job and audio are set
        self.job = None                     # pipeline.Job, once released
        self.closed = False                 # ended without a release (Esc), or done
        self.cut = 0                        # samples; the audio before this is in parts
        self.parts: list[Part] = []
        self.heard = ""                     # the newest hypothesis since the cut, for the pill
        self.hidden = False                 # a password field: never shown
        self.passes = 0
        self.pass_s: list[float] = []
        self.cut_at: list[float] = []       # seconds into the recording of each cut
        self._lock = threading.Lock()
        self._clean: Callable[[str, str], tuple[str, str]] | None = None
        self._q: list[tuple[Part, str]] = []
        self._wake = threading.Condition(self._lock)
        self._thread: threading.Thread | None = None

    # ---- controller thread

    def finish(self, job) -> bool:
        """The key was released. False when the session already ended on its own, in which
        case the caller queues the job the ordinary way."""
        with self._lock:
            if self.closed:
                return False
            self.job = job
            self.finished.set()
            return True

    # ---- main thread

    def preview(self) -> str:
        with self._lock:
            shown = " ".join(x for x in (*(p.raw for p in self.parts), self.heard) if x)
        return "" if self.hidden else shown     # read last: once hidden, never shown

    def set_heard(self, heard: str) -> None:
        with self._lock:
            self.heard = heard

    # ---- worker thread

    def give_up(self) -> bool:
        """No release came. True when the session is now closed; False when the release
        arrived in the meantime."""
        with self._lock:
            if self.finished.is_set():
                return False
            self.closed = True
            self._discard_queue()
            self._wake.notify_all()
            return True

    def drop_parts(self) -> None:
        """Forget the cuts: the whole recording is cleaned in one piece on release."""
        with self._lock:
            self.parts, self.cut = [], 0
            self._discard_queue()

    def add_part(self, raw: str, heard: str | None = None) -> Part:
        """A part cut off; `heard` = what is now left after it (set in the same step, so the pill
        never shows the part twice)."""
        part = Part(raw)
        with self._lock:
            before = " ".join(p.raw for p in self.parts)
            self.parts.append(part)
            if heard is not None:
                self.heard = heard
            if self._clean is None or self.closed:
                part.done.set()             # nothing to clean with: it will not be reused
                return part
            self._q.append((part, before))
            if self._thread is None:
                self._thread = threading.Thread(target=self._clean_loop, name="dictum-parts", daemon=True)
                self._thread.start()
            self._wake.notify_all()
        return part

    def stop_cleaning(self) -> None:
        """Shift went down: this dictation is pasted as heard, so no more parts go to a model.
        Parts waiting are dropped and none is cut from now on; one already being cleaned
        finishes (a request in flight cannot be taken back) and is never used."""
        with self._lock:
            self.split = False
            self._clean = None
            self._discard_queue()

    def close(self) -> None:
        with self._lock:
            self.closed = True
            self._discard_queue()
            self._wake.notify_all()

    def _discard_queue(self) -> None:
        """Parts not yet cleaned will not be: nobody may wait on them for nothing."""
        for part, _before in self._q:
            part.done.set()
        self._q = []

    def _clean_loop(self) -> None:
        while True:
            with self._lock:
                while not self._q and not self.closed:
                    self._wake.wait()
                if self.closed:           # cancelled, or released and past use: clean nothing more
                    self._discard_queue()
                    return
                part, before = self._q.pop(0)
                clean = self._clean
            try:
                if clean is not None:
                    part.text, part.tier = clean(part.raw, before)
            except Exception:
                log.exception("cleaning a part failed")
            finally:
                part.done.set()


def _text(words: list[Word]) -> str:
    return " ".join(w.text for w in words)


def take_pass(session: PasteSession, words: list[Word], prev: list[str],
              pause: Callable[[float, float], float | None]) -> list[str]:
    """Apply one pass's words (everything heard since the last cut): cut a finished part off
    when it is safe, and update what the pill shows. Returns what the next pass is compared
    with. The app's loop and the replay in simulate() both go through here."""
    found = split_point(words, prev, pause) if session.split else None
    if found is None:
        session.set_heard(_text(words))
        return [w.text for w in words]
    i, cut_s = found
    session.cut = int(cut_s * SR)
    session.cut_at.append(cut_s)
    session.add_part(_text(words[:i + 1]), heard=_text(words[i + 1:]))
    return [w.text for w in words[i + 1:]]


def window_for(session: PasteSession, n: int) -> int:
    """Where this pass's audio starts. A long stretch with no sentence end to cut at stops the
    cutting, so passes stay short; from then on they hear only the newest CAPTION_S."""
    if session.split and n - session.cut > MAX_WINDOW_S * SR:
        session.split = False
        log.info("paste session: %.0f s with no place to cut; the rest is cleaned on release", MAX_WINDOW_S)
    return session.cut if session.split else max(session.cut, n - int(CAPTION_S * SR))


def run(session: PasteSession, *, recorder, transcriber, clean=None,
        clock: Callable[[], float] = time.monotonic, on_pass: Callable[[], None] = lambda: None,
        hidden: Callable[[], bool] = lambda: False, poll_s: float = POLL_S,
        raw: Callable[[], bool] = lambda: False) -> None:
    """Worker-thread loop for one session: returns once the key is released (session.job is
    set) or the recording was cancelled (session.closed). Never raises: a failed pass only
    means the whole recording is cleaned in one piece."""
    session._clean = clean
    seen = 0
    need = MIN_NEW_S
    prev: list[str] = []
    gone_since: float | None = None
    broken = False
    while not session.finished.is_set():
        if raw() and session._clean is not None:    # Shift is down (paste as heard): stop sending parts
            session.stop_cleaning()
        if not recorder.recording(session.rec_id):
            # Stopped. A release sets finished within milliseconds; Esc throws the audio away.
            if recorder.discarded(session.rec_id) and session.give_up():
                return
            gone_since = clock() if gone_since is None else gone_since
            if clock() - gone_since >= GONE_GRACE_S and session.give_up():
                return
            session.finished.wait(poll_s)
            continue
        n = recorder.available(session.rec_id)
        # broken: a pass failed. Pill-only passes in a password field: nothing could be shown.
        if broken or (not session.split and session.hidden) or n - seen < need * SR:
            session.finished.wait(poll_s)
            continue
        try:
            start = window_for(session, n)
            audio = recorder.peek(session.rec_id, start)
            if len(audio) == 0:
                session.finished.wait(poll_s)
                continue
            seen = start + len(audio)
            t0 = clock()
            words = transcriber.transcribe_words(audio, offset_s=start / SR)
            took = clock() - t0
            on_pass()
            session.passes += 1
            session.pass_s.append(took)
            need = max(MIN_NEW_S, DUTY * took)
            if session.finished.is_set():
                break               # released during the pass: its words are already stale
            # Once a recording has been typed into a password field, it stays private: no
            # words in the pill and no cloud cleanup, even after focus moves on.
            session.hidden = session.hidden or hidden()
            if raw():
                session.stop_cleaning()     # Shift went down during the pass: no part from it
            prev = take_pass(session, words, prev, pause_finder(audio, start / SR))
        except Exception:
            log.exception("a pass while talking failed; this dictation is cleaned in one piece")
            session.drop_parts()
            session.set_heard("")
            broken = True


def simulate(transcriber, audio: np.ndarray, clock: Callable[[], float] = time.perf_counter) -> dict:
    """Replay one recording at speaking pace on a virtual clock, as run() and the release in
    pipeline would handle it: a pass starts once MIN_NEW_S of unheard audio exists and the
    last pass has finished (and DUTY allows), and hears the audio up to its start; a pass
    still running at release is waited for. Model time is measured for real. Nothing is
    cleaned here; the caller times cleanup itself.

    Returns the parts (raw text and the virtual time each was cut off), the whole-recording
    transcript and how many parts it repeats word for word, the rest to clean on release, and
    timings."""
    from .recorder import trim_silence

    session = PasteSession(0, 0.0)
    dur = len(audio) / SR
    busy_until = 0.0    # virtual time the last pass finished
    seen = 0.0          # audio heard by the last pass, in seconds
    need = MIN_NEW_S
    prev: list[str] = []
    cut_times: list[float] = []
    passes = []
    while True:
        start_t = max(busy_until, seen + need)
        if start_t >= dur:
            break
        n = int(start_t * SR)
        start = window_for(session, n)
        seg = audio[start:n]
        c0 = clock()
        words = transcriber.transcribe_words(seg, offset_s=start / SR)
        took = clock() - c0
        passes.append(took)
        seen = start_t
        busy_until = start_t + took
        need = max(MIN_NEW_S, DUTY * took)
        if busy_until > dur:
            break               # released during this pass: run() drops its words too
        before = len(session.parts)
        prev = take_pass(session, words, prev, pause_finder(seg, start / SR))
        if len(session.parts) > before:
            cut_times.append(busy_until)
    released = max(dur, busy_until)
    c0 = clock()
    whole = transcriber.transcribe(trim_silence(audio))
    whole_stt = clock() - c0
    raws = [p.raw for p in session.parts]
    reused, rest = plan_reuse(whole, raws, [True] * len(raws))   # as if every cleanup came back in time
    return {
        "seconds": round(dur, 2), "parts": raws, "cut_times": [round(x, 3) for x in cut_times],
        "cut_at": [round(x, 3) for x in session.cut_at], "reused": reused, "rest": rest,
        "whole": whole, "released_at": round(released, 3), "late_s": round(released - dur, 3),
        "passes": len(passes), "pass_p50": round(sorted(passes)[len(passes) // 2], 3) if passes else 0.0,
        "pass_max": round(max(passes), 3) if passes else 0.0, "whole_stt_s": round(whole_stt, 3),
        "gave_up": not session.split,
    }
