"""STT backends behind a small Protocol. Audio stays in memory end to end:
float32 mono 16 kHz numpy in, text out — no temp WAV, no ffmpeg subprocess."""

from __future__ import annotations

import logging
import wave
from pathlib import Path
from typing import Protocol

import numpy as np

from .config import FLUID_MODEL, PARAKEET_MODEL, WHISPER_MODEL, speech_model
from .recorder import SAMPLE_RATE

log = logging.getLogger(__name__)


class Transcriber(Protocol):
    def load(self) -> None: ...
    def touch(self) -> None: ...
    def transcribe(self, audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> str: ...

    # Optional (ParakeetTranscriber and FluidTranscriber): timestamped words for live typing.
    # Backends without it (whispercpp) make live mode unavailable; the pipeline
    # checks hasattr(transcriber, "transcribe_words").
    # def transcribe_words(self, audio, offset_s: float = 0.0) -> list[live.Word]


def write_wav(audio: np.ndarray, sample_rate: int, path: str) -> None:
    pcm = np.clip(audio, -1.0, 1.0)
    pcm = (pcm * 32767).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm.tobytes())


MLX_CACHE_LIMIT_BYTES = 256 * 2**20


class ParakeetTranscriber:
    def __init__(self, model_name: str = PARAKEET_MODEL, quantize_bits: int = 8) -> None:
        self.model_name = model_name
        # 8-bit Linear weights: 1.24 GB -> 0.74 GB, identical transcripts on the
        # test clips, and faster. Less to page back in from swap on an 8 GB Mac.
        self.quantize_bits = quantize_bits
        self._model = None

    def load(self) -> None:
        if self._model is not None:
            return
        import mlx.core as mx

        from .appdata import stay_offline
        stay_offline(self._backend(), self.model_name, self.quantize_bits)

        # Live typing re-transcribes a window whose length differs on every
        # pass, so MLX's buffer cache keeps a freed copy of every size it has
        # seen: measured 2026-10-18, one 25 s dictation grew the process from
        # 1.7 GB to 3.4 GB and it never came back down. Capping the cache held
        # the same clip at 1.5 GB with identical words and faster passes.
        mx.set_cache_limit(MLX_CACHE_LIMIT_BYTES)
        model = self._load_model()
        mx.eval(model.parameters())
        mx.clear_cache()  # drop the bf16 copies the quantize pass replaced
        self._model = model
        # Warm-up compiles the Metal kernels so the first real dictation isn't
        # several seconds slower.
        self.touch()

    def _backend(self) -> str:
        return "parakeet"

    def _load_model(self):
        """The model, quantized. A subclass with its own loader overrides this."""
        from mlx import nn
        from parakeet_mlx import from_pretrained

        model = from_pretrained(self.model_name)
        if self.quantize_bits:
            nn.quantize(
                model, group_size=64, bits=self.quantize_bits,
                class_predicate=lambda _p, m: isinstance(m, nn.Linear)
                and m.weight.shape[-1] % 64 == 0,
            )
        return model

    def touch(self) -> None:
        """Run a tiny inference. Every weight is read, so pages the OS swapped
        out while dictum sat idle come back now instead of on the next dictation."""
        if self._model is None:
            return
        self._run(np.zeros(SAMPLE_RATE // 2, dtype=np.float32))

    def transcribe(self, audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> str:
        if self._model is None:
            self.load()
        if sample_rate != self._model.preprocessor_config.sample_rate:
            raise ValueError(f"expected {self._model.preprocessor_config.sample_rate} Hz audio, got {sample_rate}")
        return self._run(audio)

    def _run(self, audio: np.ndarray) -> str:
        return self._generate(audio).text.strip()

    def _generate(self, audio: np.ndarray):
        import mlx.core as mx
        from parakeet_mlx.audio import get_logmel

        # float32, matching what parakeet's own ffmpeg loader hands get_logmel
        mel = get_logmel(mx.array(audio, dtype=mx.float32), self._model.preprocessor_config)
        return self._model.generate(mel)[0]

    def transcribe_words(self, audio: np.ndarray, offset_s: float = 0.0) -> list:
        """Timestamped words for live typing (absolute times: offset_s added)."""
        from .live import words_from_tokens

        if self._model is None:
            self.load()
        if len(audio) < SAMPLE_RATE // 10:
            return []
        result = self._generate(audio)
        tokens = [t for s in result.sentences for t in s.tokens]
        return words_from_tokens(tokens, offset_s)


class WhisperCppTranscriber:
    """Optional multilingual fallback: uv sync --extra whisper"""

    def __init__(self, model_name: str = WHISPER_MODEL) -> None:
        self.model_name = model_name
        self._model = None

    def load(self) -> None:
        if self._model is not None:
            return
        from pywhispercpp.model import Model

        self._model = Model(self.model_name)

    def touch(self) -> None:
        if self._model is not None:
            self._model.transcribe(np.zeros(SAMPLE_RATE // 2, dtype=np.float32))

    def transcribe(self, audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> str:
        if self._model is None:
            self.load()
        segments = self._model.transcribe(audio.astype(np.float32))
        return " ".join(s.text.strip() for s in segments).strip()


class FluidTranscriber(ParakeetTranscriber):
    """Fluid Speech Pro by FluidVoice (CC BY 4.0; built on NVIDIA Parakeet TDT 0.6B v3 and
    Moondream Parakeet Ultra): the same TDT model class with one extra encoder block, 25
    languages detected automatically. Its weights ship already quantized and it was scored
    with NeMo's audio features, so both come from its own loader (vendor/fluid_speech_mlx.py).
    clean_mode adds its adapter that drops fillers and repeated words in the model itself."""

    def __init__(self, model_name: str = FLUID_MODEL, quantize_bits: int = 8, clean_mode: bool = False) -> None:
        super().__init__(model_name, quantize_bits=quantize_bits)
        self.clean_mode = clean_mode

    def _backend(self) -> str:
        return "fluid-clean" if self.clean_mode else "fluid"

    def _load_model(self):
        from .vendor import fluid_speech_mlx as fluid

        bits = self.quantize_bits
        if bits not in (0, 8) and not Path(self.model_name).is_dir():
            # its repository has 8-bit and full weights only: any other width would not download
            log.warning("fluid: quantize_bits=%s has no weights to download, using 8", bits)
            bits = 8
        return fluid.load(self.model_name, bits=bits or None, clean_mode=self.clean_mode)

    def _generate(self, audio: np.ndarray):
        from .vendor import fluid_speech_mlx as fluid

        if len(audio) < SAMPLE_RATE // 10:     # its feature scaling divides by frames - 1
            audio = np.pad(audio, (0, SAMPLE_RATE // 10 - len(audio)))
        return self._model.generate(fluid.log_mel(audio, self._model.preprocessor_config))[0]


def make_transcriber(backend: str, model: str, quantize_bits: int = 8, *, helper: str = "",
                     locale: str = "", strict: bool = False) -> Transcriber:
    if backend == "parakeet-ane":       # opt-in, through the dictum-asr helper (asrhelper.py)
        from .asrhelper import ANE_MODEL, ANE_MODELS, AneTranscriber
        name = model.lower()
        return AneTranscriber(name if name in ANE_MODELS else ANE_MODEL, helper, strict=strict)
    if backend == "apple":              # opt-in, macOS 26 only; the locale rides in [stt] locale
        from .asrhelper import AppleTranscriber
        return AppleTranscriber(locale, helper, strict=strict)
    name = speech_model(backend, model)      # the model line may name another backend's model
    if backend == "parakeet":
        return ParakeetTranscriber(name, quantize_bits=quantize_bits)
    if backend in ("fluid", "fluid-clean"):
        return FluidTranscriber(name, quantize_bits=quantize_bits, clean_mode=backend == "fluid-clean")
    if backend == "whispercpp":
        return WhisperCppTranscriber(name)
    raise ValueError(f"unknown stt backend {backend!r}")


def load_wav(path: str | Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        assert w.getnchannels() == 1 and w.getframerate() == SAMPLE_RATE, \
            f"fixture must be {SAMPLE_RATE}Hz mono"
        frames = w.readframes(w.getnframes())
    return np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32767.0
