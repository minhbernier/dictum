from pathlib import Path

import numpy as np
import pytest

from dictum.recorder import too_quiet, trim_silence
from dictum.transcriber import load_wav, write_wav

FIXTURE = Path(__file__).parent / "fixtures" / "hello.wav"


def test_wav_roundtrip(tmp_path):
    audio = (np.sin(np.linspace(0, 440 * 2 * np.pi, 16000)) * 0.5).astype(np.float32)
    path = tmp_path / "t.wav"
    write_wav(audio, 16000, str(path))
    back = load_wav(path)
    assert len(back) == len(audio)
    assert np.allclose(back, audio, atol=1e-3)


def test_trim_silence_keeps_speech():
    silence = np.zeros(8000, dtype=np.float32)
    tone = (np.sin(np.linspace(0, 440 * 2 * np.pi, 16000)) * 0.5).astype(np.float32)
    audio = np.concatenate([silence, tone, silence])
    trimmed = trim_silence(audio)
    assert len(trimmed) < len(audio)
    assert len(trimmed) >= len(tone)


def test_too_quiet():
    assert too_quiet(np.zeros(16000, dtype=np.float32))
    assert too_quiet(np.ones(1000, dtype=np.float32))  # too short
    loud = (np.sin(np.linspace(0, 440 * 2 * np.pi, 16000)) * 0.5).astype(np.float32)
    assert not too_quiet(loud)


@pytest.mark.slow
def test_parakeet_transcribes_fixture():
    from dictum.transcriber import ParakeetTranscriber

    t = ParakeetTranscriber()
    t.load()
    text = t.transcribe(load_wav(FIXTURE)).lower()
    assert "hello" in text and "test" in text, f"got: {text!r}"


@pytest.mark.slow
def test_parakeet_needs_no_ffmpeg_and_8bit_matches(monkeypatch):
    """In-memory path: works with ffmpeg off PATH; 8-bit gives the same words."""
    from dictum.transcriber import ParakeetTranscriber

    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    audio = load_wav(FIXTURE)
    t = ParakeetTranscriber(quantize_bits=8)
    t.load()
    t.touch()
    text = t.transcribe(audio).lower()
    assert "hello" in text and "test" in text, f"got: {text!r}"


def test_fluid_backend_uses_its_own_model_even_when_the_config_still_names_parakeet():
    from dictum.transcriber import FLUID_MODEL, FluidTranscriber, ParakeetTranscriber, make_transcriber

    t = make_transcriber("fluid", "mlx-community/parakeet-tdt-0.6b-v2", quantize_bits=8)
    assert isinstance(t, FluidTranscriber) and t.model_name == FLUID_MODEL and not t.clean_mode
    assert make_transcriber("fluid-clean", "x", 8).clean_mode
    assert make_transcriber("fluid", "someone/fluid-speech-pro-mlx", 8).model_name == "someone/fluid-speech-pro-mlx"
    assert type(make_transcriber("parakeet", "m", 8)) is ParakeetTranscriber


def test_each_backend_swaps_in_its_own_model_when_the_line_names_another_backends(tmp_path):
    """Fluid is the default, so someone who switches only the backend line still has Fluid's
    model on the next line. Loading it with another backend would fail or download the wrong
    weights."""
    from dictum.transcriber import FLUID_MODEL, PARAKEET_MODEL, WHISPER_MODEL, make_transcriber

    assert make_transcriber("parakeet", FLUID_MODEL, 8).model_name == PARAKEET_MODEL
    assert make_transcriber("parakeet", "mlx-community/parakeet-tdt-0.6b-v3", 8).model_name \
        == "mlx-community/parakeet-tdt-0.6b-v3"
    own = tmp_path / "fluid-finetune"
    own.mkdir()
    assert make_transcriber("parakeet", str(own), 8).model_name == str(own)   # a local folder is kept
    assert make_transcriber("whispercpp", FLUID_MODEL, 8).model_name == WHISPER_MODEL
    assert make_transcriber("whispercpp", PARAKEET_MODEL, 8).model_name == WHISPER_MODEL
    assert make_transcriber("whispercpp", "small.en", 8).model_name == "small.en"


def test_fluid_never_asks_for_weights_its_repository_does_not_have(monkeypatch):
    from dictum import transcriber as tr
    from dictum.vendor import fluid_speech_mlx as fluid

    asked = []
    monkeypatch.setattr(fluid, "load", lambda name, *, bits, clean_mode: asked.append(bits))
    for bits in (8, 0, 4):
        tr.FluidTranscriber(quantize_bits=bits)._load_model()
    assert asked == [8, None, 8]        # only model.8bit.safetensors and model.safetensors exist


def test_live_typing_gets_timed_words_from_fluid_speech_pro(monkeypatch):
    from dictum import transcriber as tr
    from dictum.vendor import fluid_speech_mlx as fluid

    class Tok:
        def __init__(self, text, start, duration):
            self.text, self.start, self.duration = text, start, duration

    class Model:
        preprocessor_config = None

        def generate(self, mel):
            sentence = type("S", (), {"tokens": [Tok(" Hello", 0.0, 0.3), Tok(" wor", 0.4, 0.1),
                                                 Tok("ld.", 0.5, 0.2)]})
            return [type("R", (), {"sentences": [sentence]})]

    monkeypatch.setattr(fluid, "log_mel", lambda audio, cfg: audio)
    t = tr.FluidTranscriber()
    t._model = Model()
    words = t.transcribe_words(np.zeros(16000, dtype=np.float32), offset_s=2.0)
    assert [(w.text, w.start) for w in words] == [("Hello", 2.0), ("world.", 2.4)]


def test_a_subclass_supplies_the_model_through_the_load_hook(monkeypatch):
    from dictum import transcriber as tr

    class Model:
        def parameters(self):
            return {}

    class Custom(tr.ParakeetTranscriber):
        def _load_model(self):
            return Model()

    touched = []
    monkeypatch.setattr(Custom, "touch", lambda self: touched.append(True))
    c = Custom("anything")
    c.load()
    assert isinstance(c._model, Model) and touched == [True]


# ---- a terminal run must not ask huggingface.co about a model that is already on this Mac ----

def _cache_model(monkeypatch, tmp_path, files=("config.json", "model.8bit.safetensors")):
    from huggingface_hub import constants as hf

    monkeypatch.setattr(hf, "HF_HUB_OFFLINE", False)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    from dictum import appdata

    monkeypatch.setattr(appdata, "downloaded", lambda backend, model, bits: True if files else False)
    return hf


def test_a_downloaded_model_loads_with_the_hub_set_offline(monkeypatch, tmp_path):
    from dictum.transcriber import FluidTranscriber

    hf = _cache_model(monkeypatch, tmp_path)
    seen = []
    t = FluidTranscriber("some/repo")
    monkeypatch.setattr(t, "_load_model", lambda: seen.append(hf.HF_HUB_OFFLINE) or type(
        "M", (), {"parameters": lambda self: {}})())
    monkeypatch.setattr(t, "touch", lambda: None)
    t.load()
    assert seen == [True]
    import os
    assert os.environ.get("HF_HUB_OFFLINE") == "1"
    monkeypatch.delenv("HF_HUB_OFFLINE")


def test_a_missing_model_stays_online_so_warmup_can_download_it(monkeypatch, tmp_path):
    from dictum import appdata

    from huggingface_hub import constants as hf

    monkeypatch.setattr(hf, "HF_HUB_OFFLINE", False)
    monkeypatch.setattr(appdata, "downloaded", lambda backend, model, bits: False)
    assert appdata.stay_offline("fluid", "some/repo", 8) is False
    assert hf.HF_HUB_OFFLINE is False


def test_a_backend_that_cannot_tell_if_it_is_downloaded_is_left_alone(monkeypatch):
    from dictum import appdata

    from huggingface_hub import constants as hf

    monkeypatch.setattr(hf, "HF_HUB_OFFLINE", False)
    monkeypatch.setattr(appdata, "downloaded", lambda backend, model, bits: None)
    assert appdata.stay_offline("whispercpp", "base", 8) is False and hf.HF_HUB_OFFLINE is False
