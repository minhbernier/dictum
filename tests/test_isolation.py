"""conftest.py moves every file Dictum reads or writes into the test's own folder and pins this
Mac's live state. These check that it does, path by path, so a new data path that conftest
misses fails here instead of reading (or writing) someone's real files."""
from pathlib import Path

from dictum import config, focus, history, injector, localclean, maxclean, meetings, onboarding, spool, update
from dictum.config import Config
from dictum.textrules import Snippets


def inside(path, folder: Path) -> bool:
    return Path(path).resolve().is_relative_to(folder.resolve())


def test_every_data_path_is_inside_the_tests_own_folder(tmp_path):
    cfg = Config()
    paths = {
        "config file": config.CONFIG_PATH,
        "api key": config.KEY_PATH,
        "log (stats, menu digest)": config.LOG_PATH,
        "dictionary": cfg.dictionary_file(),
        "cleanup instructions": cfg.instructions_file(),
        "snippets": Snippets().path,
        "globe-key marker": onboarding._marker(),
        "history (and dictum history)": history.History(keep_audio=0).folder,
        "crash spool": spool.Spool(threaded=False).folder,
        "meetings": meetings.MEETINGS_DIR,
        "Claude session folders": maxclean.MaxCleaner(size=1)._data_dir,
        "model handover note": localclean.HANDOVER_PATH,
        "editor workspaces": focus.APP_SUPPORT,
        "dictum update's checkout": update.repo_root(),
    }
    outside = {name: str(p) for name, p in paths.items() if not inside(p, tmp_path)}
    assert outside == {}


def test_the_defaults_a_user_sees_are_unchanged():
    # Only where the files are looked for moves in tests; the config file still names them by "~".
    cfg = Config()
    assert cfg.dictionary_path == "~/.config/dictum/dictionary.txt"
    assert cfg.instructions_path == "~/.config/dictum/instructions.md"
    assert Config(dictionary_path="~/notes/words.txt").dictionary_file() == Path("~/notes/words.txt").expanduser()


def test_the_model_cache_and_its_network_are_out_of_reach(tmp_path):
    from huggingface_hub import constants, try_to_load_from_cache

    assert inside(constants.HF_HUB_CACHE, tmp_path) and constants.HF_HUB_OFFLINE is True
    assert try_to_load_from_cache("FluidVoice-Labs/fluid-speech-pro-mlx", "config.json") is None


def test_dictum_update_never_finds_the_real_checkout():
    assert update.check(update.repo_root()).kind == "not_git"


def test_this_macs_secure_input_never_decides_a_result():
    # A password dialog anywhere on the Mac turns secure input on; tests start with it off.
    assert injector.secure_input_active() is False
