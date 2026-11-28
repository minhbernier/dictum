from dictum.audiomute import OutputMute


def make(already_muted="false"):
    calls = []

    def run(script):
        calls.append(script)
        return already_muted if "get volume" in script else ""

    return OutputMute(run=run, delay_s=0, sleep=lambda s: None), calls


def test_mutes_then_restores():
    m, calls = make()
    m._wanted = True
    m._mute()
    m.restore_now()
    assert calls[-2:] == ["set volume output muted true", "set volume output muted false"]


def test_leaves_audio_alone_if_it_was_already_muted():
    m, calls = make("true")
    m._wanted = True
    m._mute()
    m.restore_now()
    assert not any(c.startswith("set volume") for c in calls)


def test_a_release_before_the_delay_ends_never_mutes():
    m, calls = make()
    m._wanted = False
    m._mute()
    assert calls == []
