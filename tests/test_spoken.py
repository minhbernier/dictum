"""The formatting rules in dictum.spoken. Every rule has inputs that must change and inputs
that must not; every rule is idempotent."""
import json

import pytest

from dictum import spoken
from dictum.spoken import Rules

ALL = Rules(*(True,) * len(spoken.RULE_NAMES))


def only(name):
    return Rules(**{name: True})


def sym(text):
    return spoken.write_symbols(text)


# ---- 1. money, percent, decimals

@pytest.mark.parametrize("src,want", [
    ("send two thousand four hundred fifty dollars", "send $2,450"),
    ("it costs twenty euros", "it costs €20"),
    ("fifteen percent off", "15% off"),
    ("15 percent", "15%"),
    ("three point five percent", "3.5%"),
    ("two dollars and fifty cents", "$2.50"),
    ("twenty three dollars", "$23"),
    ("twenty-three dollars", "$23"),
    ("20 dollars a month", "$20 a month"),
    ("three million two hundred thousand dollars", "$3,200,000"),
    ("fifteen point nine", "15.9"),
    ("version two point zero", "version 2.0"),
    ("five pounds sterling", "£5"),
    ("I have two dollars.", "I have $2."),
    ("one dollar", "$1"),
    ("twenty five hundred dollars", "$2,500"),
    ("zero percent", "0%"),
    ("Fifty percent of it", "50% of it"),
    ("pi is three point one four", "pi is 3.14"),
])
def test_symbols_change(src, want):
    assert sym(src) == want


@pytest.mark.parametrize("src", [
    "one of the best",
    "two of the dollars",
    "a dollar short",
    "five six dollars",
    "twenty twenty dollars",
    "nineteen ninety nine dollars",
    "I weigh five pounds",
    "five pounds of rice",
    "20 euros",
    "the percentage was high",
    "percent alone",
    "at that point two of us left",
    "the point is five",
    "user_two_dollars = 5",
    "price/twenty dollars",
    "Release 15.9 16.1 16.2",
    "Cut it to 5 mm.",
    "Meet at 5 p.m. tomorrow",
    "a five dollar bill",
    "point five",
    "I made one point. Two people agreed.",
    "twenty three",
    "he scored in the percentile",
])
def test_symbols_leave(src):
    assert sym(src) == src


def test_symbols_idempotent():
    for s in ("send two thousand four hundred fifty dollars", "fifteen point nine percent", "20 dollars"):
        assert sym(sym(s)) == sym(s)


# ---- 2. times and dates

def times(t):
    return spoken.write_times(t)


@pytest.mark.parametrize("src,want", [
    ("meet on Wednesday at three p.m. to go over the launch.", "meet on Wednesday at 3 p.m. to go over the launch."),
    ("at three p m", "at 3 p.m."),
    ("at three thirty p m", "at 3:30 p.m."),
    ("three oh five a m", "3:05 a.m."),
    ("at 3:30pm", "at 3:30 p.m."),
    ("at eleven forty five pm.", "at 11:45 p.m."),
    ("at 3 PM tomorrow", "at 3 p.m. tomorrow"),
    ("at 10 AM", "at 10 a.m."),
    ("at twelve fifteen a.m. sharp", "at 12:15 a.m. sharp"),
])
def test_times_change(src, want):
    assert times(src) == want


@pytest.mark.parametrize("src", [
    "at three to go over the launch",
    "Meet at 5 p.m. tomorrow, ok",
    "I have one am I ok",
    "it takes 3 am",
    "api/3pm",
    "twenty one p m",
    "at 13 pm",
    "give me a monitor",
    "three a monitor",
])
def test_times_leave(src):
    assert times(src) == src


def dates(t):
    return spoken.write_dates(t)


@pytest.mark.parametrize("src,want", [
    ("november twenty first", "November 21"),
    ("We ship November twenty first.", "We ship November 21."),
    ("on may fifth", "on May 5"),
    ("november 21st", "November 21"),
    ("December first and december second", "December 1 and December 2"),
    ("november the twenty-first", "November 21"),
    ("by March third", "by March 3"),
    ("january thirtieth", "January 30"),
])
def test_dates_change(src, want):
    assert dates(src) == want


@pytest.mark.parametrize("src", [
    "I'll march first thing",
    "you may fifth",
    "in november 2026",
    "on the twenty first",
    "november fifteen",
    "the first of may",
    "in november three people left",
    "November first thing in the morning",
    "november 21",
    "November 21",
])
def test_dates_leave(src):
    assert dates(src) == src


# ---- 3. lists

def lst(t, app="Notes"):
    return spoken.spoken_list(t, app)


@pytest.mark.parametrize("src,want", [
    ("Groceries: First, milk. Second, eggs. Third, bread.", "Groceries:\n1. Milk.\n2. Eggs.\n3. Bread."),
    ("First, write the spec. Second, build it. Third, ship it.", "1. Write the spec.\n2. Build it.\n3. Ship it."),
    ("One, buy milk. Two, buy eggs. Three, call Mom. Anyway that's all.",
     "1. Buy milk.\n2. Buy eggs.\n3. Call Mom.\n\nAnyway that's all."),
    ("Number one, fix the bug. Number two, write tests. Number three, deploy.",
     "1. Fix the bug.\n2. Write tests.\n3. Deploy."),
    ("Step one, open the app. Step two, press fn. Step three, talk.", "1. Open the app.\n2. Press fn.\n3. Talk."),
    ("Firstly, check the logs. Secondly, restart. Thirdly, retest.", "1. Check the logs.\n2. Restart.\n3. Retest."),
    ("I have two options. First, wait. Second, leave. Third, call.", "I have two options.\n1. Wait.\n2. Leave.\n3. Call."),
])
def test_lists_change(src, want):
    assert lst(src) == want


@pytest.mark.parametrize("src", [
    "First, I went home. Second, I slept.",
    "First, I went home. Second, I slept. Third, I woke up.",
    "One of the best days. Two of them came late. Three people left.",
    "Number one priority is shipping. Number two is docs. Number three is tests.",
    "One, two, three, go.",
    "I need three things: one, a pen, two, a pad, three, a stapler.",
    "First, a. Third, c. Second, b.",
    "First, a.\nSecond, b. Third, c.",
    "First, a. Second, b. Third,",
])
def test_lists_leave(src):
    assert lst(src) == src


@pytest.mark.parametrize("app", ["Terminal", "iTerm2", "Ghostty", "Warp"])
def test_lists_never_in_terminals(app):
    t = "First, write the spec. Second, build it. Third, ship it."
    assert lst(t, app) == t


# ---- 4. email layout

def mail(t, app="Mail", title="", before=""):
    return spoken.email_layout(t, app, title, before)


@pytest.mark.parametrize("src,want", [
    ("Hi Sam, thanks for the update. Can we meet Tuesday? Best, Alex.",
     "Hi Sam,\n\nThanks for the update. Can we meet Tuesday?\n\nBest,\nAlex"),
    ("Dear Dr. Lee, I am writing about the invoice. Kind regards, Alex Moreno",
     "Dear Dr. Lee,\n\nI am writing about the invoice.\n\nKind regards,\nAlex Moreno"),
    ("Good morning Sarah, the report is attached. Thank you, Alex",
     "Good morning Sarah,\n\nThe report is attached.\n\nThank you,\nAlex"),
    ("Hello team, quick note.", "Hello team,\n\nQuick note."),
    ("Hi there, got a minute?", "Hi there,\n\nGot a minute?"),
    ("Thanks for the update. Sincerely.", "Thanks for the update.\n\nSincerely,"),
])
def test_email_change(src, want):
    assert mail(src) == want


@pytest.mark.parametrize("src", [
    "Hey, can you send it?",
    "Hi Sam thanks",
    "Hey I think that works.",
    "Hello world, this is a test.",
    "Thanks Sam.",
    "Thanks.",
    "I will say thanks John",
    "Hi Sam,\n\nThanks. Best, Alex.",
])
def test_email_leave(src):
    assert mail(src) == src


def test_email_only_in_email_contexts():
    t = "Hi Sam, thanks for the update. Best, Alex."
    for app in ("Notes", "Code", "Slack", "Terminal", "Google Chrome"):
        assert mail(t, app) == t
    assert mail(t, "Google Chrome", "Inbox - Gmail") != t
    assert mail(t, "Safari", "Compose - Outlook") != t
    assert mail(t, "Arc", "Inbox (3) - Gmail") != t
    assert mail(t, "Google Chrome", "GitHub") == t
    for app in ("Mail", "Microsoft Outlook", "Outlook", "Spark", "Superhuman", "Airmail"):
        assert mail(t, app) != t


def test_email_never_in_the_middle_of_a_draft():
    t = "Hi Sam, thanks for the update. Best, Alex."
    assert mail(t, before="Dear Sam,\n") == t
    assert mail(t, before="something") == t
    assert mail(t, before="  \n ") != t


def test_is_email():
    from dictum import focus      # the app categories live in focus.py
    assert focus.is_email("Mail", "") and focus.is_email("Google Chrome", "x - Gmail")
    assert not focus.is_email("Google Chrome", "Slack") and not focus.is_email("Code", "Gmail")


# ---- 5. spoken punctuation

def punct(t):
    return spoken.spoken_punctuation(t)


@pytest.mark.parametrize("src,want", [
    ("hello comma how are you question mark", "hello, how are you?"),
    ("this is great period next point", "this is great. Next point"),
    ("so then comma we left", "so then, we left"),
    ("Hello, comma, how are you? Question mark.", "Hello, how are you?"),
    ("he said quote hello there unquote", 'he said "hello there"'),
    ("call me open paren after five close paren", "call me (after five)"),
    ("wait what exclamation point", "wait what!"),
    ("how are you. Question mark.", "how are you?"),
    ("one semicolon two", "one; two"),
    ("that is all full stop", "that is all."),
])
def test_punctuation_change(src, want):
    assert punct(src) == want


@pytest.mark.parametrize("src", [
    "a comma splice is bad",
    "the period of time was long",
    "a question mark over it",
    "after a period of rest",
    "I'm not going. Period.",
    "use a comma here",
    "he put a comma after it",
    "quote of the day",
    "open the paren in the config",
    "a quote from the book",
    "dot dot dot",
    "colon cancer screening",
    "a dash of salt",
    "comma_separated question_mark",
    "this period of time",
    "comma",
])
def test_punctuation_leave(src):
    assert punct(src) == src


def test_punctuation_idempotent():
    for s in ("hello comma how are you question mark", "this is great period next point"):
        assert punct(punct(s)) == punct(s)


# ---- 6. technical words

def tech(t, app="Notes"):
    return spoken.write_technical(t, app)


@pytest.mark.parametrize("src,want", [
    ("main dot py", "main.py"),
    ("open main dot py and fix it", "open main.py and fix it"),
    ("john at gmail dot com", "john@gmail.com"),
    ("email john dot smith at gmail dot com please", "email john.smith@gmail.com please"),
    ("example dot com slash pricing", "example.com/pricing"),
    ("go to www dot example dot com", "go to www.example.com"),
    ("test underscore polish underscore pipeline dot py", "test_polish_pipeline.py"),
    ("see config dot toml", "see config.toml"),
    ("email sales at acme dot com", "email sales@acme.com"),
    ("john underscore doe at example dot org", "john_doe@example.org"),
])
def test_technical_change(src, want):
    assert tech(src) == want


@pytest.mark.parametrize("src", [
    "look at the dot py files",
    "the dot product",
    "it is at the dot com bubble",
    "meet me at three dot com",
    "meet at noon dot com",
    "I was at home dot",
    "a dot md",
    "sales at acme dot com",
    "john@gmail.com",
    "main.py",
    "user underscore id",
    "to underscore the point",
    "run it dash dash verbose",
])
def test_technical_leave_outside_code_apps(src):
    assert tech(src) == src


def test_technical_code_tier():
    assert tech("user underscore id", "Code") == "user_id"
    assert tech("run it dash dash verbose", "Code") == "run it --verbose"
    assert tech("set test underscore polish underscore pipeline", "Cursor") == "set test_polish_pipeline"
    assert tech("to underscore the point", "Code") == "to underscore the point"
    assert tech("we should underscore the point", "Code") == "we should underscore the point"
    assert tech("user underscore id", "T3 Code (Nightly)") == "user_id"
    assert tech("user underscore id", "Slack") == "user underscore id"


def test_technical_idempotent():
    for s in ("main dot py", "john at gmail dot com", "example dot com slash pricing"):
        assert tech(tech(s)) == tech(s)


# ---- the three entry points and the switches

def test_everything_off_is_byte_identical():
    off = Rules()
    for s in ("send two thousand four hundred fifty dollars at three p m", "First, a. Second, b. Third, c.",
              "hello comma there", "main dot py"):
        assert spoken.pre(s, off) == s
        assert spoken.finish(s, off, "Mail") == s
        assert spoken.technical(s, off, "Code") == s
        assert spoken.technical(s, None, "Code") == s


def test_each_switch_only_runs_its_own_rule():
    s = "at three p m on november twenty first for twenty dollars"
    assert spoken.finish(s, only("times"), "Notes") == "at 3 p.m. on november twenty first for twenty dollars"
    assert spoken.finish(s, only("dates"), "Notes") == "at three p m on November 21 for twenty dollars"
    assert spoken.finish(s, only("symbols"), "Notes") == "at three p m on november twenty first for $20"


def test_pre_runs_symbols_and_punctuation():
    assert spoken.pre("twenty dollars comma please", ALL) == "$20, please"
    assert spoken.pre("twenty dollars comma please", only("symbols")) == "$20 comma please"
    assert spoken.pre("twenty dollars comma please", only("spoken_punctuation")) == "twenty dollars, please"


def test_finish_in_a_terminal_adds_no_line_break():
    t = "Hi Sam, thanks for the update. Best, Alex."
    assert "\n" not in spoken.finish(t, ALL, "Terminal")
    lst_t = "First, a b. Second, c d. Third, e f."
    assert "\n" not in spoken.finish(lst_t, ALL, "Terminal")
    assert "\n" in spoken.finish(lst_t, ALL, "Notes")


def test_rules_from_names():
    r = Rules.from_names("times, lists")
    assert r.times and r.lists and not r.symbols
    with pytest.raises(ValueError):
        Rules.from_names("nope")


# ---- the diff tool

def write_history(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows) + "torn line\n")


def test_diff_counts_and_examples(tmp_path):
    f = tmp_path / "h.jsonl"
    rows = [{"at": i, "app": "Notes", "raw": f"send twenty dollars {i}", "final": f"send twenty dollars {i}"}
            for i in range(30)]
    rows.append({"at": 99, "app": "Notes", "raw": "nothing", "final": "nothing"})
    write_history(f, rows)
    res = spoken.diff_history(f, ["symbols", "times"])
    assert res["symbols"]["changed"] == 30 and res["symbols"]["total"] == 31
    assert len(res["symbols"]["examples"]) == 20
    assert res["times"]["changed"] == 0
    before, after = res["symbols"]["examples"][0][1:]
    assert before == "send twenty dollars 0" and after == "send $20 0"


def test_diff_skips_restyles_of_a_dictation(tmp_path):
    # Redo Last As (commands) saves a row with a "kind": the same words again, not a new dictation
    f = tmp_path / "h.jsonl"
    said = {"at": 1, "app": "Mail", "raw": "send twenty dollars", "final": "send twenty dollars"}
    write_history(f, [said, {**said, "at": 2, "final": "Please send twenty dollars.", "kind": "redo:formal"}])
    res = spoken.diff_history(f, ["symbols"])
    assert res["symbols"]["total"] == 1 and res["symbols"]["changed"] == 1


def test_diff_cli_prints_and_saves_nothing(tmp_path, capsys):
    f = tmp_path / "h.jsonl"
    write_history(f, [{"at": 1, "app": "Notes", "raw": "a", "final": "meet at three p m"}])
    before = sorted(p.name for p in tmp_path.iterdir())
    assert spoken.main(["--diff", str(f), "--rules", "times"]) == 0
    out = capsys.readouterr().out
    assert "times" in out and "1 of 1" in out and "3 p.m." in out
    assert sorted(p.name for p in tmp_path.iterdir()) == before
    assert spoken.main(["--diff", str(tmp_path / "missing.jsonl")]) == 2


# ---- review fixes: ordinary prose must not be converted

@pytest.mark.parametrize("src", [
    "The trial period ends Friday.",
    "I have math in period three and then lunch.",
    "My third period class got cancelled.",
    "Remove the trailing comma",
    "That's a big question mark for the launch.",
    "Our grace period ends",
    "JavaScript semicolon rules are weird",
])
def test_spoken_punctuation_leaves_nouns_after_modifiers(src):
    assert spoken.spoken_punctuation(src) == src


def test_spoken_punctuation_keeps_mixed_case_first_word():
    assert spoken.spoken_punctuation("that part is done period iOS is next") == "that part is done. iOS is next"


@pytest.mark.parametrize("src", [
    "At one point two people left.",
    "At one point two of the tests were flaky.",
    "at one point oh my god",
])
def test_spoken_decimal_refuses_at_one_point(src):
    assert spoken.write_symbols(src) == src


def test_spoken_decimal_still_works_with_oh_after_version():
    assert spoken.write_symbols("version two point oh") == "version 2.0"
    assert spoken.write_symbols("two point oh five") == "2.05"


@pytest.mark.parametrize("src", [
    "Delete those dot py files.",
    "Can you check all the other dot md files in the repo?",
    "Rename those dot js files to ts.",
    "Delete both dot lock files.",
    "We should use dot net for the backend.",
    "it's at gmail dot com",
    "Delete main dot py files.",
])
def test_technical_leaves_prose_alone(src):
    assert spoken.write_technical(src, "Code") == src


def test_technical_apostrophe_underscore_in_code():
    src = "I'd underscore how important the cache is."
    assert spoken.write_technical(src, "Code") == src


def test_technical_dot_net_needs_www_or_a_path():
    assert spoken.write_technical("go to www dot acme dot net") == "go to www.acme.net"
    assert spoken.write_technical("open acme dot net slash docs") == "open acme.net/docs"


@pytest.mark.parametrize("src,want", [
    ("First, book the room. Second, send the invite. Third, meet at 3 p.m. tomorrow.",
     "1. Book the room.\n2. Send the invite.\n3. Meet at 3 p.m. tomorrow."),
    ("First, a. Second, b. Third, leave by 7 a.m. on Monday.", "1. A.\n2. B.\n3. Leave by 7 a.m. on Monday."),
    ("First, a. Second, b. Third, move to the U.S. next year.", "1. A.\n2. B.\n3. Move to the U.S. next year."),
])
def test_list_does_not_split_at_abbreviations(src, want):
    assert spoken.spoken_list(src, "Slack") == want


def test_list_and_times_work_together():
    out = spoken.finish("First, book the room. Second, send the invite. Third, meet at three p m tomorrow.",
                        Rules(times=True, lists=True), "Slack")
    assert out == "1. Book the room.\n2. Send the invite.\n3. Meet at 3 p.m. tomorrow."


def test_list_keeps_mixed_case_first_word():
    out = spoken.spoken_list("First, iOS fixes. Second, macOS fixes. Third, eBay listings.", "Slack")
    assert out == "1. iOS fixes.\n2. macOS fixes.\n3. eBay listings."


def test_email_layout_keeps_mixed_case_first_word():
    out = spoken.email_layout("Hi Sam, iPhone photos are attached. Best, Alex.", "Mail")
    assert "\n\niPhone photos are attached." in out


@pytest.mark.parametrize("src", [
    "In November thirty second clips did best.",
    "November thirty second",
    "november thirty-ninth",
    "the March thirty second ad",
    "In September first graders start",
])
def test_dates_ignore_impossible_days(src):
    assert spoken.write_dates(src) == src


# ---- Unicode look-alikes must never raise (the regexes are case-insensitive, the lookups are not)

def test_unicode_lookalike_letters_never_raise():
    rules = spoken.Rules(**{n: True for n in spoken.RULE_NAMES})
    sentences = [
        "Meet me at three p m on november twenty first, okay period",
        "First, book the room. Second, send it. Third, call.",
        "comma question mark open paren x close paren quote hi unquote",
        "at twenty five forty five pm on march thirty first",
        "number one, number two. step three: call",
    ]
    swaps = {"s": "ſ", "i": "ı", "I": "İ", "k": "K"}
    for s in sentences:
        for i, c in enumerate(s):
            for k, v in swaps.items():
                if c == k or c.lower() == k.lower():
                    t = s[:i] + v + s[i + 1:]
                    spoken.pre(t, rules)
                    spoken.finish(t, rules, "Slack", "", "")
                    spoken.technical(t, rules, "Code")


def test_lookalike_word_is_left_alone_not_converted():
    r = spoken.Rules(times=True, dates=True, lists=True, spoken_punctuation=True)
    assert spoken.finish("at fıve pm", r) == "at fıve pm"
    assert spoken.finish("november twenty fırst", r) == "november twenty fırst"
    assert spoken.pre("soſ comma", r) is not None


def test_email_layout_matches_real_mail_tab_titles_only():
    from dictum import focus
    for ok in ("Inbox (3) - me@gmail.com - Gmail", "Compose - Outlook", "Mail - Sam Lee - Outlook",
               "Inbox | Sam | Outlook", "Gmail", "Outlook", "Inbox - Gmail - Google Chrome",
               "Inbox - me@gmail.com - Gmail"):
        assert focus.is_email("Google Chrome", ok), ok
    for bad in ("Why is Gmail slow - Google Search", "Gmail - Wikipedia", "Fix Outlook sync - Claude",
                "Gmail API quickstart", "Outlook notes.md", "My Gmailer", "", "Slack"):
        assert not focus.is_email("Google Chrome", bad), bad


def test_a_list_dictated_after_text_on_the_same_line_starts_its_own_line():
    from dictum import normalize
    r = spoken.Rules(lists=True)
    said = "First, eggs. Second, milk. Third, bread."
    out = spoken.finish(said, r, "Slack", "", "Shopping list:")
    assert out == "\n1. Eggs.\n2. Milk.\n3. Bread."
    assert normalize.fit_to_cursor(out, "Shopping list:") == "\n1. Eggs.\n2. Milk.\n3. Bread."
    assert spoken.finish(said, r, "Slack", "", "Shopping list: ") == out
    # an empty field, or the start of a line, keeps the list as it was
    assert spoken.finish(said, r, "Slack", "", "") == "1. Eggs.\n2. Milk.\n3. Bread."
    assert spoken.finish(said, r, "Slack", "", "Notes\n") == "1. Eggs.\n2. Milk.\n3. Bread."
    # a terminal never gets line breaks
    assert "\n" not in spoken.finish(said, r, "Terminal", "", "ls ")


def test_diff_tool_strips_fillers_counts_per_app_and_assumes_gmail_in_browsers(tmp_path, capsys):
    import json
    f = tmp_path / "h.jsonl"
    rows = [
        {"app": "Slack", "raw": "um comma okay", "final": "Okay."},
        {"app": "Slack", "raw": "hi comma there", "final": "Hi, there."},
        {"app": "Google Chrome", "raw": "x", "final": "Hi Sam, see you. Best, Alex."},
    ]
    f.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    res = spoken.diff_history(f, ["spoken_punctuation", "email_layout"])
    sp = res["spoken_punctuation"]
    assert sp["changed"] == 1 and sp["by_app"]["Slack"] == [1, 2]
    assert res["email_layout"]["by_app"]["Google Chrome"] == [1, 1]
    assert spoken.main(["--diff", str(f), "--rules", "times"]) == 0
    out = capsys.readouterr().out
    assert "live-typing" in out and "by app:" in out


# ---- symbols and times on by default: ordinary speech is left alone

_BOTH = Rules(symbols=True, times=True)


def _both(s: str) -> str:
    return spoken.finish(spoken.pre(s, _BOTH), _BOTH, "Notes")


@pytest.mark.parametrize("said", [
    "I am a hundred percent sure.", "one or two things", "Meet me at five.", "point taken",
    "two thirds of the team", "the nineties were fun", "see page three", "it cost a couple dollars",
    "We need two PM candidates and three engineers.", "I talked to one PM yesterday.",
    "take 2 PM tablets", "Our two PM interns start Monday.", "I listen to one AM station.",
    "Between two and three pm tomorrow.", "Open from nine to five pm.", "twenty to five pm",
    "between five and ten dollars", "five or ten dollars", "one to two percent",
    "Prices adjusted to 2024 dollars", "in 2020 dollars", "in two thousand twenty dollars",
])
def test_ordinary_speech_is_left_alone_with_symbols_and_times_on(said):
    assert _both(said) == said


@pytest.mark.parametrize("said, out", [
    ("pay twenty dollars at five p m", "pay $20 at 5 p.m."),
    ("at 3 PM tomorrow", "at 3 p.m. tomorrow"), ("at three PM", "at 3 p.m."), ("see you at 5pm", "see you at 5 p.m."),
    ("the meeting is 3:30 PM", "the meeting is 3:30 p.m."), ("five pm works", "five pm works"),
    ("five percent off", "5% off"), ("The TV was 1999 dollars", "The TV was $1,999"),
    ("I paid 2000 dollars", "I paid $2,000"), ("fifteen point nine", "15.9"),
    ("between 2 and 3 pm", "between 2 and 3 p.m."),
])
def test_real_figures_still_convert(said, out):
    assert _both(said) == out


# ---- ranges written in digits stay whole (F4)

def both(text):
    rules = Rules(symbols=True, times=True)
    return spoken.finish(spoken.pre(text, rules), rules, "Notes")


@pytest.mark.parametrize("src", [
    "between 5 and 10 dollars",
    "it costs 5 to 10 dollars",
    "I need 3 or 4 dollars",
    "about 5 to 7 dollars an hour",
    "5 or 10 dollars",
    "between 1000 and 2000 dollars",
    "5 to 10 pounds sterling",
])
def test_a_money_range_in_digits_is_left_as_spoken(src):
    assert both(src) == src


def test_a_money_range_with_a_symbol_already_on_its_first_number_still_gets_both():
    assert both("between $5 and 10 dollars") == "between $5 and $10"
    assert both("it costs 10 dollars") == "it costs $10"
    assert both("between 20 and 30 percent") == "between 20 and 30%"


@pytest.mark.parametrize("src,want", [
    ("The meeting is 3 PM to 4 PM.", "The meeting is 3 p.m. to 4 p.m."),
    ("Can you call me between 3 PM and 4 PM?", "Can you call me between 3 p.m. and 4 p.m.?"),
    ("We're open 9 AM to 5 PM", "We're open 9 a.m. to 5 p.m."),
    ("2 PM or 3 PM?", "2 p.m. or 3 p.m.?"),
    ("from 3 PM to 4 PM", "from 3 p.m. to 4 p.m."),
])
def test_a_time_range_in_digits_converts_both_ends(src, want):
    assert both(src) == want


@pytest.mark.parametrize("src", ["two PM candidates", "I met 3 PM candidates yesterday", "one PM yesterday"])
def test_a_bare_pm_that_is_a_role_stays(src):
    assert both(src) == src


# ---- "point five percent" (F5)

@pytest.mark.parametrize("src", [
    "a rise of point five percent",
    "costs point five dollars",
    "it was point oh five percent",
    "about oh point five percent",
    "point five percent",
    "We raised point five million dollars.",
    "at one point five percent",
])
def test_a_decimal_starting_with_point_is_left_as_spoken_not_half_converted(src):
    assert both(src) == src


def test_decimals_with_a_leading_number_still_convert():
    assert both("Tax is eight point five percent.") == "Tax is 8.5%."
    assert both("Add zero point five percent.") == "Add 0.5%."
    assert both("it costs five dollars") == "it costs $5"


_ON = Rules(symbols=True, times=True)


@pytest.mark.parametrize("said, written", [
    ("two dollars fifty", "$2.50"),
    ("I paid five dollars twenty", "I paid $5.20"),
    ("twenty-one dollars and fifty-five cents", "$21.55"),
    ("5 dollars and 50 cents", "$5.50"),
    ("seven dollars twenty five cents", "$7.25"),
    ("two dollars fifty for the coffee", "$2.50 for the coffee"),
    ("three dollars and fifty cents", "$3.50"),
    # a number after the dollars that counts something else stays a word
    ("five dollars twenty times", "$5 twenty times"),
    ("ten dollars fifty people", "$10 fifty people"),
    ("five dollars one", "$5 one"),
    ("between five dollars and ten dollars", "between $5 and $10"),
    ("I have five dollars and ten to spare", "I have $5 and ten to spare"),
    ("five dollars twenty to go", "$5 twenty to go"),
])
def test_cents_the_way_prices_are_said(said, written):
    assert spoken.write_symbols(said) == written


def test_a_version_number_keeps_every_point():
    assert spoken.write_symbols("version two point five point one") == "version 2.5.1"
    assert spoken.write_symbols("fifteen point nine percent") == "15.9%"


@pytest.mark.parametrize("said, written", [
    ("from 9 am to 5 pm", "from 9 a.m. to 5 p.m."),
    ("at 9 am", "at 9 a.m."),
    ("be there by 7:30 am.", "be there by 7:30 a.m."),
    ("wake up at 6 am tomorrow", "wake up at 6 a.m. tomorrow"),
    ("I am 5 am I right", "I am 5 am I right"),        # "am" the verb
    ("five am I right", "five am I right"),
    ("from 5 am I", "from 5 am I"),
    ("it takes 3 am", "it takes 3 am"),
])
def test_lower_case_am_is_a_time_only_when_said_as_one(said, written):
    assert spoken.write_times(said) == written
