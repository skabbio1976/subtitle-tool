"""Tests for the built-in subtitle sync engine in subtitle_tool.py.

Everything runs on synthetic "speech", so no media files are needed:

    python test_sync.py          (or: pytest test_sync.py)
"""
import itertools
import random
import tempfile
from pathlib import Path

import numpy as np

import subtitle_tool as st


def make_video(seed: int, minutes: float = 25.0):
    """Random speech pattern: (speech intervals, in-sync cues, duration)."""
    rng = random.Random(seed)
    duration = minutes * 60
    speech = []
    t = rng.uniform(5, 20)
    while t < duration - 30:
        length = rng.uniform(0.8, 4.0)
        speech.append((t, t + length))
        pause = rng.choice([rng.uniform(0.3, 2.5)] * 9 + [rng.uniform(8, 45)])
        t += length + pause
    cues = []
    for i, (start, end) in enumerate(speech):
        nxt = speech[i + 1][0] if i + 1 < len(speech) else duration
        cue_start = start - rng.uniform(0.0, 0.15)
        cue_end = min(end + rng.uniform(0.1, 0.8), nxt - 0.08)
        cues.append({"start": cue_start, "end": cue_end, "text": f"Line number {i}."})
    return speech, cues, duration


def audio_ref(speech, duration):
    n = int(duration * st._SYNC_FS) + 1
    return st._SyncRef("audio", st._activity(speech, n, max_len=1e9), [s for s, _ in speech])


def shifted(cues, steps=(), offset=0.0, ratio=1.0):
    """Distort in-sync cues: new = (old + offset + steps so far) * ratio.

    steps: [(index of the first cue affected, seconds)]. Returns (cues, truth).
    """
    out = []
    for i, cue in enumerate(cues):
        delta = offset + sum(d for first, d in steps if i >= first)
        out.append({"start": (cue["start"] + delta) * ratio, "end": (cue["end"] + delta) * ratio,
                    "text": cue["text"]})
    return out, [c["start"] for c in cues]


def long_pause_indices(cues, min_gap=8.0):
    return [i for i in range(10, len(cues) - 10) if cues[i]["start"] - cues[i - 1]["end"] >= min_gap]


def new_starts(cues, result):
    return np.array([c["start"] * result["ratio"] + d for c, d in zip(cues, result["delays"])])


def test_sliding_max_matches_brute_force():
    rng = np.random.default_rng(0)
    for n, w in [(10, 3), (17, 5), (100, 1), (100, 100), (100, 150), (64, 8), (1000, 37)]:
        x = rng.normal(size=n)
        expected = np.array([x[j:j + w].max() for j in range(n)])
        assert np.allclose(st._sliding_max(x, w), expected), (n, w)


def test_alignment_is_optimal_on_small_problem():
    """The dynamic programme must find the same optimum as exhaustive search."""
    act = np.zeros(3000)
    for a, b in [(100, 300), (500, 650), (900, 1200), (1500, 1700), (2100, 2300)]:
        act[a:b] = 1
    ref = st._SyncRef("subs", act, [1, 5, 9, 15, 21], onset_weight=1.0)
    cues = [(0.5, 2.4), (4.6, 6.0), (7.5, 10.4), (13.6, 15.5), (19.5, 21.4)]
    aligner = st._PiecewiseAligner([ref], window=5.0, step=0.5, p0=1.0, p_long=0.5, jump_cost=0.2)
    delays, objective = aligner.align(cues)
    grid = np.arange(-5, 5.0001, 0.5)
    context = aligner._cue_context(cues)
    rows = [aligner._rate(s, e, min(aligner.guard, b), min(aligner.guard, a), -500, len(grid), 50)
            for s, e, b, a in context]
    best = -1e9
    for combo in itertools.product(range(len(grid)), repeat=len(cues)):
        total = 0.0
        for i, k in enumerate(combo):
            total += rows[i][k]
            if i:
                change = grid[k] - grid[combo[i - 1]]
                if change < -context[i][2] - 1e-9:
                    total = -1e9      # would swap the order of two cues
                    break
                if abs(change) > 1e-9:
                    total -= aligner.penalty(context[i][2]) + aligner.jump_cost * abs(change)
        best = max(best, total)
    assert abs(objective - best) < 1e-6
    assert list(delays) == [0.5, 0.5, 1.5, 1.5, 1.5]


def test_constant_offset():
    speech, cues, duration = make_video(1)
    late, truth = shifted(cues, offset=3.7)
    result = st.compute_sync(late, [audio_ref(speech, duration)])
    assert result["ok"] and result["changed"] and result["ratio"] == 1.0
    assert len(result["runs"]) == 1
    assert np.abs(new_starts(late, result) - truth).max() < 0.15


def test_offsets_that_change_at_breaks():
    speech, cues, duration = make_video(2)
    breaks = long_pause_indices(cues)
    steps = [(breaks[len(breaks) // 4], 2.5), (breaks[len(breaks) // 2], 2.5),
             (breaks[3 * len(breaks) // 4], -4.0)]
    wrong, truth = shifted(cues, steps=steps, offset=-1.2)
    result = st.compute_sync(wrong, [audio_ref(speech, duration)])
    assert result["changed"] and result["ratio"] == 1.0
    assert len(result["runs"]) == 4
    assert np.abs(new_starts(wrong, result) - truth).max() < 0.15


def test_framerate_conversion_is_undone():
    speech, cues, duration = make_video(3)
    for ratio in (25 / 24, 23.976 / 25, st._NTSC, 1 / st._NTSC):
        wrong, truth = shifted(cues, offset=1.0, ratio=ratio)
        result = st.compute_sync(wrong, [audio_ref(speech, duration)])
        assert result["changed"], ratio
        assert abs(result["ratio"] * ratio - 1.0) < 1e-6, (ratio, result["ratio"])
        assert np.abs(new_starts(wrong, result) - truth).max() < 0.15, ratio


def test_in_sync_subtitles_are_left_alone():
    speech, cues, duration = make_video(4)
    result = st.compute_sync(cues, [audio_ref(speech, duration)])
    assert result["ok"] and not result["changed"]
    assert result["reason"] == "already in sync"
    assert result["confidence"] > 0.8


def test_subtitles_for_another_video_are_refused():
    speech, _, duration = make_video(5)
    _, other_cues, _ = make_video(6)
    result = st.compute_sync(other_cues, [audio_ref(speech, duration)])
    assert result["ok"] and not result["changed"]
    assert result["confidence"] < st._SYNC_MIN_CONFIDENCE


def test_embedded_track_is_checked_against_audio():
    speech, cues, duration = make_video(7)
    n = int(duration * st._SYNC_FS) + 1
    audio = audio_ref(speech, duration)
    breaks = long_pause_indices(cues)
    off_track, _ = shifted(cues, steps=[(breaks[len(breaks) // 2], 3.0)])
    good, note = st._pick_embedded([("eng", cues)], audio, n)
    assert good is not None and note == "matches the audio"
    bad, note = st._pick_embedded([("eng", off_track)], audio, n)
    assert bad is None and "do not match" in note
    both, _ = st._pick_embedded([("swe", off_track), ("eng", cues)], audio, n)
    assert both is not None and "eng" in both.name
    short, _ = st._pick_embedded([("eng", cues[:20])], audio, n)
    assert short is None      # a forced/partial track is not a reference


def test_signs_and_credits_follow_the_dialogue():
    speech, cues, duration = make_video(8)
    cues = cues[:40] + [{"start": cues[39]["end"] + 0.5, "end": cues[39]["end"] + 2.0,
                         "text": "FORT SMITH COURTHOUSE"}] + cues[40:]
    flags = st._dialogue_flags(cues)
    assert flags[40] is False and all(flags[:40])
    late, truth = shifted(cues, offset=5.0)
    result = st.compute_sync(late, [audio_ref(speech, duration)])
    assert result["changed"]
    assert np.abs(new_starts(late, result) - truth).max() < 0.15   # the sign moved too
    # A file typed entirely in capitals has no signs to tell apart
    shouting = [dict(c, text=c["text"].upper()) for c in cues]
    assert all(st._dialogue_flags(shouting))


def test_srt_round_trip_and_timestamps():
    assert st.format_srt_timestamp(13.255) == "00:00:13,255"      # no float truncation
    assert st.format_srt_timestamp(3661.0006) == "01:01:01,001"
    text = ("1\r\n00:00:01,000 --> 00:00:02,500\r\nHello\r\nthere\r\n\r\n"
            "2\r\n00:00:03.5 --> 00:00:04.250\r\n1984\r\n\r\n"
            "00:01:00,000 --> 00:01:01,000\r\nNo index line\r\n")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "in.srt"
        path.write_bytes(text.encode("cp1252"))
        cues = st._read_srt_cues(path)
        assert [(c["start"], c["end"], c["text"]) for c in cues] == [
            (1.0, 2.5, "Hello\nthere"), (3.5, 4.25, "1984"), (60.0, 61.0, "No index line")]
        out = Path(tmp) / "out.srt"
        st._write_srt_cues(cues, out)
        assert st._read_srt_cues(out) == cues
        result = {"ratio": 1.0, "delays": [-2.0, 1.0, 0.0]}
        moved = st.apply_sync(cues, result)
        assert [c["text"] for c in moved] == ["Hello\nthere", "1984", "No index line"]
        assert moved[0]["start"] == 0.0 and moved[0]["end"] == 0.5    # clamped at zero


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_")]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"{len(tests)} tests passed")
