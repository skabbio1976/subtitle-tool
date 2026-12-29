#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "faster-whisper",
#     "ffsubsync",
#     "setuptools<81",
#     "nvidia-cublas-cu12",
#     "nvidia-cudnn-cu12",
#     "torch",
#     "transformers",
#     "sentencepiece",
#     "sacremoses",
# ]
# ///
"""Extract, transcribe, translate, or sync subtitles for video files.

Checks for embedded SRT subtitles first and extracts them.
If none are found, uses faster-whisper for transcription.
Use --sync to synchronize existing SRT files to the video (piecewise, so
offsets that change at act or ad breaks are handled).
Use --translate-subs to translate SRT files via the Claude API.
"""

import argparse
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

try:  # numpy powers the built-in sync engine; without it we fall back to ffsubsync
    import numpy as np
except ImportError:  # pragma: no cover - numpy ships with faster-whisper
    np = None

# Prevent NVBLAS crash when no GPU is available (affects torch on some systems)
if "NVBLAS_CONFIG_FILE" not in os.environ:
    _nvblas_conf = os.path.join(tempfile.gettempdir(), "subtitle_tool_nvblas.conf")
    if not os.path.exists(_nvblas_conf):
        with open(_nvblas_conf, "w") as _f:
            _f.write("NVBLAS_CPU_BLAS_LIB libblas.so\n")
    os.environ["NVBLAS_CONFIG_FILE"] = _nvblas_conf


def _setup_cuda_paths():
    """Add pip-installed NVIDIA libraries to LD_LIBRARY_PATH and pre-load them.

    Needed when the system CUDA version (e.g. 13) does not match
    the version ctranslate2/faster-whisper was built against (CUDA 12).
    """
    try:
        import nvidia.cublas
        import nvidia.cudnn
    except ImportError:
        return

    lib_paths = []
    for pkg in [nvidia.cublas, nvidia.cudnn]:
        pkg_dir = Path(pkg.__path__[0]) / "lib"
        if pkg_dir.is_dir():
            lib_paths.append(str(pkg_dir))

    if not lib_paths:
        return

    # Set LD_LIBRARY_PATH for subprocesses
    existing = os.environ.get("LD_LIBRARY_PATH", "")
    new = ":".join(lib_paths)
    os.environ["LD_LIBRARY_PATH"] = f"{new}:{existing}" if existing else new

    # Pre-load CUDA libraries so ctranslate2 can find them via dlopen
    import ctypes
    for lib_dir in lib_paths:
        for so_file in sorted(Path(lib_dir).glob("*.so*")):
            try:
                ctypes.CDLL(str(so_file), mode=ctypes.RTLD_GLOBAL)
            except OSError:
                pass


_setup_cuda_paths()

VIDEO_EXTENSIONS = {".mkv", ".mp4", ".avi", ".webm", ".mov", ".ts"}
SUBTITLE_EXTENSIONS = {".srt", ".ass", ".ssa", ".sub"}

# ANSI color codes (disabled if output is not a terminal)
if sys.stderr.isatty() and sys.stdout.isatty():
    C_RESET = "\033[0m"
    C_BOLD = "\033[1m"
    C_RED = "\033[31m"
    C_GREEN = "\033[32m"
    C_YELLOW = "\033[33m"
    C_CYAN = "\033[36m"
    C_DIM = "\033[2m"
else:
    C_RESET = C_BOLD = C_RED = C_GREEN = C_YELLOW = C_CYAN = C_DIM = ""


def check_dependencies(needs_ffmpeg=True, needs_whisper=False, needs_sync=False,
                       sync_engine="auto"):
    """Check that required tools and libraries are available. Exits with instructions if not."""
    missing = []

    if needs_ffmpeg:
        if not shutil.which("ffmpeg"):
            missing.append(("ffmpeg", "Install via package manager (apt/pacman/brew/choco)"))
        if not shutil.which("ffprobe"):
            missing.append(("ffprobe", "Installed together with ffmpeg"))

    if needs_whisper:
        try:
            from faster_whisper import WhisperModel  # noqa: F401
        except ImportError:
            missing.append(("faster-whisper", "pip install faster-whisper"))

    if needs_sync:
        has_ffsubsync = bool(shutil.which("ffsubsync"))
        if sync_engine == "ffsubsync" and not has_ffsubsync:
            missing.append(("ffsubsync", "pip install ffsubsync"))
        elif sync_engine == "builtin" and np is None:
            missing.append(("numpy", "pip install numpy"))
        elif np is None and not has_ffsubsync:
            missing.append(("numpy", "pip install numpy (or ffsubsync for --sync-engine ffsubsync)"))

    if missing:
        print(f"{C_RED}Missing dependencies:{C_RESET}", file=sys.stderr)
        for name, fix in missing:
            print(f"  {C_RED}-{C_RESET} {C_BOLD}{name}{C_RESET}: {fix}", file=sys.stderr)
        sys.exit(1)


_VIDEO_EXTENSIONS = {".mkv", ".mp4", ".avi", ".m4v", ".ts", ".webm", ".wmv"}


def _find_video_for_srt(srt_path: Path) -> Path | None:
    """Find the video file matching an SRT file by stripping language/sub suffixes."""
    # "Movie.en.srt" -> "Movie", try common video extensions
    stem = srt_path.stem
    # Strip language code suffix (e.g. ".en", ".sv")
    parts = stem.rsplit(".", 1)
    if len(parts) == 2 and len(parts[1]) <= 3 and parts[1].isalpha():
        stem = parts[0]
    for ext in _VIDEO_EXTENSIONS:
        candidate = srt_path.parent / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    return None


# ---------------------------------------------------------------------------
# Subtitle synchronisation
#
# Subtitles made for another release of the same film often need more than one
# fixed delay: recaps, act breaks and ad-break bumpers differ in length, so the
# right delay changes a few times along the way. A single global offset (which
# is all ffsubsync applies by default) then fits one part and misses the rest.
# The built-in engine therefore aligns *piecewise*:
#
#   1. Reference: speech detected in the audio (Silero VAD, bundled with
#      faster-whisper) plus, when present and in agreement with the audio, a
#      text subtitle track embedded in the video.
#   2. Every dialogue cue gets its own delay. Changing the delay between two
#      cues costs a penalty that is low across long pauses, high inside running
#      dialogue and grows with the size of the change; cues never swap order.
#      Dynamic programming finds the optimum.
#   3. Framerate conversions (23.976 / 24 / 25 fps) are tried as candidates.
#   4. The file is only rewritten when the result clearly beats its timing.
# ---------------------------------------------------------------------------

_SYNC_FS = 100                      # samples per second of the speech signals
_NTSC = 24.0 / 23.976
# Framerate conversions a subtitle may have gone through (applied to all times)
_SYNC_RATIOS = [1.0, _NTSC, 1 / _NTSC, 25 / 23.976, 23.976 / 25, 25 / 24.0, 24.0 / 25]
_SYNC_RATIO_NAMES = ["", "23.976/24", "23.976/24", "23.976/25", "23.976/25", "24/25", "24/25"]
# Embedded subtitle codecs ffmpeg can convert to SRT text
_TEXT_SUB_CODECS = {"subrip", "ass", "ssa", "mov_text", "webvtt", "text"}
# Surround layouts with a front centre channel, where dialogue lives
_CENTRE_LAYOUTS = {
    "3.0", "3.1", "4.0", "4.1", "5.0", "5.0(side)", "5.1", "5.1(side)",
    "6.1", "6.1(back)", "7.0", "7.1", "7.1(wide)", "7.1(wide-side)",
}
_SYNC_MAX_EMBEDDED = 6              # embedded tracks to consider as reference
_SYNC_MIN_CUES = 8                  # dialogue cues needed to attempt a sync
# Speech detection: short pauses split segments so their edges carry timing
_SYNC_VAD = {"threshold": 0.5, "min_silence_duration_ms": 500, "speech_pad_ms": 100}

# The file is rewritten only if the alignment gains at least this much, in
# seconds of matching speech and as a share of the final score, and moves some
# line by more than the references can resolve (detected speech is good to
# about 0.3 s, an embedded subtitle track to about 0.1 s). Measured on in-sync
# files the gain stays below 2.5 %, on files that need fixing it exceeds 12 %.
_SYNC_MIN_GAIN = 3.0
_SYNC_MIN_GAIN_SHARE = 0.03
_SYNC_MIN_MOVE_AUDIO = 0.3
_SYNC_MIN_MOVE_SUBS = 0.2
# An alignment is trusted only if the lines land on speech clearly more often
# than the same lines do in a part of the video they cannot belong to (0 = no
# better than chance, 1 = every line fully on speech). Measured: subtitles for
# another video reach at most 0.30, the right ones at least 0.51.
_SYNC_MIN_CONFIDENCE = 0.4
# Offsets are searched this far (seconds) around the best overall offset. The
# range doubles, up to the limit, while the solution runs into its edge.
_SYNC_WINDOW = 60.0
_SYNC_MAX_WINDOW = 240.0
_SYNC_MAX_TABLE = 300 * 1024 * 1024  # bytes the alignment table may take

_SRT_TIME_RE = re.compile(
    r"(\d+):(\d{1,2}):(\d{1,2})[,.:](\d{1,3})\s*-->\s*"
    r"(\d+):(\d{1,2}):(\d{1,2})[,.:](\d{1,3})"
)
_SYNC_TAG_RE = re.compile(r"<[^>]+>|\{\\[^}]*\}")
_SYNC_BRACKET_RE = re.compile(r"\[[^\]]*\]|\([^)]*\)")
_SYNC_CREDIT_RE = re.compile(
    r"undertext|översatt|översättning|subtitl|synced|synkad|opensubtitles|"
    r"english\s*-\s*sdh|www\.|https?://",
    re.IGNORECASE,
)


def _read_srt_cues(srt_path: Path) -> list[dict]:
    """Parse an SRT file into [{start, end, text}] with times in seconds.

    More forgiving than parse_srt(): downloaded files vary, so this accepts
    '.' as millisecond separator, missing index lines and stray blank lines.
    """
    raw = srt_path.read_bytes()
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            content = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    cues: list[dict] = []
    lines: list[str] | None = None
    for line in content.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        m = _SRT_TIME_RE.search(line)
        if not m:
            if lines is not None:
                lines.append(line)
            continue
        if lines and lines[-1].strip().isdigit():
            lines.pop()  # the line right above a timestamp is that cue's index
        g = m.groups()
        start = int(g[0]) * 3600 + int(g[1]) * 60 + int(g[2]) + int(g[3].ljust(3, "0")) / 1000
        end = int(g[4]) * 3600 + int(g[5]) * 60 + int(g[6]) + int(g[7].ljust(3, "0")) / 1000
        lines = []
        cues.append({"start": start, "end": max(end, start), "text": lines})
    for cue in cues:
        text = cue["text"]
        while text and not text[-1].strip():
            text.pop()
        while text and not text[0].strip():
            text.pop(0)
        cue["text"] = "\n".join(text)
    # The alignment relies on time order; the sort is stable for equal starts
    return sorted((c for c in cues if c["text"].strip()), key=lambda c: c["start"])


def _write_srt_cues(cues: list[dict], output_path: Path):
    """Write [{start, end, text}] (seconds) as an SRT file."""
    lines = []
    for i, cue in enumerate(cues, start=1):
        lines.append(str(i))
        lines.append(f"{format_srt_timestamp(cue['start'])} --> {format_srt_timestamp(cue['end'])}")
        lines.append(cue["text"])
        lines.append("")
    output_path.write_text("\n".join(lines), encoding="utf-8")


def _dialogue_flags(cues: list[dict]) -> list[bool]:
    """Mark the cues that are spoken dialogue.

    Sound descriptions, music, credits and on-screen signs have no matching
    speech in the audio, so they are left out of the alignment and simply
    follow the dialogue around them.
    """
    stripped = []
    for cue in cues:
        text = _SYNC_TAG_RE.sub("", cue["text"])
        text = _SYNC_BRACKET_RE.sub("", text)
        for ch in "♪♫*#":
            text = text.replace(ch, "")
        letters = re.sub(r"[\W\d_]", "", text)
        stripped.append((text, letters))
    textual = [letters for _, letters in stripped if len(letters) >= 2]
    caps = sum(1 for letters in textual if letters.isupper() and len(letters) >= 4)
    # All-caps cues are signs, unless the whole file is typed in capitals
    caps_are_signs = caps <= 0.5 * max(1, len(textual))
    flags = []
    for text, letters in stripped:
        if len(letters) < 2 or _SYNC_CREDIT_RE.search(text):
            flags.append(False)
        elif caps_are_signs and letters.isupper() and len(letters) >= 4:
            flags.append(False)
        else:
            flags.append(True)
    return flags


def _activity(intervals, n: int, max_len: float = 10.0):
    """Binary speech signal of length n (at _SYNC_FS) from (start, end) seconds."""
    edges = np.zeros(n + 1, dtype=np.float32)
    for start, end in intervals:
        end = min(end, start + max_len)
        i = max(0, min(n, int(round(start * _SYNC_FS))))
        j = max(0, min(n, int(round(end * _SYNC_FS))))
        if j > i:
            edges[i] += 1
            edges[j] -= 1
    return (np.cumsum(edges[:-1]) > 0).astype(np.float64)


def _onset_kernel(onsets, n: int, tol: float):
    """Signal with a triangular bump (peak 1, half-width tol) at every onset."""
    kernel = np.zeros(n)
    w = int(round(tol * _SYNC_FS))
    bump = 1.0 - np.abs(np.arange(-w, w + 1)) / float(w + 1)
    for t in onsets:
        lo = int(round(t * _SYNC_FS)) - w
        hi = lo + 2 * w + 1
        if hi <= 0 or lo >= n:
            continue
        part = kernel[max(0, lo):min(n, hi)]
        np.maximum(part, bump[max(0, -lo):len(bump) - max(0, hi - n)], out=part)
    return kernel


def _global_offset(ref, sub, max_offset: float, near: float = 60.0, far_margin: float = 1.15):
    """Best single delay (seconds) of `sub` against `ref` by cross-correlation.

    Both signals are mapped to +/-1 so matching silence counts as much as
    matching speech. A delay beyond `near` seconds must beat the best nearer
    one by `far_margin` to be chosen. Returns (delay, strength), where strength
    is how many standard deviations the peak stands above the other delays.
    """
    size = 1 << (len(ref) + len(sub) - 1).bit_length()
    a = np.zeros(size)
    b = np.zeros(size)
    a[:len(ref)] = 2 * ref - 1
    b[:len(sub)] = 2 * sub - 1
    corr = np.fft.irfft(np.fft.rfft(a) * np.conj(np.fft.rfft(b)), size)
    m = min(int(max_offset * _SYNC_FS), size // 2 - 1)
    lags = np.concatenate([np.arange(0, m + 1), np.arange(-m, 0)])
    vals = np.concatenate([corr[:m + 1], corr[-m:]])
    best = int(np.argmax(vals))
    close = np.abs(lags) <= near * _SYNC_FS
    best_close = int(np.argmax(np.where(close, vals, -np.inf)))
    base = vals.mean()
    if best != best_close and (vals[best] - base) < far_margin * (vals[best_close] - base):
        best = best_close
    strength = (vals[best] - base) / (vals.std() + 1e-9)
    return lags[best] / _SYNC_FS, float(strength)


def _sliding_max(x, w: int):
    """y[j] = max(x[j:j+w]) for every j (van Herk / Gil-Werman, vectorised)."""
    n = len(x)
    if w <= 1:
        return x
    if w >= n:
        return np.maximum.accumulate(x[::-1])[::-1]
    padded = np.concatenate([x, np.full((-n) % w + w, -np.inf)])
    blocks = padded.reshape(-1, w)
    prefix = np.maximum.accumulate(blocks, axis=1).ravel()
    suffix = np.maximum.accumulate(blocks[:, ::-1], axis=1)[:, ::-1].ravel()
    return np.maximum(suffix[:n], prefix[w - 1:w - 1 + n])


class _SyncRef:
    """A timing reference: where speech is, and where it starts.

    onset_weight > 0 rewards cues that start exactly where the reference has an
    onset. That is worth using for subtitle tracks (cue starts are precise) but
    not for detected speech, whose onsets are less exact.
    """

    def __init__(self, name: str, act, onsets, onset_weight: float = 0.0,
                 onset_tol: float = 0.15):
        self.name = name
        self.act = act
        self.onsets = np.sort(np.asarray(list(onsets), dtype=np.float64))
        self.onset_weight = onset_weight
        self.onset_tol = onset_tol


class _PiecewiseAligner:
    """Give every dialogue cue the delay that best matches the references.

    A cue is rated by how much reference speech it covers, minus speech in the
    pauses right next to it (weight guard_weight, looking guard seconds out),
    plus a bonus when it starts on a reference onset. Consecutive cues share
    their delay for free. Changing it by d seconds costs

        penalty(pause between the cues) + jump_cost * |d|

    where the penalty is p_long across pauses of long_gap seconds or more,
    rises to p0 at short_gap and to short_factor * p0 inside running dialogue.
    A cue can move earlier than its predecessor by at most the pause between
    them, so cues never swap order. Ratings are in seconds of speech, so the
    prices read as "seconds of extra matching speech a change must buy".
    """

    def __init__(self, refs: list, *, span: float = 0.0, guard: float = 1.5,
                 guard_weight: float = 0.5, p0: float = 6.0, p_long: float = 3.0,
                 long_gap: float = 20.0, short_gap: float = 3.0, short_factor: float = 3.0,
                 jump_cost: float = 0.4, step: float = 0.02, window: float = _SYNC_WINDOW):
        self.refs = refs
        self.guard = guard
        self.guard_weight = guard_weight
        self.p0, self.p_long = p0, p_long
        self.long_gap, self.short_gap, self.short_factor = long_gap, short_gap, short_factor
        self.jump_cost = jump_cost
        self.step = max(1, int(round(step * _SYNC_FS)))
        self.window = int(round(window * _SYNC_FS))
        # Padded prefix sums, so that any shifted lookup stays in range: the
        # centre of the search may be minutes away from zero, and the cues may
        # run past the end of the reference (span = latest cue end, seconds).
        overhang = max(0, int(span * _SYNC_FS) - len(refs[0].act))
        self.pad = self.window + int(guard * _SYNC_FS) + 700 * _SYNC_FS + overhang
        self._speech = []
        self._onsets = []
        for ref in refs:
            total = np.concatenate([[0.0], np.cumsum(ref.act)]) / _SYNC_FS
            self._speech.append(np.concatenate(
                [np.zeros(self.pad), total, np.full(self.pad, total[-1])]))
            if ref.onset_weight:
                kernel = _onset_kernel(ref.onsets, len(ref.act), ref.onset_tol)
                self._onsets.append(np.concatenate(
                    [np.zeros(self.pad), kernel, np.zeros(self.pad + 1)]))
            else:
                self._onsets.append(None)

    def penalty(self, gap: float) -> float:
        """Price of changing the delay between two cues `gap` seconds apart."""
        gap = max(0.0, gap)
        if gap >= self.long_gap:
            return self.p_long
        if gap >= self.short_gap:
            f = math.log(gap / self.short_gap) / math.log(self.long_gap / self.short_gap)
            return self.p0 + (self.p_long - self.p0) * f
        return self.p0 * (1.0 + (self.short_factor - 1.0) * (self.short_gap - gap) / self.short_gap)

    def _rate(self, start: float, end: float, pre: float, post: float, lo: int, count: int,
              st: int = 1):
        """Rating of one cue at delays lo, lo+st, ... (lo and st in samples)."""
        a = int(round(start * _SYNC_FS)) + self.pad + lo
        b = int(round(end * _SYNC_FS)) + self.pad + lo
        span = (count - 1) * st + 1
        pre_n = int(round(pre * _SYNC_FS))
        post_n = int(round(post * _SYNC_FS))
        total = None
        for ref, speech, onsets in zip(self.refs, self._speech, self._onsets):
            at_start = speech[a:a + span:st]
            at_end = speech[b:b + span:st]
            row = at_end - at_start
            if self.guard_weight:
                if pre_n > 0:
                    row = row - self.guard_weight * (at_start - speech[a - pre_n:a - pre_n + span:st])
                if post_n > 0:
                    row = row - self.guard_weight * (speech[b + post_n:b + post_n + span:st] - at_end)
            if onsets is not None:
                row = row + ref.onset_weight * onsets[a:a + span:st]
            total = row if total is None else total + row
        return total

    def _cue_context(self, cues: list) -> list:
        """(start, end, pause before, pause after) per cue; cues = [(start, end)]."""
        out = []
        for i, (start, end) in enumerate(cues):
            before = start - cues[i - 1][1] if i > 0 else 1e9
            after = cues[i + 1][0] - end if i + 1 < len(cues) else 1e9
            out.append((start, end, max(0.0, before), max(0.0, after)))
        return out

    def align(self, cues: list, centre: float = 0.0):
        """Best delay per cue. cues = [(start, end)] in order.

        Delays are searched within `window` seconds around `centre`.
        Returns (delays in seconds, objective value).
        """
        context = self._cue_context(cues)
        n = len(context)
        st = self.step
        while n * (2 * self.window // st + 1) * 4 > _SYNC_MAX_TABLE and st < _SYNC_FS // 4:
            st *= 2   # very long file and wide search: coarser grid, bounded memory
        lo = int(round(centre * _SYNC_FS)) - self.window
        count = 2 * self.window // st + 1
        delays = (lo + st * np.arange(count)) / _SYNC_FS
        idx = np.arange(count, dtype=np.float64)
        per_step = self.jump_cost * st / _SYNC_FS
        ramp = per_step * idx
        history = np.empty((n, count), dtype=np.float32)   # best totals before cue i
        reach = np.zeros(n, dtype=np.int64)                # how far cue i may move earlier
        prices = np.zeros(n)
        best = None
        for i, (start, end, before, after) in enumerate(context):
            row = self._rate(start, end, min(self.guard, before), min(self.guard, after), lo, count, st)
            if best is None:
                best = row.copy()
                continue
            history[i] = best
            reach[i] = int(before * _SYNC_FS) // st
            prices[i] = self.penalty(before)
            # Coming from a smaller delay is always possible; from a larger one
            # only as far as the pause before this cue allows.
            from_smaller = np.maximum.accumulate(best + ramp) - ramp
            from_larger = _sliding_max(best - ramp, int(reach[i]) + 1) + ramp
            change = np.maximum(from_smaller, from_larger) - prices[i]
            best = row + np.maximum(best, change)
        cur = int(np.argmax(best))
        objective = float(best[cur])
        out = np.empty(n)
        for i in range(n - 1, -1, -1):
            out[i] = delays[cur]
            if i == 0:
                break
            prev = history[i].astype(np.float64)
            cand = prev - per_step * np.abs(idx - cur)
            limit = cur + int(reach[i])
            if limit + 1 < count:
                cand[limit + 1:] = -np.inf
            k = int(np.argmax(cand))
            if k != cur and cand[k] - prices[i] > prev[cur] + 1e-6:
                cur = k
        return out, objective

    def ratings(self, cues: list, delays) -> "np.ndarray":
        """Rating of every cue at its given delay (seconds)."""
        return np.array([
            float(self._rate(start, end, min(self.guard, before), min(self.guard, after),
                             int(round(delay * _SYNC_FS)), 1)[0])
            for (start, end, before, after), delay in zip(self._cue_context(cues), delays)
        ])


def _delay_runs(delays, tol: float = 1e-6) -> list[tuple[int, int, float]]:
    """[(first index, last index, delay)] for runs of equal delays."""
    runs = []
    first = 0
    for i in range(1, len(delays) + 1):
        if i == len(delays) or abs(delays[i] - delays[first]) > tol:
            runs.append((first, i - 1, float(delays[first])))
            first = i
    return runs


def _snap_to_onsets(cues: list, delays, onsets, search: float = 0.4, tol: float = 0.12,
                    min_support: int = 4):
    """Fine-tune each run of equal delays so cue starts land on reference onsets.

    The alignment works on a 20 ms grid and maximises overlap, which leaves a
    few hundredths of slack. For each run this collects how far the cue starts
    are from the nearest reference onset and applies the most common distance.
    """
    out = np.array(delays, dtype=np.float64)
    for first, last, delay in _delay_runs(delays):
        diffs = []
        for i in range(first, last + 1):
            at = cues[i][0] + delay
            j = int(np.searchsorted(onsets, at))
            for q in (j - 1, j):
                if 0 <= q < len(onsets) and abs(onsets[q] - at) <= search:
                    diffs.append(onsets[q] - at)
        if len(diffs) < min_support:
            continue
        diffs = np.sort(np.array(diffs))
        upto = np.searchsorted(diffs, diffs + 2 * tol, side="right")
        support = upto - np.arange(len(diffs))
        k = int(np.argmax(support))
        if support[k] < max(min_support, 0.15 * (last - first + 1)):
            continue
        out[first:last + 1] = delay + float(np.median(diffs[k:upto[k]]))
    return out


def _spread_delays(cues: list, dialogue: list[int], delays) -> "np.ndarray":
    """Delays for all cues: non-dialogue cues copy the nearest dialogue cue."""
    out = np.zeros(len(cues))
    starts = np.array([cues[i][0] for i in dialogue])
    ends = np.array([cues[i][1] for i in dialogue])
    for k, i in enumerate(dialogue):
        out[i] = delays[k]
    spoken = set(dialogue)
    for i, (start, end) in enumerate(cues):
        if i in spoken:
            continue
        j = int(np.searchsorted(starts, start))
        near = [q for q in (j - 1, j) if 0 <= q < len(dialogue)]
        out[i] = delays[min(near, key=lambda q: max(0.0, starts[q] - end, start - ends[q]))]
    return out


def _share(parts: tuple[float, float]) -> float:
    """part / whole, or 0 for an empty whole."""
    return parts[0] / parts[1] if parts[1] else 0.0


def compute_sync(cues: list[dict], refs: list, *, max_offset: float = 600.0,
                 window: float = _SYNC_WINDOW) -> dict:
    """Work out how to re-time subtitle cues so they match the references.

    cues: [{start, end, text}] in seconds. refs: list of _SyncRef whose speech
    signals share one length. Returns a dict with

        ok        False if no alignment could be attempted (see "reason")
        changed   True if the new timing clearly beats the current one
        ratio     factor applied to every time before shifting (framerate fix)
        delays    seconds added to each cue after scaling (one per cue)
        runs      [(first cue, last cue, delay)] over the dialogue cues
        dialogue  indices of the cues that were aligned
        gain, score, match_before, match_after, confidence   quality figures

    New time of cue i = old time * ratio + delays[i].
    """
    flags = _dialogue_flags(cues)
    dialogue = [i for i, spoken in enumerate(flags) if spoken]
    result = {"ok": False, "changed": False, "ratio": 1.0, "delays": np.zeros(len(cues)),
              "runs": [], "dialogue": dialogue, "gain": 0.0, "score": 0.0,
              "match_before": 0.0, "match_after": 0.0, "max_move": 0.0, "confidence": 0.0,
              "reason": ""}
    if len(dialogue) < _SYNC_MIN_CUES:
        result["reason"] = f"only {len(dialogue)} dialogue cues"
        return result
    n = len(refs[0].act)
    if not any(ref.act.any() for ref in refs):
        result["reason"] = "no speech found in the reference"
        return result

    span = max(c["end"] for c in cues) * max(_SYNC_RATIOS)
    relaxed = _PiecewiseAligner(refs, span=span, window=window)
    # A strict aligner (every change is expensive) decides the framerate, so a
    # wrong ratio cannot hide its drift behind a staircase of small changes.
    strict = _PiecewiseAligner(refs, span=span, window=window, p0=10.0, p_long=10.0)
    union = np.clip(sum(ref.act for ref in refs), 0, 1)

    def scaled(ratio):
        return [(cues[i]["start"] * ratio, cues[i]["end"] * ratio) for i in dialogue]

    candidates = []
    for ratio in _SYNC_RATIOS:
        timed = scaled(ratio)
        centre, strength = _global_offset(union, _activity(timed, n), max_offset)
        candidates.append({"ratio": ratio, "cues": timed, "centre": centre, "strength": strength})
    # 23.976 <-> 24 fps differ by 0.1 %, too little for the global search to
    # tell apart, so those are always examined. The 4 % conversions only when
    # their global match is competitive.
    floor = 0.8 * max(c["strength"] for c in candidates[:3])
    for cand in candidates:
        if cand["ratio"] in _SYNC_RATIOS[:3] or cand["strength"] >= floor:
            cand["objective"] = strict.align(cand["cues"], cand["centre"])[1]
    scored = [c for c in candidates if "objective" in c]
    plain = candidates[0]
    chosen = max(scored, key=lambda c: c["objective"])
    margin = max(5.0, 0.01 * abs(plain["objective"]))
    if chosen is not plain and chosen["objective"] < plain["objective"] + margin:
        chosen = plain

    timed = chosen["cues"]
    delays, _ = relaxed.align(timed, chosen["centre"])
    # Ad breaks can add up to minutes: widen the search while the answer sits
    # at the edge of the range it was allowed to use.
    while window < _SYNC_MAX_WINDOW and np.abs(delays - chosen["centre"]).max() > 0.85 * window:
        window = min(2 * window, _SYNC_MAX_WINDOW)
        relaxed = _PiecewiseAligner(refs, span=span, window=window)
        delays, _ = relaxed.align(timed, chosen["centre"])
    confidence = _sync_confidence(relaxed, refs, union, timed, delays)
    for ref in refs:
        if ref.onset_weight:
            delays = _snap_to_onsets(timed, delays, ref.onsets)
            break

    original = scaled(1.0)
    zero = np.zeros(len(dialogue))
    before = float(relaxed.ratings(original, zero).sum())
    after = float(relaxed.ratings(timed, delays).sum())
    all_scaled = [(c["start"] * chosen["ratio"], c["end"] * chosen["ratio"]) for c in cues]
    moved = np.array([timed[k][0] + delays[k] - original[k][0] for k in range(len(dialogue))])
    result.update({
        "ok": True,
        "ratio": chosen["ratio"],
        "delays": _spread_delays(all_scaled, dialogue, delays),
        "runs": _delay_runs(delays),
        "gain": after - before,
        "score": after,
        "match_before": _share(_speech_overlap(refs[0].act, original, zero)),
        "match_after": _share(_speech_overlap(refs[0].act, timed, delays)),
        "max_move": float(np.abs(moved).max()),
        "confidence": confidence,
    })
    if confidence < _SYNC_MIN_CONFIDENCE:
        result["reason"] = "no reliable match with this video"
        return result
    # Only touch the file when the new timing is clearly better: small gains and
    # small moves are within the noise of the references.
    min_move = _SYNC_MIN_MOVE_SUBS if any(ref.onset_weight for ref in refs) else _SYNC_MIN_MOVE_AUDIO
    result["changed"] = bool(
        result["gain"] >= max(_SYNC_MIN_GAIN, _SYNC_MIN_GAIN_SHARE * abs(after))
        and result["max_move"] >= min_move
    )
    if not result["changed"]:
        result["reason"] = "already in sync"
    return result


def _speech_overlap(act, cues: list, delays) -> tuple[float, float]:
    """(seconds of reference speech under the cues, total seconds of the cues)."""
    total = np.concatenate([[0.0], np.cumsum(act)])
    n = len(act)
    covered = length = 0
    for (start, end), delay in zip(cues, delays):
        a = max(0, min(n, int(round((start + delay) * _SYNC_FS))))
        b = max(0, min(n, int(round((end + delay) * _SYNC_FS))))
        covered += total[b] - total[a]
        length += max(0, int(round((end - start) * _SYNC_FS)))
    return covered / _SYNC_FS, length / _SYNC_FS


def _sync_confidence(aligner, refs: list, union, cues: list, delays) -> float:
    """How far the alignment beats chance: 0 = not at all, 1 = perfect.

    The cues are also moved a third, half and two thirds of the video away,
    where they cannot belong, and aligned there with the same freedom. That
    tells how much speech these lines cover by luck in this video. Subtitles
    that fit cover clearly more in their real place; subtitles for another
    video cover about the same anywhere.
    """
    act = refs[0].act
    n = len(act)
    length = n / _SYNC_FS
    covered, cue_time = _speech_overlap(act, cues, delays)
    # A move must stay out of reach of the real position
    reach = 2 * aligner.window / _SYNC_FS + 20
    shares = [share for share in (1 / 3, 1 / 2, 2 / 3) if min(share, 1 - share) * length > reach]
    if not shares:
        return 1.0   # too short to test
    luck = 0.0
    for share in shares:
        moved = sorted(((start + share * length) % length, end - start) for start, end in cues)
        moved = [(start, start + dur) for start, dur in moved if start + dur <= length]
        if len(moved) < _SYNC_MIN_CUES:
            continue
        centre, _ = _global_offset(union, _activity(moved, n), aligner.window / _SYNC_FS)
        there, kept = _speech_overlap(act, moved, aligner.align(moved, centre)[0])
        if kept > 0:
            luck = max(luck, there * cue_time / kept)
    best = min(cue_time, float(act.sum()) / _SYNC_FS)   # all a perfect fit could cover
    if best - luck <= 1e-6:
        return 0.0
    return max(0.0, min(1.0, (covered - luck) / (best - luck)))


def apply_sync(cues: list[dict], result: dict) -> list[dict]:
    """Return re-timed copies of the cues according to a compute_sync() result."""
    out = []
    for cue, delay in zip(cues, result["delays"]):
        start = cue["start"] * result["ratio"] + delay
        end = cue["end"] * result["ratio"] + delay
        if end <= 0:
            continue  # pushed out before the start of the video
        start = max(0.0, start)
        out.append({"start": start, "end": max(end, start + 0.001), "text": cue["text"]})
    out.sort(key=lambda c: c["start"])
    return out


def _load_sync_sources(video_path: Path, want_audio: bool = True, want_subs: bool = True):
    """Decode the audio and pull out embedded text subtitles in one ffmpeg pass.

    Returns (duration in seconds, pcm, tracks): pcm is 16 kHz mono int16 audio
    (None if unavailable) and tracks is [(language, cues)] for embedded text
    subtitle streams. One pass matters for large files on slow disks.
    """
    probe = subprocess.run(
        ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_streams", "-show_format",
         str(video_path)],
        capture_output=True, text=True)
    try:
        info = json.loads(probe.stdout) if probe.returncode == 0 else {}
    except json.JSONDecodeError:
        info = {}
    streams = info.get("streams", [])
    try:
        duration = float(info.get("format", {}).get("duration", 0) or 0)
    except ValueError:
        duration = 0.0
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None) if want_audio else None
    subs = [s for s in streams
            if s.get("codec_type") == "subtitle" and s.get("codec_name") in _TEXT_SUB_CODECS]
    subs = subs[:_SYNC_MAX_EMBEDDED] if want_subs else []
    if audio is None and not subs:
        return duration, None, []

    # Dialogue sits in the centre channel of a surround mix; favouring it keeps
    # music and effects from hiding speech. A little left/right is mixed in for
    # the odd track whose centre is empty.
    if audio is not None and audio.get("channel_layout") in _CENTRE_LAYOUTS:
        mixes = [["-af", "pan=mono|c0=FC+0.2*FL+0.2*FR"], ["-ac", "1"]]
    else:
        mixes = [["-ac", "1"]]

    pcm = None
    tracks = []
    with tempfile.TemporaryDirectory(prefix="subtitle_tool_sync_") as tmp:
        def run(sub_streams, mix):
            cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(video_path)]
            for k, s in enumerate(sub_streams):
                cmd += ["-map", f"0:{s['index']}", "-f", "srt", str(Path(tmp) / f"sub{k}.srt")]
            if mix is not None:
                cmd += ["-map", f"0:{audio['index']}", "-vn", "-sn"] + mix
                cmd += ["-ar", "16000", "-f", "s16le", "pipe:1"]
            return subprocess.run(cmd, capture_output=True)

        # Try the full job first, then drop what may have made ffmpeg fail
        attempts = [(subs, mix) for mix in mixes] if audio is not None else [(subs, None)]
        if audio is not None and subs:
            attempts.append(([], mixes[-1]))
        done_subs = []
        for sub_streams, mix in attempts:
            proc = run(sub_streams, mix)
            if proc.returncode == 0:
                done_subs = sub_streams
                if mix is not None and len(proc.stdout) >= 2:
                    pcm = np.frombuffer(proc.stdout, dtype=np.int16, count=len(proc.stdout) // 2)
                break
        for k, s in enumerate(done_subs):
            path = Path(tmp) / f"sub{k}.srt"
            if path.exists():
                cues = _read_srt_cues(path)
                if cues:
                    tracks.append((s.get("tags", {}).get("language", "und"), cues))
    if pcm is not None and not duration:
        duration = len(pcm) / 16000.0
    return duration, pcm, tracks


def _detect_speech(pcm) -> list[tuple[float, float]] | None:
    """Speech segments (seconds) in 16 kHz mono int16 audio, or None.

    Uses the Silero VAD model bundled with faster-whisper (CPU, no download).
    The audio is processed in chunks on a few threads.
    """
    try:
        from faster_whisper.vad import VadOptions, get_speech_timestamps
    except Exception:
        return None
    rate = 16000
    try:
        options = VadOptions(**_SYNC_VAD)
    except TypeError:  # older faster-whisper with other option names
        options = VadOptions()

    def run(span):
        lo, hi = span
        audio = pcm[lo:hi].astype(np.float32) / 32768.0
        return [(lo + ts["start"], lo + ts["end"]) for ts in get_speech_timestamps(audio, options)]

    chunk = 10 * 60 * rate
    spans = [(lo, min(lo + chunk, len(pcm))) for lo in range(0, len(pcm), chunk)]
    if not spans:
        return []
    try:
        parts = [run(spans[0])]  # also loads the model before threads start
        workers = min(4, os.cpu_count() or 1, len(spans) - 1)
        if workers > 1:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(workers) as pool:
                parts += list(pool.map(run, spans[1:]))
        else:
            parts += [run(span) for span in spans[1:]]
    except Exception:
        return None
    segments: list[tuple[int, int]] = []
    for part in parts:
        for start, end in part:
            if segments and start - segments[-1][1] <= 0.12 * rate:  # cut by a chunk border
                segments[-1] = (segments[-1][0], end)
            else:
                segments.append((start, end))
    return [(start / rate, end / rate) for start, end in segments]


def _subtitle_ref(name: str, cues: list[dict], n: int) -> "_SyncRef":
    """Build a timing reference from subtitle cues (dialogue only)."""
    spoken = [(c["start"], c["end"]) for c, flag in zip(cues, _dialogue_flags(cues)) if flag]
    return _SyncRef(name, _activity(spoken, n), [start for start, _ in spoken], onset_weight=1.0)


def _pick_embedded(tracks: list, speech_ref, n: int):
    """Choose an embedded subtitle track to align against, if one can be trusted.

    Embedded subtitles give more exact timing than detected speech, but only if
    they fit this video. With audio available each candidate is itself aligned
    against the speech: a track that would have to move is out of sync and is
    skipped. Returns (_SyncRef, note) or (None, note).
    """
    candidates = []
    for language, cues in tracks:
        ref = _subtitle_ref(f"embedded subtitles [{language}]", cues, n)
        if len(ref.onsets) >= 40:
            candidates.append((ref, cues))
    if not candidates:
        return None, ""
    if speech_ref is None:
        ref = max(candidates, key=lambda c: len(c[0].onsets))[0]
        return ref, "not checked against audio"
    # Best overlap with the detected speech first
    candidates.sort(key=lambda c: -float((c[0].act * speech_ref.act).sum()))
    for ref, cues in candidates[:3]:
        spoken = [(c["start"], c["end"]) for c, flag in zip(cues, _dialogue_flags(cues)) if flag]
        aligner = _PiecewiseAligner([speech_ref], span=max(end for _, end in spoken))
        delays, _ = aligner.align(spoken)
        if float((np.abs(delays) <= 0.6).mean()) >= 0.9:
            return ref, "matches the audio"
    return None, "embedded subtitles do not match the audio, ignoring them"


def _format_clock(seconds: float) -> str:
    """Format seconds as H:MM:SS for progress output."""
    seconds = max(0, int(seconds))
    return f"{seconds // 3600}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def _sync_builtin(video_path: Path, srt_path: Path, output_path: Path,
                  reference: str = "auto") -> bool | None:
    """Sync with the built-in piecewise engine.

    Returns True/False for success/failure, or None when the engine could not
    run at all (no usable reference), so the caller can fall back.
    """
    cues = _read_srt_cues(srt_path)
    if not cues:
        print(f"  {C_RED}Sync error:{C_RESET} no subtitles found in {srt_path.name}", file=sys.stderr)
        return False

    doing = {"audio": "Analysing audio", "subs": "Reading embedded subtitles"}.get(
        reference, "Analysing audio and embedded subtitles")
    print(f"  {C_CYAN}{doing}...{C_RESET}")
    duration, pcm, tracks = _load_sync_sources(
        video_path, want_audio=reference != "subs", want_subs=reference != "audio")
    if not duration:
        duration = max(c["end"] for c in cues)  # ffprobe gave no duration
    if duration <= 0:
        return None
    n = int(duration * _SYNC_FS) + 1

    refs = []
    if pcm is not None:
        segments = _detect_speech(pcm)
        if segments:
            refs.append(_SyncRef("audio", _activity(segments, n, max_len=1e9),
                                 [start for start, _ in segments]))
        del pcm
    embedded, note = _pick_embedded(tracks, refs[0] if refs else None, n)
    if embedded is not None:
        refs.append(embedded)
    if not refs:
        return None
    described = " + ".join(ref.name for ref in refs)
    print(f"  Reference: {C_BOLD}{described}{C_RESET}" + (f" {C_DIM}({note}){C_RESET}" if note else ""))

    result = compute_sync(cues, refs)
    if not result["ok"]:
        print(f"  {C_YELLOW}Cannot sync:{C_RESET} {result['reason']}")
        return False
    if result["confidence"] < _SYNC_MIN_CONFIDENCE:
        print(f"  {C_YELLOW}No reliable match with this video{C_RESET} {C_DIM}"
              f"(confidence {result['confidence']:.0%}, need {_SYNC_MIN_CONFIDENCE:.0%}){C_RESET}")
        print(f"  {C_YELLOW}Left unchanged{C_RESET} - are these subtitles for another video?")
        return False
    if not result["changed"]:
        print(f"  {C_GREEN}Already in sync{C_RESET} {C_DIM}"
              f"({result['match_after']:.0%} of the lines fall on speech){C_RESET}")
        if output_path != srt_path:
            shutil.copyfile(srt_path, output_path)
        return True

    ratio = result["ratio"]
    if ratio != 1.0:
        pair = _SYNC_RATIO_NAMES[_SYNC_RATIOS.index(ratio)]
        print(f"  Framerate: times scaled by {C_BOLD}{ratio:.4f}{C_RESET} "
              f"{C_DIM}({pair} fps conversion){C_RESET}")
    dialogue = result["dialogue"]
    runs = result["runs"]
    if len(runs) == 1:
        print(f"  Offset: {C_BOLD}{runs[0][2]:+.2f} s{C_RESET}")
    else:
        print(f"  {C_BOLD}{len(runs)} sections{C_RESET} need different offsets:")
        for first, last, delay in runs:
            begin = cues[dialogue[first]]["start"] * ratio + delay
            end = cues[dialogue[last]]["end"] * ratio + delay
            print(f"    {_format_clock(begin)} - {_format_clock(end)}  {delay:+7.2f} s  "
                  f"{C_DIM}({last - first + 1} lines){C_RESET}")
    _write_srt_cues(apply_sync(cues, result), output_path)
    print(f"  {C_GREEN}Sync complete!{C_RESET} {C_DIM}Lines on speech: "
          f"{result['match_before']:.0%} -> {result['match_after']:.0%}{C_RESET}")
    return True


def _sync_ffsubsync(video_path: Path, srt_path: Path, output_path: Path) -> bool:
    """Sync with the external ffsubsync tool (fallback engine)."""
    if not shutil.which("ffsubsync"):
        print(f"  {C_RED}Sync error:{C_RESET} ffsubsync is not installed "
              f"({C_BOLD}pip install ffsubsync{C_RESET})", file=sys.stderr)
        return False
    base = ["ffsubsync", str(video_path), "-i", str(srt_path), "-o", str(output_path)]
    # --split-penalty (ffsubsync >= 0.5) allows the offset to change along the way
    result = subprocess.run(base + ["--split-penalty"], capture_output=True, text=True)
    if result.returncode != 0 and "split-penalty" in result.stderr:
        result = subprocess.run(base, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  {C_RED}Sync error:{C_RESET} {result.stderr.strip()}", file=sys.stderr)
        return False

    # Show offset if ffsubsync reports it
    for line in result.stderr.splitlines():
        if "offset" in line.lower() or "framerate" in line.lower():
            print(f"  {C_DIM}{line.strip()}{C_RESET}")

    print(f"  {C_GREEN}Sync complete!{C_RESET}")
    return True


# Defaults for sync_subtitles(), set from the command line in main()
_sync_settings = {"engine": "auto", "reference": "auto"}


def sync_subtitles(video_path: Path, srt_path: Path, output_path: Path | None,
                   engine: str | None = None, reference: str | None = None) -> bool:
    """Synchronize an SRT file to a video.

    engine: "builtin" (piecewise alignment against the audio and embedded
    subtitles), "ffsubsync" (external tool) or "auto" (built-in, falling back
    to ffsubsync if it cannot run). reference: what the built-in engine aligns
    against - "auto" (audio plus embedded subtitles that agree with it),
    "audio" or "subs". Both default to the command line settings.
    """
    engine = engine or _sync_settings["engine"]
    reference = reference or _sync_settings["reference"]
    if output_path is None:
        output_path = srt_path  # Overwrite the original file

    print(f"  Syncing: {C_BOLD}{srt_path.name}{C_RESET}")
    print(f"  Against: {C_BOLD}{video_path.name}{C_RESET}")
    if output_path != srt_path:
        print(f"  Saving to: {C_CYAN}{output_path.name}{C_RESET}")

    if engine != "ffsubsync":
        if np is None:
            print(f"  {C_YELLOW}numpy is not installed - cannot use the built-in engine{C_RESET}")
        else:
            try:
                done = _sync_builtin(video_path, srt_path, output_path, reference)
            except Exception as e:
                print(f"  {C_YELLOW}Built-in sync failed:{C_RESET} {e}", file=sys.stderr)
            else:
                if done is not None:
                    return done
                print(f"  {C_YELLOW}No usable audio or embedded subtitles to sync against{C_RESET}")
        if engine == "builtin":
            return False
        print(f"  {C_DIM}Falling back to ffsubsync...{C_RESET}")
    return _sync_ffsubsync(video_path, srt_path, output_path)


# Bitmap subtitle codecs that cannot be extracted to SRT
_BITMAP_SUB_CODECS = {"hdmv_pgs_subtitle", "dvd_subtitle", "dvb_subtitle", "xsub"}


def ffprobe_subtitle_streams(video_path: Path) -> list[dict]:
    """Return list of text-based subtitle streams in the video file.

    Bitmap formats (PGS, VobSub, DVB) are excluded as they cannot be
    converted to SRT.
    """
    cmd = [
        "ffprobe", "-v", "quiet",
        "-print_format", "json",
        "-show_streams",
        "-select_streams", "s",
        str(video_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        return []
    data = json.loads(result.stdout)
    streams = data.get("streams", [])
    # Filter out bitmap subtitle formats
    return [s for s in streams if s.get("codec_name") not in _BITMAP_SUB_CODECS]


def extract_subtitles(video_path: Path, output_path: Path) -> bool:
    """Extract the first SRT stream from the video file."""
    cmd = [
        "ffmpeg", "-y", "-v", "warning",
        "-i", str(video_path),
        "-map", "0:s:0",
        "-f", "srt",
        str(output_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  {C_RED}Extraction error:{C_RESET} {result.stderr.strip()}", file=sys.stderr)
        return False
    return True


def _load_whisper_model(whisper_cls, model_name: str, compute_type: str = "int8",
                        device: str = "auto"):
    """Load a Whisper model with informative progress messages."""
    # CPU does not support float16
    if device == "cpu" and compute_type == "float16":
        compute_type = "int8"

    cache_dir = Path.home() / ".cache" / "huggingface" / "hub"
    model_cached = (cache_dir / f"models--Systran--faster-whisper-{model_name}").exists()

    if model_cached:
        print(f"  {C_CYAN}Loading Whisper model '{model_name}' ({compute_type}, {device})...{C_RESET}")
    else:
        print(f"  {C_CYAN}Downloading Whisper model '{model_name}' "
              f"(first run, may take several minutes)...{C_RESET}")

    model = whisper_cls(model_name, device=device, compute_type=compute_type)
    print(f"  {C_GREEN}Model ready.{C_RESET}")
    return model


def _format_duration(seconds: float) -> str:
    """Format seconds as M:SS or H:MM:SS."""
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m}:{s:02d}"


# Patterns that indicate hallucinated (non-speech) content
_HALLUCINATION_RE = re.compile(
    r"^("
    r"©.*|"                          # Copyright lines
    r"[\u266a-\u266f\u2669]+.*|"     # Music note characters
    r"¶+.*|"                         # Pilcrow symbols
    r"Tack.*för att.*tittade?.*|"    # "Thanks for watching" in Swedish
    r"Thank.* for watching.*|"       # "Thanks for watching" in English
    r"Undertext.*av.*|"              # "Subtitled by" in Swedish
    r"Subtitl.*by.*|"               # "Subtitled by" in English
    r"transcript.*|"                 # Transcript credits
    r"\.{3,}"                        # Just dots
    r")$",
    re.IGNORECASE,
)

# Max characters per subtitle line before splitting (industry standard: 42)
_MAX_LINE_CHARS = 42


def _wrap_subtitle_line(text: str, max_chars: int = _MAX_LINE_CHARS) -> str:
    """Wrap a subtitle line to max 2 lines, balanced around the middle.

    Unlike _split_long_segment this does NOT change segment count or timing —
    it only inserts a newline for display purposes.
    """
    text = text.strip()
    if len(text) <= max_chars:
        return text

    # Already two lines? Check if each fits
    if "\n" in text:
        lines = text.split("\n")
        if all(len(l) <= max_chars for l in lines) and len(lines) <= 2:
            return text

    # Flatten and find best split point near the middle
    flat = text.replace("\n", " ")
    mid = len(flat) / 2
    best_pos = -1
    best_diff = len(flat)

    for i, ch in enumerate(flat):
        if ch == ' ':
            diff = abs(i - mid)
            if diff < best_diff:
                best_diff = diff
                best_pos = i

    if best_pos > 0:
        line1 = flat[:best_pos].rstrip()
        line2 = flat[best_pos + 1:].lstrip()
        if len(line1) <= max_chars and len(line2) <= max_chars:
            return f"{line1}\n{line2}"

    return flat


def _is_hallucination(text: str, duration: float = 0) -> bool:
    """Check if a segment looks like a Whisper hallucination."""
    if _HALLUCINATION_RE.match(text):
        return True
    # Very short segments that are just noise
    if len(text) <= 2 and not text.isalpha():
        return True
    # Long silent gap with short text (music/credits filler)
    if duration > 15 and len(text) < 30:
        return True
    return False


def _split_at_word_boundaries(text: str, max_chars: int) -> list[str]:
    """Split text into chunks of max_chars at word boundaries."""
    words = text.split()
    parts = []
    current = []
    current_len = 0
    for word in words:
        added_len = len(word) + (1 if current else 0)
        if current_len + added_len > max_chars and current:
            parts.append(" ".join(current))
            current = [word]
            current_len = len(word)
        else:
            current.append(word)
            current_len += added_len
    if current:
        parts.append(" ".join(current))
    return parts


def _distribute_time(parts: list[str], start: float, end: float) -> list[dict]:
    """Distribute time proportionally across text parts."""
    total_chars = sum(len(p) for p in parts)
    duration = end - start
    result = []
    t = start
    for part in parts:
        part_dur = duration * (len(part) / total_chars) if total_chars > 0 else 0
        result.append({"start": t, "end": t + part_dur, "text": part.strip()})
        t += part_dur
    return result


def _split_long_segment(start: float, end: float, text: str) -> list[dict]:
    """Split a long subtitle segment into shorter ones.

    Tries sentence boundaries first, then commas, then hard word-boundary split.
    """
    if len(text) <= _MAX_LINE_CHARS:
        return [{"start": start, "end": end, "text": text}]

    # Try sentence boundaries (. ! ? followed by space and uppercase)
    parts = re.split(r'(?<=[.!?])\s+(?=[A-ZÅÄÖ])', text)
    if len(parts) > 1:
        # Recursively split any parts that are still too long
        result = []
        for p in _distribute_time(parts, start, end):
            result.extend(_split_long_segment(p["start"], p["end"], p["text"]))
        return result

    # Try commas/semicolons
    parts = re.split(r'(?<=[,;])\s+', text)
    if len(parts) > 1:
        result = []
        for p in _distribute_time(parts, start, end):
            result.extend(_split_long_segment(p["start"], p["end"], p["text"]))
        return result

    # Hard split at word boundaries
    parts = _split_at_word_boundaries(text, _MAX_LINE_CHARS)
    if len(parts) > 1:
        return _distribute_time(parts, start, end)

    return [{"start": start, "end": end, "text": text}]


def _merge_short_segments(segments: list[tuple]) -> list[tuple]:
    """Merge consecutive short segments into longer ones.

    Prevents excessive fragmentation from Whisper (e.g. 14 tiny segments
    for one sentence).
    """
    if not segments:
        return segments

    merged = [segments[0]]
    for start, end, text in segments[1:]:
        prev_start, prev_end, prev_text = merged[-1]
        prev_dur = prev_end - prev_start
        gap = start - prev_end

        # Merge if: previous segment is short, gap is tiny, and combined text fits
        combined = f"{prev_text} {text}"
        if (prev_dur < 3 and gap < 0.5 and len(prev_text) < 30
                and len(combined) <= _MAX_LINE_CHARS):
            merged[-1] = (prev_start, end, combined)
        else:
            merged.append((start, end, text))

    return merged


def _run_whisper(whisper_model, wav_path: str, video_path: Path,
                 output_path: Path | None, force: bool,
                 language: str | None,
                 coherent: bool = False) -> tuple[bool, list[str], Path | None]:
    """Run Whisper transcription. Returns (already_exists, srt_lines, output_path).

    Raises RuntimeError on CUDA issues (OOM, missing libraries).
    If coherent=True, enables condition_on_previous_text with safeguards
    for better coherence at the cost of potential hallucination loops.
    """
    kwargs = {
        "condition_on_previous_text": coherent,
        "no_speech_threshold": 0.6,
        "hallucination_silence_threshold": 2,  # Skip silent segments >2s
    }
    if coherent:
        kwargs["compression_ratio_threshold"] = 2.4
        kwargs["log_prob_threshold"] = -1.0
        kwargs["repetition_penalty"] = 1.1
    if language:
        kwargs["language"] = language

    segments, info = whisper_model.transcribe(wav_path, **kwargs)
    detected_lang = info.language
    total_dur = info.duration
    print(f"  Detected language: {C_BOLD}{detected_lang}{C_RESET} {C_DIM}(confidence: {info.language_probability:.1%}){C_RESET}")
    print(f"  Duration: {C_BOLD}{_format_duration(total_dur)}{C_RESET}")

    # Determine output path from detected language if not specified
    if output_path is None:
        output_path = video_path.parent / (video_path.stem + f".{detected_lang}.srt")
        if output_path.exists() and not force:
            print(f"  {C_YELLOW}Already exists:{C_RESET} {output_path.name}")
            return True, [], output_path

    print(f"  Saving to: {C_CYAN}{output_path.name}{C_RESET}")

    # Collect and filter segments
    raw_segments = []
    prev_text = ""
    repeat_count = 0
    filtered = 0
    for segment in segments:
        text = segment.text.strip()
        if not text:
            continue

        # Skip repeated text (hallucination loops)
        if text == prev_text:
            repeat_count += 1
            if repeat_count >= 2:
                filtered += 1
                continue
        else:
            repeat_count = 0
        prev_text = text

        # Skip hallucination patterns
        if _is_hallucination(text, segment.end - segment.start):
            filtered += 1
            continue

        raw_segments.append((segment.start, segment.end, text))

        if total_dur > 0:
            pct = min(segment.end / total_dur * 100, 100)
            print(f"\r  {C_CYAN}Transcribing... {pct:.0f}% "
                  f"({_format_duration(segment.end)}/{_format_duration(total_dur)}){C_RESET}",
                  end="", flush=True)

    print()  # Newline after progress

    # Merge consecutive short fragments
    merged_segments = _merge_short_segments(raw_segments)
    merged_count = len(raw_segments) - len(merged_segments)

    # Split long segments
    final_segments = []
    for start, end, text in merged_segments:
        final_segments.extend(_split_long_segment(start, end, text))
    split_count = len(final_segments) - len(merged_segments)

    # Build SRT output
    srt_lines = []
    for idx, seg in enumerate(final_segments, start=1):
        start_ts = format_srt_timestamp(seg["start"])
        end_ts = format_srt_timestamp(seg["end"])
        srt_lines.append(f"{idx}")
        srt_lines.append(f"{start_ts} --> {end_ts}")
        srt_lines.append(seg["text"])
        srt_lines.append("")

    stats = []
    if filtered:
        stats.append(f"filtered {filtered} hallucination(s)")
    if merged_count:
        stats.append(f"merged {merged_count} fragment(s)")
    if split_count:
        stats.append(f"split {split_count} long segment(s)")
    if stats:
        print(f"  {C_DIM}{', '.join(stats).capitalize()}{C_RESET}")

    return False, srt_lines, output_path


def transcribe_with_whisper(video_path: Path, output_path: Path | None,
                            model_name: str, language: str | None,
                            whisper_model=None, force: bool = False,
                            compute_type: str = "int8",
                            device: str = "auto",
                            coherent: bool = False) -> bool:
    """Transcribe audio with faster-whisper and save as SRT.

    If output_path is None, the filename is determined from the detected language.
    If whisper_model is None, the model is loaded automatically.
    On CUDA OOM, automatically falls back to CPU.
    """
    if whisper_model is None:
        try:
            from faster_whisper import WhisperModel
        except ImportError:
            print(f"{C_RED}Error: faster-whisper is not installed.{C_RESET}", file=sys.stderr)
            print(f"Run: {C_BOLD}pip install faster-whisper{C_RESET}", file=sys.stderr)
            return False
        whisper_model = _load_whisper_model(WhisperModel, model_name, compute_type, device)

    # Extract audio to temporary WAV file
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        wav_path = tmp.name

    print(f"  {C_CYAN}Extracting audio...{C_RESET}")
    cmd = [
        "ffmpeg", "-y", "-v", "warning",
        "-i", str(video_path),
        "-vn", "-acodec", "pcm_s16le",
        "-ar", "16000", "-ac", "1",
        wav_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  {C_RED}Audio extraction error:{C_RESET} {result.stderr.strip()}", file=sys.stderr)
        Path(wav_path).unlink(missing_ok=True)
        return False

    print(f"  {C_CYAN}Transcribing...{C_RESET}")

    try:
        already_exists, srt_lines, output_path = _run_whisper(
            whisper_model, wav_path, video_path, output_path, force, language,
            coherent=coherent
        )
        if already_exists:
            Path(wav_path).unlink(missing_ok=True)
            return True

    except RuntimeError as e:
        err = str(e)
        if "not found or cannot be loaded" in err:
            print(f"\n  {C_RED}Error: CUDA library missing:{C_RESET} {e}", file=sys.stderr)
            print(f"  Run: {C_BOLD}pip install nvidia-cublas-cu12 nvidia-cudnn-cu12{C_RESET}", file=sys.stderr)
            Path(wav_path).unlink(missing_ok=True)
            return False

        if "out of memory" in err.lower():
            print(f"  {C_YELLOW}GPU out of memory - falling back to CPU...{C_RESET}", file=sys.stderr)
            try:
                from faster_whisper import WhisperModel
                cpu_type = "int8" if compute_type == "float16" else compute_type
                whisper_model = _load_whisper_model(
                    WhisperModel, model_name, cpu_type, "cpu"
                )
                already_exists, srt_lines, output_path = _run_whisper(
                    whisper_model, wav_path, video_path, output_path, force, language,
                    coherent=coherent
                )
                if already_exists:
                    Path(wav_path).unlink(missing_ok=True)
                    return True
            except Exception as cpu_err:
                print(f"\n  {C_RED}Error: Transcription also failed on CPU:{C_RESET} {cpu_err}",
                      file=sys.stderr)
                print(f"  Try: {C_BOLD}-m medium{C_RESET} or {C_BOLD}-m small{C_RESET}", file=sys.stderr)
                Path(wav_path).unlink(missing_ok=True)
                return False
        else:
            Path(wav_path).unlink(missing_ok=True)
            raise

    output_path.write_text("\n".join(srt_lines), encoding="utf-8")

    # Cleanup
    Path(wav_path).unlink(missing_ok=True)
    return True


def format_srt_timestamp(seconds: float) -> str:
    """Convert seconds to SRT timestamp (HH:MM:SS,mmm)."""
    # Round once on whole milliseconds: truncating the float parts separately
    # turns e.g. 13.255 into 13,254 and loses a millisecond on every rewrite.
    total_ms = int(round(max(0.0, seconds) * 1000))
    hours, rest = divmod(total_ms, 3600000)
    minutes, rest = divmod(rest, 60000)
    secs, millis = divmod(rest, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


LANG_NAMES = {
    "sv": "Swedish", "en": "English", "da": "Danish", "no": "Norwegian",
    "fi": "Finnish", "de": "German", "fr": "French", "es": "Spanish",
    "it": "Italian", "pt": "Portuguese", "ja": "Japanese", "zh": "Chinese",
}


def _srt_ts_to_seconds(ts: str) -> float:
    """Convert SRT timestamp '01:02:03,456' to seconds."""
    h, m, rest = ts.split(":")
    s, ms = rest.split(",")
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000


def _preprocess_for_translation(segments: list[dict]) -> list[dict]:
    """Merge mid-sentence fragments before sending to translation.

    Many SRT files split a single sentence across 2-3 entries with
    tiny gaps (< 150ms). This merges them back so the translator
    sees complete thoughts.
    """
    if not segments:
        return segments

    merged = []
    for seg in segments:
        text = seg["text"].replace("\n", " ").strip()

        if merged:
            prev = merged[-1]
            gap = (_srt_ts_to_seconds(seg["start"])
                   - _srt_ts_to_seconds(prev["end"]))
            prev_text = prev["text"]

            # Merge if: tiny gap + previous doesn't end a sentence + short fragment
            # But cap merged duration and length to avoid giant subtitle blocks
            merged_duration = (_srt_ts_to_seconds(seg["end"])
                               - _srt_ts_to_seconds(prev["start"]))
            should_merge = (
                gap < 0.15
                and prev_text
                and prev_text[-1] not in '.!?"\')'
                and (len(text.split()) <= 3 or text[0].islower())
                and merged_duration <= 7.0
                and len(prev_text) <= 84
            )

            if should_merge:
                prev["text"] = f"{prev_text} {text}"
                prev["end"] = seg["end"]
                continue

        merged.append({**seg, "text": text})

    return merged


def _split_into_scene_batches(segments: list[dict],
                              gap_threshold: float = 4.0,
                              max_batch: int = 200) -> list[list[int]]:
    """Split subtitle segments into scene-based batches.

    Groups segments by natural scene boundaries (time gaps > gap_threshold).
    Small scenes are merged together until max_batch is reached, but a scene
    is never split across batches.

    Returns list of index-lists (indices into the segments list).
    """
    if not segments:
        return []

    # Step 1: identify scene boundaries
    scenes: list[list[int]] = [[0]]
    for i in range(1, len(segments)):
        gap = (_srt_ts_to_seconds(segments[i]["start"])
               - _srt_ts_to_seconds(segments[i - 1]["end"]))
        if gap > gap_threshold:
            scenes.append([i])
        else:
            scenes[-1].append(i)

    # Step 2: merge small scenes into batches without breaking scenes
    batches: list[list[int]] = []
    current: list[int] = []
    for scene in scenes:
        if current and len(current) + len(scene) > max_batch:
            batches.append(current)
            current = []
        current.extend(scene)
    if current:
        batches.append(current)

    return batches


def parse_srt(srt_path: Path) -> list[dict]:
    """Parse an SRT file into a list of {index, start, end, text}."""
    # Try UTF-8 first, fall back to common encodings for older subtitle files
    for enc in ("utf-8-sig", "latin-1"):
        try:
            content = srt_path.read_text(encoding=enc)
            break
        except (UnicodeDecodeError, ValueError):
            continue
    else:
        raise UnicodeDecodeError("utf-8", b"", 0, 1, f"Cannot decode {srt_path}")
    segments = []
    blocks = content.strip().split("\n\n")

    for block in blocks:
        lines = block.strip().split("\n")
        if len(lines) < 3:
            continue
        try:
            index = int(lines[0].strip())
        except ValueError:
            continue
        timestamp_line = lines[1].strip()
        if " --> " not in timestamp_line:
            continue
        start, end = timestamp_line.split(" --> ", 1)
        text = "\n".join(lines[2:])
        segments.append({
            "index": index,
            "start": start.strip(),
            "end": end.strip(),
            "text": text,
        })

    return segments


def write_srt(segments: list[dict], output_path: Path):
    """Write a segment list as an SRT file."""
    lines = []
    for i, seg in enumerate(segments, start=1):
        lines.append(str(i))
        lines.append(f"{seg['start']} --> {seg['end']}")
        lines.append(seg["text"])
        lines.append("")
    output_path.write_text("\n".join(lines), encoding="utf-8")


def opensubtitles_hash(file_path: Path) -> str:
    """Compute the OpenSubtitles hash for a video file."""
    block_size = 65536
    file_size = file_path.stat().st_size

    if file_size < block_size * 2:
        raise ValueError(f"File too small for hash computation ({file_size} bytes)")

    hash_val = file_size
    with open(file_path, 'rb') as f:
        for _ in range(block_size // 8):
            buf = f.read(8)
            hash_val += struct.unpack('<q', buf)[0]
            hash_val &= 0xFFFFFFFFFFFFFFFF

        f.seek(max(0, file_size - block_size))
        for _ in range(block_size // 8):
            buf = f.read(8)
            hash_val += struct.unpack('<q', buf)[0]
            hash_val &= 0xFFFFFFFFFFFFFFFF

    return f"{hash_val:016x}"


def _opensubtitles_request(api_key: str, url: str, data: bytes | None = None,
                           token: str | None = None) -> dict | None:
    """Make an OpenSubtitles API request with retry on rate limit."""
    headers = {
        "Api-Key": api_key,
        "User-Agent": "subtitle-tool v1.0",
    }
    if data:
        headers["Content-Type"] = "application/json"
        headers["Accept"] = "application/json"
    if token:
        headers["Authorization"] = f"Bearer {token}"

    for attempt in range(1, 4):
        req = urllib.request.Request(url, data=data, headers=headers)
        try:
            with urllib.request.urlopen(req) as resp:
                return json.loads(resp.read().decode())
        except urllib.error.HTTPError as e:
            if e.code == 429:
                # Read retry-after header or default to 2s * attempt
                retry_after = int(e.headers.get("Retry-After", attempt * 2))
                print(f"  {C_YELLOW}Rate limited - waiting {retry_after}s...{C_RESET}")
                time.sleep(retry_after)
                continue
            print(f"  {C_RED}OpenSubtitles API error:{C_RESET} {e.code} {e.reason}",
                  file=sys.stderr)
            if e.code == 401:
                print(f"  Set OPENSUBTITLES_USERNAME and OPENSUBTITLES_PASSWORD",
                      file=sys.stderr)
            return None
        except urllib.error.URLError as e:
            print(f"  {C_RED}Network error:{C_RESET} {e.reason}", file=sys.stderr)
            return None

    print(f"  {C_RED}Rate limit exceeded, try again later{C_RESET}", file=sys.stderr)
    return None


def _opensubtitles_search(api_key: str, **params) -> list[dict]:
    """Search the OpenSubtitles API."""
    base_url = "https://api.opensubtitles.com/api/v1/subtitles"
    query_str = urllib.parse.urlencode(params)
    url = f"{base_url}?{query_str}"
    data = _opensubtitles_request(api_key, url)
    return data.get("data", []) if data else []


def _opensubtitles_login(api_key: str, username: str, password: str) -> str | None:
    """Login to OpenSubtitles and return a JWT token."""
    url = "https://api.opensubtitles.com/api/v1/login"
    body = json.dumps({"username": username, "password": password}).encode()
    data = _opensubtitles_request(api_key, url, data=body)
    return data.get("token") if data else None


def _opensubtitles_download(file_id: int, output_path: Path, api_key: str,
                            token: str | None = None) -> bool:
    """Download a subtitle file from OpenSubtitles.com."""
    url = "https://api.opensubtitles.com/api/v1/download"
    body = json.dumps({"file_id": file_id}).encode()
    dl_data = _opensubtitles_request(api_key, url, data=body, token=token)
    if not dl_data:
        return False

    dl_link = dl_data.get("link")
    if not dl_link:
        print(f"  {C_RED}No download link in API response{C_RESET}", file=sys.stderr)
        return False

    try:
        dl_req = urllib.request.Request(dl_link, headers={
            "User-Agent": "subtitle-tool v1.0",
        })
        with urllib.request.urlopen(dl_req) as resp:
            output_path.write_bytes(resp.read())
        return True
    except Exception as e:
        print(f"  {C_RED}Download failed:{C_RESET} {e}", file=sys.stderr)
        return False


def fetch_opensubtitles(video_path: Path, api_key: str, force: bool = False,
                        token: str | None = None) -> bool:
    """Search and download Swedish and English subtitles from OpenSubtitles.com."""
    print(f"\n{C_BOLD}OpenSubtitles: {video_path.name}{C_RESET}")

    try:
        file_hash = opensubtitles_hash(video_path)
    except ValueError as e:
        print(f"  {e}", file=sys.stderr)
        return False
    print(f"  Hash: {C_DIM}{file_hash}{C_RESET}")

    languages = {"en": "English", "sv": "Swedish"}
    any_found = False

    for lang, lang_name in languages.items():
        output_path = video_path.parent / (video_path.stem + f".{lang}.srt")

        if output_path.exists() and not force:
            print(f"  {C_YELLOW}{lang_name} already exists:{C_RESET} {output_path.name}")
            any_found = True
            continue

        # Search by hash
        results = _opensubtitles_search(api_key, moviehash=file_hash, languages=lang)
        hash_matched = [r for r in results if r["attributes"].get("moviehash_match")]
        non_hash = [r for r in results if not r["attributes"].get("moviehash_match")]

        # Fallback: search by filename if no results
        if not results:
            query = video_path.stem.replace(".", " ").replace("_", " ").replace("-", " ")
            results = _opensubtitles_search(api_key, query=query, languages=lang)
            non_hash = results

        if hash_matched:
            best = hash_matched[0]
            attrs = best["attributes"]
            file_id = attrs["files"][0]["file_id"]
            release = attrs.get("release", "unknown")
            print(f"  {C_GREEN}{lang_name} (hash OK):{C_RESET} {release}")
            if _opensubtitles_download(file_id, output_path, api_key, token):
                print(f"  {C_GREEN}Saved:{C_RESET} {output_path.name}")
                any_found = True
        elif non_hash:
            best = non_hash[0]
            attrs = best["attributes"]
            file_id = attrs["files"][0]["file_id"]
            release = attrs.get("release", "unknown")
            print(f"  {C_YELLOW}{lang_name} (hash mismatch):{C_RESET} {release}")
            if _opensubtitles_download(file_id, output_path, api_key, token):
                print(f"  {C_GREEN}Saved:{C_RESET} {output_path.name}")
                print(f"  {C_CYAN}Auto-syncing to video...{C_RESET}")
                sync_subtitles(video_path, output_path, None)
                any_found = True
        else:
            print(f"  {C_DIM}No {lang_name} subtitle found{C_RESET}")

    return any_found


def translate_batch_claude(texts: list[str], source_lang: str, target_lang: str,
                           api_key: str, model: str) -> list[str]:
    """Translate a batch of subtitle lines via the Claude API."""
    source_name = LANG_NAMES.get(source_lang, source_lang)
    target_name = LANG_NAMES.get(target_lang, target_lang)

    # Build numbered input (join multi-line entries with spaces)
    numbered = "\n".join(
        f"{i+1}: {t.replace(chr(10), ' ')}" for i, t in enumerate(texts)
    )

    prompt = (
        f"Translate these subtitle lines from {source_name} to {target_name}.\n\n"
        f"Rules:\n"
        f"- Return ONLY numbered translations, matching input numbering exactly.\n"
        f"- These lines are consecutive dialogue from the same scene — "
        f"maintain consistent tone and character voice across lines.\n"
        f"- This is spoken dialogue from a film/TV show. Use natural, "
        f"colloquial {target_name} appropriate for the tone.\n"
        f"- Adapt idioms and slang to equivalent {target_name} expressions "
        f"rather than translating literally.\n"
        f"- Keep proper nouns, place names, and titles unchanged.\n"
        f"- Keep each line under 42 characters when possible (subtitle display limit).\n"
        f"- Do not add explanations, notes, or commentary.\n\n"
        f"{numbered}"
    )

    body = json.dumps({
        "model": model,
        "max_tokens": 8192,
        "temperature": 0.3,
        "system": (
            "You are an expert subtitle translator for film and television. "
            "You produce natural, idiomatic translations that sound like "
            "real spoken dialogue — not written text. "
            "You match the register and tone of each character: "
            "slang stays slang, formal stays formal. "
            "You adapt idioms to equivalent expressions in the target language "
            "rather than translating literally. "
            "You never explain, add notes, or deviate from the numbered format."
        ),
        "messages": [{"role": "user", "content": prompt}],
    }).encode()

    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages",
        data=body,
        headers={
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
    )

    max_retries = 3
    for attempt in range(1, max_retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read().decode())
            break
        except urllib.error.HTTPError as e:
            error_body = e.read().decode() if e.fp else ""
            if e.code == 529 or e.code == 429:
                # Overloaded or rate limited - retry with backoff
                if attempt < max_retries:
                    wait = attempt * 15
                    print(f"  {C_YELLOW}API busy ({e.code}) - retrying in {wait}s (attempt {attempt}/{max_retries})...{C_RESET}")
                    time.sleep(wait)
                    req = urllib.request.Request(req.full_url, data=body, headers=dict(req.headers))
                    continue
            print(f"  {C_RED}Claude API error:{C_RESET} {e.code} {e.reason}", file=sys.stderr)
            if error_body:
                print(f"  {error_body[:200]}", file=sys.stderr)
            raise
        except (urllib.error.URLError, ConnectionError, OSError) as e:
            if attempt < max_retries:
                wait = attempt * 10
                print(f"  {C_YELLOW}Connection error - retrying in {wait}s (attempt {attempt}/{max_retries})...{C_RESET}")
                time.sleep(wait)
                req = urllib.request.Request(req.full_url, data=body, headers=dict(req.headers))
                continue
            print(f"  {C_RED}Network error:{C_RESET} {e}", file=sys.stderr)
            raise

    response_text = data["content"][0]["text"]
    return _parse_numbered_response(response_text, len(texts), texts)


def _parse_numbered_response(response: str, expected_count: int,
                             fallback_texts: list[str]) -> list[str]:
    """Parse numbered translation response with fallback strategies.

    Handles variants: "N: text", "N. text", "N) text", "N - text".
    Falls back to original text for missing lines.
    """
    lines = response.strip().split("\n")
    result = {}

    for line in lines:
        line = line.strip()
        if not line:
            continue
        m = re.match(r'^(\d+)\s*[.:)\-]\s*(.*)', line)
        if m:
            idx = int(m.group(1))
            text = m.group(2).strip()
            if text:
                result[idx] = text

    output = []
    missing = []
    for i in range(1, expected_count + 1):
        if i in result:
            output.append(result[i])
        else:
            missing.append(i)
            output.append(fallback_texts[i - 1] if i - 1 < len(fallback_texts) else "")

    if missing:
        print(f"  {C_YELLOW}Warning: {len(missing)} line(s) missing from response, "
              f"kept original: {missing[:10]}{'...' if len(missing) > 10 else ''}{C_RESET}")

    return output


_helsinki_model = None
_helsinki_tokenizer = None


def translate_batch_helsinki(texts: list[str], source_lang: str,
                            target_lang: str) -> list[str]:
    """Translate a batch of subtitle lines using Helsinki-NLP/opus-mt.

    Lightweight local translation (~300MB model). No GPU required.
    Quality is basic machine translation — no context awareness or idiom
    handling, but works well for straightforward dialogue.
    """
    global _helsinki_model, _helsinki_tokenizer
    if _helsinki_model is None:
        try:
            from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        except ImportError:
            print(f"  {C_RED}Error: transformers not installed.{C_RESET}", file=sys.stderr)
            print(f"  Run: {C_BOLD}pip install transformers sentencepiece torch{C_RESET}", file=sys.stderr)
            raise
        import logging
        logging.getLogger("transformers").setLevel(logging.ERROR)
        model_name = f"Helsinki-NLP/opus-mt-{source_lang}-{target_lang}"
        print(f"  {C_DIM}Loading {model_name}...{C_RESET}")
        _helsinki_tokenizer = AutoTokenizer.from_pretrained(model_name)
        _helsinki_model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        _helsinki_model.eval()

    import torch
    # Flatten multi-line entries and translate in batches
    flat_texts = [t.replace("\n", " ").strip() for t in texts]
    translated = []
    batch_size = 16
    for i in range(0, len(flat_texts), batch_size):
        chunk = flat_texts[i:i + batch_size]
        inputs = _helsinki_tokenizer(chunk, return_tensors="pt", padding=True,
                                     truncation=True, max_length=512)
        with torch.no_grad():
            # Cap output at ~1.5x source token count to keep subtitle length sane
            max_src_tokens = inputs["input_ids"].shape[1]
            outputs = _helsinki_model.generate(
                **inputs,
                max_length=int(max_src_tokens * 1.5) + 10,
                num_beams=4,
                length_penalty=0.8,  # prefer shorter translations
                no_repeat_ngram_size=3,
            )
        translated.extend(_helsinki_tokenizer.batch_decode(outputs,
                                                           skip_special_tokens=True))
    return translated


def translate_batch_ollama(texts: list[str], source_lang: str,
                           target_lang: str, model: str) -> list[str]:
    """Translate a batch of subtitle lines using a local Ollama model.

    Requires Ollama running locally (default: http://localhost:11434).
    Good quality with context awareness when using scene-based batches.
    """
    source_name = LANG_NAMES.get(source_lang, source_lang)
    target_name = LANG_NAMES.get(target_lang, target_lang)

    numbered = "\n".join(
        f"{i+1}: {t.replace(chr(10), ' ')}" for i, t in enumerate(texts)
    )

    prompt = (
        f"Translate these subtitle lines from {source_name} to {target_name}.\n\n"
        f"Rules:\n"
        f"- Return ONLY numbered translations, matching input numbering exactly.\n"
        f"- These lines are consecutive dialogue from the same scene — "
        f"maintain consistent tone and character voice across lines.\n"
        f"- This is spoken dialogue from a film/TV show. Use natural, "
        f"colloquial {target_name} appropriate for the tone.\n"
        f"- Adapt idioms and slang to equivalent {target_name} expressions "
        f"rather than translating literally.\n"
        f"- Keep proper nouns, place names, and titles unchanged.\n"
        f"- Keep each line under 42 characters when possible (subtitle display limit).\n"
        f"- Do not add explanations, notes, or commentary.\n\n"
        f"{numbered}"
    )

    system_msg = (
        "You are an expert subtitle translator for film and television. "
        "You produce natural, idiomatic translations that sound like "
        "real spoken dialogue — not written text. "
        "You match the register and tone of each character: "
        "slang stays slang, formal stays formal. "
        "You adapt idioms to equivalent expressions in the target language "
        "rather than translating literally. "
        "You never explain, add notes, or deviate from the numbered format."
    )

    body = json.dumps({
        "model": model,
        "messages": [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
    }).encode()

    ollama_url = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
    req = urllib.request.Request(
        f"{ollama_url}/api/chat",
        data=body,
        headers={"content-type": "application/json"},
    )

    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            data = json.loads(resp.read().decode())
    except urllib.error.URLError as e:
        print(f"  {C_RED}Ollama connection error:{C_RESET} {e}", file=sys.stderr)
        print(f"  Is Ollama running? Try: {C_BOLD}ollama serve{C_RESET}", file=sys.stderr)
        raise
    except Exception as e:
        print(f"  {C_RED}Ollama error:{C_RESET} {e}", file=sys.stderr)
        raise

    response_text = data.get("message", {}).get("content", "")
    # Strip <think>...</think> blocks (Qwen3 thinking mode)
    response_text = re.sub(r'<think>.*?</think>', '', response_text, flags=re.DOTALL).strip()
    return _parse_numbered_response(response_text, len(texts), texts)


def translate_batch_claude_code(texts: list[str], source_lang: str,
                                target_lang: str, model: str | None) -> list[str]:
    """Translate using Claude Code CLI (claude -p).

    Uses the user's existing Claude subscription — no API key needed.
    Requires 'claude' to be installed and authenticated.
    """
    source_name = LANG_NAMES.get(source_lang, source_lang)
    target_name = LANG_NAMES.get(target_lang, target_lang)

    numbered = "\n".join(
        f"{i+1}: {t.replace(chr(10), ' ')}" for i, t in enumerate(texts)
    )

    prompt = (
        f"Translate these subtitle lines from {source_name} to {target_name}.\n\n"
        f"Rules:\n"
        f"- Return ONLY numbered translations, matching input numbering exactly.\n"
        f"- These lines are consecutive dialogue from the same scene — "
        f"maintain consistent tone and character voice across lines.\n"
        f"- This is spoken dialogue from a film/TV show. Use natural, "
        f"colloquial {target_name} appropriate for the tone.\n"
        f"- Adapt idioms and slang to equivalent {target_name} expressions "
        f"rather than translating literally.\n"
        f"- Keep proper nouns, place names, and titles unchanged.\n"
        f"- Keep each line under 42 characters when possible (subtitle display limit).\n"
        f"- Do not add explanations, notes, or commentary.\n\n"
        f"{numbered}"
    )

    cmd = ["claude", "-p", "--no-session-persistence", "--tools", ""]
    if model:
        cmd += ["--model", model]
    cmd += ["--system-prompt",
            "You are an expert subtitle translator for film and television. "
            "You produce natural, idiomatic translations that sound like "
            "real spoken dialogue — not written text. "
            "You match the register and tone of each character: "
            "slang stays slang, formal stays formal. "
            "You adapt idioms to equivalent expressions in the target language "
            "rather than translating literally. "
            "You never explain, add notes, or deviate from the numbered format."]

    try:
        result = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=300)
    except FileNotFoundError:
        print(f"  {C_RED}Error: 'claude' command not found.{C_RESET}", file=sys.stderr)
        print(f"  Install Claude Code: {C_BOLD}npm install -g @anthropic-ai/claude-code{C_RESET}", file=sys.stderr)
        raise
    except subprocess.TimeoutExpired:
        print(f"  {C_RED}Error: Claude Code timed out after 300s{C_RESET}", file=sys.stderr)
        raise

    if result.returncode != 0:
        error = result.stderr.strip() if result.stderr else ""
        output = result.stdout.strip() if result.stdout else ""
        detail = error or output or "unknown error (exit code {})".format(result.returncode)
        print(f"  {C_RED}Claude Code error:{C_RESET} {detail[:500]}", file=sys.stderr)
        raise RuntimeError(f"claude -p failed (exit {result.returncode})")

    return _parse_numbered_response(result.stdout.strip(), len(texts), texts)


# Pre-configured OpenAI-compatible providers (base_url, env_var_for_key, default_model)
_OPENAI_PROVIDERS = {
    "groq": (
        "https://api.groq.com/openai/v1",
        "GROQ_API_KEY",
        "llama-3.3-70b-versatile",
    ),
    "gemini": (
        "https://generativelanguage.googleapis.com/v1beta/openai",
        "GEMINI_API_KEY",
        "gemini-2.5-flash",
    ),
    "github": (
        "https://models.github.ai/inference",
        "GITHUB_TOKEN",
        "openai/gpt-4o-mini",
    ),
    "mistral": (
        "https://api.mistral.ai/v1",
        "MISTRAL_API_KEY",
        "mistral-small-latest",
    ),
    "openrouter": (
        "https://openrouter.ai/api/v1",
        "OPENROUTER_API_KEY",
        "meta-llama/llama-3.3-70b-instruct:free",
    ),
    "deepseek": (
        "https://api.deepseek.com/v1",
        "DEEPSEEK_API_KEY",
        "deepseek-chat",
    ),
    "openai": (
        "https://api.openai.com/v1",
        "OPENAI_API_KEY",
        "gpt-4o-mini",
    ),
}


def translate_batch_openai(texts: list[str], source_lang: str,
                           target_lang: str, api_key: str,
                           model: str, base_url: str) -> list[str]:
    """Translate via any OpenAI-compatible API (Groq, Gemini, GitHub, Mistral, etc.)."""
    source_name = LANG_NAMES.get(source_lang, source_lang)
    target_name = LANG_NAMES.get(target_lang, target_lang)

    numbered = "\n".join(
        f"{i+1}: {t.replace(chr(10), ' ')}" for i, t in enumerate(texts)
    )

    prompt = (
        f"Translate these subtitle lines from {source_name} to {target_name}.\n\n"
        f"Rules:\n"
        f"- Return ONLY numbered translations, matching input numbering exactly.\n"
        f"- These lines are consecutive dialogue from the same scene — "
        f"maintain consistent tone and character voice across lines.\n"
        f"- This is spoken dialogue from a film/TV show. Use natural, "
        f"colloquial {target_name} appropriate for the tone.\n"
        f"- Adapt idioms and slang to equivalent {target_name} expressions "
        f"rather than translating literally.\n"
        f"- Keep proper nouns, place names, and titles unchanged.\n"
        f"- Keep each line under 42 characters when possible (subtitle display limit).\n"
        f"- Do not add explanations, notes, or commentary.\n\n"
        f"{numbered}"
    )

    system_msg = (
        "You are an expert subtitle translator for film and television. "
        "You produce natural, idiomatic translations that sound like "
        "real spoken dialogue — not written text. "
        "You match the register and tone of each character: "
        "slang stays slang, formal stays formal. "
        "You adapt idioms to equivalent expressions in the target language "
        "rather than translating literally. "
        "You never explain, add notes, or deviate from the numbered format."
    )

    body = json.dumps({
        "model": model,
        "temperature": 0.3,
        "messages": [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": prompt},
        ],
    }).encode()

    url = f"{base_url.rstrip('/')}/chat/completions"
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "subtitle-tool/1.0",
        },
    )

    max_retries = 3
    for attempt in range(1, max_retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read().decode())
            break
        except urllib.error.HTTPError as e:
            error_body = e.read().decode() if e.fp else ""
            if e.code in (429, 529) and attempt < max_retries:
                wait = attempt * 15
                print(f"  {C_YELLOW}API busy ({e.code}) - retrying in {wait}s (attempt {attempt}/{max_retries})...{C_RESET}")
                time.sleep(wait)
                req = urllib.request.Request(url, data=body, headers=dict(req.headers))
                continue
            print(f"  {C_RED}API error:{C_RESET} {e.code} {e.reason}", file=sys.stderr)
            if error_body:
                print(f"  {error_body[:200]}", file=sys.stderr)
            raise
        except (urllib.error.URLError, ConnectionError, OSError) as e:
            if attempt < max_retries:
                wait = attempt * 10
                print(f"  {C_YELLOW}Connection error - retrying in {wait}s (attempt {attempt}/{max_retries})...{C_RESET}")
                time.sleep(wait)
                req = urllib.request.Request(url, data=body, headers=dict(req.headers))
                continue
            print(f"  {C_RED}Network error:{C_RESET} {e}", file=sys.stderr)
            raise

    response_text = data["choices"][0]["message"]["content"]
    # Strip <think>...</think> blocks (some models include reasoning)
    response_text = re.sub(r'<think>.*?</think>', '', response_text, flags=re.DOTALL).strip()
    return _parse_numbered_response(response_text, len(texts), texts)


def _translate_output_path(srt_path: Path, target_lang: str) -> Path:
    """Determine output filename for translation."""
    stem = srt_path.stem
    # Check if stem ends with .xx (language code)
    parts = stem.rsplit(".", 1)
    if len(parts) == 2 and len(parts[1]) == 2 and parts[1].isalpha():
        return srt_path.parent / f"{parts[0]}.{target_lang}.srt"
    return srt_path.parent / f"{stem}.{target_lang}.srt"


def translate_subtitles(srt_path: Path, target_lang: str, api_key: str,
                        model: str, force: bool,
                        backend: str = "claude") -> bool:
    """Translate an SRT file to another language.

    Backends: helsinki (local opus-mt), ollama (local LLM),
    groq/gemini/github/mistral/openrouter/deepseek/openai (cloud),
    claude (Anthropic API).
    """
    output_path = _translate_output_path(srt_path, target_lang)

    if output_path.exists() and not force:
        print(f"  {C_YELLOW}Already exists:{C_RESET} {output_path.name} (use --force to overwrite)")
        return True

    print(f"\n{C_BOLD}Translating:{C_RESET} {srt_path.name} -> {C_CYAN}{output_path.name}{C_RESET}")

    segments = parse_srt(srt_path)
    if not segments:
        print("  No subtitles to translate", file=sys.stderr)
        return False

    # Merge mid-sentence fragments for better translation context
    original_count = len(segments)
    segments = _preprocess_for_translation(segments)
    if len(segments) < original_count:
        print(f"  Merged {original_count - len(segments)} fragment(s)")

    # Detect source language from filename
    stem_parts = srt_path.stem.rsplit(".", 1)
    if len(stem_parts) == 2 and len(stem_parts[1]) == 2 and stem_parts[1].isalpha():
        source_lang = stem_parts[1]
    else:
        source_lang = "en"

    target_name = LANG_NAMES.get(target_lang, target_lang)
    print(f"  Language: {C_BOLD}{source_lang} -> {target_lang}{C_RESET} ({target_name})")
    print(f"  Backend: {C_DIM}{backend}{C_RESET}" + (f" ({model})" if model else ""))
    print(f"  Subtitle count: {C_BOLD}{len(segments)}{C_RESET}")

    # Split into scene-based batches (never breaks mid-scene)
    # Smaller batches for backends with tighter limits
    _batch_limits = {"claude-code": 50, "groq": 100}
    max_batch = _batch_limits.get(backend, 200)
    all_texts = [s["text"] for s in segments]
    batches = _split_into_scene_batches(segments, gap_threshold=4.0, max_batch=max_batch)
    total_batches = len(batches)
    translated_texts = [""] * len(all_texts)

    for batch_num, indices in enumerate(batches, 1):
        batch = [all_texts[i] for i in indices]

        if total_batches > 1:
            print(f"  {C_CYAN}Translating batch {batch_num}/{total_batches} ({len(batch)} lines)...{C_RESET}")
        else:
            print(f"  {C_CYAN}Translating {len(batch)} lines...{C_RESET}")

        try:
            if backend == "helsinki":
                result = translate_batch_helsinki(batch, source_lang, target_lang)
            elif backend == "ollama":
                result = translate_batch_ollama(batch, source_lang, target_lang, model)
            elif backend == "claude-code":
                result = translate_batch_claude_code(batch, source_lang, target_lang, model)
            elif backend in _OPENAI_PROVIDERS:
                base_url, _, _ = _OPENAI_PROVIDERS[backend]
                result = translate_batch_openai(
                    batch, source_lang, target_lang, api_key, model, base_url
                )
            else:
                result = translate_batch_claude(
                    batch, source_lang, target_lang, api_key, model
                )
        except Exception as e:
            print(f"  {C_RED}Translation error:{C_RESET} {e}", file=sys.stderr)
            return False

        # Validate line count
        if len(result) != len(batch):
            print(f"  {C_YELLOW}Warning: got {len(result)} lines, expected {len(batch)}{C_RESET}",
                  file=sys.stderr)
            while len(result) < len(batch):
                result.append(batch[len(result)])
            result = result[:len(batch)]

        for idx, text in zip(indices, result):
            translated_texts[idx] = text

        # Delay between batches to respect rate limits (Groq free: 12K TPM)
        if batch_num < total_batches:
            delay = 8 if backend == "groq" else 2
            time.sleep(delay)

    # Build output segments with original timestamps (wrap long lines for display)
    output_segments = []
    for seg, text in zip(segments, translated_texts):
        output_segments.append({
            "index": seg["index"],
            "start": seg["start"],
            "end": seg["end"],
            "text": _wrap_subtitle_line(text),
        })

    write_srt(output_segments, output_path)
    print(f"  {C_GREEN}Done! Saved: {output_path.name} ({len(segments)} lines translated){C_RESET}")

    # Auto-sync translated subs against video if we can find it
    video = _find_video_for_srt(output_path)
    if video:
        print(f"  {C_DIM}Auto-syncing translated subs...{C_RESET}")
        sync_subtitles(video, output_path, output_path)
    return True


def process_file(video_path: Path, force: bool, model: str,
                 language: str | None, only_whisper: bool = False,
                 whisper_model=None, compute_type: str = "int8",
                 device: str = "auto",
                 os_api_key: str | None = None,
                 os_token: str | None = None,
                 coherent: bool = False) -> bool:
    """Process a video file - extract, download, or transcribe subtitles.

    Priority: 1) embedded subs, 2) OpenSubtitles, 3) Whisper transcription.
    """
    print(f"\n{C_BOLD}Processing: {video_path.name}{C_RESET}")

    if not only_whisper:
        # Step 1: Check for embedded subtitles
        streams = ffprobe_subtitle_streams(video_path)
        if streams:
            codec = streams[0].get("codec_name", "unknown")
            lang = streams[0].get("tags", {}).get("language", "und")
            output_path = video_path.parent / (video_path.stem + f".{lang}.srt")
            if output_path.exists() and not force:
                print(f"  {C_YELLOW}Already exists:{C_RESET} {output_path.name}")
                return True
            print(f"  Found embedded subtitle: {C_BOLD}{codec}{C_RESET} ({lang})")
            print(f"  Extracting to: {C_CYAN}{output_path.name}{C_RESET}")
            return extract_subtitles(video_path, output_path)

        # Step 2: Try OpenSubtitles if credentials are available
        if os_api_key:
            if fetch_opensubtitles(video_path, os_api_key, force, os_token):
                return True

        print(f"  {C_DIM}No subtitles found - falling back to Whisper{C_RESET}")
    else:
        print(f"  Starting Whisper transcription {C_DIM}(--only-whisper){C_RESET}")

    # Step 3: Whisper transcription
    if language:
        output_path = video_path.parent / (video_path.stem + f".{language}.srt")
        if output_path.exists() and not force:
            print(f"  {C_YELLOW}Already exists:{C_RESET} {output_path.name}")
            return True
    else:
        output_path = None  # Determined by detected language

    return transcribe_with_whisper(video_path, output_path, model, language,
                                   whisper_model, force, compute_type, device,
                                   coherent=coherent)


def main():
    parser = argparse.ArgumentParser(
        description="Extract, transcribe, or translate subtitles for video files"
    )
    parser.add_argument(
        "path",
        help="Path to video file or directory (batch mode)"
    )
    parser.add_argument(
        "-l", "--language",
        default=None,
        help="Whisper language (default: auto-detect)"
    )
    parser.add_argument(
        "-m", "--model",
        default="large-v3",
        help="Whisper model (default: large-v3)"
    )
    parser.add_argument(
        "-c", "--compute-type",
        default="int8",
        help="Whisper compute type: int8, float16, float32 (default: int8)"
    )
    parser.add_argument(
        "-d", "--device",
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Device for Whisper: auto, cuda, cpu (default: auto)"
    )
    parser.add_argument(
        "-f", "--force",
        action="store_true",
        help="Overwrite existing subtitle files"
    )
    parser.add_argument(
        "-s", "--sync",
        metavar="SRT",
        help="Sync an SRT file to video audio (requires: video_path + --sync sub.srt)"
    )
    parser.add_argument(
        "-o", "--output",
        default=None,
        help="Output file for --sync (default: overwrite input)"
    )
    parser.add_argument(
        "--sync-engine",
        default="auto",
        choices=["auto", "builtin", "ffsubsync"],
        help="Sync engine: builtin (piecewise, handles offsets that change at act/ad "
             "breaks), ffsubsync (external tool), auto (builtin, ffsubsync as fallback; default)"
    )
    parser.add_argument(
        "--sync-ref",
        default="auto",
        choices=["auto", "audio", "subs"],
        help="What the builtin engine syncs against: audio (detected speech), subs "
             "(embedded subtitle track, fast but unchecked), auto (audio plus embedded "
             "subtitles that agree with it; default)"
    )
    parser.add_argument(
        "-w", "--only-whisper",
        action="store_true",
        help="Skip embedded subtitles, always use Whisper"
    )
    parser.add_argument(
        "--opensubtitles",
        action="store_true",
        help="Download Swedish and English subtitles from OpenSubtitles.com"
    )
    parser.add_argument(
        "-t", "--translate-subs",
        metavar="SRT",
        help="Translate an SRT file to another language (requires: --to)"
    )
    parser.add_argument(
        "--to",
        default=None,
        help="Target language for --translate-subs (e.g. sv, en, de, fr)"
    )
    parser.add_argument(
        "--translate-model",
        default=None,
        help="Model for translation (default varies per backend)"
    )
    parser.add_argument(
        "--translate-backend",
        default="mistral",
        choices=["claude", "claude-code", "helsinki", "ollama"] + list(_OPENAI_PROVIDERS.keys()),
        help="Translation backend: mistral (cloud, free, default), groq (cloud, free, fast), helsinki (local, free), "
             "ollama (local LLM), claude-code (Claude subscription via CLI), "
             "gemini/github/mistral/openrouter/deepseek/openai (cloud), "
             "claude (Anthropic API key)"
    )
    parser.add_argument(
        "--coherent",
        action="store_true",
        help="Enable Whisper coherence mode (condition_on_previous_text=True with "
             "hallucination safeguards). Better for dialogue-heavy content."
    )
    args = parser.parse_args()

    _sync_settings["engine"] = args.sync_engine
    _sync_settings["reference"] = args.sync_ref

    # Check dependencies based on mode
    if args.sync:
        check_dependencies(needs_ffmpeg=True, needs_sync=True, sync_engine=args.sync_engine)
    elif not args.opensubtitles and not args.translate_subs:
        check_dependencies(needs_ffmpeg=True, needs_whisper=args.only_whisper)

    target = Path(args.path)

    # Sync mode: sync an SRT to video audio
    if args.sync:
        srt_path = Path(args.sync)
        if not target.is_file():
            print(f"Video file not found: {target}", file=sys.stderr)
            sys.exit(1)
        if not srt_path.is_file():
            print(f"SRT file not found: {srt_path}", file=sys.stderr)
            sys.exit(1)
        out = Path(args.output) if args.output else None
        success = sync_subtitles(target, srt_path, out)
        sys.exit(0 if success else 1)

    # OpenSubtitles login (if credentials are available)
    os_api_key = os.environ.get("OPENSUBTITLES_API_KEY")
    os_token = None
    if os_api_key:
        os_user = os.environ.get("OPENSUBTITLES_USERNAME")
        os_pass = os.environ.get("OPENSUBTITLES_PASSWORD")
        if os_user and os_pass:
            print(f"{C_CYAN}OpenSubtitles: logging in as {os_user}...{C_RESET}")
            os_token = _opensubtitles_login(os_api_key, os_user, os_pass)
            if os_token:
                print(f"{C_GREEN}OpenSubtitles: login OK{C_RESET}")
            else:
                print(f"{C_YELLOW}OpenSubtitles: login failed, downloads may fail{C_RESET}")

    # OpenSubtitles-only mode: just download subtitles
    if args.opensubtitles:
        if not os_api_key:
            print(f"{C_RED}Error: OPENSUBTITLES_API_KEY is not set.{C_RESET}", file=sys.stderr)
            print(f"See README for instructions.", file=sys.stderr)
            sys.exit(1)
        if target.is_file():
            if target.suffix.lower() not in VIDEO_EXTENSIONS:
                print(f"{C_YELLOW}Warning: {target.suffix} is not a known video format{C_RESET}", file=sys.stderr)
            success = fetch_opensubtitles(target, os_api_key, args.force, os_token)
            sys.exit(0 if success else 1)
        elif target.is_dir():
            video_files = sorted(
                f for f in target.rglob("*")
                if f.is_file() and f.suffix.lower() in VIDEO_EXTENSIONS
            )
            if not video_files:
                print(f"No video files found in: {target}")
                sys.exit(1)
            print(f"Found {C_BOLD}{len(video_files)}{C_RESET} video files in: {target}")
            for vf in video_files:
                fetch_opensubtitles(vf, os_api_key, args.force, os_token)
                time.sleep(1)  # Rate limit courtesy
            sys.exit(0)
        else:
            print(f"Path not found: {target}", file=sys.stderr)
            sys.exit(1)

    # Translate mode
    if args.translate_subs:
        if not args.to:
            print(f"{C_RED}Error: --translate-subs requires --to (target language){C_RESET}", file=sys.stderr)
            print("Example: --translate-subs movie.en.srt --to sv", file=sys.stderr)
            sys.exit(1)

        backend = args.translate_backend
        # Resolve model: use explicit --translate-model, or backend default
        _backend_defaults = {
            "claude": "claude-haiku-4-5-20251001",
            "ollama": "qwen3:8b",
            "helsinki": None,  # model auto-constructed from language pair
        }
        # Add defaults from OpenAI providers
        for pname, (_, _, default_model) in _OPENAI_PROVIDERS.items():
            _backend_defaults[pname] = default_model
        model = args.translate_model or _backend_defaults.get(backend)

        # Resolve API key based on backend
        api_key = None
        if backend == "claude":
            api_key = os.environ.get("ANTHROPIC_API_KEY")
            if not api_key:
                print(f"{C_RED}Error: ANTHROPIC_API_KEY is not set.{C_RESET}", file=sys.stderr)
                print(f"  Use --translate-backend helsinki or ollama for local translation.", file=sys.stderr)
                sys.exit(1)
        elif backend in _OPENAI_PROVIDERS:
            _, env_var, _ = _OPENAI_PROVIDERS[backend]
            api_key = os.environ.get(env_var)
            if not api_key:
                print(f"{C_RED}Error: {env_var} is not set.{C_RESET}", file=sys.stderr)
                print(f"  Get a free API key and set: export {env_var}=your-key", file=sys.stderr)
                sys.exit(1)

        srt_target = Path(args.translate_subs)
        if srt_target.is_file():
            success = translate_subtitles(
                srt_target, args.to, api_key, model, args.force, backend=backend
            )
            sys.exit(0 if success else 1)
        elif srt_target.is_dir():
            srt_files = sorted(
                f for f in srt_target.rglob("*")
                if f.is_file() and f.suffix.lower() == ".srt"
                and not f.stem.endswith(f".{args.to}")  # skip already-translated
            )
            if not srt_files:
                print(f"No SRT files found in: {srt_target}")
                sys.exit(1)
            print(f"Found {C_BOLD}{len(srt_files)}{C_RESET} SRT files in: {srt_target}")
            ok = 0
            for sf in srt_files:
                if translate_subtitles(
                    sf, args.to, api_key, model, args.force, backend=backend
                ):
                    ok += 1
            print(f"\n{C_GREEN}Done!{C_RESET} {ok}/{len(srt_files)} translated.")
            sys.exit(0 if ok == len(srt_files) else 1)
        else:
            print(f"SRT file not found: {srt_target}", file=sys.stderr)
            sys.exit(1)

    if target.is_file():
        if target.suffix.lower() not in VIDEO_EXTENSIONS:
            print(f"{C_YELLOW}Warning: {target.suffix} is not a known video format{C_RESET}", file=sys.stderr)
        success = process_file(target, args.force, args.model, args.language,
                               args.only_whisper, compute_type=args.compute_type,
                               device=args.device,
                               os_api_key=os_api_key, os_token=os_token,
                               coherent=args.coherent)
        sys.exit(0 if success else 1)

    elif target.is_dir():
        video_files = sorted(
            f for f in target.rglob("*")
            if f.is_file() and f.suffix.lower() in VIDEO_EXTENSIONS
        )
        if not video_files:
            print(f"No video files found in: {target}")
            sys.exit(1)

        print(f"Found {len(video_files)} video files in: {target}")

        # Load Whisper model once for batch mode
        whisper_model = None
        try:
            from faster_whisper import WhisperModel
            whisper_model = _load_whisper_model(WhisperModel, args.model,
                                                args.compute_type, args.device)
        except ImportError:
            pass  # Handled per file if Whisper is needed

        ok = 0
        fail = 0
        for vf in video_files:
            if process_file(vf, args.force, args.model, args.language,
                            args.only_whisper, whisper_model, args.compute_type,
                            args.device, os_api_key, os_token,
                            coherent=args.coherent):
                ok += 1
            else:
                fail += 1

        print(f"\n{C_GREEN}Done!{C_RESET} {ok} succeeded, {f'{C_RED}{fail}{C_RESET}' if fail else '0'} failed out of {len(video_files)} files.")
        sys.exit(0 if fail == 0 else 1)

    else:
        print(f"Path not found: {target}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    main()
