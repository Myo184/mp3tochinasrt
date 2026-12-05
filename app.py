# ================================================================
# CHINESE SUBTITLE STUDIO V10 - PAUSE-FIRST, SPEECH-TIMED CAPTIONS
# Cuts immediately when the speaker pauses (1 natural line per turn)
# GOOGLE COLAB + TESLA T4 GPU + CUDA 12
# QWEN3-ASR + WHISPER LARGE-V3 + CLOUDFLARE QUICK TUNNEL
# ONE CELL - ONE RUN
# ================================================================

import os
from bisect import bisect_right
import sys
import re
import glob
import gc
from types import SimpleNamespace
import time
import ctypes
import subprocess
import urllib.request
import traceback
from concurrent.futures import ThreadPoolExecutor, wait
from threading import Lock
import html
import math
import textwrap
import uuid
from pathlib import Path

print("=" * 65)
print("CHINESE SUBTITLE STUDIO V10 (PAUSE-FIRST)")
print("=" * 65)

# ================================================================
# 1. INSTALL DEPENDENCIES
# ================================================================

print("\n[1/9] Installing dependencies...")

packages = [
    "av==18.1.0",
    "faster-whisper==1.2.1",
    "gradio==5.49.1",
    "nvidia-cublas-cu12",
    "nvidia-cudnn-cu12==9.*",
    "opencc-python-reimplemented",
    "jieba",
    "pyannote.audio>=4,<5",
    "funasr",
    "qwen-asr"
]


def missing_requirements(requirements):
    """Return only the requirements that are not already satisfied."""
    from importlib import metadata
    from packaging.requirements import Requirement
    missing = []
    for text in requirements:
        try:
            requirement = Requirement(text)
            installed = metadata.version(requirement.name)
            if requirement.specifier and not requirement.specifier.contains(
                    installed, prereleases=True):
                missing.append(text)
        except Exception:
            missing.append(text)
    return missing


def run_streaming(command, quiet_after=30):
    """Run a command, show its output live, and print a heartbeat when silent."""
    import threading
    started = time.monotonic()
    state = {"last": started, "done": False}

    def heartbeat():
        while not state["done"]:
            time.sleep(5)
            idle = time.monotonic() - state["last"]
            if not state["done"] and idle >= quiet_after:
                print(f"  ... still working ({time.monotonic() - started:.0f}s elapsed)",
                      flush=True)
                state["last"] = time.monotonic()

    threading.Thread(target=heartbeat, daemon=True).start()
    process = subprocess.Popen(command, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in process.stdout:
        line = line.rstrip()
        if line:
            state["last"] = time.monotonic()
            print(f"  [{time.monotonic() - started:4.0f}s] {line[:150]}", flush=True)
    code = process.wait()
    state["done"] = True
    return code


def install_packages(requirements):
    todo = missing_requirements(requirements)
    if not todo:
        print("All dependencies are already installed - skipping.")
        return
    print(f"{len(todo)} package(s) to install: {', '.join(todo)}")
    print("First run normally takes several minutes (large CUDA/torch downloads).")
    os.environ["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
    code = run_streaming([sys.executable, "-m", "pip", "install", "-q", "uv"])
    if code == 0:
        print("Installing with uv (fast resolver)...")
        code = run_streaming([sys.executable, "-m", "uv", "pip", "install",
                              "--python", sys.executable] + todo)
    if code != 0:
        print("uv unavailable or failed - falling back to pip...")
        code = run_streaming([sys.executable, "-m", "pip", "install",
                              "--progress-bar", "off"] + todo)
    if code != 0:
        raise RuntimeError("Dependency installation failed (see the log above).")


install_packages(packages)

print("All dependencies installed!")

# ================================================================
# 2. FIND NVIDIA CUDA LIBRARIES
# ================================================================

print("\n[2/9] Finding CUDA libraries...")

import nvidia

nvidia_roots = list(nvidia.__path__)
cuda_paths = []

for root in nvidia_roots:
    cuda_paths.extend(glob.glob(os.path.join(root, "*", "lib")))

cuda_paths = list(dict.fromkeys(cuda_paths))

if not cuda_paths:
    raise RuntimeError("NVIDIA CUDA library directories not found.")

print("CUDA library directories found:", len(cuda_paths))

os.environ["LD_LIBRARY_PATH"] = (
    ":".join(cuda_paths) + ":" + os.environ.get("LD_LIBRARY_PATH", "")
)

# ================================================================
# 3. PRELOAD CUDA LIBRARIES
# ================================================================

print("\n[3/9] Loading CUDA libraries...")


def find_library(name):
    matches = []
    for folder in cuda_paths:
        matches.extend(glob.glob(os.path.join(folder, name)))
    return matches[0] if matches else None


def preload_library(name, required=True):
    path = find_library(name)

    if path is None:
        if required:
            raise RuntimeError("Required CUDA library missing: " + name)
        print("Optional library not found:", name)
        return

    try:
        ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
        print("Loaded:", name)
    except OSError as error:
        if required:
            raise RuntimeError(f"Failed to load {name}: {error}")
        print("Optional preload warning:", error)


preload_library("libnvJitLink.so.12", required=False)
preload_library("libcublasLt.so.12", required=False)
preload_library("libcublas.so.12", required=True)

cudnn_components = [
    "libcudnn_ops.so.9",
    "libcudnn_cnn.so.9",
    "libcudnn_adv.so.9",
    "libcudnn_graph.so.9",
    "libcudnn_engines_precompiled.so.9",
    "libcudnn_engines_runtime_compiled.so.9",
    "libcudnn_heuristic.so.9"
]

for lib in cudnn_components:
    preload_library(lib, required=False)

preload_library("libcudnn.so.9", required=True)

print("CUDA library preload completed!")

# ================================================================
# 4. GPU DETECTION
# ================================================================

print("\n[4/9] Checking GPU...")

gpu_info = subprocess.run(["nvidia-smi"], capture_output=True, text=True)

if gpu_info.returncode != 0:
    raise RuntimeError("GPU unavailable. Select Tesla T4 in Colab.")

print(gpu_info.stdout[:1500])

import ctranslate2

gpu_count = ctranslate2.get_cuda_device_count()

if gpu_count < 1:
    raise RuntimeError("CTranslate2 cannot detect CUDA GPU.")

DEVICE = "cuda"
COMPUTE_TYPE = "float16"

print("CUDA GPU count:", gpu_count)

# ================================================================
# 5. LOAD AI MODEL
# ================================================================

print("\n[5/9] Preparing speech recognition...")

from faster_whisper import WhisperModel
from opencc import OpenCC
import gradio as gr

asr_model = None
asr_engine = None
converter = OpenCC("s2t")

print("Speech recognition ready. The selected model loads on demand.")

# ================================================================
# 6. SRT HELPERS & PAUSE-FIRST SEGMENTATION (V10)
# ================================================================

OUTPUT_FOLDER = "/content/subtitle_output"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)


def srt_time(seconds):
    total_ms = int(round(max(0, seconds) * 1000))
    hours = total_ms // 3600000
    minutes = (total_ms % 3600000) // 60000
    secs = (total_ms % 60000) // 1000
    ms = total_ms % 1000
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


SENTENCE_END = re.compile(r"""[。！？!?.]+[”’」』】）"']*$""")
DIARIZATION_MODEL = "pyannote/speaker-diarization-community-1"
speaker_pipeline = None
punctuation_model = None


def get_hf_token():
    token = os.environ.get("HF_TOKEN")
    if token:
        return token
    try:
        from google.colab import userdata
        return userdata.get("HF_TOKEN")
    except Exception:
        return None


def detect_speakers(file_path, token):
    global speaker_pipeline
    from faster_whisper.audio import decode_audio
    from pyannote.audio import Pipeline
    import torch

    if speaker_pipeline is None:
        speaker_pipeline = Pipeline.from_pretrained(DIARIZATION_MODEL, token=token)

    sample_rate = 16000
    samples = decode_audio(file_path, sampling_rate=sample_rate)
    audio = {"waveform": torch.from_numpy(samples).unsqueeze(0),
             "sample_rate": sample_rate}
    result = speaker_pipeline(audio)
    return sorted(
        (round(turn.start * 1000), round(turn.end * 1000), speaker)
        for turn, speaker in result.exclusive_speaker_diarization
        if round(turn.end * 1000) > round(turn.start * 1000)
    )


def speaker_at(start, end, turns, turn_ends):
    if start == end:
        end += 1
    best_overlap, best_speaker = 0, None
    for index in range(bisect_right(turn_ends, start), len(turns)):
        turn_start, turn_end, speaker = turns[index]
        if turn_start >= end:
            break
        overlap = min(turn_end, end) - max(turn_start, start)
        if overlap > best_overlap:
            best_overlap, best_speaker = overlap, speaker
    return best_speaker


def text_without_punctuation(text):
    return re.sub(r"""[\s，。！？；：、,.!?;:“”‘’「」『』【】（）"'()]+""", "", text)


def predicted_sentence_ends(timed_words, predict_punctuation, marks="。！？!?."):
    """Use CT-Punc predictions as boundary hints while keeping original words."""
    pieces = [text_without_punctuation(piece) for _, _, piece in timed_words]
    plain = "".join(pieces)
    if not plain:
        return set()
    punctuated = predict_punctuation(plain)
    if text_without_punctuation(punctuated) != plain:
        return set()
    offsets = set()
    offset = 0
    for char in punctuated:
        if char in marks:
            offsets.add(offset)
        elif text_without_punctuation(char):
            offset += 1
    ends = set()
    offset = 0
    for index, piece in enumerate(pieces):
        offset += len(piece)
        if piece and offset in offsets:
            ends.add(index)
    return ends


# Clause break: , ; : 。 ！ ？ (full-width or ASCII) at the end of a piece.
CLAUSE_END = re.compile(r"""[，、；：,;:。！？!?.]+[”’」』】）"']*$""")
# Keep ？ and ！ so tone/questions remain clear when translating!
EDGE_PUNCT = re.compile(r"[，、；：,;:。.\s]+$")
LEADING_PUNCT = re.compile(r"^[,.;:!?，。！？；、]")
CLAUSE_MARKS = "，、；：,;:。！？!?."

# Avoid cutting right after an open connector or right before a sentence-final particle
# when forced to split continuous speech with NO pause.
OPEN_END_WORDS = ("和", "跟", "与", "把", "被", "对", "给", "向", "往", "从", "在", "要是", "如果",
                  "因为", "所以", "但是", "可是", "而", "并", "或", "就", "也", "还", "都", "才",
                  "又", "再", "要", "想", "会", "能", "可", "这", "那", "些", "个", "怎么",
                  "为什么", "一", "二", "三", "每", "第")
CLOSED_START = ("吗", "吧", "呢", "啊", "呀", "嘛", "啦", "么", "哦", "了")

# Common sentence-closing vs sentence-opening single chars used only when an
# aligner accidentally anchors the first character of the NEXT sentence before
# a long silence gap (e.g. "...我胡说二" | <14s gap> | "姐刚到京市").
LIKELY_SENTENCE_CLOSE = set("了的吗吧呢啊呀嘛啦哦好说人爷吴妹叔爸妈姐哥走来去有没对行")
LIKELY_SENTENCE_OPEN = set("我你他她它这那怎什哪为如要因所但可就好是让从请说别老小大二三一")


def open_cut_penalty(words, j):
    """Cost of cutting between words[j-1] and words[j] when it tears a phrase apart."""
    left = text_without_punctuation("".join(p for _, _, p in words[max(0, j - 2):j]))
    right = text_without_punctuation(words[j][2])
    if left.endswith(OPEN_END_WORDS) or right.startswith(CLOSED_START):
        return 300
    return 0


def piece_cap_ms(piece, compact):
    """Longest believable spoken length of one aligned unit.

    V10 FIX: Tightened for Chinese (160 + 110*n instead of 350 + 120*n).
    Forced aligners stretch the last syllable before a pause all the way to the
    next word. Previously a 1-char syllable was allowed 470 ms, which swallowed
    200-300 ms pauses completely!
    """
    n = max(1, len(text_without_punctuation(piece)))
    return 160 + 110 * n if compact else 450 + 90 * n


def chinese_word_cuts(plain):
    """Plain-character offsets that are real word boundaries (needs jieba)."""
    try:
        import jieba
        cuts, offset = set(), 0
        for token in jieba.lcut(plain, HMM=True):
            offset += len(token)
            cuts.add(offset)
        return cuts
    except Exception:
        return None


def chinese_tokens(plain):
    try:
        import jieba
        return jieba.lcut(plain, HMM=True)
    except Exception:
        return None


def compute_energy_rms(samples, sample_rate=16000):
    """Return 10 ms smoothed RMS energy frames for acoustic pause detection."""
    import numpy as np
    hop = sample_rate // 100  # 10 ms per frame
    count = len(samples) // hop
    if count < 10:
        return None
    frames = np.asarray(samples[:count * hop], dtype=np.float32).reshape(count, hop)
    rms = np.sqrt((frames ** 2).mean(axis=1) + 1e-12)
    return np.convolve(rms, np.ones(3) / 3, mode="same")


def _word_span_index(w_start, w_end, spans, span_starts):
    """Assign a word to the VAD speech span it overlaps most with (or nearest)."""
    if not spans:
        return -1
    k = max(0, bisect_right(span_starts, w_start) - 1)
    best_idx, best_ov = -1, 0
    for idx in range(k, len(spans)):
        s, e = spans[idx]
        if s > w_end and best_idx != -1:
            break
        ov = min(e, w_end) - max(s, w_start)
        if ov > best_ov:
            best_ov, best_idx = ov, idx
        if s > w_end:
            break
    if best_idx != -1:
        return best_idx
    mid = (w_start + w_end) // 2
    best_dist = float("inf")
    for idx in (max(0, k), min(len(spans) - 1, k + 1)):
        s, e = spans[idx]
        dist = 0 if s <= mid <= e else (s - mid if mid < s else mid - e)
        if dist < best_dist:
            best_dist, best_idx = dist, idx
    return best_idx


def spans_have_pause_between(left_word, right_word, spans, span_starts, min_gap_ms):
    """True when two adjacent words belong to different VAD speech bursts
    separated by at least min_gap_ms of silence."""
    if not spans:
        return False
    i = _word_span_index(left_word[0], left_word[1], spans, span_starts)
    j = _word_span_index(right_word[0], right_word[1], spans, span_starts)
    if i >= 0 and j > i:
        for k in range(i, j):
            if spans[k + 1][0] - spans[k][1] >= min_gap_ms:
                return True
    return False


def energy_has_pause_between(rms, t_start_ms, t_end_ms, min_quiet_ms):
    """Detect a clear local quiet valley between two adjacent word onsets,
    catching pauses even when an aligner stretches word.end across silence."""
    if rms is None or t_end_ms - t_start_ms < min_quiet_ms + 80:
        return False
    import numpy as np
    lo = max(0, int(t_start_ms // 10))
    hi = min(len(rms), int(t_end_ms // 10))
    if hi - lo < 6:
        return False
    # Measure local speech level in a +-1.2 s context window
    ctx_lo = max(0, lo - 120)
    ctx_hi = min(len(rms), hi + 120)
    ctx = rms[ctx_lo:ctx_hi]
    floor = float(np.percentile(ctx, 10))
    peak = float(np.percentile(ctx, 95))
    # Skip if audio is flat/noisy with no real speech-vs-silence contrast
    if peak < floor * 3.5 + 0.002:
        return None
    thresh = floor + 0.14 * (peak - floor)
    need_frames = max(3, int(round(min_quiet_ms / 10)))
    run = 0
    for val in rms[lo:hi]:
        if val <= thresh:
            run += 1
            if run >= need_frames:
                return True
        else:
            run = 0
    return False


def repair_split_words(clauses, compact, pause_ms):
    """V10 FIX: Fix the trailing 1-character bleed bug across pauses.

    Forced aligners sometimes anchor the FIRST character of the NEXT sentence
    at the end of the PREVIOUS sentence right before a silence gap, producing:
      "...我胡说二"  (00:00:15,600)  |  "姐刚到京市..." (00:00:30,220)
      "...谢谢你欢"  (00:00:54,190)  |  "迎来到京市..." (00:00:55,640)
      "...京市岳"    (00:00:57,620)  |  "爷你脸..."     (00:01:05,040)

    When the trailing single character of clause[i] joins with the start of
    clause[i+1] into a real jieba multi-character word (or hangs right after a
    sentence closer across a clear pause), move it to the front of clause[i+1]
    and re-anchor its start timestamp next to clause[i+1].
    """
    if not compact or len(clauses) < 2:
        return 0
    moved = 0
    for idx in range(len(clauses) - 1):
        left_words = clauses[idx]["words"]
        right_words = clauses[idx + 1]["words"]
        if len(left_words) < 2 or not right_words:
            continue
        last_word = left_words[-1]
        last_raw = last_word[2]
        if CLAUSE_END.search(last_raw):
            continue
        last_char = text_without_punctuation(last_raw)
        if len(last_char) != 1:
            continue

        left_plain = "".join(text_without_punctuation(p) for _, _, p in left_words)
        right_plain = "".join(text_without_punctuation(p) for _, _, p in right_words)
        if len(left_plain) < 2 or not right_plain:
            continue

        gap = right_words[0][0] - last_word[1]
        if gap < max(180, int(pause_ms * 0.8)):
            continue

        # Check jieba tokenization across the boundary window
        left_tail = left_plain[-4:]
        right_head = right_plain[:4]
        combined = left_tail + right_head
        boundary = len(left_tail)

        should_move = False
        tokens = chinese_tokens(combined)
        if tokens is not None:
            pos = 0
            for tok in tokens:
                nxt = pos + len(tok)
                # Does a single token start at boundary-1 (last_char) and cross into right_head?
                if pos == boundary - 1 and nxt > boundary:
                    # Make sure last_char doesn't instead form a strong word with left_tail[-2]
                    left_only = chinese_tokens(left_tail) or []
                    if not left_only or len(left_only[-1]) == 1:
                        should_move = True
                    elif gap >= 600:
                        should_move = True
                    break
                pos = nxt

        # Secondary check for very clear pauses (>= 600 ms): hanging single sentence opener
        # immediately after a sentence closer (e.g. "...一直盯着你呢我" | <2.2s> | "对主动的女的...")
        if (not should_move and gap >= 600
                and last_char in LIKELY_SENTENCE_OPEN
                and left_plain[-2] in LIKELY_SENTENCE_CLOSE):
            left_only = chinese_tokens(left_tail)
            if left_only is None or (left_only and len(left_only[-1]) == 1):
                should_move = True

        if should_move:
            prev_end = left_words[-2][1]
            next_start = right_words[0][0]
            new_start = max(prev_end + 40, next_start - 180)
            new_end = max(new_start + 60, next_start)
            left_words.pop()
            right_words.insert(0, (new_start, new_end, last_raw))
            moved += 1
    return moved


def split_clause(words, max_chars, max_span, compact, word_cuts=None):
    """Split one clause into short, balanced, readable parts. Returns [(i, j), ...]."""
    count = len(words)
    sep = 0 if compact else 1
    lens = [len(piece) for _, _, piece in words]
    plain = [len(text_without_punctuation(piece)) for _, _, piece in words]
    prefix = [0]
    for value in plain:
        prefix.append(prefix[-1] + value)

    def length(i, j):
        return sum(lens[i:j]) + sep * (j - i - 1)

    def span(i, j):
        return words[j - 1][1] - words[i][0]

    if prefix[count] <= 6:
        max_span = round(max_span * 1.2)     # very short phrase: keep together unless very long
    total, duration = length(0, count), span(0, count)
    need = max(1, math.ceil(total / max_chars), math.ceil(duration / max_span))
    if need == 1 or count == 1:
        return [(0, count)]

    def cost(i, j, ideal):
        value = (length(i, j) - ideal) ** 2
        if prefix[j] - prefix[i] < 2:
            value += 60                      # avoid single-character orphans
        if j < count:
            gap = max(0, words[j][0] - words[j - 1][1])
            value -= min(gap, 600) / 15      # strongly prefer cutting where speech pauses
            if word_cuts is not None and prefix[j] not in word_cuts:
                value += 400                 # never cut inside a word
            value += open_cut_penalty(words, j)   # avoid cutting inside a phrase
        return value

    infinity = float("inf")
    for parts in (need, need + 1):
        if parts > count:
            break
        ideal = total / parts
        table = [[infinity] * (count + 1) for _ in range(parts + 1)]
        back = [[0] * (count + 1) for _ in range(parts + 1)]
        table[0][0] = 0.0
        for p in range(1, parts + 1):
            for j in range(p, count + 1):
                for i in range(p - 1, j):
                    if table[p - 1][i] == infinity:
                        continue
                    if j - i > 1 and (length(i, j) > max_chars or span(i, j) > max_span):
                        continue
                    value = table[p - 1][i] + cost(i, j, ideal)
                    if value < table[p][j]:
                        table[p][j], back[p][j] = value, i
        if table[parts][count] < infinity:
            bounds, j = [], count
            for p in range(parts, 0, -1):
                i = back[p][j]
                bounds.append((i, j))
                j = i
            return bounds[::-1]

    # Fallback: equal parts if a single token violates limits
    cuts, running, goal = [0], 0, total / need
    for index in range(count):
        running += lens[index] + sep
        if len(cuts) < need and running >= goal * len(cuts) and index + 1 < count:
            cuts.append(index + 1)
    cuts.append(count)
    return list(zip(cuts, cuts[1:]))


def split_fallback_text(text, lower, upper, max_chars, max_span, compact,
                        predict_punctuation=None):
    """When a segment lacks word timestamps, split text cleanly by punctuation /
    max_chars and distribute timing proportionally instead of emitting one giant line."""
    if compact and predict_punctuation and not CLAUSE_END.search(text):
        try:
            punct = predict_punctuation(text)
            if text_without_punctuation(punct) == text_without_punctuation(text):
                text = punct
        except Exception:
            pass
    parts = [p.strip() for p in re.split(r"(?<=[。！？!?，、；：,;:])", text) if p.strip()]
    if not parts:
        parts = [text]
    refined = []
    for part in parts:
        if len(part) <= max_chars:
            refined.append(part)
        else:
            n = math.ceil(len(part) / max_chars)
            step = math.ceil(len(part) / n)
            for k in range(0, len(part), step):
                chunk = part[k:k + step].strip()
                if chunk:
                    refined.append(chunk)
    total_chars = max(1, sum(len(p) for p in refined))
    dur = max(80, upper - lower)
    cursor = lower
    out = []
    for idx, part in enumerate(refined):
        share = round(dur * len(part) / total_chars)
        end = upper if idx == len(refined) - 1 else min(upper, cursor + max(80, share))
        out.append((cursor, max(cursor + 80, end), part))
        cursor = end
    return out


def spread_collapsed(words, compact):
    """Aligners sometimes give several units the same instant. Spread such a run
    over the free time before the next distinct onset (at most ~0.16 s per unit)."""
    result, index = [], 0
    while index < len(words):
        end_index = index
        while end_index + 1 < len(words) and words[end_index + 1][0] == words[index][0]:
            end_index += 1
        count = end_index - index + 1
        if count == 1:
            result.append(words[index])
        else:
            nxt = words[end_index + 1][0] if end_index + 1 < len(words) else None
            start = words[index][0]
            room = (nxt - start) if nxt is not None else count * 160
            step = min(160 if compact else 240, room // count)
            for offset in range(count):
                begin = start + offset * step
                piece = words[index + offset][2]
                result.append((begin, begin + max(step, 1), piece))
        index = end_index + 1
    return result


def effective_end(word, compact):
    """V10 FIX: Do NOT artificially inflate word ends across pauses.
    Just trust the capped end time so short pauses (0.18-0.30s) stay visible."""
    start, end, piece = word
    cap = piece_cap_ms(piece, compact)
    return min(end, start + cap)


MERGEABLE_BREAKS = {"clause", "predicted"}


def merge_orphans(clauses, max_chars, max_span, compact, sep, max_gap=140):
    """V10 FIX: Only attach 1-char fragments (or 2-char with ZERO real pause).
    NEVER merge across a real speech pause, sentence end, or speaker change!
    Short real replies like 好 / 有 / 行了 / 没事 after a pause stay their own line."""
    def plain_len(words):
        return sum(len(text_without_punctuation(piece)) for _, _, piece in words)

    def fits(words):
        text_len = sum(len(piece) for _, _, piece in words) + sep * (len(words) - 1)
        return text_len <= max_chars and words[-1][1] - words[0][0] <= max_span

    index = 0
    while index < len(clauses):
        current = clauses[index]
        size = plain_len(current["words"])
        # Keep standalone 2-char phrases unless there's almost no gap at all
        if size > 2 or len(clauses) == 1:
            index += 1
            continue
        allowed_gap = max_gap if size == 1 else min(80, max_gap)
        options = []
        if index > 0 and clauses[index - 1]["reason"] in MERGEABLE_BREAKS:
            previous = clauses[index - 1]
            gap = current["words"][0][0] - effective_end(previous["words"][-1], compact)
            if gap <= allowed_gap and fits(previous["words"] + current["words"]):
                options.append((gap, "previous"))
        if index + 1 < len(clauses) and current["reason"] in MERGEABLE_BREAKS:
            following = clauses[index + 1]
            gap = following["words"][0][0] - effective_end(current["words"][-1], compact)
            if gap <= allowed_gap and fits(current["words"] + following["words"]):
                options.append((gap, "next"))
        if not options:
            index += 1
            continue
        options.sort()
        if options[0][1] == "previous":
            previous = clauses[index - 1]
            previous["words"] = previous["words"] + current["words"]
            previous["reason"] = current["reason"]
            del clauses[index]
        else:
            following = clauses[index + 1]
            following["words"] = current["words"] + following["words"]
            del clauses[index]
    return clauses


def enforce_min_display(captions, min_ms, audio_end_ms, breath_gap_ms=40):
    """Extend very short captions slightly into free silence, leaving a small
    breath gap before the next caption so lines don't look glued together."""
    if min_ms <= 0:
        return captions
    for index, cap in enumerate(captions):
        if index + 1 < len(captions):
            next_start = captions[index + 1]["start"]
            limit = max(cap["end"], next_start - breath_gap_ms)
        else:
            limit = audio_end_ms
        wanted = cap["start"] + min_ms
        if cap["end"] < wanted:
            cap["end"] = max(cap["end"], min(wanted, limit))
    return captions


def closed_level(reason, last_piece):
    """How firmly a caption's right edge ends a thought.
    2 = sentence end / speaker change / real pause,
    1 = soft (comma, predicted break, length cut),
    0 = open: cut mid-phrase at an ASR chunk boundary."""
    if reason in ("speaker", "sentence", "pause"):
        return 2
    if reason in ("clause", "predicted"):
        return 1
    if SENTENCE_END.search(last_piece):
        return 2
    if CLAUSE_END.search(last_piece):
        return 1
    return 0


def repair_fragments(captions, max_chars, max_span, compact, pause_ms):
    """V10 FIX: Only glue tiny fragments broken by an ASR chunk boundary when
    there is NO real silence pause between them (gap <= min(200ms, pause_ms)).
    Previously this merged across 1-3 SECONDS of silence!"""
    sep = "" if compact else " "
    max_len = max_chars
    span_cap = max_span
    tight_gap = min(180, max(60, int(pause_ms * 0.75)))

    def flat(cap):
        return cap["text"].replace("\n", "") if compact else " ".join(cap["text"].split())

    def plain_len(cap):
        return len(text_without_punctuation(cap["text"]))

    def option(a, b, size, side):
        level = a["closed"]
        # Never merge across a real pause, sentence end, or speaker change (level == 2)
        if level >= 2:
            return None
        if not ((size == 1 and level <= 1) or (size <= 3 and level == 0)):
            return None
        gap = b["start"] - a["end"]
        if gap > tight_gap:
            return None
        if len(flat(a) + sep + flat(b)) > max_len or b["end"] - a["start"] > span_cap:
            return None
        return (level, gap, side)

    merged_count = 0
    index = 0
    while index < len(captions):
        cur = captions[index]
        size = plain_len(cur)
        options = []
        if size <= 3:
            if index + 1 < len(captions):
                found = option(cur, captions[index + 1], size, "next")
                if found:
                    options.append(found)
            if index > 0:
                found = option(captions[index - 1], cur, size, "prev")
                if found:
                    options.append(found)
        if not options:
            index += 1
            continue
        options.sort()
        side = options[0][2]
        first, second = (cur, captions[index + 1]) if side == "next" else (captions[index - 1], cur)
        joined = flat(first) + sep + flat(second)
        text = joined if compact else textwrap.fill(joined, width=max_len, break_long_words=False).strip()
        if compact:
            text = EDGE_PUNCT.sub("", text).strip()
        start_index = index if side == "next" else index - 1
        captions[start_index:start_index + 2] = [{
            "start": first["start"], "end": max(first["end"], second["end"]),
            "text": text, "closed": second["closed"],
        }]
        merged_count += 1
        index = max(0, start_index - 1)
    return merged_count


def repair_open_phrases(captions, max_chars, max_span, pause_ms):
    """Join a caption that ends in an open connector (和 / 把 / 怎么 ...) or starts
    with a sentence-final particle (吗 / 吧 / 了 ...) ONLY when the speaker did
    NOT pause (gap < min(140ms, pause*0.65)) and the result stays short."""
    tight_gap = min(140, max(50, int(pause_ms * 0.65)))
    merged, i = 0, 0
    while i + 1 < len(captions):
        a, b = captions[i], captions[i + 1]
        if a.get("closed", 1) >= 2:
            i += 1
            continue
        text_a = a["text"].replace("\n", "")
        text_b = b["text"].replace("\n", "")
        stripped = EDGE_PUNCT.sub("", text_a)
        open_end = stripped.endswith(OPEN_END_WORDS) and not SENTENCE_END.search(text_a)
        bad_start = text_b.startswith(CLOSED_START)
        gap = b["start"] - a["end"]
        if ((open_end or bad_start)
                and gap < tight_gap
                and len(text_a) + len(text_b) <= max_chars
                and max(a["end"], b["end"]) - a["start"] <= max_span):
            captions[i:i + 2] = [{
                "start": a["start"],
                "end": max(a["end"], b["end"]),
                "text": text_a + text_b,
                "closed": b.get("closed", 1),
            }]
            merged += 1
            i = max(0, i - 1)
        else:
            i += 1
    return merged


def build_captions(segments, normalize, compact, max_chars, max_duration,
                   pause_threshold, audio_duration, speaker_turns=(),
                   predict_punctuation=None, speech_spans=(), audio_rms=None,
                   use_audio_pauses=True):
    """V10 Pause-First Caption Builder.

    Cuts immediately whenever:
    1. The speaker pauses (word gap >= pause_threshold, OR VAD speech-span gap,
       OR clear acoustic energy valley between words).
    2. Speaker changes (pyannote diarization).
    3. Sentence or clause punctuation appears (native or CT-Punc predicted).
    4. A continuous stretch exceeds max_chars or max_duration (cut at best
       pause + real jieba word boundary).
    """
    captions = []
    fallback_count = 0
    fixed_split_words = 0
    acoustic_cuts = 0
    turn_ends = [end for _, end, _ in speaker_turns]
    span_starts = [s for s, _ in speech_spans]
    audio_end = round(audio_duration * 1000)
    max_span = round(max_duration * 1000)
    pause = round(pause_threshold * 1000)
    vad_pause_ms = max(120, int(pause * 0.70))
    energy_pause_ms = max(130, int(pause * 0.80))
    break_pattern = CLAUSE_END if compact else SENTENCE_END
    sep = 0 if compact else 1

    def emit(start, end, text, closed=1):
        if not text:
            return
        if captions:
            previous = captions[-1]
            if start <= previous["start"]:
                if compact and len(previous["text"]) + len(text) <= max_chars + 2:
                    previous["text"] = previous["text"] + text
                else:
                    previous["text"] += "\n" + text
                previous["end"] = max(previous["end"], end)
                previous["closed"] = closed
                return
            if previous["end"] > start:
                previous["end"] = start
        end = max(end, start + 60)
        captions.append({"start": start, "end": end, "text": text, "closed": closed})

    def join(pieces):
        text = ""
        for piece in pieces:
            if not text or compact or LEADING_PUNCT.match(piece):
                text += piece
            else:
                text += " " + piece
        return text

    def finish(text):
        if compact:
            text = text.replace("\n", "")
            text = EDGE_PUNCT.sub("", text).strip()
            return text
        return textwrap.fill(text, width=max_chars, break_long_words=False).strip()

    all_clauses = []

    for segment in segments:
        if not all(math.isfinite(t) for t in (segment.start, segment.end)):
            continue
        lower = max(0, round(segment.start * 1000))
        upper = min(audio_end, round(segment.end * 1000))
        if upper <= lower:
            continue

        # V10 FIX: Sanitize slightly unordered word timestamps instead of throwing
        # away the entire segment and emitting a giant 30-char fallback block.
        timed_words = []
        for word in segment.words or ():
            piece = normalize(word.word)
            if not piece:
                continue
            if not all(math.isfinite(t) for t in (word.start, word.end)):
                continue
            start = min(audio_end, max(0, round(word.start * 1000)))
            end = min(audio_end, max(0, round(word.end * 1000)))
            if timed_words and start < timed_words[-1][0]:
                start = timed_words[-1][0]
            if end < start:
                end = start
            timed_words.append((start, end, piece))

        if not timed_words or not any(end > start for start, end, _ in timed_words):
            text = normalize(segment.text)
            if text:
                for p_start, p_end, p_text in split_fallback_text(
                        text, lower, upper, max_chars, max_span, compact,
                        predict_punctuation):
                    all_clauses.append({
                        "words": [(p_start, p_end, p_text)],
                        "reason": "sentence" if SENTENCE_END.search(p_text) else "clause",
                    })
                fallback_count += 1
            continue

        timed_words = spread_collapsed(timed_words, compact)
        timed_words = [
            (start, min(end, start + piece_cap_ms(piece, compact)), piece)
            for start, end, piece in timed_words
        ]

        # V10 FIX: Check punctuation DENSITY, not just "any single mark exists".
        predicted_ends = set()
        if predict_punctuation:
            plain_len_seg = sum(len(text_without_punctuation(p)) for _, _, p in timed_words)
            punct_count = sum(1 for _, _, p in timed_words if CLAUSE_END.search(p))
            sparse_punct = punct_count < max(1, plain_len_seg / 10)
            marks = CLAUSE_MARKS if (compact and sparse_punct) else "。！？!?."
            predicted_ends = predicted_sentence_ends(timed_words, predict_punctuation, marks)

        current, current_speaker = [], None
        for index, (word_start, word_end, piece) in enumerate(timed_words):
            current.append((word_start, word_end, piece))
            speaker = speaker_at(word_start, word_end, speaker_turns, turn_ends)
            if speaker is not None:
                current_speaker = speaker
            if index + 1 == len(timed_words):
                all_clauses.append({"words": current, "reason": "end"})
                break

            next_word = timed_words[index + 1]
            next_has_text = bool(text_without_punctuation(next_word[2]))
            next_speaker = speaker_at(next_word[0], next_word[1], speaker_turns, turn_ends)
            reason = None

            silence = next_word[0] - effective_end(timed_words[index], compact)

            if (next_speaker is not None and current_speaker is not None
                    and next_speaker != current_speaker):
                reason = "speaker"
            elif silence >= pause:
                reason = "pause"
            elif use_audio_pauses and speech_spans and spans_have_pause_between(
                timed_words[index], next_word,
                speech_spans, span_starts, vad_pause_ms
            ):
                reason = "pause"
                acoustic_cuts += 1
            elif use_audio_pauses and audio_rms is not None and energy_has_pause_between(
                audio_rms, word_start + 60, next_word[0] + 20, energy_pause_ms
            ):
                reason = "pause"
                acoustic_cuts += 1
            elif next_has_text and break_pattern.search(piece):
                if SENTENCE_END.search(piece):
                    reason = "sentence"
                else:
                    so_far = sum(len(text_without_punctuation(p)) for _, _, p in current)
                    if so_far >= 2 or silence >= 80:
                        reason = "clause"
            elif next_has_text and index in predicted_ends:
                so_far = sum(len(text_without_punctuation(p)) for _, _, p in current)
                if so_far >= 3 or silence >= 80:
                    reason = "predicted"

            if reason:
                all_clauses.append({"words": current, "reason": reason})
                current, current_speaker = [], None

    # Mark real silence pauses across ASR chunk/segment boundaries too!
    for idx in range(len(all_clauses) - 1):
        if all_clauses[idx]["reason"] == "end":
            gap = (all_clauses[idx + 1]["words"][0][0]
                   - effective_end(all_clauses[idx]["words"][-1], compact))
            if gap >= pause:
                all_clauses[idx]["reason"] = "pause"

    # V10 FIX: Move trailing 1-char bleeds (e.g. "...我胡说二" | "姐...") to next clause
    fixed_split_words = repair_split_words(all_clauses, compact, pause)

    # Remove any clause that became empty after repair
    all_clauses = [c for c in all_clauses if c["words"]]

    # Only attach genuine 1-char fragments with NO pause
    merge_orphans(all_clauses, max_chars, max_span, compact, sep,
                  max_gap=min(140, int(pause * 0.7)))

    for clause in all_clauses:
        words = clause["words"]
        plain = "".join(text_without_punctuation(piece) for _, _, piece in words)
        cuts = chinese_word_cuts(plain) if compact and len(plain) > 3 else None
        parts = split_clause(words, max_chars, max_span, compact, cuts)
        for number, (i, j) in enumerate(parts):
            part = words[i:j]
            text = finish(join([piece for _, _, piece in part]))
            if not text:
                continue
            start = part[0][0]
            end = max(part[-1][1], start + 60)
            closed = (closed_level(clause["reason"], words[-1][2])
                      if number == len(parts) - 1 else 1)
            emit(start, end, text, closed)

    # Final global pass: only merge chunk-cut fragments with NO pause between them
    repair_fragments(captions, max_chars, max_span, compact, pause)
    if compact:
        repair_open_phrases(captions, max_chars, max_span, pause)
        for cap in captions:                       # Chinese/Japanese: always ONE line
            cap["text"] = EDGE_PUNCT.sub("", cap["text"].replace("\n", "")).strip()
        captions = [c for c in captions if c["text"]]

    stats = {
        "fallback_count": fallback_count,
        "fixed_split_words": fixed_split_words,
        "acoustic_cuts": acoustic_cuts,
    }
    return captions, stats


WATERMARK = re.compile(
    r"createdwith|withfree|freeversion|versionfor|noncommercial|forcommercialuse|subtitlesby|subtitledby|"
    r"amara\.?org|thanksforwatching|thankyouforwatching|pleasesubscribe|"
    r"字幕由|字幕志愿|请不吝点赞|明镜与点点|优优独播剧场")
CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")


def drop_watermarks(captions, chinese):
    """Remove tool watermarks / ASR hallucinations and runs of 3+ Latin-only
    captions on Chinese audio."""
    def key(cap):
        return re.sub(r"[^a-z0-9\u4e00-\u9fff.]", "", cap["text"].lower())

    drop = {i for i, cap in enumerate(captions) if WATERMARK.search(key(cap))}
    if chinese:
        run = []
        for i, cap in enumerate(captions + [{"text": "中"}]):
            latin_only = (not CJK.search(cap["text"])
                          and len(re.findall(r"[A-Za-z]", cap["text"])) >= 3)
            if latin_only:
                run.append(i)
                continue
            if len(run) >= 3:
                drop.update(run)
            run = []
    removed = [captions[i] for i in sorted(drop)]
    captions[:] = [cap for i, cap in enumerate(captions) if i not in drop]
    return removed


def detect_speech_spans(samples, sample_rate=16000, min_silence_ms=140):
    """Fine-grained speech/silence map (ms) used for pause cutting & snapping."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    spans = get_speech_timestamps(
        samples,
        VadOptions(threshold=0.38, min_speech_duration_ms=70,
                   min_silence_duration_ms=min_silence_ms, speech_pad_ms=0),
        sampling_rate=sample_rate,
    )
    return [(round(s["start"] * 1000 / sample_rate),
             round(s["end"] * 1000 / sample_rate)) for s in spans]


def refine_captions(captions, spans, max_shift_ms=500):
    """Snap caption edges to the real speech onset/offset found by the VAD."""
    if not captions or not spans:
        return 0
    span_starts = [s for s, _ in spans]
    span_ends = [e for _, e in spans]
    claimed = set()
    changed = 0

    for index, cap in enumerate(captions):
        original = (cap["start"], cap["end"])
        start, end = original

        k = bisect_right(span_starts, start) - 1
        if k >= 0 and start < span_ends[k]:
            if k not in claimed and start - span_starts[k] <= max_shift_ms:
                start = span_starts[k]
            claimed.add(k)
        elif k + 1 < len(spans):
            onset = span_starts[k + 1]
            if onset - start <= max_shift_ms and onset < end:
                start = onset
                claimed.add(k + 1)

        j = bisect_right(span_starts, end) - 1
        if j >= 0:
            if end <= span_ends[j]:
                next_start = (captions[index + 1]["start"]
                              if index + 1 < len(captions) else None)
                last_in_burst = next_start is None or next_start >= span_ends[j]
                if last_in_burst and span_ends[j] - end <= max_shift_ms:
                    end = span_ends[j]
            elif span_ends[j] > start:
                end = span_ends[j]

        if end - start < 40:
            start, end = original
        if (start, end) != original:
            changed += 1
        cap["start"], cap["end"] = start, end

    for previous, cap in zip(captions, captions[1:]):
        if cap["start"] <= previous["start"]:
            cap["start"] = previous["start"] + 1
        if previous["end"] > cap["start"]:
            previous["end"] = cap["start"]
        if cap["end"] <= cap["start"]:
            cap["end"] = cap["start"] + 40
    return changed


def refine_edges_energy(captions, samples, sample_rate=16000,
                        search_ms=180, gap_ms=100):
    """Fine-tune speech-burst edges to ~10 ms using the audio energy itself."""
    import numpy as np
    hop = sample_rate // 100
    count = len(samples) // hop
    if count < 10 or not captions:
        return 0
    frames = np.asarray(samples[:count * hop], dtype=np.float32).reshape(count, hop)
    rms = np.sqrt((frames ** 2).mean(axis=1) + 1e-12)
    rms = np.convolve(rms, np.ones(3) / 3, mode="same")
    search = search_ms // 10
    changed = 0

    def threshold(lo, hi):
        window = rms[lo:hi]
        floor = float(np.percentile(window, 10))
        peak = float(window.max())
        if peak < floor * 3 + 1e-4:
            return None
        return floor + 0.15 * (peak - floor)

    for index, cap in enumerate(captions):
        previous_end = captions[index - 1]["end"] if index else None
        next_start = captions[index + 1]["start"] if index + 1 < len(captions) else None

        if previous_end is None or cap["start"] - previous_end >= gap_ms:
            center = cap["start"] // 10
            lo, hi = max(0, center - search), min(count, center + search)
            limit = min(count, center + 40)
            level = threshold(lo, max(hi, limit)) if hi > lo else None
            if level is not None:
                above = np.nonzero(rms[lo:hi] >= level)[0]
                if len(above):
                    new_start = (lo + int(above[0])) * 10
                    if new_start < cap["end"] - 40:
                        changed += new_start != cap["start"]
                        cap["start"] = new_start

        if next_start is None or next_start - cap["end"] >= gap_ms:
            center = cap["end"] // 10
            lo, hi = max(0, center - search), min(count, center + search)
            level = threshold(max(0, lo - 40), hi) if hi > lo else None
            if level is not None:
                above = np.nonzero(rms[lo:hi] >= level)[0]
                if len(above):
                    new_end = (lo + int(above[-1]) + 1) * 10
                    if new_end > cap["start"] + 40:
                        changed += new_end != cap["end"]
                        cap["end"] = new_end
    return changed


def apply_offsets(captions, shift_ms, audio_end_ms):
    """Apply the user's global shift only. Preserves real silence gaps."""
    previous_end = 0
    for cap in captions:
        start = max(previous_end, cap["start"] + shift_ms, 0)
        end = cap["end"] + shift_ms
        if audio_end_ms:
            end = min(end, audio_end_ms)
        end = max(end, start + 60)
        cap["start"], cap["end"] = start, end
        previous_end = end
    return captions


def write_srt(text, base_name):
    """Write SRT text to disk and return the path."""
    safe = re.sub(r"[^\w\-]+", "_", base_name).strip("_") or "subtitle"
    folder = os.path.join(OUTPUT_FOLDER, uuid.uuid4().hex)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, safe + "_subtitle.srt")
    with open(path, "w", encoding="utf-8-sig") as f:
        f.write(text)
    return path


# ================================================================
# 7. TRANSCRIPTION ENGINE
# ================================================================

QWEN = "Qwen3-ASR-1.7B"
WHISPER = "Whisper Large-v3"
AUTO = "Auto · Qwen / Whisper"
QWEN_LANGUAGES = {
    "zh": "Chinese", "en": "English", "ja": "Japanese", "ko": "Korean",
}


def preferred_engine(choice, language):
    if choice != AUTO:
        return choice
    return QWEN if language == "zh" else WHISPER


def load_asr(engine):
    global asr_model, asr_engine
    if asr_engine == engine:
        return asr_model

    asr_model = asr_engine = None
    gc.collect()
    import torch
    torch.cuda.empty_cache()
    if engine == QWEN:
        from qwen_asr import Qwen3ASRModel
        asr_model = Qwen3ASRModel.from_pretrained(
            "Qwen/Qwen3-ASR-1.7B", dtype=torch.float16, device_map="cuda:0",
            max_inference_batch_size=1, max_new_tokens=1024,
            forced_aligner="Qwen/Qwen3-ForcedAligner-0.6B",
            forced_aligner_kwargs={"dtype": torch.float16, "device_map": "cuda:0"},
        )
    else:
        asr_model = WhisperModel("large-v3", device=DEVICE, compute_type=COMPUTE_TYPE)
    asr_engine = engine
    return asr_model


def qwen_words(result, offset, duration):
    """Restore punctuation from the Qwen transcript onto aligned word timestamps."""
    items = list(result.time_stamps or ())
    if not items:
        raise ValueError("Qwen returned speech without alignment timestamps.")
    pieces = [item.text for item in items]
    lengths = [len(text_without_punctuation(piece)) for piece in pieces]
    text = result.text.strip()
    plain = text_without_punctuation(text)
    if "".join(map(text_without_punctuation, pieces)) == plain:
        ends = [index for index, ch in enumerate(text) if text_without_punctuation(ch)]
        cursor = consumed = 0
        for index, length in enumerate(lengths):
            consumed += length
            end = ends[consumed] if consumed < len(ends) else len(text)
            pieces[index] = text[cursor:end].strip()
            cursor = end
    words = []
    for item, piece in zip(items, pieces):
        if not all(math.isfinite(value) for value in (item.start_time, item.end_time)):
            continue
        start = offset + min(duration, max(0, item.start_time))
        end = offset + min(duration, max(0, item.end_time))
        if words and start < words[-1].start:
            start = words[-1].start
        if end < start:
            end = start
        if piece:
            words.append(SimpleNamespace(word=piece, start=start, end=end))
    if not any(word.end > word.start for word in words):
        raise ValueError("Qwen returned no usable alignment timestamps.")
    return words


def plan_chunks(samples, sample_rate=16000, max_len=15.0):
    """Cover the whole file in <=max_len windows, preferring real silent pauses
    (>= 160 ms) so chunks rarely slice inside a word."""
    import numpy as np
    hop = sample_rate // 50                         # 20 ms frames
    count = len(samples) // hop
    if count == 0:
        return []
    frames = np.asarray(samples[:count * hop], dtype=np.float32).reshape(count, hop)
    rms = np.sqrt((frames ** 2).mean(axis=1))
    smooth = np.convolve(rms, np.ones(5) / 5, mode="same")
    loud = rms > 0.004
    max_frames = int(max_len * 50)
    chunks, pos = [], 0
    while pos < count:
        while pos < count and not loud[pos]:
            pos += 1
        if pos >= count:
            break
        end = min(count, pos + max_frames)
        if end < count:
            low = min(end - 1, max(pos + 7 * 50, end - 7 * 50))
            window = smooth[low:end]
            floor = float(window.min())
            level = floor + 0.25 * (float(np.percentile(window, 60)) - floor) + 1e-9
            best_len, best_mid, run = 0, None, 0
            for offset, quiet in enumerate(window <= level):
                run = run + 1 if quiet else 0
                if run >= best_len and run >= 8:      # prefer >= 160 ms real pause
                    best_len, best_mid = run, offset - run // 2
            if best_mid is None:
                best_len, run = 0, 0
                for offset, quiet in enumerate(window <= level):
                    run = run + 1 if quiet else 0
                    if run >= best_len and run >= 3:  # fallback >= 60 ms quiet
                        best_len, best_mid = run, offset - run // 2
            end = low + (best_mid if best_mid is not None else int(np.argmin(window)))
        if end - pos >= 15:                          # >= 0.3 s
            chunks.append((pos * hop, end * hop))
        pos = max(end, pos + 1)
    return chunks


def uncovered_gaps(captions, audio, sample_rate=16000, min_gap_ms=3000):
    """Stretches >= min_gap_ms with sound but no caption (for the status report)."""
    import numpy as np
    hop = sample_rate // 10
    count = len(audio) // hop
    if count == 0:
        return []
    rms = np.sqrt((np.asarray(audio[:count * hop], dtype=np.float32)
                   .reshape(count, hop) ** 2).mean(axis=1))
    gaps, previous = [], 0
    for cap in captions + [{"start": count * 100, "end": count * 100}]:
        if cap["start"] - previous >= min_gap_ms:
            lo, hi = previous // 100, cap["start"] // 100
            if hi > lo and float(np.mean(rms[lo:hi] > 0.01)) > 0.5:
                gaps.append((previous, cap["start"]))
        previous = max(previous, cap["end"])
    return gaps


def transcribe_qwen(samples, sample_rate, language, progress, full_coverage=True):
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    model = load_asr(QWEN)
    duration = len(samples) / sample_rate
    if full_coverage:
        chunks = plan_chunks(samples, sample_rate)
    else:
        speech = get_speech_timestamps(
            samples, VadOptions(min_silence_duration_ms=220, speech_pad_ms=100,
                                max_speech_duration_s=18), sampling_rate=sample_rate,
        )
        chunks = []
        for span in speech:
            start, end = span["start"], span["end"]
            if chunks and start - chunks[-1][1] <= int(0.6 * sample_rate) and end - chunks[-1][0] <= 18 * sample_rate:
                chunks[-1] = (chunks[-1][0], end)
            else:
                chunks.append((start, end))

    segments = []
    detected_languages = {}
    for number, (start, end) in enumerate(chunks, 1):
        progress(desc=f"Qwen · အပိုင်း {number}/{len(chunks)}",
                 phase="qwen", fraction=(number - 1) / len(chunks))
        result = model.transcribe(
            audio=(samples[start:end], sample_rate),
            language=QWEN_LANGUAGES.get(language), return_time_stamps=True,
        )[0]
        if not result.text.strip():
            continue
        detected_languages[result.language] = detected_languages.get(result.language, 0) + end - start
        words = qwen_words(result, start / sample_rate, (end - start) / sample_rate)
        segments.append(SimpleNamespace(start=words[0].start, end=max(w.end for w in words),
                                        text=result.text, words=words))

    if not segments:
        raise ValueError("Qwen တွင် စကားပြောသံ မတွေ့ပါ။")
    detected = max(detected_languages, key=detected_languages.get)
    language_names = {name: code for code, name in QWEN_LANGUAGES.items()}
    language_names["Cantonese"] = "yue"
    return segments, SimpleNamespace(
        duration=duration, language=language or language_names.get(detected, detected),
        language_probability=None,
    )


def transcribe_audio(file_path, samples, sample_rate, language, script,
                     beam_size, choice, progress, notes, full_coverage=True):
    engine = preferred_engine(choice, language)
    if engine == QWEN:
        if language is not None and language not in QWEN_LANGUAGES:
            raise ValueError("ဤဘာသာစကားအတွက် Whisper သို့မဟုတ် Auto ကို ရွေးပါ။")
        try:
            progress(desc="Qwen model ပြင်ဆင်နေသည်...")
            segments, info = transcribe_qwen(samples, sample_rate, language,
                                             progress, full_coverage)
            return segments, info, QWEN
        except Exception:
            if choice != AUTO:
                raise
        notes.append("Qwen ဖြင့် မပြီးစီးသဖြင့် Whisper သို့ အလိုအလျောက် ပြောင်းသုံးထားပါတယ်။")

    progress(desc="Whisper model ပြင်ဆင်နေသည်...")
    model = load_asr(WHISPER)

    # V10 FIX: Prompt Whisper to always emit natural Chinese punctuation!
    initial_prompt = None
    if language == "zh":
        initial_prompt = (
            "以下是普通話對話，請加上標點符號。"
            if script == "ရိုးရာ တရုတ်စာ"
            else "以下是普通话对话，请加上标点符号。"
        )

    segments, info = model.transcribe(
        file_path, language=language, task="transcribe", beam_size=int(beam_size),
        temperature=0.0, word_timestamps=True, vad_filter=True,
        initial_prompt=initial_prompt,
        vad_parameters={"threshold": 0.28 if full_coverage else 0.45,
                        "min_silence_duration_ms": 180, "speech_pad_ms": 80},
        condition_on_previous_text=False,
    )
    progress(desc="Whisper · အသံဖမ်းနေသည်", phase="whisper", fraction=0.0)
    return segments, info, WHISPER


def generate_subtitle(
    file_path,
    language,
    script,
    max_chars,
    max_duration,
    pause_threshold,
    beam_size,
    engine_choice,
    full_coverage,
    use_audio_pauses,
    snap_edges,
    shift_s,
    min_display_s,
    progress
):

    global punctuation_model

    if not file_path:
        raise gr.Error("အသံ သို့မဟုတ် ဗီဒီယိုဖိုင် အရင်တင်ပါ။")

    try:
        from faster_whisper.audio import decode_audio

        progress(desc="အသံဖိုင် ပြင်ဆင်နေသည်...")
        sample_rate = 16000
        audio_samples = decode_audio(file_path, sampling_rate=sample_rate)

        speaker_turns = ()
        notes = []
        token = get_hf_token()
        if token:
            progress(desc="ပြောသူပြောင်းချိန် ရှာနေသည်...")
            try:
                speaker_turns = detect_speakers(file_path, token)
                if speaker_turns:
                    notes.append("ပြောသူခွဲခြားမှု · pyannote Community‑1")
                else:
                    notes.append("pyannote တွင် ပြောသူအချိန် မတွေ့ပါ။")
            except Exception:
                notes.append("pyannote အလုပ်မလုပ်ပါ။ Model access နှင့် HF_TOKEN ကို စစ်ပါ။")
        else:
            notes.append("ပြောသူခွဲရန် Colab Secrets တွင် HF_TOKEN ထည့်ပါ။")

        # V10 FIX: Detect real acoustic speech/silence spans BEFORE cutting captions!
        speech_spans = ()
        audio_rms = None
        if use_audio_pauses or snap_edges:
            progress(desc="စကားရပ်နားချိန်များ ရှာနေသည် (VAD)...")
            try:
                min_sil = max(110, int(round(float(pause_threshold) * 700)))
                speech_spans = detect_speech_spans(audio_samples, sample_rate, min_sil)
                audio_rms = compute_energy_rms(audio_samples, sample_rate)
            except Exception as exc:
                notes.append(f"VAD ရပ်နားချိန် စစ်ဆေးမှု မအောင်မြင်ပါ: {exc}")

        language_map = {
            "အလိုအလျောက် သိရှိရန်": None,
            "တရုတ် (မန်ဒရင်)": "zh",
            "အင်္ဂလိပ်": "en",
            "ထိုင်း": "th",
            "ဂျပန်": "ja",
            "ကိုရီးယား": "ko"
        }

        selected_language = language_map[language]

        segments, info, active_engine = transcribe_audio(
            file_path, audio_samples, sample_rate, selected_language, script,
            beam_size, engine_choice, progress, notes, full_coverage,
        )

        detected_chinese = info.language in {"zh", "yue"}
        duration = info.duration
        predict_punctuation = None
        punctuation_failed = False
        if detected_chinese:
            try:
                if punctuation_model is None:
                    from funasr import AutoModel
                    punctuation_model = AutoModel(
                        model="funasr/ct-punc", hub="hf", device="cpu",
                        disable_update=True, disable_pbar=True,
                    )

                def predict_punctuation(text):
                    nonlocal punctuation_failed
                    if punctuation_failed:
                        return text
                    try:
                        return punctuation_model.generate(input=text)[0]["text"]
                    except Exception:
                        punctuation_failed = True
                        return text
            except Exception:
                punctuation_failed = True

        def normalize(text):
            text = " ".join(text.split())
            if detected_chinese:
                text = text.replace(" ", "")
                if script == "ရိုးရာ တရုတ်စာ":
                    text = converter.convert(text)
            return text

        def track_progress():
            for count, segment in enumerate(segments, 1):
                fraction = segment.end / duration if duration > 0 else 0
                if active_engine == WHISPER:
                    media_fraction = min(1.0, max(0.0, fraction))
                    progress(desc=f"Whisper · အသံဖိုင်၏ {media_fraction:.0%}",
                             phase="whisper", fraction=media_fraction)
                yield segment

        subtitles, stats = build_captions(
            track_progress(), normalize, info.language in {"zh", "yue", "ja"},
            int(max_chars), float(max_duration), float(pause_threshold), duration,
            speaker_turns, predict_punctuation,
            speech_spans=speech_spans, audio_rms=audio_rms,
            use_audio_pauses=bool(use_audio_pauses),
        )

        removed = drop_watermarks(subtitles, detected_chinese)
        if removed:
            notes.append(f"Watermark / မလိုအပ်သော စာတန်း {len(removed)} ခု ဖယ်ရှားပြီး "
                         f"({format_time(removed[0]['start'] / 1000)})")

        if not subtitles:
            raise ValueError("ဖိုင်တွင် စကားပြောသံ မတွေ့ပါ။")

        if stats["acoustic_cuts"]:
            notes.append(f"အသံရပ်နားချိန် (VAD/Energy) ဖြင့် ထပ်မံဖြတ်တောက်မှု: {stats['acoustic_cuts']} နေရာ")
        if stats["fixed_split_words"]:
            notes.append(f"နောက်ကြောင်းမှ ကပ်ပါလာသော စာလုံးပြင်ဆင်မှု: {stats['fixed_split_words']} နေရာ")

        # ------------------------------------------------------------
        # TIMING CORRECTION (real speech edges + user offset)
        # ------------------------------------------------------------
        progress(desc="အချိန်ကိုက်ညီမှု စစ်ဆေးနေသည်...")
        try:
            if snap_edges and speech_spans:
                snapped = refine_captions(subtitles, speech_spans)
                fine = refine_edges_energy(subtitles, audio_samples)
                notes.append(
                    f"VAD ညှိမှု: {snapped}/{len(subtitles)} · "
                    f"အသံပမာဏဖြင့် တိကျညှိမှု: {fine} နေရာ")
            gaps = uncovered_gaps(subtitles, audio_samples)
            if gaps:
                listing = ", ".join(f"{format_time(a / 1000)}–{format_time(b / 1000)}"
                                    for a, b in gaps[:8])
                notes.append(f"⚠️ စာတန်းမပါသော အသံရှိနေသည့် နေရာ {len(gaps)} ခု "
                             f"(စုစုပေါင်း {sum(b - a for a, b in gaps) / 1000:.0f} စက္ကန့်): {listing}")
            else:
                notes.append("စာတန်းမပါဘဲ အသံရှိနေသည့် ၃ စက္ကန့်အထက် နေရာ မရှိပါ။")
        except Exception as error:
            notes.append(f"အချိန်စစ်ဆေးမှု မအောင်မြင်ပါ: {error}")

        enforce_min_display(subtitles, round(float(min_display_s) * 1000), round(duration * 1000))
        apply_offsets(subtitles, round(float(shift_s) * 1000), round(duration * 1000))

        # ------------------------------------------------------------
        # EXPORT SRT
        # ------------------------------------------------------------

        progress(desc="SRT ဖိုင် ဖန်တီးနေသည်...")

        srt_blocks = []

        for index, item in enumerate(subtitles, 1):
            srt_blocks.append(
                f"{index}\n"
                f"{srt_time(item['start'] / 1000)} --> {srt_time(item['end'] / 1000)}\n"
                f"{item['text']}\n"
            )

        srt_text = "\n".join(srt_blocks)

        base_name = os.path.splitext(os.path.basename(file_path))[0]
        output_path = write_srt(srt_text, base_name)

        avg_dur = sum(c["end"] - c["start"] for c in subtitles) / max(1, len(subtitles)) / 1000
        avg_chars = sum(len(text_without_punctuation(c["text"])) for c in subtitles) / max(1, len(subtitles))

        confidence = (
            f" ({info.language_probability:.0%} ယုံကြည်မှု)"
            if info.language_probability is not None else ""
        )
        status_md = (
            "### ✅ ပြီးစီးပါပြီ! (V10 Pause-First)\n"
            f"- **ဘာသာစကား:** `{html.escape(str(info.language))}`{confidence}\n"
            f"- **စာတန်းအရေအတွက်:** {len(subtitles)} ကြောင်း "
            f"(ပျမ်းမျှ {avg_dur:.2f} စက္ကန့် · {avg_chars:.1f} လုံး)\n"
            f"- **ဖိုင်:** `{os.path.basename(output_path)}`\n"
            f"- **AI မော်ဒယ်:** {active_engine}"
        )

        if detected_chinese:
            notes.append(
                "CT‑Punc အလုပ်မလုပ်သဖြင့် ရရှိထားတဲ့ သတ်ပုံကို သုံးထားပါတယ်။"
                if punctuation_failed else "တရုတ်ဝါကျ ခွဲခြားမှု · CT‑Punc"
            )
        status_md += "".join(f"\n- {note}" for note in notes)

        if stats["fallback_count"]:
            status_md += (
                f"\n- **အပိုဒ်အလိုက် ခွဲထားသော စာတန်း:** {stats['fallback_count']} နေရာ "
                "(စကားလုံးတစ်လုံးချင်းစီ၏ အချိန် မရရှိသောနေရာများ)"
            )

        progress(desc="ပြီးစီးပါပြီ!")

        return (
            gr.DownloadButton(
                label="⬇️  SRT ဖိုင် ရယူရန်",
                value=output_path,
                visible=True,
                interactive=True
            ),
            srt_text,
            status_md,
            base_name
        )

    except Exception as error:
        traceback.print_exc()
        raise gr.Error("စာတန်းထုတ်ယူမှု မအောင်မြင်ပါ - " + str(error))


def format_time(seconds):
    minutes, seconds = divmod(max(0, round(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


class SubtitleTimer:
    def __init__(self):
        self.started = time.monotonic()
        self.lock = Lock()
        self.update(desc="အသံဖိုင် ပြင်ဆင်နေသည်...")

    def update(self, *, desc, phase=None, fraction=0.0):
        with self.lock:
            if phase is None or phase != getattr(self, "phase", None):
                self.phase_started = time.monotonic()
                self.fraction = 0.0
                self.updated_at = self.phase_started
            if fraction > self.fraction:
                self.updated_at = time.monotonic()
            self.desc = desc
            self.phase = phase
            self.fraction = max(self.fraction, fraction)

    def render(self, finished=False):
        now = time.monotonic()
        with self.lock:
            elapsed = format_time(now - self.started)
            if finished:
                return f"**ပြီးစီးပါပြီ** · စုစုပေါင်းကြာချိန် **{elapsed}**"

            estimate = "တွက်ချက်နေသည်…"
            phase_elapsed = self.updated_at - self.phase_started
            if self.phase and 0.05 <= self.fraction < 1 and phase_elapsed >= 3:
                remaining = phase_elapsed / self.fraction - (now - self.phase_started)
                if remaining > 0:
                    estimate = "≈ " + format_time(remaining)
            elif self.phase and self.fraction >= 1:
                estimate = "နောက်ဆုံးအဆင့်…"

            return (
                f"**{self.desc}**\n\n"
                f"ကြာခဲ့ချိန် **{elapsed}** · ခန့်မှန်းကျန်ချိန် **{estimate}**"
            )


current_timer = None


def poll_timer():
    """Polled every second by the browser so the clock keeps running."""
    timer = current_timer
    if timer is None:
        return gr.skip()
    if not timer.done:
        return timer.render()
    if not timer.announced:
        timer.announced = True
        return timer.render(finished=True)
    return gr.skip()


def reset_ui(file_path):
    """Runs the instant the button is pressed: wipe the old result, start the clock."""
    if not file_path:
        return gr.skip(), gr.skip(), gr.skip(), gr.skip()
    return (gr.DownloadButton(visible=False), "",
            "⏳ စတင်နေပါပြီ… ရလဒ်အဟောင်းကို ဖျက်လိုက်ပြီ။",
            "⏱️ ကြာခဲ့ချိန် **00:00:00** · ခန့်မှန်းကျန်ချိန် **တွက်ချက်နေသည်…**")


def generate_with_timer(*inputs):
    global current_timer
    if not inputs[0]:
        raise gr.Error("အသံ သို့မဟုတ် ဗီဒီယိုဖိုင် အရင်တင်ပါ။")

    timer = SubtitleTimer()
    timer.done = False
    timer.announced = False
    current_timer = timer
    with ThreadPoolExecutor(max_workers=1) as executor:
        job = executor.submit(generate_subtitle, *inputs, progress=timer.update)
        yield (gr.DownloadButton(visible=False),
               "", "", "", timer.render())
        while not wait([job], timeout=1).done:
            yield (gr.skip(), gr.skip(), gr.skip(), gr.skip(), timer.render())
        try:
            result = job.result()
        except Exception:
            timer.done = timer.announced = True
            elapsed = format_time(time.monotonic() - timer.started)
            yield (gr.skip(), gr.skip(), gr.skip(), gr.skip(),
                   f"**စာတန်းထုတ်ယူမှု မပြီးပါ။** · ကြာခဲ့ချိန် **{elapsed}**")
            raise
        timer.done = timer.announced = True
        yield (*result, timer.render(finished=True))


def save_edited(srt_text, base_name):
    """Re-export the (possibly edited) subtitle text as a new SRT file."""
    if not srt_text or not srt_text.strip():
        raise gr.Error("စာတန်းမရှိသေးပါ။")

    path = write_srt(srt_text, base_name or "edited")

    return gr.DownloadButton(
        label="⬇️  ပြင်ဆင်ထားသော SRT ရယူရန်",
        value=path,
        visible=True,
        interactive=True
    )


# ================================================================
# 8. WEBSITE INTERFACE
# ================================================================

print("\n[6/9] Building website interface...")

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Noto+Sans+Myanmar:wght@400;600;700&family=Noto+Sans+SC:wght@400;600&display=swap');

body, .gradio-container {
    font-family: 'Noto Sans Myanmar', 'Noto Sans SC', sans-serif !important;
}

.gradio-container {
    max-width: 1180px !important;
    margin: auto !important;
}

footer { display: none !important; }

/* ---------- HERO ---------- */
#hero {
    background:
        radial-gradient(circle at 15% 20%, rgba(168,85,247,.55), transparent 45%),
        radial-gradient(circle at 85% 80%, rgba(56,189,248,.45), transparent 45%),
        linear-gradient(135deg, #0f172a, #1e1b4b);
    border-radius: 24px;
    padding: 38px 24px;
    text-align: center;
    color: #fff;
    box-shadow: 0 20px 50px rgba(30,27,75,.35);
    margin-bottom: 18px;
}
#hero h1 {
    margin: 0 0 6px 0;
    font-size: 38px;
    font-weight: 800;
    letter-spacing: -0.5px;
}
#hero p { margin: 4px 0; opacity: .85; font-size: 15px; }
.badges { margin-top: 14px; display: flex; gap: 8px; justify-content: center; flex-wrap: wrap; }
.badge {
    background: rgba(255,255,255,.14);
    border: 1px solid rgba(255,255,255,.25);
    padding: 5px 14px;
    border-radius: 999px;
    font-size: 12.5px;
    font-weight: 600;
    backdrop-filter: blur(6px);
}

/* ---------- CARDS ---------- */
.card {
    border: 1px solid var(--border-color-primary) !important;
    border-radius: 20px !important;
    padding: 20px !important;
    background: var(--background-fill-primary) !important;
    box-shadow: 0 6px 24px rgba(0,0,0,.06);
}
.card-title {
    font-size: 17px;
    font-weight: 700;
    margin-bottom: 6px;
}

/* ---------- BUTTONS ---------- */
#generate {
    height: 58px;
    font-size: 18px;
    font-weight: 700;
    border-radius: 14px !important;
    background: linear-gradient(135deg, #6366f1, #a855f7) !important;
    border: none !important;
    color: #fff !important;
    box-shadow: 0 10px 24px rgba(99,102,241,.4);
    transition: transform .15s ease, box-shadow .15s ease;
}
#generate:hover {
    transform: translateY(-2px);
    box-shadow: 0 14px 30px rgba(99,102,241,.55);
}

#download, #download-edit {
    height: 58px;
    font-size: 18px;
    font-weight: 700;
    border-radius: 14px !important;
    background: linear-gradient(135deg, #10b981, #059669) !important;
    border: none !important;
    color: #fff !important;
    box-shadow: 0 10px 24px rgba(16,185,129,.4);
    transition: transform .15s ease, box-shadow .15s ease;
}
#download:hover, #download-edit:hover {
    transform: translateY(-2px);
    box-shadow: 0 14px 30px rgba(16,185,129,.55);
}

.card .pending, .card .generating, .card.pending { opacity: 1 !important; }
#timing, #timing * { opacity: 1 !important; }

#preview textarea {
    font-family: 'Noto Sans Myanmar', 'Noto Sans SC', ui-monospace, monospace !important;
    font-size: 14px !important;
    line-height: 1.6 !important;
}
"""

CSS += """
#public-links { border: 1px solid #c7d2fe; border-radius: 20px; padding: 16px; background: var(--background-fill-secondary); }
.link-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; }
.link-card { padding: 16px; border-radius: 14px; border: 1px solid var(--border-color-primary); background: var(--background-fill-primary); }
.link-card a { display: block; overflow-wrap: anywhere; color: #6366f1; margin-top: 8px; font-weight: 600; }
@media(max-width: 700px) { .link-grid { grid-template-columns: 1fr; } #hero h1 { font-size: 25px; } }
"""

links = {"cloudflare": None, "gradio": None}
link_errors = {"cloudflare": False, "gradio": False}


def render_links():
    cards = []
    for key, name in [("cloudflare", "☁️ Cloudflare")]:
        url = links[key]
        if url:
            safe = html.escape(url, quote=True)
            body = f'<a href="{safe}" target="_blank" rel="noopener noreferrer">{safe}</a><small>လင့်ခ်ကို နှိပ်၍ ဖွင့်နိုင်ပါသည်။</small>'
        else:
            body = '<p>လင့်ခ် မရရှိသေးပါ။</p>' if link_errors[key] else '<p>ချိတ်ဆက်နေသည်…</p>'
        cards.append(f'<div class="link-card"><strong>{name}</strong>{body}</div>')
    return '<h3>🌐 ဝဘ်ဆိုက် လင့်ခ်များ</h3><div class="link-grid">' + ''.join(cards) + '</div>'


theme = gr.themes.Soft(
    primary_hue="indigo",
    secondary_hue="violet",
    neutral_hue="slate",
    radius_size=gr.themes.sizes.radius_lg
)

with gr.Blocks(title="တရုတ်စာတန်းထိုး စတူဒီယို V10", theme=theme, css=CSS) as app:

    base_name_state = gr.State("")

    gr.HTML("""
    <div id="hero">
        <h1>🎬 တရုတ်စာတန်းထိုး စတူဒီယို V10</h1>
        <p>စကားရပ်တာနဲ့ တန်းဖြတ်ပေးသော ပုံမှန်စကားပြောပုံစံ SRT စာတန်းထိုး</p>
        <div class="badges">
            <span class="badge">✂️ Pause-First Cutting</span>
            <span class="badge">Qwen3-ASR · Whisper</span>
            <span class="badge">🖥️ Tesla T4 GPU</span>
            <span class="badge">🇨🇳 တရုတ်စာ ရိုးရှင်း / ရိုးရာ</span>
        </div>
    </div>
    """)

    link_panel = gr.HTML(render_links(), elem_id="public-links")
    link_timer = gr.Timer(3)
    link_timer.tick(render_links, outputs=link_panel, queue=False, show_progress="hidden")
    app.load(render_links, outputs=link_panel, queue=False)

    with gr.Row(equal_height=False):

        # -------------------- LEFT : INPUT --------------------
        with gr.Column(scale=5):

            with gr.Group(elem_classes="card"):
                gr.HTML('<div class="card-title">① အသံ / ဗီဒီယိုဖိုင် တင်ရန်</div>')
                gr.Markdown("ဖိုင်ကို ဤနေရာသို့ ဆွဲထည့်ပါ သို့မဟုတ် နှိပ်၍ ရွေးချယ်ပါ။")
                upload = gr.File(
                    label="MP3 / WAV / M4A / MP4 / WEBM",
                    file_types=[
                        ".mp3", ".wav", ".m4a", ".mp4",
                        ".mpeg", ".mpga", ".webm"
                    ],
                    type="filepath",
                    elem_id="media-upload"
                )

            with gr.Group(elem_classes="card"):
                gr.HTML('<div class="card-title">② ဘာသာစကား ရွေးချယ်ရန်</div>')
                with gr.Row():
                    language = gr.Dropdown(
                        choices=[
                            "တရုတ် (မန်ဒရင်)",
                            "အလိုအလျောက် သိရှိရန်",
                            "အင်္ဂလိပ်",
                            "ထိုင်း",
                            "ဂျပန်",
                            "ကိုရီးယား"
                        ],
                        value="တရုတ် (မန်ဒရင်)",
                        label="ပြောဆိုသည့် ဘာသာစကား"
                    )
                    script = gr.Dropdown(
                        choices=["ရိုးရှင်း တရုတ်စာ", "ရိုးရာ တရုတ်စာ"],
                        value="ရိုးရှင်း တရုတ်စာ",
                        label="စာတန်းရေးသားပုံ"
                    )

            with gr.Group(elem_classes="card"):
                gr.HTML('<div class="card-title">③ စာတန်းထိုး သတ်မှတ်ချက်များ</div>')
                engine_choice = gr.Dropdown(
                    choices=[AUTO, QWEN, WHISPER], value=AUTO,
                    label="အသံဖမ်းမော်ဒယ်",
                    info="Auto တွင် မန်ဒရင် ရွေးထားပါက Qwen ဦးစားပေးသုံးပါတယ်။",
                )
                max_chars = gr.Slider(
                    6, 40, value=12, step=1,
                    label="စာတန်းတစ်ခုလျှင် အများဆုံး စာလုံးရေ (တိုတိုရှင်းရှင်း: 10–14)"
                )
                max_duration = gr.Slider(
                    0.8, 5.0, value=2.2, step=0.1,
                    label="စာတန်းတစ်ခု၏ အများဆုံးကြာချိန် (စက္ကန့်)"
                )
                pause = gr.Slider(
                    0.10, 1.50, value=0.20, step=0.05,
                    label="စာတန်းခွဲမည့် ရပ်နားချိန် (စက္ကန့်) · ရပ်တာနဲ့ တန်းဖြတ်သည်"
                )
                beam_size = gr.Slider(
                    1, 10, value=5, step=1,
                    label="အသံဖမ်းယူမှု ရှာဖွေမှုအဆင့် (Beam size)"
                )

            with gr.Group(elem_classes="card"):
                gr.HTML('<div class="card-title">⏱️ အချိန်ကိုက်ညှိရန်</div>')
                full_coverage = gr.Checkbox(
                    value=True,
                    label="အသံတစ်ခုလုံးကို ဖမ်းမည် (နောက်ခံတေးဂီတ ပါသောဖိုင်များအတွက် · စကားလွတ်မသွားစေရန်)"
                )
                use_audio_pauses = gr.Checkbox(
                    value=True,
                    label="အသံတကယ်ရပ်သည့် နေရာတိုင်း တန်းဖြတ်မည် (VAD + Energy Pause Cut)"
                )
                snap_edges = gr.Checkbox(
                    value=False,
                    label="စာတန်းစ/ဆုံးကို အသံနှင့် ကပ်ညှိမည် (တေးဂီတမပါသော အသံသန့်ဖိုင်သာ)"
                )
                min_display = gr.Slider(
                    0, 1.0, value=0.25, step=0.05,
                    label="စာတန်းတစ်ခု အနည်းဆုံးပြချိန် (စက္ကန့်) · 0 = ပိတ်"
                )
                shift = gr.Slider(
                    -1.0, 1.0, value=0.0, step=0.05,
                    label="စာတန်းအားလုံး ရွှေ့ရန် (စက္ကန့်) · အနုတ် = စောစေ၊ အပေါင်း = နောက်ကျစေ"
                )

            generate_button = gr.Button(
                "🚀  စာတန်းထိုး စတင်ထုတ်ယူရန်",
                variant="primary",
                elem_id="generate"
            )

        # -------------------- RIGHT : RESULT --------------------
        with gr.Column(scale=6):

            with gr.Group(elem_classes="card"):
                gr.HTML('<div class="card-title">④ ရလဒ်</div>')

                timing_status = gr.Markdown(
                    "⏱️ ကြာခဲ့ချိန် **00:00:00** · ခန့်မှန်းကျန်ချိန် **—** "
                    "(စတင်ထုတ်ယူသောအခါ ဤနေရာတွင် စက္ကန့်တိုင်း ပြောင်းပါမည်)",
                    elem_id="timing"
                )
                status = gr.Markdown(
                    "ဖိုင်တင်ပြီး **စာတန်းထိုး စတင်ထုတ်ယူရန်** ကို နှိပ်ပါ။"
                )

                download_btn = gr.DownloadButton(
                    "⬇️  SRT ဖိုင် ရယူရန်",
                    visible=False,
                    elem_id="download"
                )

            with gr.Group(elem_classes="card"):
                gr.HTML('<div class="card-title">📝 စာတန်းများ (ပြင်ဆင်နိုင်သည်)</div>')

                preview = gr.Textbox(
                    label="SRT စာသား",
                    lines=20,
                    max_lines=20,
                    interactive=True,
                    show_copy_button=True,
                    elem_id="preview",
                    placeholder="ထုတ်ယူထားသော စာတန်းများ ဤနေရာတွင် ပေါ်လာမည်..."
                )

                gr.Markdown(
                    "💡 အပေါ်ရှိ စာသားများကို ပြင်ဆင်ပြီး "
                    "အောက်ပါခလုတ်ဖြင့် ပြင်ဆင်ထားသောဖိုင် ရယူနိုင်ပါသည်။"
                )

                save_button = gr.Button(
                    "💾  ပြင်ဆင်ထားသော စာတန်း သိမ်းရန်",
                    variant="secondary"
                )

                download_edit_btn = gr.DownloadButton(
                    "⬇️  ပြင်ဆင်ထားသော SRT ရယူရန်",
                    visible=False,
                    elem_id="download-edit"
                )

    generate_button.click(
        fn=reset_ui, inputs=[upload],
        outputs=[download_btn, preview, status, timing_status],
        queue=False, show_progress="hidden"
    )

    progress_timer = gr.Timer(1)
    progress_timer.tick(poll_timer, outputs=timing_status, queue=False,
                        show_progress="hidden")

    generate_button.click(
        fn=generate_with_timer,
        inputs=[
            upload, language, script,
            max_chars, max_duration, pause, beam_size, engine_choice,
            full_coverage, use_audio_pauses, snap_edges, shift, min_display
        ],
        outputs=[download_btn, preview, status, base_name_state, timing_status],
        concurrency_limit=1, show_progress="hidden"
    )

    save_button.click(
        fn=save_edited,
        inputs=[preview, base_name_state],
        outputs=[download_edit_btn]
    )

    gr.Markdown(
        "<center style='opacity:.6;font-size:13px;margin-top:10px'>"
        "V10 Pause-First · Qwen3-ASR · Whisper Large-v3 · "
        "စကားလုံးအလိုက် အချိန်မှတ်ချက် · UTF-8 SRT</center>"
    )


# ================================================================
# 9. START WEBSITE AND PUBLIC LINK
# ================================================================
print("ဝဘ်ဆိုက် စတင်နေသည်...")
app.queue(default_concurrency_limit=1)
launch_options = dict(server_name="127.0.0.1", server_port=7860,
                      prevent_thread_lock=True, show_error=True,
                      allowed_paths=[OUTPUT_FOLDER], quiet=True, inline=False)
app.launch(share=False, **launch_options)


def self_test():
    """Print whether the website really answers locally."""
    targets = [("local", "http://127.0.0.1:7860/"), ("config", "http://127.0.0.1:7860/config")]
    if links["gradio"]:
        targets.append(("gradio-public", links["gradio"]))
    for name, url in targets:
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(request, timeout=25) as reply:
                body = reply.read(300000)
                print(f"[စစ်ဆေးမှု] {name}: HTTP {reply.status} · {len(body)} bytes")
        except Exception as error:
            print(f"[စစ်ဆေးမှု] {name}: မအောင်မြင်ပါ -> {type(error).__name__}: {str(error)[:200]}")


self_test()

try:
    from google.colab import output as colab_output
    colab_output.serve_kernel_port_as_iframe(7860, height=900)
except Exception as exc:
    print("Colab ထဲတွင် ဝဘ်ဆိုက် တိုက်ရိုက်ပြ၍ မရပါ:", exc)


def show_colab_links():
    print("\nCloudflare:", links["cloudflare"] or "မရရှိသေးပါ")
    try:
        from IPython.display import display, HTML
        display(HTML('<div style="padding:18px;border:1px solid #c7d2fe;border-radius:16px;line-height:2;overflow-wrap:anywhere">' + render_links() + '</div>'))
    except ImportError:
        pass


show_colab_links()
cloudflare_process = None
try:
    print("Cloudflare ချိတ်ဆက်နေသည်...")
    cloudflared_path = "/content/cloudflared"
    if not os.path.isfile(cloudflared_path):
        urllib.request.urlretrieve("https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64", cloudflared_path)
    os.chmod(cloudflared_path, 0o755)
    log_path = "/content/cloudflared.log"
    logs = ""
    for retry in range(6):
        with open(log_path, "w") as log_file:
            cloudflare_process = subprocess.Popen(
                [cloudflared_path, "tunnel", "--no-autoupdate", "--url", "http://127.0.0.1:7860"],
                stdout=log_file, stderr=subprocess.STDOUT)
        for attempt in range(30):
            time.sleep(2)
            logs = Path(log_path).read_text(errors="replace")
            found = [u for u in re.findall(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", logs)
                     if not u.startswith("https://api.")]
            if found:
                links["cloudflare"] = found[0]
                break
            if cloudflare_process.poll() is not None:
                break
        if links["cloudflare"]:
            break
        if cloudflare_process.poll() is None:
            cloudflare_process.terminate()
        wait_s = 20 * (retry + 1)
        print(f"Cloudflare မရသေးပါ (အကြိမ် {retry + 1}/6) - {wait_s} စက္ကန့်စောင့်ပြီး ပြန်စမ်းမည်...")
        time.sleep(wait_s)
    if not links["cloudflare"]:
        link_errors["cloudflare"] = True
        print(logs[-2000:])
except Exception as exc:
    link_errors["cloudflare"] = True
    print("Cloudflare ချိတ်ဆက်မှု အမှား:", exc)

show_colab_links()
print("အသုံးပြုနေစဉ် Colab Runtime မပိတ်ပါနှင့်။")
try:
    while True:
        time.sleep(10)
        if cloudflare_process is not None and cloudflare_process.poll() is not None:
            links["cloudflare"] = None
            link_errors["cloudflare"] = True
except KeyboardInterrupt:
    if cloudflare_process is not None and cloudflare_process.poll() is None:
        cloudflare_process.terminate()
    app.close()
