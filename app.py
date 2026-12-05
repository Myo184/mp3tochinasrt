# ================================================================
# CHINESE SUBTITLE STUDIO V9 - SHORT, SPEECH-TIMED CAPTIONS (NO BROKEN FRAGMENTS)
# GOOGLE COLAB + TESLA T4 GPU + CUDA 12
# WHISPER LARGE-V3 + CLOUDFLARE QUICK TUNNEL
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
print("CHINESE SUBTITLE STUDIO V9")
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
# 6. SRT HELPERS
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
    # Use predictions only as boundary hints. Preserve the original words.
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


# A clause break: , ; : 。 ！ ？ (full-width or ASCII) at the end of a piece.
CLAUSE_END = re.compile(r"""[，、；：,;:。！？!?.]+[”’」』】）"']*$""")
EDGE_PUNCT = re.compile(r"[，、；：,;:。.\s]+$")
LEADING_PUNCT = re.compile(r"^[,.;:!?，。！？；、]")
CLAUSE_MARKS = "，、；：,;:。！？!?."

# Only used when a stretch of continuous speech is too long and has to be cut
# without any pause: never cut right after these (phrase still open) or right
# before a sentence-final particle.
OPEN_END_WORDS = ("和", "跟", "与", "把", "被", "对", "给", "向", "往", "从", "在", "要是", "如果",
                  "因为", "所以", "但是", "可是", "而", "并", "或", "就", "也", "还", "都", "才",
                  "又", "再", "要", "想", "会", "能", "可", "这", "那", "些", "个", "怎么",
                  "为什么", "一", "二", "三", "每", "第")
CLOSED_START = ("吗", "吧", "呢", "啊", "呀", "嘛", "啦", "么", "哦", "了")


def open_cut_penalty(words, j):
    """Cost of cutting between words[j-1] and words[j] when it tears a phrase apart."""
    left = text_without_punctuation("".join(p for _, _, p in words[max(0, j - 2):j]))
    right = text_without_punctuation(words[j][2])
    if left.endswith(OPEN_END_WORDS) or right.startswith(CLOSED_START):
        return 300
    return 0


def piece_cap_ms(piece, compact):
    """Longest believable spoken length of one aligned unit.

    Forced aligners fill pauses by stretching the previous unit up to the next
    one, so the end of a clause looks like it lasts until the next clause starts.
    """
    n = max(1, len(text_without_punctuation(piece)))
    return 350 + 120 * n if compact else 600 + 100 * n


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


def split_clause(words, max_chars, max_span, compact, word_cuts=None):
    """Split one clause into balanced, readable parts. Returns [(i, j), ...]."""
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

    if prefix[count] <= 8:
        max_span = round(max_span * 1.5)     # short clause: keep it in one piece
    total, duration = length(0, count), span(0, count)
    need = max(1, math.ceil(total / max_chars), math.ceil(duration / max_span))
    if need == 1 or count == 1:
        return [(0, count)]

    def cost(i, j, ideal):
        value = (length(i, j) - ideal) ** 2
        if prefix[j] - prefix[i] < 3:
            value += 40                      # avoid one-or-two character orphans
        if j < count:
            gap = max(0, words[j][0] - words[j - 1][1])
            value -= min(gap, 600) / 40      # prefer cutting where speech pauses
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

    # Nothing satisfies the limits (e.g. one huge word): fall back to equal parts.
    cuts, running, goal = [0], 0, total / need
    for index in range(count):
        running += lens[index] + sep
        if len(cuts) < need and running >= goal * len(cuts) and index + 1 < count:
            cuts.append(index + 1)
    cuts.append(count)
    return list(zip(cuts, cuts[1:]))


def spread_collapsed(words, compact):
    """Aligners sometimes give several units the same instant. Spread such a run
    over the free time before the next distinct onset (at most ~0.18 s per unit)."""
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
            room = (nxt - start) if nxt is not None else count * 180
            step = min(180 if compact else 250, room // count)
            for offset in range(count):
                begin = start + offset * step
                piece = words[index + offset][2]
                result.append((begin, begin + max(step, 1), piece))
        index = end_index + 1
    return result


def effective_end(word, compact):
    """End used to measure silence: aligner ends are often shorter than the sound."""
    start, end, piece = word
    floor = 150 * max(1, len(text_without_punctuation(piece))) if compact else 0
    return max(end, start + floor)


MERGEABLE_BREAKS = {"clause", "pause", "predicted"}


def merge_orphans(clauses, max_chars, max_span, compact, sep, max_gap=1000):
    """Attach one/two-character fragments to a neighbouring clause (never across
    a sentence end or a speaker change, never over a long silence)."""
    def plain_len(words):
        return sum(len(text_without_punctuation(piece)) for _, _, piece in words)

    def fits(words):
        text_len = sum(len(piece) for _, _, piece in words) + sep * (len(words) - 1)
        return text_len <= max_chars and words[-1][1] - words[0][0] <= int(max_span * 1.5)

    index = 0
    while index < len(clauses):
        current = clauses[index]
        if plain_len(current["words"]) > 2 or len(clauses) == 1:
            index += 1
            continue
        options = []
        if index > 0 and clauses[index - 1]["reason"] in MERGEABLE_BREAKS:
            previous = clauses[index - 1]
            gap = current["words"][0][0] - effective_end(previous["words"][-1], compact)
            if gap <= max_gap and fits(previous["words"] + current["words"]):
                options.append((gap, "previous"))
        if index + 1 < len(clauses) and current["reason"] in MERGEABLE_BREAKS:
            following = clauses[index + 1]
            gap = following["words"][0][0] - effective_end(current["words"][-1], compact)
            if gap <= max_gap and fits(current["words"] + following["words"]):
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


def enforce_min_display(captions, min_ms, audio_end_ms):
    """Very short captions cannot be read: extend them into free time only."""
    for index, cap in enumerate(captions):
        limit = captions[index + 1]["start"] if index + 1 < len(captions) else audio_end_ms
        wanted = cap["start"] + min_ms
        if cap["end"] < wanted:
            cap["end"] = max(cap["end"], min(wanted, limit))
    return captions



def closed_level(reason, last_piece):
    """How firmly a caption's right edge ends a thought.
    2 = sentence end / speaker change, 1 = soft (comma, pause, length cut),
    0 = open: the text was cut mid-phrase (chunk boundary) and continues."""
    if reason in ("speaker", "sentence"):
        return 2
    if reason in ("clause", "pause", "predicted"):
        return 1
    if SENTENCE_END.search(last_piece):
        return 2
    if CLAUSE_END.search(last_piece):
        return 1
    return 0


def repair_fragments(captions, max_chars, max_span, compact):
    """Global clean-up over the FINAL caption list (works across ASR chunks).

    A caption of 1-2 characters (or 3-4 characters sitting right after an open,
    mid-phrase cut) is almost never a real subtitle: it is half of a phrase that
    a chunk/segment boundary or a short pause tore apart. Glue it to the
    neighbour it belongs to, unless that boundary is a real sentence end /
    speaker change, the gap is too long, or the result would be too long.
    """
    sep = "" if compact else " "
    max_len = max_chars + 2
    span_cap = max(int(max_span * 2), 3000)

    def flat(cap):
        return cap["text"].replace("\n", "") if compact else " ".join(cap["text"].split())

    def plain_len(cap):
        return len(text_without_punctuation(cap["text"]))

    def option(a, b, size, side):
        level = a["closed"]
        if not ((size <= 2 and level <= 1) or (size <= 4 and level == 0)):
            return None
        gap = b["start"] - a["end"]
        if gap > (3000 if size <= 2 else 1500) or (level == 1 and gap > 1000):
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
        if size <= 4:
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
        text = textwrap.fill(joined, width=max_len, break_long_words=compact).strip()
        if compact:
            text = "\n".join(EDGE_PUNCT.sub("", line) for line in text.split("\n"))
        start_index = index if side == "next" else index - 1
        captions[start_index:start_index + 2] = [{
            "start": first["start"], "end": max(first["end"], second["end"]),
            "text": text, "closed": second["closed"],
        }]
        merged_count += 1
        index = max(0, start_index - 1)
    return merged_count


def repair_open_phrases(captions, max_chars, pause_ms):
    """Join a caption that ends in an open phrase (和 / 把 / 怎么 ...) or starts with a
    sentence-final particle (吗 / 吧 / 了 ...) to its neighbour, but ONLY when the
    speaker did not really stop (gap < pause) and the result is still ONE short line."""
    merged, i = 0, 0
    while i + 1 < len(captions):
        a, b = captions[i], captions[i + 1]
        text_a = a["text"].replace("\n", "")
        text_b = b["text"].replace("\n", "")
        stripped = EDGE_PUNCT.sub("", text_a)
        open_end = (a.get("closed", 1) <= 1 and stripped.endswith(OPEN_END_WORDS)
                    and not SENTENCE_END.search(text_a))
        bad_start = text_b.startswith(CLOSED_START)
        gap = b["start"] - a["end"]
        if (open_end or bad_start) and gap < pause_ms and len(text_a) + len(text_b) <= max_chars:
            captions[i:i + 2] = [{"start": a["start"], "end": max(a["end"], b["end"]),
                                  "text": text_a + text_b, "closed": b.get("closed", 1)}]
            merged += 1
            i = max(0, i - 1)
        else:
            i += 1
    return merged


def build_captions(segments, normalize, compact, max_chars, max_duration,
                   pause_threshold, audio_duration, speaker_turns=(),
                   predict_punctuation=None):
    """Group timestamped words into captions that follow how the speech is phrased.

    1. Hard breaks: clause punctuation, speaker change, a long pause, predicted
       sentence/clause end.
    2. One/two-character fragments are attached to a neighbouring clause.
    3. A clause that is too long is cut into balanced parts, preferring pauses
       and real word boundaries.
    """
    captions = []
    fallback_count = 0
    turn_ends = [end for _, end, _ in speaker_turns]
    audio_end = round(audio_duration * 1000)
    max_span = round(max_duration * 1000)
    pause = round(pause_threshold * 1000)
    break_pattern = CLAUSE_END if compact else SENTENCE_END
    sep = 0 if compact else 1

    def emit(start, end, text, closed=1):
        if captions:
            previous = captions[-1]
            if start <= previous["start"]:
                # Two groups with the same onset cannot be shown in sequence.
                previous["text"] += "\n" + text
                previous["end"] = max(previous["end"], end)
                previous["closed"] = closed
                return
            previous["end"] = min(previous["end"], start)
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
        text = textwrap.fill(text, width=max_chars, break_long_words=compact)
        if compact:
            text = "\n".join(EDGE_PUNCT.sub("", line) for line in text.split("\n"))
        return text.strip()

    for segment in segments:
        if not all(math.isfinite(t) for t in (segment.start, segment.end)):
            continue
        lower = max(0, round(segment.start * 1000))
        upper = min(audio_end, round(segment.end * 1000))
        if upper <= lower:
            continue

        timed_words = []
        complete = True
        for word in segment.words or ():
            piece = normalize(word.word)
            if not piece:
                continue
            if not all(math.isfinite(t) for t in (word.start, word.end)):
                complete = False
                break
            start = min(audio_end, max(0, round(word.start * 1000)))
            end = min(audio_end, max(0, round(word.end * 1000)))
            if end < start or (timed_words and start < timed_words[-1][0]):
                complete = False
                break
            timed_words.append((start, end, piece))

        if not complete or not any(end > start for start, end, _ in timed_words):
            text = normalize(segment.text)
            if text:
                # Segment-level timing is the only evidence for this phrase.
                emit(lower, upper, finish(text), closed_level("end", text))
                fallback_count += 1
            continue

        timed_words = spread_collapsed(timed_words, compact)
        timed_words = [
            (start, min(end, start + piece_cap_ms(piece, compact)), piece)
            for start, end, piece in timed_words
        ]

        predicted_ends = set()
        if predict_punctuation:
            native = any(CLAUSE_END.search(piece) for _, _, piece in timed_words)
            marks = "。！？!?." if native or not compact else CLAUSE_MARKS
            predicted_ends = predicted_sentence_ends(timed_words, predict_punctuation, marks)

        clauses, current, current_speaker = [], [], None
        for index, (word_start, word_end, piece) in enumerate(timed_words):
            current.append((word_start, word_end, piece))
            speaker = speaker_at(word_start, word_end, speaker_turns, turn_ends)
            if speaker is not None:
                current_speaker = speaker
            if index + 1 == len(timed_words):
                clauses.append({"words": current, "reason": "end"})
                break
            next_word = timed_words[index + 1]
            next_has_text = bool(text_without_punctuation(next_word[2]))
            next_speaker = speaker_at(next_word[0], next_word[1], speaker_turns, turn_ends)
            reason = None
            silence = next_word[0] - effective_end(timed_words[index], compact)
            if (next_speaker is not None and current_speaker is not None
                    and next_speaker != current_speaker):
                reason = "speaker"
            else:
                if next_has_text and break_pattern.search(piece):
                    reason = "sentence" if SENTENCE_END.search(piece) else "clause"
                elif next_has_text and index in predicted_ends:
                    reason = "predicted"
                if compact and reason in ("clause", "predicted"):
                    # a comma with no real stop and only a few characters so far: keep going
                    so_far = sum(len(text_without_punctuation(p)) for _, _, p in current)
                    if silence < pause * 0.5 and so_far < 6:
                        reason = None
                if reason is None and silence >= pause:
                    reason = "pause"
            if reason:
                clauses.append({"words": current, "reason": reason})
                current, current_speaker = [], None

        merge_orphans(clauses, max_chars, max_span, compact, sep)

        for clause in clauses:
            words = clause["words"]
            plain = "".join(text_without_punctuation(piece) for _, _, piece in words)
            cuts = chinese_word_cuts(plain) if compact and len(plain) > 4 else None
            parts = split_clause(words, max_chars, max_span, compact, cuts)
            for number, (i, j) in enumerate(parts):
                part = words[i:j]
                text = finish(join([piece for _, _, piece in part]))
                if not text:
                    continue
                start = part[0][0]
                end = max(part[-1][1], start + 40)
                closed = (closed_level(clause["reason"], words[-1][2])
                          if number == len(parts) - 1 else 1)
                emit(start, end, text, closed)

    # Final global pass: glue 1-2 character fragments (also across ASR chunks).
    repair_fragments(captions, max_chars, max_span, compact)
    if compact:
        repair_open_phrases(captions, max_chars, pause)
        for cap in captions:                       # Chinese/Japanese: always ONE line
            cap["text"] = cap["text"].replace("\n", "")
    return captions, fallback_count


WATERMARK = re.compile(
    r"createdwith|withfree|freeversion|versionfor|noncommercial|forcommercialuse|subtitlesby|subtitledby|"
    r"amara\.?org|thanksforwatching|thankyouforwatching|pleasesubscribe|"
    r"字幕由|字幕志愿|请不吝点赞|明镜与点点|优优独播剧场")
CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")


def drop_watermarks(captions, chinese):
    """Remove tool watermarks / ASR hallucinations ("Created with free version
    for non-commercial use", "Subtitles by Amara.org", ...) and, for Chinese
    audio, runs of 3+ captions made only of Latin letters."""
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


def detect_speech_spans(samples, sample_rate=16000):
    """Fine-grained speech/silence map (ms) used to correct caption boundaries."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    spans = get_speech_timestamps(
        samples,
        VadOptions(threshold=0.4, min_speech_duration_ms=80,
                   min_silence_duration_ms=150, speech_pad_ms=0),
        sampling_rate=sample_rate,
    )
    return [(round(s["start"] * 1000 / sample_rate),
             round(s["end"] * 1000 / sample_rate)) for s in spans]


def fit_words_to_speech(segments, spans):
    """Trim each word's timing to the speech the VAD actually heard.

    With background music the aligner often stretches words across the short
    silences between sentences, so build_captions never sees the pause and joins
    two sentences into one long caption. Clipping words to the VAD speech spans
    makes those pauses visible again. Words the VAD missed (speech buried in
    music) are left untouched. Yields (segment, words_changed).
    """
    starts = [s for s, _ in spans]
    for segment in segments:
        words = []
        changed = 0
        for word in segment.words or ():
            start, end = word.start, word.end
            if all(math.isfinite(t) for t in (start, end)) and end > start:
                s_ms, e_ms = start * 1000, end * 1000
                k = bisect_right(starts, e_ms) - 1
                best, best_overlap = None, 0
                while k >= 0 and spans[k][1] > s_ms:
                    overlap = min(e_ms, spans[k][1]) - max(s_ms, spans[k][0])
                    if overlap > best_overlap:
                        best, best_overlap = spans[k], overlap
                    k -= 1
                if best is not None:
                    new_start = max(s_ms, best[0]) / 1000
                    new_end = min(e_ms, best[1]) / 1000
                    if new_end - new_start >= 0.03:
                        if words and new_start < words[-1].start:
                            new_start = words[-1].start
                        if new_end > new_start:
                            changed += (new_start, new_end) != (start, end)
                            start, end = new_start, new_end
            words.append(SimpleNamespace(word=word.word, start=start, end=end))
        timed = [w for w in words if math.isfinite(w.start) and math.isfinite(w.end)]
        yield SimpleNamespace(
            start=min([w.start for w in timed] or [segment.start]),
            end=max([w.end for w in timed] or [segment.end]),
            text=segment.text, words=words), changed


def refine_captions(captions, spans, max_shift_ms=600):
    """Snap caption edges to the real speech onset/offset found by the VAD.

    ASR word times (especially Whisper) can start late or stretch into silence.
    - first caption of a speech burst  -> starts at the burst onset
    - last caption of a speech burst   -> ends at the burst offset
    - a caption edge sitting in silence -> pulled to the nearest speech edge
    Returns the number of captions that were adjusted.
    """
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

        if end - start < 30:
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
            cap["end"] = cap["start"] + 30
    return changed


def refine_edges_energy(captions, samples, sample_rate=16000,
                        search_ms=200, gap_ms=120):
    """Fine-tune speech-burst edges to ~10 ms using the audio energy itself."""
    import numpy as np
    hop = sample_rate // 100                       # 10 ms frames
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
        if peak < floor * 3 + 1e-4:                # no clear speech/silence contrast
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
                    if new_start < cap["end"] - 30:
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
                    if new_end > cap["start"] + 30:
                        changed += new_end != cap["end"]
                        cap["end"] = new_end
    return changed


def apply_offsets(captions, shift_ms, audio_end_ms):
    """Apply the user's global shift only. No automatic early display."""
    previous_end = 0
    for cap in captions:
        start = max(previous_end, cap["start"] + shift_ms, 0)
        end = cap["end"] + shift_ms
        if audio_end_ms:
            end = min(end, audio_end_ms)
        end = max(end, start + 80)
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
    # Restore punctuation from the transcript when it matches the aligned units.
    items = list(result.time_stamps or ())
    if not items:
        raise ValueError("Qwen returned speech without alignment timestamps.")
    pieces = [item.text for item in items]
    lengths = [len(text_without_punctuation(piece)) for piece in pieces]
    text = result.text.strip()
    plain = text_without_punctuation(text)
    if "".join(map(text_without_punctuation, pieces)) == plain:
        # Attach each inter-word punctuation mark to the preceding aligned unit.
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
            raise ValueError("Qwen returned invalid alignment timestamps.")
        start = offset + min(duration, max(0, item.start_time))
        end = offset + min(duration, max(0, item.end_time))
        if end < start or (words and start < words[-1].start):
            raise ValueError("Qwen returned unordered alignment timestamps.")
        if piece:
            words.append(SimpleNamespace(word=piece, start=start, end=end))
    if not any(word.end > word.start for word in words):
        raise ValueError("Qwen returned no usable alignment timestamps.")
    return words


def plan_chunks(samples, sample_rate=16000, max_len=12.0):
    """Cover the whole file in <=max_len windows, cutting at quiet points.

    Silero VAD often rejects dialogue that sits on loud background music, which
    silently drops whole stretches of speech. Here nothing is skipped except
    true digital silence.
    """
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
            low = min(end - 1, max(pos + 8 * 50, end - 5 * 50))
            window = smooth[low:end]
            floor = float(window.min())
            level = floor + 0.3 * (float(np.percentile(window, 60)) - floor) + 1e-9
            best_len, best_mid, run = 0, None, 0
            for offset, quiet in enumerate(window <= level):
                run = run + 1 if quiet else 0
                if run >= best_len and run >= 3:      # >= 60 ms of quiet; later wins ties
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


def transcribe_qwen(file_path, language, progress, full_coverage=True):
    from faster_whisper.audio import decode_audio
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    model = load_asr(QWEN)
    sample_rate = 16000
    samples = decode_audio(file_path, sampling_rate=sample_rate)
    duration = len(samples) / sample_rate
    if full_coverage:
        chunks = plan_chunks(samples, sample_rate)
    else:
        speech = get_speech_timestamps(
            samples, VadOptions(min_silence_duration_ms=350, speech_pad_ms=150,
                                max_speech_duration_s=24), sampling_rate=sample_rate,
        )
        chunks = []
        for span in speech:
            start, end = span["start"], span["end"]
            if chunks and start - chunks[-1][1] <= sample_rate and end - chunks[-1][0] <= 25 * sample_rate:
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


def transcribe_audio(file_path, language, beam_size, choice, progress, notes,
                     full_coverage=True):
    engine = preferred_engine(choice, language)
    if engine == QWEN:
        if language is not None and language not in QWEN_LANGUAGES:
            raise ValueError("ဤဘာသာစကားအတွက် Whisper သို့မဟုတ် Auto ကို ရွေးပါ။")
        try:
            progress(desc="Qwen model ပြင်ဆင်နေသည်...")
            segments, info = transcribe_qwen(file_path, language, progress, full_coverage)
            return segments, info, QWEN
        except Exception:
            if choice != AUTO:
                raise
        notes.append("Qwen ဖြင့် မပြီးစီးသဖြင့် Whisper သို့ အလိုအလျောက် ပြောင်းသုံးထားပါတယ်။")

    progress(desc="Whisper model ပြင်ဆင်နေသည်...")
    model = load_asr(WHISPER)
    segments, info = model.transcribe(
        file_path, language=language, task="transcribe", beam_size=int(beam_size),
        temperature=0.0, word_timestamps=True, vad_filter=True,
        vad_parameters={"threshold": 0.25 if full_coverage else 0.5,
                        "min_silence_duration_ms": 250, "speech_pad_ms": 100},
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
    snap_edges,
    shift_s,
    min_display_s,
    split_on_speech,
    progress
):

    global punctuation_model

    if not file_path:
        raise gr.Error("အသံ သို့မဟုတ် ဗီဒီယိုဖိုင် အရင်တင်ပါ။")

    try:

        progress(desc="အသံဖိုင် ပြင်ဆင်နေသည်...")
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
            file_path, selected_language, beam_size, engine_choice, progress, notes,
            full_coverage,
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

        audio_samples = None
        speech_spans = None
        try:
            from faster_whisper.audio import decode_audio
            audio_samples = decode_audio(file_path, sampling_rate=16000)
            if split_on_speech:
                speech_spans = detect_speech_spans(audio_samples)
        except Exception as error:
            notes.append(f"စကားပြောနေရာ ရှာဖွေမှု မအောင်မြင်ပါ: {error}")

        fitted_words = 0
        if speech_spans:
            def fitted(source):
                nonlocal fitted_words
                for segment, changed in fit_words_to_speech(source, speech_spans):
                    fitted_words += changed
                    yield segment
            segments = fitted(segments)

        def track_progress():
            for count, segment in enumerate(segments, 1):
                fraction = segment.end / duration if duration > 0 else 0
                if active_engine == WHISPER:
                    media_fraction = min(1.0, max(0.0, fraction))
                    progress(desc=f"Whisper · အသံဖိုင်၏ {media_fraction:.0%}",
                             phase="whisper", fraction=media_fraction)
                yield segment

        subtitles, fallback_count = build_captions(
            track_progress(), normalize, info.language in {"zh", "yue", "ja"},
            int(max_chars), max_duration, pause_threshold, duration,
            speaker_turns, predict_punctuation,
        )
        if speech_spans:
            notes.append(f"စကားပြောနေရာ (VAD) အတိုင်း ညှိထားသော စကားလုံး: {fitted_words} လုံး")

        removed = drop_watermarks(subtitles, detected_chinese)
        if removed:
            notes.append(f"Watermark / မလိုအပ်သော စာတန်း {len(removed)} ခု ဖယ်ရှားပြီး "
                         f"({format_time(removed[0]['start'] / 1000)})")

        if not subtitles:
            raise ValueError("ဖိုင်တွင် စကားပြောသံ မတွေ့ပါ။")

        leftovers = [c for c in subtitles
                     if len(text_without_punctuation(c["text"])) <= 2 and c.get("closed", 1) <= 1]
        if leftovers:
            listing = ", ".join(format_time(c["start"] / 1000) for c in leftovers[:8])
            notes.append(f"⚠️ စာလုံး ၂ လုံးအောက် စာတန်း {len(leftovers)} ခု ကျန်နေသည် "
                         f"(ဘေးက စကားနှင့် ကွာလွန်း၍ ပေါင်း၍မရ - စစ်ကြည့်ပါ): {listing}")

        # ------------------------------------------------------------
        # TIMING CORRECTION (real speech edges + user offset)
        # ------------------------------------------------------------
        progress(desc="အချိန်ကိုက်ညီမှု စစ်ဆေးနေသည်...")
        try:
            if audio_samples is None:
                from faster_whisper.audio import decode_audio
                audio_samples = decode_audio(file_path, sampling_rate=16000)
            if snap_edges:
                spans = speech_spans or detect_speech_spans(audio_samples)
                snapped = refine_captions(subtitles, spans)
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

        confidence = (
            f" ({info.language_probability:.0%} ယုံကြည်မှု)"
            if info.language_probability is not None else ""
        )
        status_md = (
            "### ✅ ပြီးစီးပါပြီ!\n"
            f"- **ဘာသာစကား:** `{html.escape(str(info.language))}`{confidence}\n"
            f"- **စာတန်းအရေအတွက်:** {len(subtitles)} ကြောင်း\n"
            f"- **ဖိုင်:** `{os.path.basename(output_path)}`\n"
            f"- **AI မော်ဒယ်:** {active_engine}"
        )

        if detected_chinese:
            notes.append(
                "CT‑Punc အလုပ်မလုပ်သဖြင့် ရရှိထားတဲ့ သတ်ပုံကို သုံးထားပါတယ်။"
                if punctuation_failed else "တရုတ်ဝါကျ ခွဲခြားမှု · CT‑Punc"
            )
        status_md += "".join(f"\n- {note}" for note in notes)

        if fallback_count:
            status_md += (
                f"\n- **အပိုဒ်အလိုက် ချိန်ထားသော စာတန်း:** {fallback_count} ကြောင်း "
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
    """Polled every second by the browser: short requests are never held back by
    a proxy, so the clock keeps running even when the live stream is buffered."""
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
    # Keep the event active until the worker exits so model use remains serialized.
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


# ----------------------------------------------------------------
# WAVEFORM + SPEECH MAP (for planning how long dubbed lines can be)
# ----------------------------------------------------------------

WAVE_RATE = 16000
_wave_cache = {"path": None, "samples": None, "raw_spans": None}


def _wave_samples(file_path):
    """Decode once per file and keep the result (decoding a long file is slow)."""
    if _wave_cache["path"] != file_path:
        from faster_whisper.audio import decode_audio
        samples = decode_audio(file_path, sampling_rate=WAVE_RATE)
        _wave_cache.update(path=file_path, samples=samples,
                           raw_spans=detect_speech_spans(samples, WAVE_RATE))
    return _wave_cache["samples"], _wave_cache["raw_spans"]


def merge_spans(spans, min_gap_ms):
    """Join speech pieces separated by less than min_gap_ms of silence."""
    merged = []
    for start, end in spans:
        if merged and start - merged[-1][1] < min_gap_ms:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(s, e) for s, e in merged]


def parse_srt_times(text):
    """Return [(start_ms, end_ms, text)] from SRT text (edited text works too)."""
    pattern = re.compile(
        r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)[^\n]*\n(.*?)(?=\n\s*\n|\Z)",
        re.S)
    cues = []
    for m in pattern.finditer((text or "").replace("\r", "")):
        g = [int(x) for x in m.groups()[:8]]
        start = ((g[0] * 60 + g[1]) * 60 + g[2]) * 1000 + g[3]
        end = ((g[4] * 60 + g[5]) * 60 + g[6]) * 1000 + g[7]
        cues.append((start, end, " ".join(m.group(9).split())))
    return cues


def clock(ms):
    minutes, ms = divmod(max(0, int(ms)), 60000)
    return f"{minutes:02d}:{ms / 1000:06.3f}"


def waveform_svg(samples, spans, cues):
    import numpy as np
    duration = len(samples) / WAVE_RATE
    px_per_sec = 60 if duration <= 300 else max(12, 18000 / max(duration, 1))
    width = max(900, int(duration * px_per_sec))
    px_per_sec = width / max(duration, 1e-3)
    wave_top, wave_h = 22, 120
    lane_y, lane_h = wave_top + wave_h + 8, 26
    height = lane_y + lane_h + 6
    mid = wave_top + wave_h / 2

    # Peak envelope, one bar every 2 px.
    bars = max(1, width // 2)
    usable = len(samples) // bars * bars
    peaks = (np.abs(np.asarray(samples[:usable], dtype=np.float32))
             .reshape(bars, -1).max(axis=1) if usable else np.zeros(bars))
    scale = float(np.percentile(peaks, 99)) or 1.0
    peaks = np.clip(peaks / scale, 0, 1)
    path = "".join(f"M{i * 2 + 1} {mid - p * wave_h / 2:.1f}V{mid + p * wave_h / 2 + 0.5:.1f}"
                   for i, p in enumerate(peaks))

    x = lambda ms: ms / 1000 * px_per_sec
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
             f'style="display:block;background:#0f172a;border-radius:12px">']

    # Speech regions behind the waveform.
    for n, (s, e) in enumerate(spans, 1):
        parts.append(f'<rect x="{x(s):.1f}" y="{wave_top}" width="{max(1, x(e) - x(s)):.1f}" '
                     f'height="{wave_h}" fill="#10b981" fill-opacity=".22"/>'
                     f'<rect x="{x(s):.1f}" y="{wave_top + wave_h - 4}" width="{max(1, x(e) - x(s)):.1f}" '
                     f'height="4" fill="#10b981">'
                     f'<title>စကား {n}: {clock(s)} → {clock(e)} ({(e - s) / 1000:.2f}s)</title></rect>')

    # Time ruler.
    step = next(t for t in (1, 2, 5, 10, 15, 30, 60, 120, 300) if t * px_per_sec >= 55)
    for t in range(0, int(duration) + 1, step):
        parts.append(f'<line x1="{t * px_per_sec:.1f}" x2="{t * px_per_sec:.1f}" y1="14" '
                     f'y2="{wave_top + wave_h}" stroke="#334155" stroke-width="1"/>'
                     f'<text x="{t * px_per_sec + 3:.1f}" y="12" fill="#94a3b8" '
                     f'font-size="10" font-family="monospace">{t // 60}:{t % 60:02d}</text>')

    parts.append(f'<path d="{path}" stroke="#38bdf8" stroke-width="1.4"/>')

    # Subtitle lane: each caption block, plus the free time until the next one.
    for n, (s, e, text) in enumerate(cues, 1):
        next_start = cues[n][0] if n < len(cues) else len(samples) * 1000 // WAVE_RATE
        free = max(0, next_start - s)
        w = max(2, x(e) - x(s))
        label = html.escape(text, quote=True)
        parts.append(
            f'<rect x="{x(s):.1f}" y="{lane_y}" width="{max(w, x(next_start) - x(s)):.1f}" '
            f'height="{lane_h}" fill="#a855f7" fill-opacity=".18"/>'
            f'<rect x="{x(s):.1f}" y="{lane_y}" width="{w:.1f}" height="{lane_h}" rx="4" '
            f'fill="#a855f7" fill-opacity=".85"><title>#{n} {clock(s)} → {clock(e)} · '
            f'ကြာချိန် {(e - s) / 1000:.2f}s · နောက်စာတန်းအထိ {free / 1000:.2f}s\n{label}</title></rect>')
        if w > 16:
            parts.append(f'<text x="{x(s) + 4:.1f}" y="{lane_y + 17}" fill="#fff" font-size="11" '
                         f'font-family="monospace" pointer-events="none">{n}</text>')
    if not cues:
        parts.append(f'<text x="8" y="{lane_y + 17}" fill="#64748b" font-size="11">'
                     f'စာတန်း မရှိသေးပါ — ထုတ်ယူပြီးလျှင် ဤနေရာတွင် ပေါ်ပါမည်</text>')
    parts.append("</svg>")
    return "".join(parts), duration


def show_waveform(file_path, min_gap, srt_text):
    empty = ("<div style='padding:18px;opacity:.7'>အသံဖိုင် တင်လိုက်သည်နှင့် အသံလှိုင်း ဤနေရာတွင် ပေါ်ပါမည်။</div>",
             None, None, "")
    if not file_path:
        return empty
    try:
        samples, raw_spans = _wave_samples(file_path)
    except Exception as error:
        return (f"<div style='padding:18px'>⚠️ အသံဖိုင်ကို ဖတ်၍ မရပါ - {html.escape(str(error))}</div>",
                None, None, "")

    total_ms = len(samples) * 1000 // WAVE_RATE
    spans = merge_spans(raw_spans, int(min_gap * 1000))
    cues = parse_srt_times(srt_text)
    svg, duration = waveform_svg(samples, spans, cues)

    span_rows = []
    for n, (s, e) in enumerate(spans, 1):
        next_start = spans[n][0] if n < len(spans) else total_ms
        span_rows.append([n, clock(s), clock(e), round((e - s) / 1000, 2),
                          round((next_start - e) / 1000, 2), round((next_start - s) / 1000, 2)])

    cue_rows = []
    for n, (s, e, text) in enumerate(cues, 1):
        next_start = cues[n][0] if n < len(cues) else total_ms
        cue_rows.append([n, clock(s), clock(e), round((e - s) / 1000, 2),
                         round((next_start - s) / 1000, 2), text])

    speech = sum(e - s for s, e in spans) / 1000
    summary = (f"⏱️ စုစုပေါင်း **{duration:.1f}s** · 🟩 စကားပြော **{speech:.1f}s** · "
               f"အငြိမ် **{duration - speech:.1f}s** · စကားအပိုင်း **{len(spans)}** ခု"
               + (f" · 🟪 စာတန်း **{len(cues)}** ခု" if cues else ""))
    html_out = (f"<div style='overflow-x:auto;padding-bottom:6px'>{svg}</div>"
                "<div style='font-size:12.5px;opacity:.75;margin-top:6px'>"
                "🟩 အစိမ်း = စကားပြောနေသောနေရာ · 🟪 ခရမ်းရင့် = စာတန်းပြချိန် · "
                "🟪 ခရမ်းဖျော့ = နောက်စာတန်းမတိုင်မီ ဆက်သုံးနိုင်သော အချိန် · "
                "အကွက်ပေါ် mouse တင်ထားလျှင် အချိန်အတိအကျ ပြပါမည်</div>")
    return html_out, span_rows, cue_rows or None, summary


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

with gr.Blocks(title="တရုတ်စာတန်းထိုး စတူဒီယို", theme=theme, css=CSS) as app:

    base_name_state = gr.State("")

    gr.HTML("""
    <div id="hero">
        <h1>🎬 တရုတ်စာတန်းထိုး စတူဒီယို</h1>
        <p>အသံနှင့် ဗီဒီယိုမှ TikTok ပုံစံ SRT စာတန်းထိုး ထုတ်ယူရန်</p>
        <div class="badges">
            <span class="badge">Qwen3-ASR · Whisper</span>
            <span class="badge">🖥️ Tesla T4 GPU</span>
            <span class="badge">🔑 API Key မလိုပါ</span>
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
                    6, 50, value=16, step=1,
                    label="စာတန်းတစ်ခုလျှင် အများဆုံး စာလုံးရေ"
                )
                max_duration = gr.Slider(
                    1, 5, value=3.0, step=0.1,
                    label="စာတန်းတစ်ခု၏ အများဆုံးကြာချိန် (စက္ကန့်)"
                )
                pause = gr.Slider(
                    0.2, 1.5, value=0.3, step=0.05,
                    label="စာတန်းခွဲမည့် ရပ်နားချိန် (စက္ကန့်) · ကော်မာ/ပုဒ်မ ရှိလျှင် အမြဲခွဲသည်"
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
                split_on_speech = gr.Checkbox(
                    value=True,
                    label="စကားပြောနေရာ (🟩 အစိမ်း) အတိုင်း စာတန်းခွဲမည် · ဝါကျများ အရှည်ကြီး မဆက်စေရန်"
                )
                snap_edges = gr.Checkbox(
                    value=False,
                    label="စာတန်းစ/ဆုံးကို အသံနှင့် ကပ်ညှိမည် (တေးဂီတမပါသော အသံသန့်ဖိုင်သာ)"
                )
                min_display = gr.Slider(
                    0, 1.0, value=0.4, step=0.05,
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

    # -------------------- WAVEFORM : FULL WIDTH --------------------
    with gr.Group(elem_classes="card"):
        gr.HTML('<div class="card-title">🎧 အသံလှိုင်း နှင့် စကားပြောချိန်များ</div>')
        gr.Markdown("မြန်မာဘာသာပြန် အသံသွင်းရာတွင် စာကြောင်းတစ်ခုစီ ဘယ်နှစ်စက္ကန့် "
                    "အသုံးပြုနိုင်သည်ကို တွက်ရန်။ **အများဆုံး သုံးနိုင်ချိန်** = ထိုစကားစချိန်မှ "
                    "နောက်စကား စချိန်အထိ။")
        wave_summary = gr.Markdown("")
        wave_html = gr.HTML(
            "<div style='padding:18px;opacity:.7'>အသံဖိုင် တင်လိုက်သည်နှင့် အသံလှိုင်း ဤနေရာတွင် ပေါ်ပါမည်။</div>")
        wave_player = gr.Audio(label="နားထောင်ရန်", type="filepath", interactive=False)
        with gr.Row():
            wave_gap = gr.Slider(
                0.1, 1.5, value=0.3, step=0.05, scale=4,
                label="ဤထက်တိုသော အငြိမ်ကို စကားတစ်ဆက်တည်းဟု ယူမည် (စက္ကန့်)")
            wave_refresh = gr.Button("🔄 ပြန်ဆွဲရန် (ပြင်ထားသော SRT ဖြင့်)", scale=2)
        with gr.Tabs():
            with gr.Tab("🟩 စကားပြောအပိုင်းများ"):
                span_table = gr.Dataframe(
                    headers=["#", "စချိန်", "ဆုံးချိန်", "စကားကြာချိန် (s)",
                             "နောက်အငြိမ် (s)", "အများဆုံး သုံးနိုင်ချိန် (s)"],
                    interactive=False, wrap=True)
            with gr.Tab("🟪 စာတန်းအလိုက်"):
                cue_table = gr.Dataframe(
                    headers=["#", "စချိန်", "ဆုံးချိန်", "ကြာချိန် (s)",
                             "နောက်စာတန်းအထိ ရနိုင်ချိန် (s)", "စာသား"],
                    interactive=False, wrap=True)

    wave_outputs = [wave_html, span_table, cue_table, wave_summary]

    def _player(file_path):
        audio_ext = (".mp3", ".wav", ".m4a", ".mpga", ".mpeg")
        return file_path if file_path and file_path.lower().endswith(audio_ext) else None

    upload.change(_player, inputs=upload, outputs=wave_player, queue=False)
    upload.change(show_waveform, inputs=[upload, wave_gap, preview], outputs=wave_outputs)
    wave_gap.release(show_waveform, inputs=[upload, wave_gap, preview], outputs=wave_outputs)
    wave_refresh.click(show_waveform, inputs=[upload, wave_gap, preview], outputs=wave_outputs)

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
            full_coverage, snap_edges, shift, min_display, split_on_speech
        ],
        outputs=[download_btn, preview, status, base_name_state, timing_status],
        concurrency_limit=1, show_progress="hidden"
    ).then(show_waveform, inputs=[upload, wave_gap, preview], outputs=wave_outputs)

    save_button.click(
        fn=save_edited,
        inputs=[preview, base_name_state],
        outputs=[download_edit_btn]
    )

    gr.Markdown(
        "<center style='opacity:.6;font-size:13px;margin-top:10px'>"
         "Qwen3-ASR · Whisper Large-v3 · "
        "စကားလုံးအလိုက် အချိန်မှတ်ချက် · UTF-8 SRT</center>"
    )


# ================================================================
# 9. START WEBSITE AND BOTH PUBLIC LINKS
# ================================================================
print("ဝဘ်ဆိုက် စတင်နေသည်...")
app.queue(default_concurrency_limit=1)
launch_options = dict(server_name="127.0.0.1", server_port=7860,
                      prevent_thread_lock=True, show_error=True,
                      allowed_paths=[OUTPUT_FOLDER], quiet=True, inline=False)
# The gradio.live share link was unreliable (page kept loading forever), so only the
# local server + Cloudflare tunnel + the Colab inline view are used.
app.launch(share=False, **launch_options)


def self_test():
    """Print whether the website really answers locally and through the public link."""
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

# Show the website inside the Colab output itself (needs no public link).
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
        # Cloudflare quick tunnels often answer 429 (rate limit) on shared Colab IPs: retry.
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
