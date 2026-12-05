# ================================================================
# CHINESE SUBTITLE STUDIO V9 - SHORT, SPEECH-TIMED CAPTIONS
# GOOGLE COLAB + TESLA T4 GPU + CUDA 12
# QWEN3-ASR-1.7B + WHISPER LARGE-V3 + CLOUDFLARE QUICK TUNNEL
# ONE CELL - ONE RUN
# ================================================================

import ctypes
import gc
import glob
import html
import math
import os
import re
import shutil
import subprocess
import sys
import textwrap
import time
import traceback
import urllib.request
import uuid
import zipfile
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path
from threading import Event, Lock
from types import SimpleNamespace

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
    "pyannote.audio>=4,<5",
    "funasr",
    "qwen-asr",
    "deep-translator",
]

subprocess.check_call(
    [sys.executable, "-m", "pip", "install", "-q"] + packages
)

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
    "libcudnn_heuristic.so.9",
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
DEFAULT_COMPUTE_TYPE = "float16"

print("CUDA GPU count:", gpu_count)

# ================================================================
# 5. LOAD CORE LIBRARIES & CONVERTERS
# ================================================================

print("\n[5/9] Preparing speech recognition...")

import gradio as gr
from faster_whisper import WhisperModel
from opencc import OpenCC

asr_model = None
asr_engine = None
asr_compute_type = None

# Bidirectional Chinese conversion ensures consistent output
# even when Whisper mixes Simplified and Traditional characters.
converter_s2t = OpenCC("s2t")
converter_t2s = OpenCC("t2s")

# Cooperative cancellation event for long jobs
active_cancel_event = Event()
cancel_lock = Lock()

print("Speech recognition ready. The selected model loads on demand.")

# ================================================================
# 6. SUBTITLE HELPERS (SRT / VTT / ASS / TXT)
# ================================================================

print("\n[6/9] Initializing subtitle formatters & audio helpers...")

OUTPUT_FOLDER = "/content/subtitle_output"
MAX_OUTPUT_FOLDERS = 30
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

SUPPORTED_MEDIA_TYPES = [
    ".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".opus",
    ".mp4", ".mkv", ".mov", ".webm", ".mpeg", ".mpga", ".ts", ".avi",
]

STYLE_PRESETS = {
    "TikTok / Reels (တိုတို)": {
        "max_chars": 12,
        "max_duration": 1.8,
        "pause": 0.25,
        "min_duration": 0.45,
        "strip_punct": True,
    },
    "YouTube / Drama (ပုံမှန်)": {
        "max_chars": 20,
        "max_duration": 3.2,
        "pause": 0.35,
        "min_duration": 0.60,
        "strip_punct": False,
    },
    "စာတန်းရှည် (၂ ကြောင်း)": {
        "max_chars": 30,
        "max_duration": 4.5,
        "pause": 0.45,
        "min_duration": 0.70,
        "strip_punct": False,
    },
}

SENTENCE_END = re.compile(r"""[。！？!?.]+[”’」』】）"']*$""")
TRAILING_PUNCT = re.compile(r"""[，。、；：,.;:]+$""")
SRT_TIME_RE = re.compile(
    r"^\s*(\d{2}):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2})[,.](\d{3})\s*$"
)

DIARIZATION_MODEL = "pyannote/speaker-diarization-community-1"
speaker_pipeline = None
punctuation_model = None


def cleanup_old_outputs(keep=MAX_OUTPUT_FOLDERS):
    """Prevent /content/subtitle_output from filling Colab disk over long sessions."""
    try:
        entries = [
            os.path.join(OUTPUT_FOLDER, name)
            for name in os.listdir(OUTPUT_FOLDER)
        ]
        entries = [p for p in entries if os.path.isdir(p)]
        if len(entries) <= keep:
            return
        entries.sort(key=os.path.getmtime)
        for stale in entries[:-keep]:
            shutil.rmtree(stale, ignore_errors=True)
    except Exception:
        pass


def free_cuda_memory():
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass


def check_cancelled(cancel_event):
    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("အသုံးပြုသူမှ စာတန်းထုတ်ယူမှုကို ရပ်တန့်လိုက်ပါသည်။")


def srt_time(ms_value):
    total_ms = int(round(max(0, ms_value)))
    hours = total_ms // 3600000
    minutes = (total_ms % 3600000) // 60000
    secs = (total_ms % 60000) // 1000
    ms = total_ms % 1000
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def vtt_time(ms_value):
    return srt_time(ms_value).replace(",", ".")


def ass_time(ms_value):
    total_cs = int(round(max(0, ms_value) / 10.0))
    hours = total_cs // 360000
    minutes = (total_cs % 360000) // 6000
    secs = (total_cs % 6000) // 100
    cs = total_cs % 100
    return f"{hours:d}:{minutes:02d}:{secs:02d}.{cs:02d}"


def get_hf_token():
    token = os.environ.get("HF_TOKEN")
    if token:
        return token.strip()
    try:
        from google.colab import userdata
        value = userdata.get("HF_TOKEN")
        return value.strip() if value else None
    except Exception:
        return None


def extract_diarization_turns(result):
    """Support pyannote.audio v3 Annotation and v4 DiarizeOutput safely."""
    raw = []
    if hasattr(result, "exclusive_speaker_diarization"):
        for turn, speaker in result.exclusive_speaker_diarization:
            raw.append((round(turn.start * 1000), round(turn.end * 1000), str(speaker)))
    elif hasattr(result, "speaker_diarization"):
        diar = result.speaker_diarization
        if hasattr(diar, "itertracks"):
            for turn, _, speaker in diar.itertracks(yield_label=True):
                raw.append((round(turn.start * 1000), round(turn.end * 1000), str(speaker)))
        else:
            for turn, speaker in diar:
                raw.append((round(turn.start * 1000), round(turn.end * 1000), str(speaker)))
    elif hasattr(result, "itertracks"):
        for turn, _, speaker in result.itertracks(yield_label=True):
            raw.append((round(turn.start * 1000), round(turn.end * 1000), str(speaker)))

    turns = sorted(
        (s, e, spk) for s, e, spk in raw if e > s
    )
    # Build monotonically non-decreasing prefix max-end array so bisect_right
    # remains valid even if overlapping turns appear.
    max_ends = []
    running = 0
    for _, end, _ in turns:
        if end > running:
            running = end
        max_ends.append(running)
    return turns, max_ends


def detect_speakers(samples, sample_rate, token):
    """Run pyannote on GPU for speed, then move back to CPU to free T4 VRAM for ASR."""
    global speaker_pipeline
    import torch
    from pyannote.audio import Pipeline

    if speaker_pipeline is None:
        speaker_pipeline = Pipeline.from_pretrained(DIARIZATION_MODEL, token=token)

    use_cuda = torch.cuda.is_available()
    try:
        if use_cuda:
            speaker_pipeline.to(torch.device("cuda"))
        waveform = torch.from_numpy(samples).unsqueeze(0)
        audio = {"waveform": waveform, "sample_rate": sample_rate}
        with torch.inference_mode():
            result = speaker_pipeline(audio)
        return extract_diarization_turns(result)
    finally:
        if use_cuda and speaker_pipeline is not None:
            try:
                speaker_pipeline.to(torch.device("cpu"))
            except Exception:
                pass
        free_cuda_memory()


def speaker_at(start, end, turns, max_ends):
    if not turns:
        return None
    if start == end:
        end += 1
    best_overlap, best_speaker = 0, None
    start_idx = bisect_right(max_ends, start)
    for index in range(start_idx, len(turns)):
        turn_start, turn_end, speaker = turns[index]
        if turn_start >= end:
            break
        if turn_end <= start:
            continue
        overlap = min(turn_end, end) - max(turn_start, start)
        if overlap > best_overlap:
            best_overlap, best_speaker = overlap, speaker
    return best_speaker


def friendly_speaker_map(captions):
    """Map raw pyannote labels (SPEAKER_00) to compact readable tags (S1, S2, ...)."""
    mapping = {}
    for item in captions:
        spk = item.get("speaker")
        if spk and spk not in mapping:
            mapping[spk] = f"S{len(mapping) + 1}"
    return mapping


def text_without_punctuation(text):
    return re.sub(r"""[\s，。！？；：、,.!?;:“”‘’「」『』【】（）"'()]+""", "", text)


def predicted_sentence_ends(timed_words, predict_punctuation):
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
        if char in "。！？!?.":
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


def clean_caption_text(text, strip_trailing_punct=False):
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if strip_trailing_punct and lines:
        lines[-1] = TRAILING_PUNCT.sub("", lines[-1]).strip()
    return "\n".join(lines).strip()


def postprocess_timings(captions, min_duration_s, offset_ms, audio_end_ms):
    """Apply optional sync shift and enforce a readable minimum duration without overlap."""
    min_ms = max(0, round(min_duration_s * 1000))
    shift = int(round(offset_ms))
    adjusted = []

    for item in captions:
        start = max(0, item["start"] + shift)
        end = max(start + 1, item["end"] + shift)
        if audio_end_ms > 0:
            start = min(start, max(0, audio_end_ms - 1))
            end = min(end, audio_end_ms)
        if end <= start:
            continue
        adjusted.append({
            "start": start,
            "end": end,
            "text": item["text"],
            "speaker": item.get("speaker"),
        })

    for i, item in enumerate(adjusted):
        next_start = adjusted[i + 1]["start"] if i + 1 < len(adjusted) else audio_end_ms
        if min_ms > 0 and (item["end"] - item["start"]) < min_ms:
            target_end = item["start"] + min_ms
            if next_start > item["start"]:
                item["end"] = min(target_end, next_start)
        if i + 1 < len(adjusted) and item["end"] > next_start:
            item["end"] = max(item["start"] + 1, next_start)

    return adjusted


def build_captions(
    segments,
    normalize,
    compact,
    max_chars,
    max_duration,
    pause_threshold,
    audio_duration,
    speaker_turns=(),
    speaker_max_ends=(),
    predict_punctuation=None,
    strip_trailing_punct=False,
    min_duration=0.45,
    offset_ms=0,
    cancel_event=None,
):
    """Group timestamped words without spreading text across estimated times."""
    captions = []
    fallback_count = 0
    audio_end = round(audio_duration * 1000)
    max_span = round(max_duration * 1000)
    pause = round(pause_threshold * 1000)

    def emit(start, end, text, speaker=None):
        cleaned = clean_caption_text(text, strip_trailing_punct=strip_trailing_punct)
        if not cleaned:
            return
        if captions:
            previous = captions[-1]
            if start <= previous["start"]:
                previous["text"] += "\n" + cleaned
                previous["end"] = max(previous["end"], end)
                return
            previous["end"] = min(previous["end"], start)
        captions.append({
            "start": start,
            "end": end,
            "text": cleaned,
            "speaker": speaker,
        })

    for segment in segments:
        check_cancelled(cancel_event)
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
                seg_speaker = speaker_at(lower, upper, speaker_turns, speaker_max_ends)
                emit(
                    lower,
                    upper,
                    textwrap.fill(text, width=max_chars, break_long_words=compact),
                    speaker=seg_speaker,
                )
                fallback_count += 1
            continue

        predicted_ends = (
            predicted_sentence_ends(timed_words, predict_punctuation)
            if predict_punctuation else set()
        )
        text = ""
        current_speaker = None
        start = end = lower
        for index, (word_start, word_end, piece) in enumerate(timed_words):
            speaker = speaker_at(word_start, word_end, speaker_turns, speaker_max_ends)
            speaker_changed = (
                speaker is not None and current_speaker is not None
                and speaker != current_speaker
            )
            separator = "" if compact or re.match(r"^[,.;:!?，。！？；、]", piece) else " "
            candidate = text + separator + piece if text else piece
            split = text and end > start and word_start > start and (
                word_start - end >= pause
                or len(candidate) > max_chars
                or word_end - start > max_span
                or speaker_changed
                or (SENTENCE_END.search(text) and not SENTENCE_END.fullmatch(piece))
                or (index - 1 in predicted_ends and bool(text_without_punctuation(piece)))
            )
            if split and word_end > word_start:
                emit(
                    start,
                    end,
                    textwrap.fill(text, width=max_chars, break_long_words=compact),
                    speaker=current_speaker,
                )
                text = ""
                current_speaker = None
            if speaker is not None:
                current_speaker = speaker
            if not text:
                start, end, text = word_start, word_end, piece
            else:
                text = candidate
                end = max(end, word_end)

        if text and end > start:
            emit(
                start,
                end,
                textwrap.fill(text, width=max_chars, break_long_words=compact),
                speaker=current_speaker,
            )

    captions = postprocess_timings(captions, min_duration, offset_ms, audio_end)
    return captions, fallback_count


def translate_captions_batch(captions, target_lang, mode, progress, cancel_event=None):
    """Optional free Google Translate draft via deep-translator (no API key needed)."""
    from deep_translator import GoogleTranslator

    translator = GoogleTranslator(source="auto", target=target_lang)
    batch_size = 20
    separator = "\n<|SUBSEP|>\n"
    total = len(captions)
    translated_all = []

    for start_idx in range(0, total, batch_size):
        check_cancelled(cancel_event)
        chunk = captions[start_idx:start_idx + batch_size]
        progress(
            desc=f"ဘာသာပြန်နေသည် ({min(start_idx + batch_size, total)}/{total})",
            phase="translate",
            fraction=start_idx / max(1, total),
        )
        originals = [c["text"].replace("\n", " ") for c in chunk]
        joined = separator.join(originals)
        try:
            result = translator.translate(joined) or ""
            parts = [p.strip() for p in result.split("<|SUBSEP|>")]
            if len(parts) != len(chunk):
                raise ValueError("Batch split mismatch")
        except Exception:
            parts = []
            for line in originals:
                check_cancelled(cancel_event)
                try:
                    parts.append((translator.translate(line) or line).strip())
                except Exception:
                    parts.append(line)
        translated_all.extend(parts)

    output = []
    for item, tr in zip(captions, translated_all):
        new_item = dict(item)
        if mode == "နှစ်ဘာသာ (မူရင်း + ဘာသာပြန်)":
            new_item["text"] = f"{item['text']}\n{tr}"
        elif mode == "နှစ်ဘာသာ (ဘာသာပြန် + မူရင်း)":
            new_item["text"] = f"{tr}\n{item['text']}"
        else:
            new_item["text"] = tr
        output.append(new_item)
    return output


def format_caption_lines(captions, show_speaker_labels=False):
    spk_map = friendly_speaker_map(captions) if show_speaker_labels else {}
    rendered = []
    for item in captions:
        text = item["text"]
        spk = spk_map.get(item.get("speaker"))
        if spk:
            text = f"[{spk}] {text}"
        rendered.append((item["start"], item["end"], text))
    return rendered


def export_srt(captions, show_speaker_labels=False):
    blocks = []
    for idx, (start, end, text) in enumerate(format_caption_lines(captions, show_speaker_labels), 1):
        blocks.append(f"{idx}\n{srt_time(start)} --> {srt_time(end)}\n{text}\n")
    return "\n".join(blocks)


def export_vtt(captions, show_speaker_labels=False):
    blocks = ["WEBVTT\n"]
    for idx, (start, end, text) in enumerate(format_caption_lines(captions, show_speaker_labels), 1):
        blocks.append(f"{idx}\n{vtt_time(start)} --> {vtt_time(end)}\n{text}\n")
    return "\n".join(blocks)


def export_ass(captions, show_speaker_labels=False):
    header = textwrap.dedent("""\
        [Script Info]
        Title: Chinese Subtitle Studio V9
        ScriptType: v4.00+
        WrapStyle: 0
        ScaledBorderAndShadow: yes
        PlayResX: 1080
        PlayResY: 1920

        [V4+ Styles]
        Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
        Style: Default,Noto Sans SC,64,&H00FFFFFF,&H000000FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,3,1,2,48,48,180,1

        [Events]
        Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
    """)
    events = []
    for start, end, text in format_caption_lines(captions, show_speaker_labels):
        escaped = text.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}").replace("\n", "\\N")
        events.append(f"Dialogue: 0,{ass_time(start)},{ass_time(end)},Default,,0,0,0,,{escaped}")
    return header + "\n".join(events) + "\n"


def export_txt(captions, show_speaker_labels=False):
    lines = []
    for start, _, text in format_caption_lines(captions, show_speaker_labels):
        lines.append(f"[{srt_time(start)[:-4]}] {text.replace(chr(10), ' / ')}")
    return "\n".join(lines) + "\n"


def validate_and_renumber_srt(srt_text):
    """Renumber blocks cleanly and report any malformed timestamps."""
    blocks = re.split(r"\r?\n\s*\r?\n", srt_text.strip())
    fixed = []
    warnings = []

    for raw_idx, block in enumerate(blocks, 1):
        lines = [line.rstrip() for line in block.splitlines() if line.strip() != ""]
        if not lines:
            continue
        time_line_idx = 1 if (len(lines) >= 2 and lines[0].strip().isdigit()) else 0
        if time_line_idx >= len(lines):
            warnings.append(f"အပိုဒ် {raw_idx}: စာသား/အချိန် မပြည့်စုံပါ")
            continue
        time_line = lines[time_line_idx].strip()
        match = SRT_TIME_RE.match(time_line)
        if not match:
            warnings.append(f"အပိုဒ် {raw_idx}: အချိန်ပုံစံ မှားနေပါသည် (`{time_line[:32]}`)")
            fixed.append(f"{len(fixed) + 1}\n" + "\n".join(lines[time_line_idx:]))
            continue

        h1, m1, s1, ms1, h2, m2, s2, ms2 = map(int, match.groups())
        t1 = ((h1 * 60 + m1) * 60 + s1) * 1000 + ms1
        t2 = ((h2 * 60 + m2) * 60 + s2) * 1000 + ms2
        if t2 <= t1:
            warnings.append(f"အပိုဒ် {raw_idx}: ပြီးချိန်သည် စချိန်ထက် နည်း/တူ နေပါသည်")
        body = "\n".join(lines[time_line_idx + 1:]).strip()
        if not body:
            warnings.append(f"အပိုဒ် {raw_idx}: စာတန်းစာသား ဗလာဖြစ်နေပါသည်")
        norm_time = f"{srt_time(t1)} --> {srt_time(t2)}"
        fixed.append(f"{len(fixed) + 1}\n{norm_time}\n{body}")

    return "\n\n".join(fixed) + ("\n" if fixed else ""), warnings


def write_output_file(text, base_name, ext, folder=None):
    cleanup_old_outputs()
    safe = re.sub(r"[^\w\-]+", "_", base_name).strip("_") or "subtitle"
    if folder is None:
        folder = os.path.join(OUTPUT_FOLDER, uuid.uuid4().hex)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{safe}_subtitle.{ext}")
    encoding = "utf-8-sig" if ext in {"srt", "txt"} else "utf-8"
    with open(path, "w", encoding=encoding) as f:
        f.write(text)
    return path


# ================================================================
# 7. TRANSCRIPTION ENGINE
# ================================================================

print("\n[7/9] Registering ASR engines (Qwen3-ASR & Whisper Large-v3)...")

QWEN = "Qwen3-ASR-1.7B"
WHISPER = "Whisper Large-v3"
AUTO = "Auto · Qwen / Whisper"
QWEN_LANGUAGES = {
    "zh": "Chinese",
    "en": "English",
    "ja": "Japanese",
    "ko": "Korean",
}

LANGUAGE_MAP = {
    "အလိုအလျောက် သိရှိရန်": None,
    "တရုတ် (မန်ဒရင်)": "zh",
    "အင်္ဂလိပ်": "en",
    "ထိုင်း": "th",
    "ဂျပန်": "ja",
    "ကိုရီးယား": "ko",
}

TRANSLATE_TARGETS = {
    "မပြန်ပါ (မူရင်းအတိုင်း)": None,
    "မြန်မာ (Burmese)": "my",
    "အင်္ဂလိပ် (English)": "en",
    "ထိုင်း (Thai)": "th",
    "တရုတ် ရိုးရှင်း (Chinese)": "zh-CN",
}


def preferred_engine(choice, language):
    if choice != AUTO:
        return choice
    return QWEN if language == "zh" else WHISPER


def unload_asr():
    global asr_model, asr_engine, asr_compute_type
    if asr_model is not None:
        del asr_model
    asr_model = None
    asr_engine = None
    asr_compute_type = None
    free_cuda_memory()


def load_asr(engine, compute_type=DEFAULT_COMPUTE_TYPE):
    global asr_model, asr_engine, asr_compute_type
    if asr_engine == engine and (engine == QWEN or asr_compute_type == compute_type):
        return asr_model

    unload_asr()
    import torch

    if engine == QWEN:
        from qwen_asr import Qwen3ASRModel
        asr_model = Qwen3ASRModel.from_pretrained(
            "Qwen/Qwen3-ASR-1.7B",
            dtype=torch.float16,
            device_map="cuda:0",
            max_inference_batch_size=1,
            max_new_tokens=1024,
            forced_aligner="Qwen/Qwen3-ForcedAligner-0.6B",
            forced_aligner_kwargs={"dtype": torch.float16, "device_map": "cuda:0"},
        )
        asr_compute_type = "float16"
    else:
        asr_model = WhisperModel("large-v3", device=DEVICE, compute_type=compute_type)
        asr_compute_type = compute_type
    asr_engine = engine
    return asr_model


def qwen_words(result, offset, duration):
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


def transcribe_qwen(samples, sample_rate, language, progress, cancel_event=None):
    import torch
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    model = load_asr(QWEN)
    duration = len(samples) / sample_rate
    speech = get_speech_timestamps(
        samples,
        VadOptions(
            min_silence_duration_ms=350,
            speech_pad_ms=150,
            max_speech_duration_s=24,
        ),
        sampling_rate=sample_rate,
    )
    chunks = []
    for span in speech:
        start, end = span["start"], span["end"]
        if (
            chunks
            and start - chunks[-1][1] <= sample_rate
            and end - chunks[-1][0] <= 25 * sample_rate
        ):
            chunks[-1] = (chunks[-1][0], end)
        else:
            chunks.append((start, end))

    segments = []
    detected_languages = {}
    for number, (start, end) in enumerate(chunks, 1):
        check_cancelled(cancel_event)
        progress(
            desc=f"Qwen · အပိုင်း {number}/{len(chunks)}",
            phase="qwen",
            fraction=(number - 1) / max(1, len(chunks)),
        )
        with torch.inference_mode():
            result = model.transcribe(
                audio=(samples[start:end], sample_rate),
                language=QWEN_LANGUAGES.get(language),
                return_time_stamps=True,
            )[0]
        if not result.text.strip():
            continue
        detected_languages[result.language] = (
            detected_languages.get(result.language, 0) + end - start
        )
        words = qwen_words(result, start / sample_rate, (end - start) / sample_rate)
        segments.append(
            SimpleNamespace(
                start=words[0].start,
                end=max(w.end for w in words),
                text=result.text,
                words=words,
            )
        )

    if not segments:
        raise ValueError("Qwen တွင် စကားပြောသံ မတွေ့ပါ။")
    detected = max(detected_languages, key=detected_languages.get)
    language_names = {name: code for code, name in QWEN_LANGUAGES.items()}
    language_names["Cantonese"] = "yue"
    return segments, SimpleNamespace(
        duration=duration,
        language=language or language_names.get(detected, detected),
        language_probability=None,
    )


def transcribe_audio(
    samples,
    sample_rate,
    file_path,
    language,
    beam_size,
    choice,
    compute_type,
    initial_prompt,
    script,
    anti_hallucination,
    progress,
    notes,
    cancel_event=None,
):
    engine = preferred_engine(choice, language)
    if engine == QWEN:
        if language is not None and language not in QWEN_LANGUAGES:
            raise ValueError("ဤဘာသာစကားအတွက် Whisper သို့မဟုတ် Auto ကို ရွေးပါ။")
        try:
            progress(desc="Qwen model ပြင်ဆင်နေသည်...")
            segments, info = transcribe_qwen(
                samples, sample_rate, language, progress, cancel_event=cancel_event
            )
            return segments, info, QWEN
        except InterruptedError:
            raise
        except Exception as exc:
            print("[Qwen fallback reason]:", repr(exc))
            traceback.print_exc()
            unload_asr()
            if choice != AUTO:
                raise
            short_err = str(exc).splitlines()[0][:100]
            notes.append(
                f"Qwen မအောင်မြင်သဖြင့် Whisper သို့ ပြောင်းသုံးထားသည် ({short_err})။"
            )

    progress(desc=f"Whisper model ({compute_type}) ပြင်ဆင်နေသည်...")
    model = load_asr(WHISPER, compute_type=compute_type)

    prompt = (initial_prompt or "").strip() or None
    if prompt is None and language == "zh":
        prompt = (
            "以下是繁體中文的句子。"
            if script == "ရိုးရာ တရုတ်စာ"
            else "以下是普通话的句子。"
        )

    whisper_kwargs = dict(
        language=language,
        task="transcribe",
        beam_size=int(beam_size),
        temperature=0.0,
        word_timestamps=True,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 250, "speech_pad_ms": 100},
        condition_on_previous_text=not anti_hallucination,
        initial_prompt=prompt,
    )
    if anti_hallucination:
        whisper_kwargs["repetition_penalty"] = 1.1
        whisper_kwargs["no_speech_threshold"] = 0.6
        whisper_kwargs["hallucination_silence_threshold"] = 1.0

    # Pass decoded audio buffer directly so Whisper avoids decoding the file a second time.
    audio_input = samples if samples is not None else file_path
    segments, info = model.transcribe(audio_input, **whisper_kwargs)
    progress(desc="Whisper · အသံဖမ်းနေသည်", phase="whisper", fraction=0.0)
    return segments, info, f"{WHISPER} ({compute_type})"


def process_single_file(
    file_path,
    language,
    script,
    max_chars,
    max_duration,
    min_duration,
    pause_threshold,
    offset_ms,
    strip_trailing_punct,
    beam_size,
    engine_choice,
    compute_type,
    enable_diarization,
    show_speaker_labels,
    initial_prompt,
    anti_hallucination,
    translate_target,
    translate_mode,
    progress,
    cancel_event=None,
):
    global punctuation_model
    from faster_whisper.audio import decode_audio

    check_cancelled(cancel_event)
    progress(desc="အသံဖိုင် ဖတ်နေသည် (16kHz decode)...")
    sample_rate = 16000
    samples = decode_audio(file_path, sampling_rate=sample_rate)
    duration = len(samples) / sample_rate
    if duration <= 0:
        raise ValueError("အသံဖိုင် အလျား 0 စက္ကန့် ဖြစ်နေပါသည်။")

    notes = []
    speaker_turns = ()
    speaker_max_ends = ()

    if enable_diarization:
        token = get_hf_token()
        if token:
            check_cancelled(cancel_event)
            progress(desc="ပြောသူပြောင်းချိန် ရှာနေသည် (pyannote GPU)...")
            try:
                speaker_turns, speaker_max_ends = detect_speakers(samples, sample_rate, token)
                if speaker_turns:
                    unique_spk = len({s for _, _, s in speaker_turns})
                    notes.append(f"ပြောသူခွဲခြားမှု · pyannote ({unique_spk} ဦး တွေ့ရှိ)")
                else:
                    notes.append("pyannote တွင် ပြောသူအချိန် မတွေ့ပါ။")
            except Exception as exc:
                print("[pyannote warning]:", repr(exc))
                short_err = str(exc).splitlines()[0][:90]
                notes.append(f"pyannote မအောင်မြင်ပါ ({short_err}) — HF_TOKEN နှင့် Model access စစ်ပါ။")
        else:
            notes.append("ပြောသူခွဲရန် Colab Secrets တွင် HF_TOKEN ထည့်ပါ။")

    selected_language = LANGUAGE_MAP[language]

    segments, info, active_engine = transcribe_audio(
        samples=samples,
        sample_rate=sample_rate,
        file_path=file_path,
        language=selected_language,
        beam_size=beam_size,
        choice=engine_choice,
        compute_type=compute_type,
        initial_prompt=initial_prompt,
        script=script,
        anti_hallucination=anti_hallucination,
        progress=progress,
        notes=notes,
        cancel_event=cancel_event,
    )

    detected_chinese = info.language in {"zh", "yue"}
    predict_punctuation = None
    punctuation_failed = False

    if detected_chinese:
        try:
            if punctuation_model is None:
                from funasr import AutoModel
                punctuation_model = AutoModel(
                    model="funasr/ct-punc",
                    hub="hf",
                    device="cpu",
                    disable_update=True,
                    disable_pbar=True,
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
                text = converter_s2t.convert(text)
            else:
                text = converter_t2s.convert(text)
        return text

    def track_progress():
        for segment in segments:
            check_cancelled(cancel_event)
            fraction = segment.end / duration if duration > 0 else 0
            if active_engine.startswith(WHISPER):
                media_fraction = min(1.0, max(0.0, fraction))
                progress(
                    desc=f"Whisper · အသံဖိုင်၏ {media_fraction:.0%}",
                    phase="whisper",
                    fraction=media_fraction,
                )
            yield segment

    subtitles, fallback_count = build_captions(
        track_progress(),
        normalize=normalize,
        compact=info.language in {"zh", "yue", "ja"},
        max_chars=int(max_chars),
        max_duration=float(max_duration),
        pause_threshold=float(pause_threshold),
        audio_duration=duration,
        speaker_turns=speaker_turns,
        speaker_max_ends=speaker_max_ends,
        predict_punctuation=predict_punctuation,
        strip_trailing_punct=bool(strip_trailing_punct),
        min_duration=float(min_duration),
        offset_ms=float(offset_ms),
        cancel_event=cancel_event,
    )

    if not subtitles:
        raise ValueError("ဖိုင်တွင် စကားပြောသံ မတွေ့ပါ။")

    target_code = TRANSLATE_TARGETS.get(translate_target)
    if target_code:
        try:
            subtitles = translate_captions_batch(
                subtitles, target_code, translate_mode, progress, cancel_event=cancel_event
            )
            notes.append(f"အလိုအလျောက် ဘာသာပြန် · {translate_target} ({translate_mode})")
        except InterruptedError:
            raise
        except Exception as exc:
            print("[translate warning]:", repr(exc))
            notes.append("ဘာသာပြန်ခြင်း မအောင်မြင်သဖြင့် မူရင်းစာသားကိုသာ ထုတ်ပေးထားပါသည်။")

    if detected_chinese:
        notes.append(
            "CT-Punc အလုပ်မလုပ်သဖြင့် ရရှိထားသည့် သတ်ပုံကို သုံးထားပါသည်။"
            if punctuation_failed else "တရုတ်ဝါကျ ခွဲခြားမှု · CT-Punc"
        )

    srt_text = export_srt(subtitles, show_speaker_labels=bool(show_speaker_labels and speaker_turns))
    vtt_text = export_vtt(subtitles, show_speaker_labels=bool(show_speaker_labels and speaker_turns))
    ass_text = export_ass(subtitles, show_speaker_labels=bool(show_speaker_labels and speaker_turns))
    txt_text = export_txt(subtitles, show_speaker_labels=bool(show_speaker_labels and speaker_turns))

    base_name = os.path.splitext(os.path.basename(file_path))[0]
    out_folder = os.path.join(OUTPUT_FOLDER, uuid.uuid4().hex)
    srt_path = write_output_file(srt_text, base_name, "srt", folder=out_folder)
    vtt_path = write_output_file(vtt_text, base_name, "vtt", folder=out_folder)
    ass_path = write_output_file(ass_text, base_name, "ass", folder=out_folder)
    txt_path = write_output_file(txt_text, base_name, "txt", folder=out_folder)

    return {
        "base_name": base_name,
        "duration": duration,
        "info": info,
        "active_engine": active_engine,
        "count": len(subtitles),
        "fallback_count": fallback_count,
        "notes": notes,
        "srt_text": srt_text,
        "srt_path": srt_path,
        "vtt_path": vtt_path,
        "ass_path": ass_path,
        "txt_path": txt_path,
    }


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

    def render(self, finished=False, cancelled=False):
        now = time.monotonic()
        with self.lock:
            elapsed = format_time(now - self.started)
            if cancelled:
                return f"**ရပ်တန့်လိုက်ပါပြီ** · ကြာခဲ့ချိန် **{elapsed}**"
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


def request_cancel():
    with cancel_lock:
        active_cancel_event.set()
    return "**ရပ်တန့်ရန် တောင်းဆိုထားသည်…** လက်ရှိအပိုင်း ပြီးဆုံးသည်နှင့် ရပ်ပါမည်။"


def generate_single_with_timer(*inputs):
    file_path = inputs[0]
    if not file_path:
        raise gr.Error("အသံ သို့မဟုတ် ဗီဒီယိုဖိုင် အရင်တင်ပါ။")

    with cancel_lock:
        active_cancel_event.clear()
        cancel_ev = active_cancel_event

    timer = SubtitleTimer()
    hidden_btn = gr.DownloadButton(visible=False)

    def run_job():
        res = process_single_file(*inputs, progress=timer.update, cancel_event=cancel_ev)
        info = res["info"]
        confidence = (
            f" ({info.language_probability:.0%} ယုံကြည်မှု)"
            if info.language_probability is not None else ""
        )
        status_md = (
            "### ✅ ပြီးစီးပါပြီ!\n"
            f"- **ဘာသာစကား:** `{html.escape(str(info.language))}`{confidence}\n"
            f"- **အသံကြာချိန်:** {format_time(res['duration'])}\n"
            f"- **စာတန်းအရေအတွက်:** {res['count']} ကြောင်း\n"
            f"- **AI မော်ဒယ်:** {res['active_engine']}"
        )
        status_md += "".join(f"\n- {note}" for note in res["notes"])
        if res["fallback_count"]:
            status_md += (
                f"\n- **အပိုဒ်အလိုက် ချိန်ထားသော စာတန်း:** {res['fallback_count']} ကြောင်း"
            )
        return (
            gr.DownloadButton(label="⬇️ SRT ရယူရန်", value=res["srt_path"], visible=True, interactive=True),
            gr.DownloadButton(label="⬇️ VTT", value=res["vtt_path"], visible=True, interactive=True),
            gr.DownloadButton(label="⬇️ ASS (TikTok)", value=res["ass_path"], visible=True, interactive=True),
            gr.DownloadButton(label="⬇️ TXT", value=res["txt_path"], visible=True, interactive=True),
            res["srt_text"],
            status_md,
            res["base_name"],
        )

    with ThreadPoolExecutor(max_workers=1) as executor:
        job = executor.submit(run_job)
        yield (hidden_btn, hidden_btn, hidden_btn, hidden_btn, "", "", "", timer.render())
        while not wait([job], timeout=1).done:
            yield (gr.skip(),) * 7 + (timer.render(),)
        try:
            result = job.result()
        except InterruptedError as exc:
            yield (gr.skip(),) * 5 + (f"### ⏹️ {exc}", gr.skip(), timer.render(cancelled=True))
            return
        except Exception as error:
            traceback.print_exc()
            elapsed = format_time(time.monotonic() - timer.started)
            yield (gr.skip(),) * 7 + (f"**မအောင်မြင်ပါ** · ကြာခဲ့ချိန် **{elapsed}**",)
            raise gr.Error("စာတန်းထုတ်ယူမှု မအောင်မြင်ပါ - " + str(error))
        yield (*result, timer.render(finished=True))


def generate_batch_with_timer(files, *settings):
    if not files:
        raise gr.Error("အနည်းဆုံး ဖိုင် ၁ ဖိုင် တင်ပါ။")

    with cancel_lock:
        active_cancel_event.clear()
        cancel_ev = active_cancel_event

    timer = SubtitleTimer()
    hidden_btn = gr.DownloadButton(visible=False)

    def run_batch():
        zip_folder = os.path.join(OUTPUT_FOLDER, uuid.uuid4().hex)
        os.makedirs(zip_folder, exist_ok=True)
        zip_path = os.path.join(zip_folder, "subtitles_batch.zip")
        summary_lines = ["### 📦 Batch ရလဒ်"]
        succeeded = 0

        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for idx, file_path in enumerate(files, 1):
                check_cancelled(cancel_ev)
                name = os.path.basename(file_path)

                def sub_progress(*, desc, phase=None, fraction=0.0):
                    timer.update(
                        desc=f"[{idx}/{len(files)}] {name} · {desc}",
                        phase=f"batch_{idx}_{phase}",
                        fraction=fraction,
                    )

                try:
                    res = process_single_file(
                        file_path, *settings, progress=sub_progress, cancel_event=cancel_ev
                    )
                    zf.write(res["srt_path"], os.path.basename(res["srt_path"]))
                    zf.write(res["vtt_path"], os.path.basename(res["vtt_path"]))
                    summary_lines.append(f"- ✅ `{name}` — {res['count']} ကြောင်း ({res['active_engine']})")
                    succeeded += 1
                except InterruptedError:
                    raise
                except Exception as exc:
                    summary_lines.append(f"- ❌ `{name}` — {exc}")

        if succeeded == 0:
            raise ValueError("မည်သည့်ဖိုင်မှ မအောင်မြင်ပါ။")

        return (
            gr.DownloadButton(
                label=f"⬇️ ZIP ရယူရန် ({succeeded}/{len(files)} ဖိုင်)",
                value=zip_path,
                visible=True,
                interactive=True,
            ),
            "\n".join(summary_lines),
        )

    with ThreadPoolExecutor(max_workers=1) as executor:
        job = executor.submit(run_batch)
        yield (hidden_btn, "", timer.render())
        while not wait([job], timeout=1).done:
            yield (gr.skip(), gr.skip(), timer.render())
        try:
            result = job.result()
        except InterruptedError as exc:
            yield (gr.skip(), f"### ⏹️ {exc}", timer.render(cancelled=True))
            return
        except Exception as error:
            traceback.print_exc()
            raise gr.Error("Batch မအောင်မြင်ပါ - " + str(error))
        yield (*result, timer.render(finished=True))


def apply_preset(preset_name):
    cfg = STYLE_PRESETS.get(preset_name, STYLE_PRESETS["TikTok / Reels (တိုတို)"])
    return (
        cfg["max_chars"],
        cfg["max_duration"],
        cfg["pause"],
        cfg["min_duration"],
        cfg["strip_punct"],
    )


def find_and_replace_srt(srt_text, find_str, replace_str):
    if not srt_text or not find_str:
        return srt_text, "ရှာမည့် စာသား ထည့်ပါ။"
    count = srt_text.count(find_str)
    if count == 0:
        return srt_text, f"`{find_str}` မတွေ့ပါ။"
    updated = srt_text.replace(find_str, replace_str or "")
    return updated, f"`{find_str}` → `{replace_str or ''}` ({count} နေရာ ပြောင်းပြီး)"


def save_edited(srt_text, base_name):
    if not srt_text or not srt_text.strip():
        raise gr.Error("စာတန်းမရှိသေးပါ။")

    cleaned, warnings = validate_and_renumber_srt(srt_text)
    path = write_output_file(cleaned, base_name or "edited", "srt")

    if warnings:
        note = "⚠️ သတိပြုရန်:\n" + "\n".join(f"- {w}" for w in warnings[:8])
    else:
        note = "✅ SRT အချိန်နှင့် နံပါတ်စဉ်များ မှန်ကန်ပါသည်။"

    return (
        cleaned,
        note,
        gr.DownloadButton(
            label="⬇️ ပြင်ဆင်ထားသော SRT ရယူရန်",
            value=path,
            visible=True,
            interactive=True,
        ),
    )


# ================================================================
# 8. WEBSITE INTERFACE
# ================================================================

print("\n[8/9] Building website interface...")

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Noto+Sans+Myanmar:wght@400;600;700&family=Noto+Sans+SC:wght@400;600&display=swap');

body, .gradio-container {
    font-family: 'Noto Sans Myanmar', 'Noto Sans SC', sans-serif !important;
}
.gradio-container {
    max-width: 1220px !important;
    margin: auto !important;
}
footer { display: none !important; }

#hero {
    background: linear-gradient(135deg, #0f172a, #1e293b);
    border-radius: 18px;
    padding: 28px 24px;
    color: #fff;
    margin-bottom: 16px;
}
#hero h1 { margin: 0 0 6px 0; font-size: 30px; font-weight: 700; }
#hero p { margin: 0; opacity: .82; font-size: 14.5px; }

.card {
    border: 1px solid var(--border-color-primary) !important;
    border-radius: 16px !important;
    padding: 18px !important;
    background: var(--background-fill-primary) !important;
}
.card-title { font-size: 16px; font-weight: 700; margin-bottom: 8px; }

#generate, #batch-generate {
    height: 52px;
    font-size: 16px;
    font-weight: 700;
    border-radius: 12px !important;
}
#preview textarea {
    font-family: 'Noto Sans Myanmar', 'Noto Sans SC', ui-monospace, monospace !important;
    font-size: 13.5px !important;
    line-height: 1.6 !important;
}
#public-links {
    border: 1px solid var(--border-color-primary);
    border-radius: 14px;
    padding: 14px 16px;
    margin-bottom: 14px;
}
.link-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; }
.link-card { padding: 12px 14px; border-radius: 10px; border: 1px solid var(--border-color-primary); }
.link-card a { display: block; overflow-wrap: anywhere; font-weight: 600; margin-top: 4px; }
@media(max-width: 700px) { .link-grid { grid-template-columns: 1fr; } }
"""

links = {"cloudflare": None, "gradio": None}
link_errors = {"cloudflare": False, "gradio": False}


def render_links():
    cards = []
    for key, name in [("cloudflare", "☁️ Cloudflare"), ("gradio", "⚡ Gradio")]:
        url = links[key]
        if url:
            safe = html.escape(url, quote=True)
            body = f'<a href="{safe}" target="_blank" rel="noopener noreferrer">{safe}</a>'
        else:
            body = "<p>လင့်ခ် မရရှိသေးပါ (ပြန်လည်ချိတ်ဆက်နေနိုင်သည်)။</p>" if link_errors[key] else "<p>ချိတ်ဆက်နေသည်…</p>"
        cards.append(f'<div class="link-card"><strong>{name}</strong>{body}</div>')
    return '<div class="link-grid">' + "".join(cards) + "</div>"


theme = gr.themes.Soft(
    primary_hue="slate",
    secondary_hue="blue",
    neutral_hue="slate",
    radius_size=gr.themes.sizes.radius_md,
)

with gr.Blocks(title="တရုတ်စာတန်းထိုး စတူဒီယို V9", theme=theme, css=CSS) as app:
    base_name_state = gr.State("")

    gr.HTML("""
    <div id="hero">
        <h1>🎬 တရုတ်စာတန်းထိုး စတူဒီယို V9</h1>
        <p>Qwen3-ASR · Whisper Large-v3 · SRT / VTT / ASS / TXT · နှစ်ဘာသာ ဘာသာပြန် · Batch ZIP</p>
    </div>
    """)

    link_panel = gr.HTML(render_links(), elem_id="public-links")
    link_timer = gr.Timer(5)
    link_timer.tick(render_links, outputs=link_panel, queue=False, show_progress="hidden")
    app.load(render_links, outputs=link_panel, queue=False)

    with gr.Row(equal_height=False):
        # -------------------- LEFT : SETTINGS --------------------
        with gr.Column(scale=5):
            with gr.Tabs():
                with gr.Tab("ဖိုင်တစ်ခုချင်း"):
                    upload = gr.File(
                        label="အသံ / ဗီဒီယိုဖိုင် (MP4, MKV, MOV, MP3, WAV, M4A...)",
                        file_types=SUPPORTED_MEDIA_TYPES,
                        type="filepath",
                    )
                    with gr.Row():
                        generate_button = gr.Button(
                            "🚀 စာတန်းထိုး ထုတ်ယူရန်",
                            variant="primary",
                            elem_id="generate",
                            scale=3,
                        )
                        stop_button = gr.Button("⏹️ ရပ်ရန်", variant="stop", scale=1)

                with gr.Tab("Batch (ဖိုင်များစွာ)"):
                    batch_upload = gr.File(
                        label="ဖိုင်များစွာ တစ်ပြိုင်နက် ရွေးချယ်ပါ",
                        file_count="multiple",
                        file_types=SUPPORTED_MEDIA_TYPES,
                        type="filepath",
                    )
                    with gr.Row():
                        batch_button = gr.Button(
                            "📦 Batch ZIP ထုတ်ယူရန်",
                            variant="primary",
                            elem_id="batch-generate",
                            scale=3,
                        )
                        batch_stop_button = gr.Button("⏹️ ရပ်ရန်", variant="stop", scale=1)
                    batch_download = gr.DownloadButton("⬇️ ZIP ရယူရန်", visible=False)
                    batch_status = gr.Markdown()

            with gr.Group(elem_classes="card"):
                gr.HTML('<div class="card-title">ဘာသာစကားနှင့် ဘာသာပြန်</div>')
                with gr.Row():
                    language = gr.Dropdown(
                        choices=list(LANGUAGE_MAP.keys()),
                        value="တရုတ် (မန်ဒရင်)",
                        label="ပြောဆိုသည့် ဘာသာစကား",
                    )
                    script = gr.Dropdown(
                        choices=["ရိုးရှင်း တရုတ်စာ", "ရိုးရာ တရုတ်စာ"],
                        value="ရိုးရှင်း တရုတ်စာ",
                        label="တရုတ်စာ ရေးသားပုံ (s2t / t2s)",
                    )
                with gr.Row():
                    translate_target = gr.Dropdown(
                        choices=list(TRANSLATE_TARGETS.keys()),
                        value="မပြန်ပါ (မူရင်းအတိုင်း)",
                        label="အလိုအလျောက် ဘာသာပြန် (Optional)",
                    )
                    translate_mode = gr.Dropdown(
                        choices=[
                            "နှစ်ဘာသာ (မူရင်း + ဘာသာပြန်)",
                            "နှစ်ဘာသာ (ဘာသာပြန် + မူရင်း)",
                            "ဘာသာပြန်စာသားသာ",
                        ],
                        value="နှစ်ဘာသာ (မူရင်း + ဘာသာပြန်)",
                        label="ဘာသာပြန် ပြသပုံ",
                    )

            with gr.Group(elem_classes="card"):
                gr.HTML('<div class="card-title">စာတန်းပုံစံ Preset</div>')
                preset = gr.Radio(
                    choices=list(STYLE_PRESETS.keys()),
                    value="TikTok / Reels (တိုတို)",
                    label="အမြန်ရွေးချယ်ရန်",
                )
                with gr.Row():
                    max_chars = gr.Slider(6, 50, value=12, step=1, label="အများဆုံး စာလုံးရေ")
                    max_duration = gr.Slider(1.0, 6.0, value=1.8, step=0.1, label="အများဆုံး ကြာချိန် (s)")
                with gr.Row():
                    pause = gr.Slider(0.15, 1.5, value=0.25, step=0.05, label="ရပ်နားချိန် (s)")
                    min_duration = gr.Slider(0.0, 1.5, value=0.45, step=0.05, label="အနည်းဆုံး ကြာချိန် (s)")
                with gr.Row():
                    offset_ms = gr.Slider(-1000, 1000, value=0, step=25, label="အချိန် ချိန်ညှိ (ms)")
                    strip_punct = gr.Checkbox(value=True, label="အဆုံးသတ် ပုဒ်ဖြတ် (。，) ဖျက်ရန်")

            with gr.Accordion("အဆင့်မြင့် AI သတ်မှတ်ချက်များ", open=False):
                with gr.Row():
                    engine_choice = gr.Dropdown(
                        choices=[AUTO, QWEN, WHISPER],
                        value=AUTO,
                        label="အသံဖမ်းမော်ဒယ်",
                    )
                    compute_type = gr.Dropdown(
                        choices=["float16", "int8_float16"],
                        value="float16",
                        label="Whisper Precision (T4 VRAM)",
                    )
                beam_size = gr.Slider(1, 10, value=5, step=1, label="Beam size (Whisper)")
                anti_hallucination = gr.Checkbox(
                    value=True,
                    label="သီချင်း/တိတ်ဆိတ်ချိန် စကားထပ်ခြင်း ကာကွယ်ရန် (Whisper)",
                )
                initial_prompt = gr.Textbox(
                    label="အထူးဝေါဟာရ / ဇာတ်ကောင်အမည် Hint (Optional)",
                    placeholder="ဥပမာ - 萧炎, 纳兰嫣然, 斗破苍穹",
                )
                with gr.Row():
                    enable_diarization = gr.Checkbox(
                        value=False,
                        label="ပြောသူခွဲခြားမှု ဖွင့်ရန် (HF_TOKEN လိုသည်)",
                    )
                    show_speaker_labels = gr.Checkbox(
                        value=False,
                        label="စာတန်းတွင် [S1], [S2] ထည့်ပြရန်",
                    )

        # -------------------- RIGHT : RESULTS --------------------
        with gr.Column(scale=6):
            with gr.Group(elem_classes="card"):
                gr.HTML('<div class="card-title">ရလဒ်နှင့် ဖိုင်ရယူရန်</div>')
                timing_status = gr.Markdown()
                status = gr.Markdown("ဖိုင်တင်ပြီး **စာတန်းထိုး ထုတ်ယူရန်** ကို နှိပ်ပါ။")
                with gr.Row():
                    download_srt = gr.DownloadButton("⬇️ SRT", visible=False)
                    download_vtt = gr.DownloadButton("⬇️ VTT", visible=False)
                    download_ass = gr.DownloadButton("⬇️ ASS", visible=False)
                    download_txt = gr.DownloadButton("⬇️ TXT", visible=False)

            with gr.Group(elem_classes="card"):
                gr.HTML('<div class="card-title">SRT စာတန်း ပြင်ဆင်ရန်</div>')
                with gr.Row():
                    find_box = gr.Textbox(label="ရှာရန်", placeholder="စာလုံးအမှား", scale=2)
                    replace_box = gr.Textbox(label="အစားထိုးရန်", placeholder="စာလုံးအမှန်", scale=2)
                    replace_btn = gr.Button("အစားထိုး", scale=1)
                replace_info = gr.Markdown()

                preview = gr.Textbox(
                    label="SRT စာသား",
                    lines=20,
                    max_lines=22,
                    interactive=True,
                    show_copy_button=True,
                    elem_id="preview",
                    placeholder="ထုတ်ယူထားသော စာတန်းများ ဤနေရာတွင် ပေါ်လာမည်...",
                )
                with gr.Row():
                    save_button = gr.Button("💾 စစ်ဆေးပြီး SRT သိမ်းရန်", variant="secondary")
                    download_edit_btn = gr.DownloadButton("⬇️ ပြင်ပြီးသား SRT", visible=False)
                validate_info = gr.Markdown()

    shared_settings = [
        language, script, max_chars, max_duration, min_duration,
        pause, offset_ms, strip_punct, beam_size, engine_choice,
        compute_type, enable_diarization, show_speaker_labels,
        initial_prompt, anti_hallucination, translate_target, translate_mode,
    ]

    preset.change(
        fn=apply_preset,
        inputs=[preset],
        outputs=[max_chars, max_duration, pause, min_duration, strip_punct],
        queue=False,
    )

    generate_button.click(
        fn=generate_single_with_timer,
        inputs=[upload, *shared_settings],
        outputs=[
            download_srt, download_vtt, download_ass, download_txt,
            preview, status, base_name_state, timing_status,
        ],
        concurrency_limit=1,
        show_progress="hidden",
    )

    batch_button.click(
        fn=generate_batch_with_timer,
        inputs=[batch_upload, *shared_settings],
        outputs=[batch_download, batch_status, timing_status],
        concurrency_limit=1,
        show_progress="hidden",
    )

    stop_button.click(fn=request_cancel, outputs=[timing_status], queue=False)
    batch_stop_button.click(fn=request_cancel, outputs=[timing_status], queue=False)

    replace_btn.click(
        fn=find_and_replace_srt,
        inputs=[preview, find_box, replace_box],
        outputs=[preview, replace_info],
        queue=False,
    )

    save_button.click(
        fn=save_edited,
        inputs=[preview, base_name_state],
        outputs=[preview, validate_info, download_edit_btn],
        queue=False,
    )


# ================================================================
# 9. START WEBSITE & PUBLIC LINKS (WITH AUTO-RECONNECT)
# ================================================================

print("\n[9/9] Starting website & public tunnels...")

# Close any previous Gradio server if the user re-runs the Colab cell.
gr.close_all()

app.queue(default_concurrency_limit=1)
launch_options = dict(
    server_name="127.0.0.1",
    server_port=7860,
    prevent_thread_lock=True,
    show_error=True,
    allowed_paths=[OUTPUT_FOLDER],
    quiet=True,
)
try:
    app.launch(share=True, **launch_options)
    links["gradio"] = app.share_url
    if not links["gradio"]:
        link_errors["gradio"] = True
except Exception as exc:
    print("Gradio လင့်ခ် အမှား:", exc)
    link_errors["gradio"] = True
    if not app.is_running:
        app.launch(share=False, **launch_options)


def show_colab_links():
    print("\nCloudflare:", links["cloudflare"] or "မရရှိသေးပါ")
    print("Gradio:", links["gradio"] or "မရရှိသေးပါ")
    try:
        from IPython.display import HTML, display
        display(
            HTML(
                '<div style="padding:16px;border:1px solid #cbd5e1;border-radius:14px;'
                'line-height:1.9;overflow-wrap:anywhere">'
                + render_links()
                + "</div>"
            )
        )
    except ImportError:
        pass


def start_cloudflare_tunnel():
    cloudflared_path = "/content/cloudflared"
    if not os.path.isfile(cloudflared_path):
        urllib.request.urlretrieve(
            "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",
            cloudflared_path,
        )
    os.chmod(cloudflared_path, 0o755)
    log_path = "/content/cloudflared.log"
    with open(log_path, "w") as log_file:
        proc = subprocess.Popen(
            [cloudflared_path, "tunnel", "--no-autoupdate", "--url", "http://127.0.0.1:7860"],
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
    logs = ""
    for _ in range(45):
        time.sleep(2)
        logs = Path(log_path).read_text(errors="replace")
        match = re.search(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", logs)
        if match:
            links["cloudflare"] = match.group(0)
            link_errors["cloudflare"] = False
            return proc
        if proc.poll() is not None:
            break
    link_errors["cloudflare"] = True
    print(logs[-1500:])
    return proc


show_colab_links()
cloudflare_process = None
try:
    print("Cloudflare ချိတ်ဆက်နေသည်...")
    cloudflare_process = start_cloudflare_tunnel()
except Exception as exc:
    link_errors["cloudflare"] = True
    print("Cloudflare ချိတ်ဆက်မှု အမှား:", exc)

show_colab_links()
print("အသုံးပြုနေစဉ် Colab Runtime မပိတ်ပါနှင့်။")

reconnect_attempts = 0
try:
    while True:
        time.sleep(10)
        if cloudflare_process is not None and cloudflare_process.poll() is not None:
            links["cloudflare"] = None
            link_errors["cloudflare"] = True
            if reconnect_attempts < 5:
                reconnect_attempts += 1
                print(f"Cloudflare ပြတ်တောက်သွားသဖြင့် ပြန်ချိတ်နေသည် ({reconnect_attempts}/5)...")
                try:
                    cloudflare_process = start_cloudflare_tunnel()
                    if links["cloudflare"]:
                        show_colab_links()
                except Exception as exc:
                    print("Reconnect error:", exc)
except KeyboardInterrupt:
    if cloudflare_process is not None and cloudflare_process.poll() is None:
        cloudflare_process.terminate()
    app.close()
