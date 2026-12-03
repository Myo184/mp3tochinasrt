# ================================================================
# CHINESE SUBTITLE STUDIO V10 - FAST BATCH GOOGLE TRANSLATE
# GOOGLE COLAB + TESLA T4 GPU + CUDA 12
# WHISPER LARGE-V3 + CLOUDFLARE QUICK TUNNEL
# ONE CELL - ONE RUN
# ================================================================

import os
import sys
import re
import glob
import time
import ctypes
import subprocess
import urllib.request
import traceback

print("=" * 65)
print("CHINESE SUBTITLE STUDIO V10")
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
    "deep-translator",
    "transformers",
    "sentencepiece"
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

print("\n[5/9] Loading Whisper Large-v3...")

from faster_whisper import WhisperModel
from opencc import OpenCC
import gradio as gr

model = WhisperModel("large-v3", device=DEVICE, compute_type=COMPUTE_TYPE)
converter = OpenCC("s2t")

print("Whisper Large-v3 loaded successfully!")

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


def write_srt(text, base_name):
    """Write SRT text to disk and return the path."""
    safe = re.sub(r"[^\w\-]+", "_", base_name).strip("_") or "subtitle"
    path = os.path.join(OUTPUT_FOLDER, safe + "_subtitle.srt")
    with open(path, "w", encoding="utf-8-sig") as f:
        f.write(text)
    return path


# ================================================================
# 7. TRANSCRIPTION ENGINE
# ================================================================

def generate_subtitle(
    file_path,
    language,
    script,
    max_chars,
    max_duration,
    pause_threshold,
    beam_size,
    progress=gr.Progress()
):

    if not file_path:
        raise gr.Error("Please upload a media file first.")

    try:

        progress(0.02, desc="Preparing audio...")

        language_map = {
            "Auto Detect": None,
            "Chinese (Mandarin)": "zh",
            "English": "en",
            "Thai": "th",
            "Japanese": "ja",
            "Korean": "ko"
        }

        selected_language = language_map[language]

        print("\nTranscribing:", file_path)

        segments, info = model.transcribe(
            file_path,
            language=selected_language,
            task="transcribe",
            beam_size=int(beam_size),
            temperature=0.0,
            word_timestamps=True,
            vad_filter=True,
            vad_parameters={
                "min_silence_duration_ms": 250,
                "speech_pad_ms": 100
            },
            condition_on_previous_text=True
        )

        subtitles = []
        current_text = ""
        current_start = None
        current_end = None

        detected_chinese = info.language in ["zh", "yue"]

        def save_caption():
            nonlocal current_text, current_start, current_end

            if not current_text:
                return

            text = current_text.strip()

            if script == "Traditional Chinese" and detected_chinese:
                text = converter.convert(text)

            if text:
                subtitles.append({
                    "start": current_start,
                    "end": current_end,
                    "text": text
                })

            current_text = ""
            current_start = None
            current_end = None

        processed_segments = 0

        for segment in segments:

            processed_segments += 1

            progress(
                min(0.90, 0.10 + processed_segments * 0.005),
                desc=f"Recognizing speech: {processed_segments}"
            )

            if not segment.words:

                if current_text:
                    save_caption()

                text = segment.text.strip()

                if text:
                    current_start = segment.start
                    current_end = segment.end
                    current_text = text
                    save_caption()

                continue

            for word in segment.words:

                piece = word.word.strip()

                if not piece:
                    continue

                if detected_chinese:
                    piece = re.sub(r"\s+", "", piece)

                if current_start is None:
                    current_start = word.start
                    current_end = word.end
                    current_text = piece
                    continue

                gap = word.start - current_end

                if detected_chinese:
                    candidate = current_text + piece
                else:
                    candidate = current_text + " " + piece

                should_split = (
                    gap >= pause_threshold
                    or len(candidate) > max_chars
                    or word.end - current_start > max_duration
                )

                if should_split:
                    save_caption()
                    current_start = word.start
                    current_end = word.end
                    current_text = piece
                else:
                    current_text = candidate
                    current_end = word.end

                if re.search(r"[。！？!?；;]$", current_text):
                    save_caption()

        if current_text:
            save_caption()

        if not subtitles:
            raise ValueError("No speech detected in the uploaded file.")

        # ------------------------------------------------------------
        # EXPORT SRT
        # ------------------------------------------------------------

        progress(0.94, desc="Creating SRT file...")

        srt_blocks = []

        for index, item in enumerate(subtitles, 1):
            srt_blocks.append(
                f"{index}\n"
                f"{srt_time(item['start'])} --> {srt_time(item['end'])}\n"
                f"{item['text']}\n"
            )

        srt_text = "\n".join(srt_blocks)

        base_name = os.path.splitext(os.path.basename(file_path))[0]
        output_path = write_srt(srt_text, base_name)

        status_md = (
            "### ✅ Completed!\n"
            f"- **Language:** `{info.language}` "
            f"({info.language_probability:.0%} confidence)\n"
            f"- **Subtitles:** {len(subtitles)} lines\n"
            f"- **File:** `{os.path.basename(output_path)}`\n"
            "- **Model:** Whisper Large-v3 · Tesla T4"
        )

        progress(1.0, desc="Completed!")

        return (
            gr.DownloadButton(
                label="⬇️  DOWNLOAD SRT FILE",
                value=output_path,
                visible=True,
                interactive=True
            ),
            srt_text,
            status_md,
            base_name,
            info.language
        )

    except Exception as error:
        traceback.print_exc()
        raise gr.Error("Transcription failed: " + str(error))


def save_edited(srt_text, base_name):
    """Re-export the (possibly edited) subtitle text as a new SRT file."""
    if not srt_text or not srt_text.strip():
        raise gr.Error("Subtitle text is empty.")

    path = write_srt(srt_text, base_name or "edited")

    return gr.DownloadButton(
        label="⬇️  DOWNLOAD EDITED SRT",
        value=path,
        visible=True,
        interactive=True
    )


# ================================================================
# 7B. MYANMAR TRANSLATION ENGINE
# ================================================================

from concurrent.futures import ThreadPoolExecutor
from deep_translator import GoogleTranslator

ENGINE_GEMINI = "Gemini API (best quality, needs API key)"
ENGINE_GOOGLE = "Google Translate (free, no key)"
ENGINE_NLLB = "NLLB-200 (offline AI on GPU)"

NLLB_NAME = "facebook/nllb-200-distilled-600M"
NLLB_SRC = {
    "zh": "zho_Hans",
    "yue": "zho_Hant",
    "en": "eng_Latn",
    "th": "tha_Thai",
    "ja": "jpn_Jpan",
    "ko": "kor_Hang"
}
nllb_cache = {"tokenizer": None, "model": None}


def parse_srt(text):
    """Turn SRT text into a list of {timing, text} cues."""
    text = text.replace("\r\n", "\n").replace("\ufeff", "").strip()
    cues = []

    for block in re.split(r"\n\s*\n", text):
        lines = block.split("\n")

        timing_index = None
        for i, line in enumerate(lines):
            if "-->" in line:
                timing_index = i
                break

        if timing_index is None:
            continue

        content = " ".join(
            l.strip() for l in lines[timing_index + 1:] if l.strip()
        )

        if content:
            cues.append({
                "timing": lines[timing_index].strip(),
                "text": content
            })

    return cues


def build_srt(cues, translated, bilingual):
    blocks = []

    for i, (cue, mm) in enumerate(zip(cues, translated), 1):
        body = mm.strip()
        if bilingual:
            body = body + "\n" + cue["text"]
        blocks.append(f"{i}\n{cue['timing']}\n{body}\n")

    return "\n".join(blocks)


def _google_batch(lines, session):
    """Translate several subtitle lines in ONE request (joined by newline).
    Returns a list with the same length, or None if the answer is malformed."""
    url = "https://translate.googleapis.com/translate_a/single"

    params = {
        "client": "gtx",
        "sl": "auto",
        "tl": "my",
        "dt": "t",
        "q": "\n".join(lines)
    }

    for attempt in range(3):
        try:
            response = session.get(url, params=params, timeout=20)

            if response.status_code == 200:
                data = response.json()
                joined = "".join(
                    seg[0] for seg in data[0] if seg and seg[0]
                ).strip("\n")
                out = [x.strip() for x in joined.split("\n")]

                if len(out) == len(lines):
                    return out

                return None  # line count changed: caller falls back

            time.sleep(1.5 * (attempt + 1))

        except Exception:
            time.sleep(1.5 * (attempt + 1))

    return None


def _google_single(text):
    """Slow fallback: one line per request."""
    translator = GoogleTranslator(source="auto", target="my")

    for attempt in range(3):
        try:
            result = translator.translate(text)
            if result:
                return result
        except Exception:
            time.sleep(1.2 * (attempt + 1))

    return text  # keep original line


def translate_google(texts, progress):
    import requests

    started = time.time()

    # group lines: max 15 lines or ~500 characters per request
    batches = []
    current, current_chars, current_start = [], 0, 0

    for i, text in enumerate(texts):
        if current and (len(current) >= 15 or current_chars + len(text) > 500):
            batches.append((current_start, current))
            current, current_chars, current_start = [], 0, i

        current.append(text)
        current_chars += len(text)

    if current:
        batches.append((current_start, current))

    session = requests.Session()
    session.headers["User-Agent"] = "Mozilla/5.0"

    results = [None] * len(texts)
    fallback_batches = []

    def work(batch):
        start, lines = batch
        out = _google_batch(lines, session)

        if out is None:
            fallback_batches.append(start)
            out = [_google_single(line) for line in lines]

        return start, out

    done = 0

    with ThreadPoolExecutor(max_workers=6) as pool:
        for start, out in pool.map(work, batches):
            results[start:start + len(out)] = out
            done += len(out)
            progress(
                0.05 + 0.85 * done / len(texts),
                desc=f"Translating {done}/{len(texts)}"
            )

    print(
        f"Google translate: {len(texts)} lines, {len(batches)} requests, "
        f"{len(fallback_batches)} slow fallbacks, "
        f"{time.time() - started:.1f}s"
    )

    return results


def translate_nllb(texts, lang_code, progress):
    import torch
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

    if nllb_cache["model"] is None:
        progress(0.05, desc="Loading NLLB-200 model (first time only)...")
        nllb_cache["tokenizer"] = AutoTokenizer.from_pretrained(NLLB_NAME)
        nllb_cache["model"] = (
            AutoModelForSeq2SeqLM
            .from_pretrained(NLLB_NAME, torch_dtype=torch.float16)
            .to("cuda")
            .eval()
        )

    tok = nllb_cache["tokenizer"]
    mdl = nllb_cache["model"]

    tok.src_lang = NLLB_SRC.get(lang_code, "zho_Hans")
    target_id = tok.convert_tokens_to_ids("mya_Mymr")

    results = []
    batch_size = 16

    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]

        enc = tok(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=128
        ).to("cuda")

        with torch.no_grad():
            generated = mdl.generate(
                **enc,
                forced_bos_token_id=target_id,
                max_new_tokens=160,
                num_beams=4
            )

        results.extend(tok.batch_decode(generated, skip_special_tokens=True))

        progress(
            0.10 + 0.80 * min(1.0, (start + batch_size) / len(texts)),
            desc=f"Translating {min(start + batch_size, len(texts))}/{len(texts)}"
        )

    return results


GEMINI_LANG_NAMES = {
    "zh": "Chinese", "yue": "Cantonese Chinese", "en": "English",
    "th": "Thai", "ja": "Japanese", "ko": "Korean"
}

GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta"

GEMINI_DEFAULT_MODELS = [
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.0-flash",
    "gemini-flash-latest"
]

GEMINI_SKIP_WORDS = [
    "tts", "image", "live", "audio", "embedding", "vision", "robotics",
    "computer-use", "native", "learnlm", "aqa", "imagen", "veo"
]

# remembers which model worked last, and which one produced the result
gemini_state = {"working": None, "used": None}


def _model_rank(name):
    """Sort order: flash first, then flash-lite, then others;
    stable models before preview/experimental; newer versions first."""
    low = name.lower()
    match = re.search(r"gemini-(\d+(?:\.\d+)?)", low)
    version = float(match.group(1)) if match else 0.0

    if "flash-lite" in low or "lite" in low:
        tier = 1
    elif "flash" in low:
        tier = 2
    else:
        tier = 0

    is_preview = 1 if ("preview" in low or "exp" in low) else 0

    return (-tier, is_preview, -version, low)


def list_gemini_models(api_key):
    """Ask Google which models this API key can actually use."""
    import requests

    try:
        response = requests.get(
            GEMINI_BASE + "/models",
            headers={"x-goog-api-key": api_key},
            params={"pageSize": 200},
            timeout=30
        )
    except requests.RequestException:
        return []

    if response.status_code != 200:
        low = response.text.lower()
        if "api_key_invalid" in low or "api key not valid" in low:
            raise RuntimeError("Gemini API key is invalid. Please check the key.")
        return []

    names = []

    for item in response.json().get("models", []):
        if "generateContent" not in item.get("supportedGenerationMethods", []):
            continue

        name = item.get("name", "").replace("models/", "")
        low = name.lower()

        if not low.startswith("gemini"):
            continue

        if any(word in low for word in GEMINI_SKIP_WORDS):
            continue

        names.append(name)

    return sorted(set(names), key=_model_rank)


def resolve_gemini_models(api_key, spec):
    """'auto' -> discover models; otherwise use the names typed by the user
    (comma separated = fallback order)."""
    spec = (spec or "auto").strip()

    if spec.lower() == "auto":
        models = list_gemini_models(api_key) or list(GEMINI_DEFAULT_MODELS)
    else:
        models = [
            m.strip().replace("models/", "")
            for m in re.split(r"[,\n]+", spec) if m.strip()
        ]

    return models[:5]


def _gemini_body(prompt, thinking_off):
    config = {
        "temperature": 0.3,
        "responseMimeType": "application/json"
    }

    if thinking_off:
        # translation does not need "thinking"; turning it off saves seconds
        config["thinkingConfig"] = {"thinkingBudget": 0}

    return {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": config
    }


def _gemini_call(prompt, api_key, models):
    """Try the models one by one until one answers. Returns response text."""
    import json
    import requests

    order = list(models)

    # try the model that worked last time first
    last_good = gemini_state["working"]
    if last_good in order:
        order.remove(last_good)
        order.insert(0, last_good)

    errors = []

    for model_name in order:

        url = f"{GEMINI_BASE}/models/{model_name}:generateContent"
        thinking_off = "2.5-flash" in model_name.lower()

        for attempt in range(2):

            try:
                response = requests.post(
                    url,
                    headers={
                        "x-goog-api-key": api_key,
                        "Content-Type": "application/json"
                    },
                    data=json.dumps(_gemini_body(prompt, thinking_off)),
                    timeout=90
                )
            except requests.RequestException as net_error:
                errors.append(f"{model_name}: network error {net_error}")
                time.sleep(2)
                continue

            code = response.status_code

            if code == 200:
                try:
                    parts = response.json()["candidates"][0]["content"]["parts"]
                    text = "".join(part.get("text", "") for part in parts)
                except Exception:
                    text = ""

                if text.strip():
                    gemini_state["working"] = model_name
                    gemini_state["used"] = model_name
                    return text

                errors.append(f"{model_name}: empty or blocked response")
                break  # next model

            low = response.text.lower()

            if "api_key_invalid" in low or "api key not valid" in low:
                raise RuntimeError(
                    "Gemini API key is invalid. Please check the key."
                )

            # this model does not accept the thinking setting: retry without it
            if code == 400 and thinking_off and "thinking" in low:
                thinking_off = False
                continue

            errors.append(f"{model_name}: HTTP {code}")

            # busy / rate limited: one short retry, then move to next model
            if code in (429, 500, 503) and attempt == 0:
                time.sleep(3)
                continue

            break  # 404 / 403 / other: next model

    raise RuntimeError(
        "All Gemini models failed. " + " | ".join(errors[-8:])
    )


def _gemini_chunk(texts, src_name, api_key, models):
    """Translate a chunk. Splits recursively if the output is malformed."""
    import json

    prompt = (
        "You are a professional subtitle translator. Translate each subtitle "
        f"line from {src_name} into natural, spoken Myanmar (Burmese, Unicode "
        "script) that is easy to read quickly on screen. Keep names and terms "
        "consistent. Do not merge, split, add or remove lines. Keep numbers "
        "and proper names accurate.\n"
        f"The input is a JSON array of {len(texts)} strings. Return ONLY a "
        f"JSON array of exactly {len(texts)} translated strings, in the same "
        "order.\n\n"
        + json.dumps(texts, ensure_ascii=False)
    )

    try:
        raw = _gemini_call(prompt, api_key, models).strip()
        raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.M).strip()
        result = json.loads(raw)

        if (
            isinstance(result, list)
            and len(result) == len(texts)
            and all(isinstance(x, str) for x in result)
        ):
            return result
    except RuntimeError:
        raise  # key / all-models-failed: stop and show the message
    except Exception:
        pass

    # malformed output: split and retry
    if len(texts) == 1:
        return texts  # keep original line as last resort

    mid = len(texts) // 2
    return (
        _gemini_chunk(texts[:mid], src_name, api_key, models)
        + _gemini_chunk(texts[mid:], src_name, api_key, models)
    )


def translate_gemini(texts, lang_code, api_key, model_spec, progress):
    src_name = GEMINI_LANG_NAMES.get(lang_code, "the source language")

    started = time.time()

    progress(0.03, desc="Finding available Gemini models...")
    models = resolve_gemini_models(api_key, model_spec)
    print("Gemini models to try:", models)

    gemini_state["used"] = None

    chunk_size = 30
    chunks = [
        texts[i:i + chunk_size] for i in range(0, len(texts), chunk_size)
    ]

    def work(item):
        index, chunk = item
        t = time.time()
        out = _gemini_chunk(chunk, src_name, api_key, models)
        print(
            f"Gemini chunk {index + 1}/{len(chunks)} finished in "
            f"{time.time() - t:.1f}s (model: {gemini_state['used']})"
        )
        return out

    results = []

    # 3 chunks at the same time (results stay in order)
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i, out in enumerate(pool.map(work, enumerate(chunks)), 1):
            results.extend(out)
            progress(
                0.05 + 0.85 * i / len(chunks),
                desc=f"Gemini translating part {i}/{len(chunks)}"
            )

    print(f"Gemini translation total: {time.time() - started:.1f}s")

    return results


def _mm_fail(msg):
    """Show the failure reason inside the Myanmar card (not only a toast)."""
    try:
        gr.Warning(msg)
    except Exception:
        pass
    return (
        gr.skip(),
        gr.skip(),
        "### ❌ Myanmar translation failed\n" + msg,
        gr.skip()
    )


def translate_srt(
    srt_text,
    base_name,
    lang_code,
    engine,
    bilingual,
    api_key="",
    gemini_model="auto",
    progress=gr.Progress()
):
    if not srt_text or not srt_text.strip():
        return _mm_fail("Generate subtitles first (or paste SRT text).")

    cues = parse_srt(srt_text)

    if not cues:
        return _mm_fail("Could not read any subtitle lines from the SRT text.")

    texts = [c["text"] for c in cues]

    t_start = time.time()

    try:
        progress(0.02, desc="Starting translation...")

        if engine == ENGINE_GEMINI:
            key = (api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
            if not key:
                raise gr.Error("Please enter your Gemini API key.")
            translated = translate_gemini(
                texts, lang_code, key,
                (gemini_model or "auto").strip(), progress
            )
        elif engine == ENGINE_NLLB:
            translated = translate_nllb(texts, lang_code, progress)
        else:
            translated = translate_google(texts, progress)

        mm_srt = build_srt(cues, translated, bilingual)

        path = write_srt(mm_srt, (base_name or "subtitle") + "_myanmar")

    except Exception as error:
        traceback.print_exc()
        return _mm_fail(getattr(error, "message", None) or str(error))

    progress(1.0, desc="Translation completed!")

    engine_label = engine
    if engine == ENGINE_GEMINI and gemini_state["used"]:
        engine_label = engine + " · `" + gemini_state["used"] + "`"

    status_md = (
        "### ✅ Myanmar translation completed!\n"
        f"- **Lines translated:** {len(cues)}\n"
        f"- **Engine:** {engine_label}\n"
        f"- **Time:** {time.time() - t_start:.0f} sec\n"
        f"- **Bilingual:** {'Yes' if bilingual else 'No'}\n"
        f"- **File:** `{os.path.basename(path)}`"
    )

    return (
        gr.DownloadButton(
            label="⬇️  DOWNLOAD MYANMAR SRT",
            value=path,
            visible=True,
            interactive=True
        ),
        mm_srt,
        status_md,
        path
    )


def maybe_translate(
    auto_flag,
    srt_text,
    base_name,
    lang_code,
    engine,
    bilingual,
    api_key="",
    gemini_model="auto",
    progress=gr.Progress()
):
    """Runs right after generation when 'auto translate' is ticked."""
    if not auto_flag:
        return gr.skip(), gr.skip(), gr.skip(), gr.skip()

    if engine == ENGINE_GEMINI and not (
        (api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
    ):
        return (
            gr.skip(),
            gr.skip(),
            "⚠️ Enter your **Gemini API key** on the left, then press "
            "**Translate to Myanmar**.",
            gr.skip()
        )

    return translate_srt(
        srt_text, base_name, lang_code, engine, bilingual,
        api_key, gemini_model, progress
    )


# ================================================================
# 8. WEBSITE INTERFACE
# ================================================================

print("\n[6/9] Building website interface...")

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&family=Noto+Sans+SC:wght@400;600&family=Noto+Sans+Myanmar:wght@400;600&display=swap');

body, .gradio-container {
    font-family: 'Inter', 'Noto Sans SC', 'Noto Sans Myanmar', sans-serif !important;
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

#download, #download-edit, #download-mm {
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
#download:hover, #download-edit:hover, #download-mm:hover {
    transform: translateY(-2px);
    box-shadow: 0 14px 30px rgba(16,185,129,.55);
}

#preview textarea, #mm-preview textarea {
    font-family: 'Noto Sans SC', 'Noto Sans Myanmar', ui-monospace, monospace !important;
    font-size: 14px !important;
    line-height: 1.6 !important;
}
"""

theme = gr.themes.Soft(
    primary_hue="indigo",
    secondary_hue="violet",
    neutral_hue="slate",
    radius_size=gr.themes.sizes.radius_lg
)

with gr.Blocks(title="Chinese Subtitle Studio", theme=theme, css=CSS) as app:

    base_name_state = gr.State("")
    lang_state = gr.State("zh")

    gr.HTML("""
    <div id="hero">
        <h1>🎬 Chinese Subtitle Studio</h1>
        <p>AI Speech → TikTok-style SRT Subtitles</p>
        <div class="badges">
            <span class="badge">⚡ Whisper Large-v3</span>
            <span class="badge">🖥️ Tesla T4 GPU</span>
            <span class="badge">🔑 No API Key</span>
            <span class="badge">🇨🇳 简体 / 繁體</span>
        </div>
    </div>
    """)

    with gr.Row(equal_height=False):

        # -------------------- LEFT : INPUT --------------------
        with gr.Column(scale=5):

            with gr.Group(elem_classes="card"):
                gr.HTML('<div class="card-title">① Upload Audio / Video</div>')
                upload = gr.File(
                    label="MP3 / WAV / M4A / MP4 / WEBM",
                    file_types=[
                        ".mp3", ".wav", ".m4a", ".mp4",
                        ".mpeg", ".mpga", ".webm"
                    ],
                    type="filepath"
                )

            with gr.Group(elem_classes="card"):
                gr.HTML('<div class="card-title">② Language</div>')
                with gr.Row():
                    language = gr.Dropdown(
                        choices=[
                            "Chinese (Mandarin)",
                            "Auto Detect",
                            "English",
                            "Thai",
                            "Japanese",
                            "Korean"
                        ],
                        value="Chinese (Mandarin)",
                        label="Speech Language"
                    )
                    script = gr.Dropdown(
                        choices=["Simplified Chinese", "Traditional Chinese"],
                        value="Simplified Chinese",
                        label="Subtitle Script"
                    )

            with gr.Group(elem_classes="card"):
                gr.HTML('<div class="card-title">③ TikTok Subtitle Settings</div>')
                max_chars = gr.Slider(
                    10, 50, value=25, step=1,
                    label="Max characters per subtitle"
                )
                max_duration = gr.Slider(
                    1, 5, value=2.5, step=0.1,
                    label="Max duration per subtitle (sec)"
                )
                pause = gr.Slider(
                    0.2, 1.5, value=0.35, step=0.05,
                    label="Pause detection (sec)"
                )
                beam_size = gr.Slider(
                    1, 10, value=5, step=1,
                    label="Recognition beam size"
                )

            with gr.Group(elem_classes="card"):
                gr.HTML('<div class="card-title">④ Myanmar Translation 🇲🇲</div>')
                auto_translate = gr.Checkbox(
                    value=True,
                    label="Auto-translate to Myanmar after generating"
                )
                engine = gr.Dropdown(
                    choices=[ENGINE_GEMINI, ENGINE_GOOGLE, ENGINE_NLLB],
                    value=ENGINE_GOOGLE,
                    label="Translation engine"
                )
                gemini_key = gr.Textbox(
                    label="Gemini API key (only for Gemini engine)",
                    type="password",
                    placeholder="Paste your key from aistudio.google.com"
                )
                gemini_model = gr.Textbox(
                    label="Gemini model (auto = tries available models one by one)",
                    value="auto",
                    info="Or type model names separated by commas, e.g. gemini-2.5-flash, gemini-2.5-flash-lite"
                )
                bilingual = gr.Checkbox(
                    value=False,
                    label="Bilingual SRT (Myanmar + original text)"
                )

            generate_button = gr.Button(
                "🚀  START GENERATING",
                variant="primary",
                elem_id="generate"
            )

        # -------------------- RIGHT : RESULT --------------------
        with gr.Column(scale=6):

            with gr.Group(elem_classes="card"):
                gr.HTML('<div class="card-title">④ Result</div>')

                status = gr.Markdown(
                    "Upload a file and press **START GENERATING**."
                )

                download_btn = gr.DownloadButton(
                    "⬇️  DOWNLOAD SRT FILE",
                    visible=False,
                    elem_id="download"
                )

            with gr.Group(elem_classes="card"):
                gr.HTML('<div class="card-title">📝 Subtitle Text (editable)</div>')

                preview = gr.Textbox(
                    label="SRT content",
                    lines=20,
                    max_lines=20,
                    interactive=True,
                    show_copy_button=True,
                    elem_id="preview",
                    placeholder="Your subtitles will appear here..."
                )

                gr.Markdown(
                    "💡 You can fix any text above, then press the button "
                    "below to download the edited version."
                )

                save_button = gr.Button(
                    "💾  Save Edited Version",
                    variant="secondary"
                )

                download_edit_btn = gr.DownloadButton(
                    "⬇️  DOWNLOAD EDITED SRT",
                    visible=False,
                    elem_id="download-edit"
                )

            with gr.Group(elem_classes="card"):
                gr.HTML('<div class="card-title">🇲🇲 Myanmar Subtitle (မြန်မာ စာတန်းထိုး)</div>')

                mm_status = gr.Markdown(
                    "Myanmar translation will appear here. "
                    "You can also press the button below to translate the "
                    "text above (including your edits)."
                )

                translate_button = gr.Button(
                    "🌐  Translate to Myanmar",
                    variant="secondary"
                )

                mm_download_btn = gr.DownloadButton(
                    "⬇️  DOWNLOAD MYANMAR SRT",
                    visible=False,
                    elem_id="download-mm"
                )

                mm_file = gr.File(
                    label="🇲🇲 Myanmar SRT file (click the file name to download)",
                    interactive=False
                )

                mm_preview = gr.Textbox(
                    label="Myanmar SRT content",
                    lines=20,
                    max_lines=20,
                    interactive=True,
                    show_copy_button=True,
                    elem_id="mm-preview",
                    placeholder="မြန်မာ စာတန်းထိုး ဒီမှာ ပေါ်လာပါမယ်..."
                )

    generate_button.click(
        fn=generate_subtitle,
        inputs=[
            upload, language, script,
            max_chars, max_duration, pause, beam_size
        ],
        outputs=[download_btn, preview, status, base_name_state, lang_state],
        concurrency_limit=1
    ).success(
        fn=maybe_translate,
        inputs=[
            auto_translate, preview, base_name_state,
            lang_state, engine, bilingual, gemini_key, gemini_model
        ],
        outputs=[mm_download_btn, mm_preview, mm_status, mm_file],
        concurrency_limit=1
    )

    save_button.click(
        fn=save_edited,
        inputs=[preview, base_name_state],
        outputs=[download_edit_btn]
    )

    translate_button.click(
        fn=translate_srt,
        inputs=[
            preview, base_name_state,
            lang_state, engine, bilingual, gemini_key, gemini_model
        ],
        outputs=[mm_download_btn, mm_preview, mm_status, mm_file],
        concurrency_limit=1
    )

    gr.Markdown(
        "<center style='opacity:.6;font-size:13px;margin-top:10px'>"
        "Whisper Large-v3 · Voice Activity Detection · "
        "Word-level Timestamps · UTF-8 SRT</center>"
    )


# ================================================================
# 9. START WEBSITE
# ================================================================

print("\n[7/9] Starting local website...")

app.queue(default_concurrency_limit=1)

app.launch(
    server_name="127.0.0.1",
    server_port=7860,
    share=False,
    prevent_thread_lock=True,
    show_error=True,
    allowed_paths=[OUTPUT_FOLDER]
)

print("Website started on port 7860!")

# ================================================================
# 10. INSTALL CLOUDFLARED
# ================================================================

print("\n[8/9] Installing Cloudflare Tunnel...")

cloudflared_path = "/content/cloudflared"

urllib.request.urlretrieve(
    "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",
    cloudflared_path
)

os.chmod(cloudflared_path, 0o755)

print("Cloudflare installed!")

# ================================================================
# 11. CREATE CLOUDFLARE QUICK TUNNEL
# ================================================================

print("\n[9/9] Connecting Cloudflare...")

log_path = "/content/cloudflared.log"
log_file = open(log_path, "w")

cloudflare_process = subprocess.Popen(
    [
        cloudflared_path,
        "tunnel",
        "--no-autoupdate",
        "--url",
        "http://127.0.0.1:7860"
    ],
    stdout=log_file,
    stderr=subprocess.STDOUT
)

public_url = None

for attempt in range(60):

    time.sleep(2)

    if cloudflare_process.poll() is not None:
        break

    if os.path.exists(log_path):
        with open(log_path, "r") as f:
            logs = f.read()

        match = re.search(
            r"https://[a-zA-Z0-9-]+\.trycloudflare\.com",
            logs
        )

        if match:
            public_url = match.group(0)
            break

# ================================================================
# 12. WEBSITE READY
# ================================================================

if public_url:
    print("\n" + "=" * 65)
    print("CHINESE SUBTITLE STUDIO IS READY!")
    print("=" * 65)
    print("\nYOUR CLOUDFLARE WEBSITE:")
    print(public_url)
    print("\n" + "=" * 65)
else:
    print("\nCloudflare tunnel failed.")
    with open(log_path, "r") as f:
        print(f.read()[-5000:])

print("\nKEEP THIS COLAB CELL RUNNING.")
print("Do not disconnect the Runtime while using the website.")
