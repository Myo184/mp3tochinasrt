# ================================================================
# CHINESE SUBTITLE STUDIO V13 - MYANMAR UI + SELECTABLE SPEAKING STYLES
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
print("CHINESE SUBTITLE STUDIO V13")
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
    "requests"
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
    key_ok=False,
    progress=gr.Progress()
):

    if not key_ok:
        raise gr.Error("အရင်ဆုံး Gemini API Key ထည့်ပြီး အတည်ပြုပေးပါ။")

    if not file_path:
        raise gr.Error("ဖိုင်တစ်ခု အရင်တင်ပေးပါ။")

    try:

        progress(0.02, desc="အသံကို ပြင်ဆင်နေပါတယ်...")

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
                desc=f"အသံကို စာအဖြစ် ပြောင်းနေပါတယ်: {processed_segments}"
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
            raise ValueError("တင်လိုက်တဲ့ဖိုင်ထဲမှာ စကားပြောသံ မတွေ့ပါ။")

        # ------------------------------------------------------------
        # EXPORT SRT
        # ------------------------------------------------------------

        progress(0.94, desc="SRT ဖိုင် ဖန်တီးနေပါတယ်...")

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
            "### ✅ ပြီးစီးပါပြီ!\n"
            f"- **ဘာသာစကား:** `{info.language}` "
            f"(ယုံကြည်မှု {info.language_probability:.0%})\n"
            f"- **စာတန်း:** {len(subtitles)} ကြောင်း\n"
            f"- **ဖိုင်:** `{os.path.basename(output_path)}`\n"
            "- **မော်ဒယ်:** Whisper Large-v3 · Tesla T4"
        )

        progress(1.0, desc="ပြီးစီးပါပြီ!")

        return (
            gr.DownloadButton(
                label="⬇️  SRT ဖိုင် ဒေါင်းလုဒ်လုပ်မယ်",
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
        raise gr.Error("စာတန်းထုတ်လုပ်မှု မအောင်မြင်ပါ: " + str(error))


def save_edited(srt_text, base_name):
    """Re-export the (possibly edited) subtitle text as a new SRT file."""
    if not srt_text or not srt_text.strip():
        raise gr.Error("စာတန်းစာသား ဗလာဖြစ်နေပါတယ်။")

    path = write_srt(srt_text, base_name or "edited")

    return gr.DownloadButton(
        label="⬇️  ပြင်ပြီးသား SRT ဒေါင်းလုဒ်လုပ်မယ်",
        value=path,
        visible=True,
        interactive=True
    )


# ================================================================
# 7B. MYANMAR TRANSLATION ENGINE
# ================================================================

from concurrent.futures import ThreadPoolExecutor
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
            raise RuntimeError("Gemini API Key မမှန်ပါ။ Key ကို ပြန်စစ်ပေးပါ။")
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

    return models[:8]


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


CHUNK_CACHE = {}
DEAD_MODELS = set()


def _gemini_problem_summary(problems):
    codes = set(problems.values())
    lines = []

    if "HTTP 503" in codes:
        lines.append(
            "- **503** - Google ရဲ့ ဆာဗာတွေ အလုပ်များနေပါတယ် (ခဏပဲ ဖြစ်တာများတယ်)"
        )
    if "HTTP 429" in codes:
        lines.append(
            "- **429** - ဒီ Key ရဲ့ အသုံးပြုခွင့် (အခမဲ့ quota) ပြည့်နေပါတယ်"
        )
    if "HTTP 404" in codes:
        lines.append(
            "- **404** - တချို့မော်ဒယ်တွေကို ဒီ Key နဲ့ မရပါဘူး (ကျော်ထားပါတယ်)"
        )
    if "HTTP 403" in codes:
        lines.append("- **403** - ဒီမော်ဒယ်ကို သုံးခွင့် မရှိပါဘူး")
    if "network" in codes:
        lines.append("- **အင်တာနက်** - Google နဲ့ ချိတ်ဆက်လို့ မရပါဘူး")
    if "empty" in codes:
        lines.append("- **အဖြေမပါ** - မော်ဒယ်က အလွတ်ပြန်လာပါတယ်")

    tried = ", ".join(f"`{m}`" for m in problems)

    return (
        "Gemini မော်ဒယ်အားလုံး (၃ ကြိမ် ပြန်စမ်းပြီးနောက်) မအောင်မြင်ပါ။\n\n"
        + "\n".join(lines)
        + "\n\n**စမ်းခဲ့တဲ့ မော်ဒယ်:** " + tried
        + "\n\n💡 **လုပ်ကြည့်ရန်:** စက္ကန့် ၃၀ - ၆၀ ခန့် စောင့်ပြီး "
        "**🌐 မြန်မာလို ဘာသာပြန်မယ်** ကို ပြန်နှိပ်ပါ။ အရင်ပြီးသွားတဲ့ "
        "အပိုင်းတွေကို မှတ်ထားလို့ ထပ်မပြန်ရပါဘူး။ 429 ဖြစ်နေရင် "
        "အချိန်အနည်းငယ် စောင့်ရပါမယ် (သို့) မော်ဒယ်ကွက်ထဲမှာ "
        "`gemini-2.5-flash-lite` လို တခြားမော်ဒယ်ကို ရိုက်ထည့်ကြည့်ပါ။"
    )


def _gemini_call(prompt, api_key, models):
    """Cycle through the models; busy (503) or limited (429) models are
    skipped and retried in later rounds with a growing wait."""
    import json
    import requests

    order = [m for m in models if m not in DEAD_MODELS] or list(models)

    last_good = gemini_state["working"]
    if last_good in order:
        order.remove(last_good)
        order.insert(0, last_good)

    problems = {}
    rounds = 3

    for round_no in range(rounds):

        if round_no > 0:
            time.sleep(8 * round_no)   # 8s, then 16s

        alive = [m for m in order if m not in DEAD_MODELS]

        if not alive:
            break

        for model_name in alive:

            url = f"{GEMINI_BASE}/models/{model_name}:generateContent"
            thinking_off = "2.5-flash" in model_name.lower()

            for attempt in range(2):   # 2nd pass only if thinking is rejected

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
                except requests.RequestException:
                    problems[model_name] = "network"
                    break

                code = response.status_code

                if code == 200:
                    try:
                        parts = response.json()["candidates"][0]["content"]["parts"]
                        text = "".join(p.get("text", "") for p in parts)
                    except Exception:
                        text = ""

                    if text.strip():
                        gemini_state["working"] = model_name
                        gemini_state["used"] = model_name
                        return text

                    problems[model_name] = "empty"
                    break

                low = response.text.lower()

                if "api_key_invalid" in low or "api key not valid" in low:
                    raise RuntimeError(
                        "Gemini API Key မမှန်ပါ။ Key ကို ပြန်စစ်ပေးပါ။"
                    )

                if code == 400 and thinking_off and "thinking" in low:
                    thinking_off = False
                    continue

                problems[model_name] = f"HTTP {code}"

                if code in (404, 403):
                    DEAD_MODELS.add(model_name)

                if code == 429:
                    time.sleep(1)

                break

    raise RuntimeError(_gemini_problem_summary(problems))


STYLE_MOVIE = "🎬 ရုပ်ရှင်စကားပြော"
STYLE_CASUAL = "💬 ပုံမှန်စကားပြော"
STYLE_POLITE = "🙏 ယဉ်ကျေးစကားပြော"
STYLE_RECAP = "📖 ဇာတ်လမ်းပြော"
STYLE_YOUTH = "😎 လူငယ်စကားပြော"
STYLE_ROMANCE = "💕 ချစ်ကြိုက်ဇာတ်လမ်း"
STYLE_ACTION = "🔥 အက်ရှင်စကားပြော"
STYLE_EXPLAIN = "🎙️ ရှင်းပြစကားပြော"

STYLE_LIST = [
    STYLE_MOVIE, STYLE_CASUAL, STYLE_POLITE, STYLE_RECAP,
    STYLE_YOUTH, STYLE_ROMANCE, STYLE_ACTION, STYLE_EXPLAIN
]

STYLE_HINTS = {
    STYLE_MOVIE: (
        "**ရုပ်ရှင်စကားပြော** - ဇာတ်ကောင်တွေ ပြောနေသလို သဘာဝကျကျ၊ "
        "ပြောသူတွေရဲ့ ဆက်ဆံရေးနဲ့ ခံစားချက်ကို လိုက်ပြီး ရေးပေးမယ်။"
    ),
    STYLE_CASUAL: (
        "**ပုံမှန်စကားပြော** - သူငယ်ချင်းချင်း နေ့စဉ်ပြောသလို "
        "ရိုးရိုး၊ တိုတိုနဲ့ ရင်းရင်းနှီးနှီး။"
    ),
    STYLE_POLITE: (
        "**ယဉ်ကျေးစကားပြော** - လူကြီးသူမ၊ သူစိမ်းနဲ့ ပြောသလို "
        "ရိုသေလေးစားတဲ့ နှုတ်ဆက်ပုံ (ပါတယ်၊ ခင်ဗျာ၊ ရှင်)။"
    ),
    STYLE_RECAP: (
        "**ဇာတ်လမ်းပြော** - ရုပ်ရှင်အကျဉ်းချုပ် ဇာတ်ကြောင်းပြောသူလို "
        "စိတ်ဝင်စားဖို့ကောင်းတဲ့ ပုံပြင်ပြောသံနဲ့။"
    ),
    STYLE_YOUTH: (
        "**လူငယ်စကားပြော** - TikTok / chat မှာ လူငယ်တွေ သုံးတဲ့ "
        "ပေါ့ပါးပြီး ခေတ်ဆန်တဲ့ စကားပြော (ရိုင်းတာ မပါဘူး)။"
    ),
    STYLE_ROMANCE: (
        "**ချစ်ကြိုက်ဇာတ်လမ်း** - ပျော့ပျောင်း နူးညံ့ပြီး ခံစားချက်ပါတဲ့ "
        "အချစ်ဇာတ်လမ်း ဒိုင်ယာလော့ဂ်။"
    ),
    STYLE_ACTION: (
        "**အက်ရှင်စကားပြော** - တင်းမာ၊ တိုတို၊ အားပါတဲ့ "
        "အက်ရှင် / ရာဇဝတ်ဇာတ်လမ်း ဒိုင်ယာလော့ဂ်။"
    ),
    STYLE_EXPLAIN: (
        "**ရှင်းပြစကားပြော** - vlog၊ documentary၊ သင်ခန်းစာ ဗီဒီယိုလို "
        "ရှင်းလင်းပြီး ချစ်စဖွယ် ရှင်းပြတဲ့ ပုံစံ။"
    ),
}

STYLE_RULES = {
    STYLE_MOVIE: (
        "Write like natural Burmese MOVIE / DRAMA DIALOGUE, the way "
        "characters actually talk on screen. Match each line's emotion and "
        "the relationship between speakers: rough or casual speech between "
        "friends, rivals and enemies (ငါ၊ နင်၊ မင်း၊ ကွာ၊ ဟေ့၊ ဟာ၊ ဟဲ့), "
        "warmer or more polite speech toward elders and strangers "
        "(ကျွန်တော်၊ ကျွန်မ၊ ခင်ဗျား၊ ရှင်၊ ပါတယ်၊ ပါဗျာ). Use colloquial "
        "endings, particles and natural interjections (တယ်၊ တာ၊ ပေါ့၊ လေ၊ "
        "နော်၊ ဟ၊ ကွာ၊ ဗျာ၊ လား၊ ပါလား၊ အော်၊ ဟာ). Keep lines short, "
        "punchy and expressive so they read well as subtitles over a scene. "
        "When the speaker or relationship is unclear, use neutral spoken "
        "forms, and keep the same pronouns for the same people. NEVER use "
        "literary written forms such as သည်၊ ၏၊ ၍၊ သော၊ ဖြစ်သည်၊ ပါသည်."
    ),
    STYLE_CASUAL: (
        "Write in everyday CASUAL SPOKEN Burmese, exactly how friends talk "
        "in real life. Use colloquial endings such as တယ်၊ ပါတယ်၊ တာ၊ လား၊ "
        "နော်၊ ဟ၊ ပေါ့၊ လေ၊ ဗျ. NEVER use formal or literary written "
        "forms such as သည်၊ ၏၊ ၍၊ သော၊ ဖြစ်သည်၊ ပါသည်. Keep each line short "
        "and natural, like real dialogue."
    ),
    STYLE_POLITE: (
        "Write in POLITE SPOKEN Burmese as used in respectful everyday "
        "conversation (ပါတယ်၊ ပါဘူး၊ ခင်ဗျာ/ရှင် when someone addresses another "
        "person politely). It must still sound spoken, not literary: avoid "
        "သည်၊ ၏၊ ၍၊ သော."
    ),
    STYLE_RECAP: (
        "Write like a lively Burmese movie-recap narrator telling the story "
        "to viewers, in a spoken storytelling tone (…တယ်၊ …ခဲ့တယ်၊ …လိုက်တယ်၊ "
        "…လေ). Engaging and natural, but never formal or literary: avoid "
        "သည်၊ ၏၊ ၍၊ သော."
    )
}

STYLE_RULES.update({
    STYLE_YOUTH: (
        "Write in trendy YOUNG-PEOPLE Burmese slang, the way teens and "
        "twenty-somethings chat with friends and talk in TikTok videos "
        "(ဟေ့ကောင်၊ ဟာ၊ ကွာ၊ ဟုတ်ပီ၊ တကယ်လားဟ၊ ဟယ်၊ အရမ်းကောင်းတာပဲ၊ "
        "ပေါ့လေ). Playful, light and energetic, but NOT vulgar: no "
        "profanity. NEVER use literary written forms such as သည်၊ ၏၊ ၍၊ "
        "သော၊ ဖြစ်သည်၊ ပါသည်."
    ),
    STYLE_ROMANCE: (
        "Write like Burmese ROMANTIC DRAMA dialogue: soft, tender and "
        "emotional. Use affectionate, gentle address that fits the "
        "relationship (ကိုယ်၊ ကျွန်မ၊ ရှင်၊ မောင်၊ အစ်ကို၊ ချစ်လေး) and soft "
        "spoken particles (နော်၊ ပါ၊ လေ၊ ဟင်း၊ ဟုတ်လား). Let hurt, longing "
        "and joy come through the wording. Keep lines short enough to "
        "read as subtitles. NEVER use literary forms such as သည်၊ ၏၊ ၍၊ "
        "သော၊ ဖြစ်သည်၊ ပါသည်."
    ),
    STYLE_ACTION: (
        "Write like Burmese ACTION / CRIME movie dialogue: tough, blunt, "
        "tense and punchy. Very short sentences and commands "
        "(ငါ၊ မင်း၊ ကွာ၊ ဟေ့၊ ထွက်သွား၊ မလုပ်နဲ့၊ မြန်မြန်လုပ်). Threats, "
        "urgency and attitude should come through, but avoid heavy "
        "profanity. NEVER use literary forms such as သည်၊ ၏၊ ၍၊ သော၊ "
        "ဖြစ်သည်၊ ပါသည်."
    ),
    STYLE_EXPLAIN: (
        "Write like a friendly Burmese VLOG / DOCUMENTARY / TUTORIAL "
        "narrator explaining something clearly to viewers: clear, "
        "informative and warm, in spoken form (…ပါတယ်၊ …တယ်၊ …ပေါ့၊ …နော်၊ "
        "…ရအောင်). Keep terms accurate and easy to follow. NEVER use "
        "literary forms such as သည်၊ ၏၊ ၍၊ သော၊ ဖြစ်သည်၊ ပါသည်."
    )
})


def _style_instructions(style, glossary):
    rules = STYLE_RULES.get(style, STYLE_RULES[STYLE_CASUAL])

    text = (
        rules
        + " Write character names, places and titles in Myanmar script "
        "(transliterate by sound) and spell each name the same way every "
        "time; do not leave pinyin or Latin letters unless it is a brand "
        "or abbreviation. The lines are consecutive pieces of one continuous "
        "video and a sentence may continue across lines, so translate each "
        "piece so that, read one after another, the subtitles flow naturally."
    )

    glossary = (glossary or "").strip()

    if glossary:
        text += (
            "\nAlways use these fixed translations for names and terms "
            "(one per line):\n" + glossary
        )

    return text


def _gemini_chunk(texts, src_name, api_key, models, style_text):
    """Translate a chunk. Splits recursively if the output is malformed."""
    import json

    cache_key = (tuple(texts), style_text)
    if cache_key in CHUNK_CACHE:
        return CHUNK_CACHE[cache_key]

    prompt = (
        "You are a professional subtitle translator. Translate each subtitle "
        f"line from {src_name} into Myanmar (Burmese, Unicode script).\n"
        + style_text + "\n"
        "Do not merge, split, add or remove lines. Keep numbers and facts "
        "accurate.\n"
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
            CHUNK_CACHE[cache_key] = result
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
        _gemini_chunk(texts[:mid], src_name, api_key, models, style_text)
        + _gemini_chunk(texts[mid:], src_name, api_key, models, style_text)
    )


def translate_gemini(
    texts, lang_code, api_key, model_spec, style, glossary, progress
):
    src_name = GEMINI_LANG_NAMES.get(lang_code, "the source language")
    style_text = _style_instructions(style, glossary)

    started = time.time()

    progress(0.03, desc="သုံးလို့ရတဲ့ Gemini မော်ဒယ်တွေကို ရှာနေပါတယ်...")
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
        out = _gemini_chunk(chunk, src_name, api_key, models, style_text)
        print(
            f"Gemini chunk {index + 1}/{len(chunks)} finished in "
            f"{time.time() - t:.1f}s (model: {gemini_state['used']})"
        )
        return out

    results = []

    # 2 chunks at the same time (results stay in order)
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i, out in enumerate(pool.map(work, enumerate(chunks)), 1):
            results.extend(out)
            progress(
                0.05 + 0.85 * i / len(chunks),
                desc=f"Gemini နဲ့ ဘာသာပြန်နေပါတယ်: အပိုင်း {i}/{len(chunks)}"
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
        "### ❌ မြန်မာဘာသာပြန်မှု မအောင်မြင်ပါ\n" + msg,
        gr.skip()
    )


def translate_srt(
    srt_text,
    base_name,
    lang_code,
    bilingual,
    api_key="",
    gemini_model="auto",
    style=STYLE_MOVIE,
    glossary="",
    progress=gr.Progress()
):
    if not srt_text or not srt_text.strip():
        return _mm_fail("စာတန်းကို အရင်ထုတ်ပါ (သို့မဟုတ် SRT စာသားကို ကူးထည့်ပါ)။")

    cues = parse_srt(srt_text)

    if not cues:
        return _mm_fail("SRT စာသားထဲက စာတန်းတွေကို ဖတ်မရပါ။")

    texts = [c["text"] for c in cues]

    t_start = time.time()

    try:
        progress(0.02, desc="ဘာသာပြန်ခြင်း စတင်နေပါတယ်...")

        key = (api_key or os.environ.get("GEMINI_API_KEY", "")).strip()

        if not key:
            raise RuntimeError("Gemini API Key ကို ထည့်ပေးပါ။")

        translated = translate_gemini(
            texts, lang_code, key,
            (gemini_model or "auto").strip(),
            style, glossary, progress
        )

        mm_srt = build_srt(cues, translated, bilingual)

        path = write_srt(mm_srt, (base_name or "subtitle") + "_myanmar")

    except Exception as error:
        traceback.print_exc()
        return _mm_fail(getattr(error, "message", None) or str(error))

    progress(1.0, desc="ဘာသာပြန်ပြီးပါပြီ!")

    model_label = gemini_state["used"] or "Gemini"

    status_md = (
        "### ✅ မြန်မာဘာသာပြန်ပြီးပါပြီ!\n"
        f"- **ဘာသာပြန်တဲ့ စာတန်း:** {len(cues)} ကြောင်း\n"
        f"- **မော်ဒယ်:** `{model_label}`\n"
        f"- **စကားပြောစတိုင်:** {style}\n"
        f"- **ကြာချိန်:** {time.time() - t_start:.0f} စက္ကန့်\n"
        f"- **နှစ်ဘာသာ SRT:** {'ဟုတ်ကဲ့' if bilingual else 'မဟုတ်ပါ'}\n"
        f"- **ဖိုင်:** `{os.path.basename(path)}`"
    )

    return (
        gr.DownloadButton(
            label="⬇️  မြန်မာ SRT ဒေါင်းလုဒ်လုပ်မယ်",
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
    bilingual,
    api_key="",
    gemini_model="auto",
    style=STYLE_MOVIE,
    glossary="",
    progress=gr.Progress()
):
    """Runs right after generation when 'auto translate' is ticked."""
    if not auto_flag:
        return gr.skip(), gr.skip(), gr.skip(), gr.skip()

    if not (api_key or os.environ.get("GEMINI_API_KEY", "")).strip():
        return (
            gr.skip(),
            gr.skip(),
            "⚠️ ဘယ်ဘက်မှာ **Gemini API Key** ထည့်ပြီး "
            "**မြန်မာလို ဘာသာပြန်မယ်** ကို နှိပ်ပါ။",
            gr.skip()
        )

    return translate_srt(
        srt_text, base_name, lang_code, bilingual,
        api_key, gemini_model, style, glossary, progress
    )


# ================================================================
# 8. WEBSITE INTERFACE
# ================================================================

print("\n[6/9] Building website interface...")

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Noto+Sans+Myanmar:wght@400;500;600;700&family=Noto+Sans+SC:wght@400;600&family=Inter:wght@400;600;800&display=swap');

:root {
    --mm-grad: linear-gradient(135deg, #6366f1 0%, #a855f7 55%, #ec4899 100%);
    --mm-green: linear-gradient(135deg, #10b981, #059669);
}

body, .gradio-container, .gradio-container * {
    font-family: 'Noto Sans Myanmar', 'Inter', 'Noto Sans SC', sans-serif;
}

/* Myanmar script has tall stacked marks: give it room so nothing is clipped */
.gradio-container { line-height: 1.9; max-width: 1200px !important; margin: auto !important; }
.gradio-container p, .gradio-container li,
.gradio-container label span, .gradio-container button,
.gradio-container .prose { line-height: 1.95 !important; }

footer { display: none !important; }

/* ---------- HERO ---------- */
#hero {
    position: relative;
    overflow: hidden;
    background: linear-gradient(135deg, #0f172a, #1e1b4b 50%, #312e81);
    border-radius: 28px;
    padding: 46px 26px 38px;
    text-align: center;
    color: #fff;
    box-shadow: 0 24px 60px rgba(49,46,129,.40);
    margin-bottom: 20px;
}
#hero::before, #hero::after {
    content: "";
    position: absolute;
    border-radius: 50%;
    filter: blur(60px);
    opacity: .55;
    animation: floaty 9s ease-in-out infinite alternate;
}
#hero::before { width: 320px; height: 320px; left: -80px; top: -90px; background: #a855f7; }
#hero::after  { width: 300px; height: 300px; right: -70px; bottom: -110px; background: #38bdf8; animation-delay: -4s; }
@keyframes floaty { from { transform: translate(0,0) scale(1); } to { transform: translate(30px,20px) scale(1.15); } }

#hero > * { position: relative; z-index: 1; }
#hero .logo {
    font-size: 46px;
    display: inline-block;
    background: rgba(255,255,255,.12);
    border: 1px solid rgba(255,255,255,.25);
    border-radius: 22px;
    padding: 6px 18px;
    margin-bottom: 12px;
    backdrop-filter: blur(8px);
}
#hero h1 { margin: 0 0 8px 0; font-size: 34px; font-weight: 700; line-height: 1.6; color: #fff; }
#hero p { margin: 4px 0; opacity: .88; font-size: 15.5px; color: #fff; }
.badges { margin-top: 18px; display: flex; gap: 8px; justify-content: center; flex-wrap: wrap; }
.badge {
    background: rgba(255,255,255,.14);
    border: 1px solid rgba(255,255,255,.28);
    padding: 4px 14px;
    border-radius: 999px;
    font-size: 13px;
    font-weight: 600;
    backdrop-filter: blur(6px);
    color: #fff;
}

/* ---------- CARDS ---------- */
.card {
    border: 1px solid var(--border-color-primary) !important;
    border-radius: 22px !important;
    padding: 20px !important;
    background: var(--background-fill-primary) !important;
    box-shadow: 0 8px 28px rgba(15,23,42,.07);
    transition: box-shadow .2s ease, transform .2s ease;
}
.card:hover { box-shadow: 0 12px 34px rgba(99,102,241,.16); }

.card-title {
    display: flex;
    align-items: center;
    gap: 10px;
    font-size: 18px;
    font-weight: 700;
    margin-bottom: 8px;
}
.step-no {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    min-width: 34px;
    height: 34px;
    border-radius: 12px;
    background: var(--mm-grad);
    color: #fff;
    font-size: 16px;
    font-weight: 700;
    box-shadow: 0 6px 14px rgba(139,92,246,.35);
}
.card-sub { font-size: 13.5px; opacity: .7; margin: -2px 0 8px 44px; }

/* ---------- SPEAKING STYLE PICKER ---------- */
#style-radio .wrap {
    display: grid !important;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 10px;
}
#style-radio label {
    border: 1.5px solid var(--border-color-primary) !important;
    border-radius: 16px !important;
    padding: 10px 14px !important;
    cursor: pointer;
    background: var(--background-fill-secondary) !important;
    transition: transform .15s ease, border-color .15s ease, box-shadow .15s ease;
}
#style-radio label:hover { transform: translateY(-2px); border-color: #a855f7 !important; }
#style-radio label.selected {
    background: linear-gradient(135deg, rgba(99,102,241,.18), rgba(236,72,153,.16)) !important;
    border-color: #8b5cf6 !important;
    box-shadow: 0 8px 20px rgba(139,92,246,.28);
}
#style-radio input[type=radio] { display: none !important; }
#style-radio label span { font-weight: 600; font-size: 15px; }
@media (max-width: 640px) { #style-radio .wrap { grid-template-columns: 1fr; } }

#style-hint {
    border-left: 4px solid #8b5cf6;
    background: rgba(139,92,246,.09);
    border-radius: 0 14px 14px 0;
    padding: 6px 14px;
    margin-top: 6px;
}
#style-hint p { margin: 4px 0; font-size: 14.5px; }

/* ---------- BUTTONS ---------- */
#generate {
    height: 62px;
    font-size: 19px;
    font-weight: 700;
    border-radius: 16px !important;
    background: var(--mm-grad) !important;
    border: none !important;
    color: #fff !important;
    box-shadow: 0 12px 28px rgba(139,92,246,.45);
    transition: transform .15s ease, box-shadow .15s ease;
}
#generate:hover { transform: translateY(-2px); box-shadow: 0 16px 34px rgba(139,92,246,.6); }

#translate-btn {
    border-radius: 14px !important;
    font-weight: 700;
    border: 1.5px solid #8b5cf6 !important;
    color: #7c3aed !important;
}

#download, #download-edit, #download-mm {
    height: 58px;
    font-size: 18px;
    font-weight: 700;
    border-radius: 16px !important;
    background: var(--mm-green) !important;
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
    font-family: 'Noto Sans Myanmar', 'Noto Sans SC', ui-monospace, monospace !important;
    font-size: 14.5px !important;
    line-height: 1.9 !important;
    border-radius: 14px !important;
}

#verify-btn {
    border-radius: 14px !important;
    font-weight: 700;
    background: var(--mm-grad) !important;
    border: none !important;
    color: #fff !important;
    box-shadow: 0 8px 20px rgba(139,92,246,.4);
}
#key-card { border: 2px solid #8b5cf6 !important; }
#key-status p { font-size: 15px; margin: 6px 0 0; }

/* ================= MOBILE FIRST TUNING ================= */

/* iOS zooms in on inputs under 16px: keep every field at 16px */
.gradio-container input, .gradio-container textarea, .gradio-container select {
    font-size: 16px !important;
}
/* comfortable tap targets everywhere */
.gradio-container button, .gradio-container label { min-height: 46px; }
#download, #download-edit, #download-mm, #generate, #verify-btn, #translate-btn {
    width: 100% !important;
}
.badges { flex-wrap: wrap; }

@media (max-width: 768px) {
    .gradio-container { padding: 8px !important; }

    /* everything stacks in one column, full width */
    .gradio-container .row { flex-direction: column !important; gap: 10px !important; }
    .gradio-container .row > * { min-width: 100% !important; width: 100% !important; }

    #hero { padding: 26px 16px 22px; border-radius: 22px; margin-bottom: 14px; }
    #hero::before { width: 180px; height: 180px; filter: blur(44px); }
    #hero::after  { width: 170px; height: 170px; filter: blur(44px); }
    #hero .logo { font-size: 34px; padding: 4px 14px; border-radius: 18px; }
    #hero h1 { font-size: 23px; line-height: 1.7; }
    #hero p { font-size: 14px; }
    .badges { gap: 6px; margin-top: 12px; }
    .badge { font-size: 12px; padding: 2px 10px; }

    .card { padding: 14px !important; border-radius: 18px !important; }
    .card-title { font-size: 16.5px; gap: 8px; }
    .step-no { min-width: 30px; height: 30px; border-radius: 10px; font-size: 14px; }
    .card-sub { margin-left: 0; font-size: 13px; }

    /* style picker: two compact cards per row */
    #style-radio .wrap { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
    #style-radio label { padding: 10px 8px !important; justify-content: center; text-align: center; }
    #style-radio label span { font-size: 14px; }

    /* shorter text boxes so the page does not become endless */
    #preview textarea, #mm-preview textarea {
        height: 260px !important;
        max-height: 260px !important;
        font-size: 15px !important;
    }

    /* main action button stays within thumb reach */
    #generate {
        position: sticky;
        bottom: calc(10px + env(safe-area-inset-bottom, 0px));
        z-index: 50;
        height: 60px;
        font-size: 18px;
    }

    #footer-note { font-size: 12px; padding-bottom: 70px; }
}

@media (max-width: 360px) {
    #style-radio .wrap { grid-template-columns: 1fr; }
    #hero h1 { font-size: 21px; }
}

/* no hover jumps on touch screens */
@media (hover: none) {
    #generate:hover, #download:hover, #download-edit:hover, #download-mm:hover,
    #style-radio label:hover, .card:hover { transform: none; }
}

@media (prefers-reduced-motion: reduce) {
    #hero::before, #hero::after { animation: none; }
}

#footer-note { text-align: center; opacity: .6; font-size: 13.5px; margin-top: 14px; }
"""

# Gradio's built-in English texts (upload box etc.) -> Myanmar
JS_MM = """
() => {
  const MAP = {
    "Drop File Here": "ဖိုင်ကို ဒီနေရာမှာ ချပါ",
    "Click to Upload": "နှိပ်ပြီး ဖိုင်ရွေးပါ",
    "- or -": "- သို့မဟုတ် -",
    "Error": "အမှား",
    "Processing": "လုပ်ဆောင်နေပါတယ်",
    "processing": "လုပ်ဆောင်နေပါတယ်"
  };
  const swap = (root) => {
    try {
      const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
      let node;
      while ((node = walker.nextNode())) {
        const t = node.nodeValue.trim();
        if (MAP[t]) node.nodeValue = node.nodeValue.replace(t, MAP[t]);
      }
    } catch (e) {}
  };
  swap(document.body);
  new MutationObserver(() => swap(document.body))
    .observe(document.body, { childList: true, subtree: true });
}
"""

theme = gr.themes.Soft(
    primary_hue="violet",
    secondary_hue="indigo",
    neutral_hue="slate",
    radius_size=gr.themes.sizes.radius_lg
)


def show_style_hint(style_name):
    return STYLE_HINTS.get(style_name, "")



def verify_key(key):
    """Check the Gemini key. Unlock the app only if the key is valid."""
    key = (key or "").strip()

    locked = (
        gr.update(visible=False),
        False
    )

    if not key:
        return (
            *locked,
            "🔒 Gemini API Key ကို အရင်ထည့်ပေးပါ။ မထည့်ရင် ဆက်မသုံးနိုင်ပါဘူး။"
        )

    try:
        models = list_gemini_models(key)
    except RuntimeError as error:
        return (*locked, "❌ " + str(error))
    except Exception as error:
        return (*locked, "❌ Key ကို စစ်လို့မရပါ: " + str(error))

    if not models:
        return (
            *locked,
            "❌ Key ကို အတည်မပြုနိုင်ပါ။ Key မှန်မမှန် (သို့) အင်တာနက်ကို "
            "စစ်ပြီး ထပ်ကြိုးစားပါ။"
        )

    return (
        gr.update(visible=True),
        True,
        f"✅ Key မှန်ပါတယ်။ သုံးလို့ရတဲ့ မော်ဒယ် {len(models)} ခု တွေ့ပါတယ်။ "
        "အောက်မှာ ဆက်လုပ်နိုင်ပါပြီ။"
    )


def relock_on_change(key):
    """Editing the key locks the app again until it is verified."""
    return (
        gr.update(visible=False),
        False,
        "🔒 Key ပြောင်းလိုက်လို့ ပြန်အတည်ပြုပေးပါ။"
    )


def step_title(number, text):
    return (
        '<div class="card-title">'
        f'<span class="step-no">{number}</span><span>{text}</span>'
        '</div>'
    )


with gr.Blocks(
    title="တရုတ်စာတန်းထိုး စတူဒီယို",
    theme=theme,
    css=CSS,
    js=JS_MM
) as app:

    base_name_state = gr.State("")
    lang_state = gr.State("zh")

    gr.HTML("""
    <div id="hero">
        <div class="logo">🎬</div>
        <h1>တရုတ်စာတန်းထိုး စတူဒီယို</h1>
        <p>အသံကို AI နဲ့ စာတန်းထိုး SRT ဖိုင်အဖြစ် ပြောင်းပေးပြီး</p>
        <p>မြန်မာလို ကြိုက်တဲ့ စကားပြောစတိုင်နဲ့ ဘာသာပြန်ပေးပါတယ်</p>
        <div class="badges">
            <span class="badge">⚡ Whisper Large-v3</span>
            <span class="badge">🖥️ Tesla T4 GPU</span>
            <span class="badge">🇲🇲 မြန်မာဘာသာပြန်</span>
            <span class="badge">🎭 စကားပြောစတိုင် ရွေးလို့ရ</span>
            <span class="badge">🇨🇳 简体 / 繁體</span>
        </div>
    </div>
    """)

    with gr.Group(elem_classes="card", elem_id="key-card"):
        gr.HTML(step_title("၁", "Gemini API Key ထည့်ပါ 🔑"))
        gr.HTML(
            '<div class="card-sub">'
            'Key မထည့်ရသေးရင် အောက်က အလုပ်တွေ မလုပ်နိုင်သေးပါဘူး။ '
            'Key ကို <b>aistudio.google.com</b> မှာ အခမဲ့ ယူနိုင်ပါတယ်။'
            '</div>'
        )
        with gr.Row():
            gemini_key = gr.Textbox(
                label="Gemini API Key",
                type="password",
                placeholder="Key ကို ဒီမှာ ထည့်ပါ",
                scale=5
            )
            verify_button = gr.Button(
                "🔓  အတည်ပြုပြီး စတင်မယ်",
                variant="primary",
                elem_id="verify-btn",
                scale=2
            )
        key_status = gr.Markdown(
            "🔒 Gemini API Key ထည့်ပြီး **အတည်ပြုပြီး စတင်မယ်** ကို နှိပ်ပါ။",
            elem_id="key-status"
        )

    key_ok = gr.State(False)

    main_area = gr.Column(visible=False)
    with main_area:
        with gr.Row(equal_height=False):

            # -------------------- LEFT : INPUT --------------------
            with gr.Column(scale=5):

                with gr.Group(elem_classes="card"):
                    gr.HTML(step_title("၂", "အသံ / ဗီဒီယို ဖိုင်တင်ပါ"))
                    upload = gr.File(
                        label="MP3 · WAV · M4A · MP4 · WEBM",
                        file_types=[
                            ".mp3", ".wav", ".m4a", ".mp4",
                            ".mpeg", ".mpga", ".webm"
                        ],
                        type="filepath"
                    )

                with gr.Group(elem_classes="card"):
                    gr.HTML(step_title("၃", "ဘာသာစကား"))
                    with gr.Row():
                        language = gr.Dropdown(
                            choices=[
                                ("🇨🇳 တရုတ် (မန်ဒရင်း)", "Chinese (Mandarin)"),
                                ("🔍 အလိုအလျောက် ရှာမယ်", "Auto Detect"),
                                ("🇬🇧 အင်္ဂလိပ်", "English"),
                                ("🇹🇭 ထိုင်း", "Thai"),
                                ("🇯🇵 ဂျပန်", "Japanese"),
                                ("🇰🇷 ကိုရီးယား", "Korean")
                            ],
                            value="Chinese (Mandarin)",
                            label="ပြောထားတဲ့ ဘာသာစကား"
                        )
                        script = gr.Dropdown(
                            choices=[
                                ("简体 (ရိုးရှင်းသော တရုတ်စာ)", "Simplified Chinese"),
                                ("繁體 (ရိုးရာ တရုတ်စာ)", "Traditional Chinese")
                            ],
                            value="Simplified Chinese",
                            label="စာတန်း စာလုံးပုံစံ"
                        )

                with gr.Group(elem_classes="card"):
                    gr.HTML(step_title("၄", "စာတန်းထိုး ဆက်တင် (TikTok ပုံစံ)"))
                    max_chars = gr.Slider(
                        10, 50, value=25, step=1,
                        label="စာတန်းတစ်ကြောင်းမှာ အများဆုံး စာလုံးရေ"
                    )
                    max_duration = gr.Slider(
                        1, 5, value=2.5, step=0.1,
                        label="စာတန်းတစ်ကြောင်း အများဆုံး ကြာချိန် (စက္ကန့်)"
                    )
                    pause = gr.Slider(
                        0.2, 1.5, value=0.35, step=0.05,
                        label="ရပ်နားချိန်ကို ခွဲခြားမယ့် တန်ဖိုး (စက္ကန့်)"
                    )
                    beam_size = gr.Slider(
                        1, 10, value=5, step=1,
                        label="အသံသိရှိမှု အတိအကျအဆင့် (Beam size)"
                    )

                with gr.Group(elem_classes="card"):
                    gr.HTML(step_title("၅", "စကားပြောစတိုင် ရွေးပါ 🎭"))
                    gr.HTML(
                        '<div class="card-sub">'
                        'မြန်မာဘာသာပြန်တဲ့အခါ ဘယ်လိုပြောပုံ ပြောနည်းနဲ့ ရေးစေချင်လဲ ရွေးပါ'
                        '</div>'
                    )
                    style = gr.Radio(
                        choices=STYLE_LIST,
                        value=STYLE_MOVIE,
                        label="စကားပြောစတိုင်",
                        elem_id="style-radio"
                    )
                    style_hint = gr.Markdown(
                        STYLE_HINTS[STYLE_MOVIE],
                        elem_id="style-hint"
                    )

                with gr.Group(elem_classes="card"):
                    gr.HTML(step_title("၆", "မြန်မာဘာသာပြန် ဆက်တင် 🇲🇲"))
                    auto_translate = gr.Checkbox(
                        value=True,
                        label="စာတန်းထုတ်ပြီးတာနဲ့ မြန်မာလို အလိုအလျောက် ဘာသာပြန်မယ်"
                    )
                    gemini_model = gr.Textbox(
                        label="Gemini မော်ဒယ် (auto = ရနိုင်တဲ့ မော်ဒယ်တွေကို တစ်ခုချင်း စမ်းမယ်)",
                        value="auto",
                        info="သို့မဟုတ် မော်ဒယ်နာမည်တွေကို ကော်မာခြား ရိုက်ထည့်နိုင်ပါတယ်။ ဥပမာ - gemini-2.5-flash, gemini-2.5-flash-lite"
                    )
                    glossary = gr.Textbox(
                        label="နာမည် / ဝေါဟာရ (မထည့်လည်းရ၊ တစ်ကြောင်းကို တစ်ခု)",
                        lines=3,
                        placeholder="陈 = ချန်း\n尚 = ရှန်း"
                    )
                    bilingual = gr.Checkbox(
                        value=False,
                        label="နှစ်ဘာသာ SRT (မြန်မာ + မူရင်းစာသား)"
                    )

                generate_button = gr.Button(
                    "🚀  စတင်ထုတ်လုပ်မယ်",
                    variant="primary",
                    elem_id="generate"
                )

            # -------------------- RIGHT : RESULT --------------------
            with gr.Column(scale=6):

                with gr.Group(elem_classes="card"):
                    gr.HTML(step_title("📊", "ရလဒ်"))

                    status = gr.Markdown(
                        "ဖိုင်တင်ပြီး **စတင်ထုတ်လုပ်မယ်** ကို နှိပ်ပါ။"
                    )

                    download_btn = gr.DownloadButton(
                        "⬇️  SRT ဖိုင် ဒေါင်းလုဒ်လုပ်မယ်",
                        visible=False,
                        elem_id="download"
                    )

                with gr.Group(elem_classes="card"):
                    gr.HTML(step_title("📝", "စာတန်းစာသား (ပြင်လို့ရတယ်)"))

                    preview = gr.Textbox(
                        label="SRT အကြောင်းအရာ",
                        lines=20,
                        max_lines=20,
                        interactive=True,
                        show_copy_button=True,
                        elem_id="preview",
                        placeholder="စာတန်းတွေ ဒီမှာ ပေါ်လာပါမယ်..."
                    )

                    gr.Markdown(
                        "💡 အပေါ်က စာသားကို ကြိုက်သလို ပြင်ပြီး အောက်က ခလုတ်ကို "
                        "နှိပ်ရင် ပြင်ပြီးသား ဖိုင်ကို ဒေါင်းလုဒ်လုပ်လို့ရပါတယ်။"
                    )

                    save_button = gr.Button(
                        "💾  ပြင်ထားတာကို သိမ်းမယ်",
                        variant="secondary"
                    )

                    download_edit_btn = gr.DownloadButton(
                        "⬇️  ပြင်ပြီးသား SRT ဒေါင်းလုဒ်လုပ်မယ်",
                        visible=False,
                        elem_id="download-edit"
                    )

                with gr.Group(elem_classes="card"):
                    gr.HTML(step_title("🇲🇲", "မြန်မာ စာတန်းထိုး"))

                    mm_status = gr.Markdown(
                        "မြန်မာဘာသာပြန်ထားတာ ဒီမှာ ပေါ်လာပါမယ်။ "
                        "အပေါ်က စာသား (ပြင်ထားတာတွေ အပါအဝင်) ကို "
                        "အောက်ကခလုတ်နဲ့ ဘာသာပြန်လို့လည်း ရပါတယ်။"
                    )

                    translate_button = gr.Button(
                        "🌐  မြန်မာလို ဘာသာပြန်မယ်",
                        variant="secondary",
                        elem_id="translate-btn"
                    )

                    mm_download_btn = gr.DownloadButton(
                        "⬇️  မြန်မာ SRT ဒေါင်းလုဒ်လုပ်မယ်",
                        visible=False,
                        elem_id="download-mm"
                    )

                    mm_file = gr.File(
                        label="🇲🇲 မြန်မာ SRT ဖိုင် (ဖိုင်နာမည်ကို နှိပ်ပြီး ဒေါင်းလုဒ်လုပ်ပါ)",
                        interactive=False
                    )

                    mm_preview = gr.Textbox(
                        label="မြန်မာ SRT အကြောင်းအရာ",
                        lines=20,
                        max_lines=20,
                        interactive=True,
                        show_copy_button=True,
                        elem_id="mm-preview",
                        placeholder="မြန်မာ စာတန်းထိုး ဒီမှာ ပေါ်လာပါမယ်..."
                    )

    verify_button.click(
        fn=verify_key,
        inputs=[gemini_key],
        outputs=[main_area, key_ok, key_status]
    )

    gemini_key.submit(
        fn=verify_key,
        inputs=[gemini_key],
        outputs=[main_area, key_ok, key_status]
    )

    gemini_key.input(
        fn=relock_on_change,
        inputs=[gemini_key],
        outputs=[main_area, key_ok, key_status]
    )

    style.change(
        fn=show_style_hint,
        inputs=[style],
        outputs=[style_hint]
    )

    generate_button.click(
        fn=generate_subtitle,
        inputs=[
            upload, language, script,
            max_chars, max_duration, pause, beam_size, key_ok
        ],
        outputs=[download_btn, preview, status, base_name_state, lang_state],
        concurrency_limit=1
    ).success(
        fn=maybe_translate,
        inputs=[
            auto_translate, preview, base_name_state,
            lang_state, bilingual, gemini_key, gemini_model, style, glossary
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
            lang_state, bilingual, gemini_key, gemini_model, style, glossary
        ],
        outputs=[mm_download_btn, mm_preview, mm_status, mm_file],
        concurrency_limit=1
    )

    gr.HTML(
        '<div id="footer-note">'
        'Whisper Large-v3 · အသံပါဝင်မှု စစ်ဆေးခြင်း (VAD) · '
        'စကားလုံးအလိုက် အချိန်တိုင်းခြင်း · UTF-8 SRT'
        '</div>'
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
