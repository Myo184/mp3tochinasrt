# ================================================================
# CHINESE SUBTITLE STUDIO V5 - SHORT, SPEECH-TIMED CAPTIONS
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
import html
import math
import textwrap
import uuid
from pathlib import Path

print("=" * 65)
print("CHINESE SUBTITLE STUDIO V5")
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
    "opencc-python-reimplemented"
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


def build_captions(segments, normalize, compact, max_chars, max_duration,
                   pause_threshold, audio_duration):
    """Group timestamped words without spreading text across estimated times."""
    captions = []
    fallback_count = 0
    audio_end = round(audio_duration * 1000)
    max_span = round(max_duration * 1000)
    pause = round(pause_threshold * 1000)

    def emit(start, end, text):
        if captions:
            previous = captions[-1]
            if start <= previous["start"]:
                # Two groups with the same onset cannot be shown in sequence.
                previous["text"] += "\n" + text
                previous["end"] = max(previous["end"], end)
                return
            previous["end"] = min(previous["end"], start)
        captions.append({"start": start, "end": end, "text": text})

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
                emit(lower, upper, textwrap.fill(text, width=max_chars,
                                                break_long_words=compact))
                fallback_count += 1
            continue

        text = ""
        start = end = lower
        for word_start, word_end, piece in timed_words:
            separator = "" if compact or re.match(r"^[,.;:!?，。！？；、]", piece) else " "
            candidate = text + separator + piece if text else piece
            split = text and end > start and word_start > start and (
                word_start - end >= pause
                or len(candidate) > max_chars
                or word_end - start > max_span
                or re.search(r"[。！？!?；;]$", text)
            )
            if split and word_end > word_start:
                emit(start, end, textwrap.fill(text, width=max_chars,
                                               break_long_words=compact))
                text = ""
            if not text:
                start, end, text = word_start, word_end, piece
            else:
                text = candidate
                end = max(end, word_end)

        if text and end > start:
            emit(start, end, textwrap.fill(text, width=max_chars,
                                           break_long_words=compact))

    return captions, fallback_count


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
        raise gr.Error("အသံ သို့မဟုတ် ဗီဒီယိုဖိုင် အရင်တင်ပါ။")

    try:

        progress(0.02, desc="အသံဖိုင် ပြင်ဆင်နေသည်...")

        language_map = {
            "အလိုအလျောက် သိရှိရန်": None,
            "တရုတ် (မန်ဒရင်)": "zh",
            "အင်္ဂလိပ်": "en",
            "ထိုင်း": "th",
            "ဂျပန်": "ja",
            "ကိုရီးယား": "ko"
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

        detected_chinese = info.language in {"zh", "yue"}
        duration = info.duration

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
                progress(
                    min(0.90, 0.10 + max(0, fraction) * 0.80),
                    desc=f"စကားပြောသံ ဖမ်းယူနေသည် - {count}"
                )
                yield segment

        subtitles, fallback_count = build_captions(
            track_progress(), normalize, info.language in {"zh", "yue", "ja"},
            int(max_chars), max_duration, pause_threshold, duration,
        )

        if not subtitles:
            raise ValueError("ဖိုင်တွင် စကားပြောသံ မတွေ့ပါ။")

        # ------------------------------------------------------------
        # EXPORT SRT
        # ------------------------------------------------------------

        progress(0.94, desc="SRT ဖိုင် ဖန်တီးနေသည်...")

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

        status_md = (
            "### ✅ ပြီးစီးပါပြီ!\n"
            f"- **ဘာသာစကား:** `{info.language}` "
            f"({info.language_probability:.0%} ယုံကြည်မှု)\n"
            f"- **စာတန်းအရေအတွက်:** {len(subtitles)} ကြောင်း\n"
            f"- **ဖိုင်:** `{os.path.basename(output_path)}`\n"
            "- **AI မော်ဒယ်:** Whisper Large-v3 · Tesla T4"
        )

        if fallback_count:
            status_md += (
                f"\n- **အပိုဒ်အလိုက် ချိန်ထားသော စာတန်း:** {fallback_count} ကြောင်း "
                "(စကားလုံးတစ်လုံးချင်းစီ၏ အချိန် မရရှိသောနေရာများ)"
            )

        progress(1.0, desc="ပြီးစီးပါပြီ!")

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
    for key, name in [("cloudflare", "☁️ Cloudflare"), ("gradio", "⚡ Gradio")]:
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
            <span class="badge">⚡ Whisper Large-v3</span>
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
                max_chars = gr.Slider(
                    6, 50, value=12, step=1,
                    label="စာတန်းတစ်ခုလျှင် အများဆုံး စာလုံးရေ"
                )
                max_duration = gr.Slider(
                    1, 5, value=1.8, step=0.1,
                    label="စာတန်းတစ်ခု၏ အများဆုံးကြာချိန် (စက္ကန့်)"
                )
                pause = gr.Slider(
                    0.2, 1.5, value=0.25, step=0.05,
                    label="စကားရပ်နားချိန် (စက္ကန့်)"
                )
                beam_size = gr.Slider(
                    1, 10, value=5, step=1,
                    label="အသံဖမ်းယူမှု ရှာဖွေမှုအဆင့် (Beam size)"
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
        fn=generate_subtitle,
        inputs=[
            upload, language, script,
            max_chars, max_duration, pause, beam_size
        ],
        outputs=[download_btn, preview, status, base_name_state],
        concurrency_limit=1
    )

    save_button.click(
        fn=save_edited,
        inputs=[preview, base_name_state],
        outputs=[download_edit_btn]
    )

    gr.Markdown(
        "<center style='opacity:.6;font-size:13px;margin-top:10px'>"
        "Whisper Large-v3 · စကားပြောသံ ခွဲခြားမှု · "
        "စကားလုံးအလိုက် အချိန်မှတ်ချက် · UTF-8 SRT</center>"
    )


# ================================================================
# 9. START WEBSITE AND BOTH PUBLIC LINKS
# ================================================================
print("ဝဘ်ဆိုက် စတင်နေသည်...")
app.queue(default_concurrency_limit=1)
launch_options = dict(server_name="127.0.0.1", server_port=7860,
                      prevent_thread_lock=True, show_error=True,
                      allowed_paths=[OUTPUT_FOLDER], quiet=True)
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
    with open(log_path, "w") as log_file:
        cloudflare_process = subprocess.Popen([cloudflared_path, "tunnel", "--no-autoupdate", "--url", "http://127.0.0.1:7860"], stdout=log_file, stderr=subprocess.STDOUT)
    for attempt in range(60):
        time.sleep(2)
        logs = Path(log_path).read_text(errors="replace")
        match = re.search(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", logs)
        if match:
            links["cloudflare"] = match.group(0)
            break
        if cloudflare_process.poll() is not None:
            break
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
