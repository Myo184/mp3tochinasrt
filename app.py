# ================================================================
# CHINESE SUBTITLE STUDIO V4 - DOWNLOAD BUTTON + NEW UI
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
print("CHINESE SUBTITLE STUDIO V4")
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
            base_name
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
# 8. WEBSITE INTERFACE
# ================================================================

print("\n[6/9] Building website interface...")

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&family=Noto+Sans+SC:wght@400;600&display=swap');

body, .gradio-container {
    font-family: 'Inter', 'Noto Sans SC', sans-serif !important;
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
    font-family: 'Noto Sans SC', ui-monospace, monospace !important;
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
