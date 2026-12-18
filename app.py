import io
import os
import shutil
import subprocess
import tempfile
import time
import easyocr
import numpy as np
import pytesseract
import speech_recognition as sr
import streamlit as st
import torch
from docx import Document
from gtts import gTTS
from gtts.lang import tts_langs
from PIL import Image, ImageEnhance, ImageOps
from pypdf import PdfReader
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

MODEL_NAME = "facebook/nllb-200-distilled-600M"

LANG_CODES = {
    "Amharic": "amh_Ethi",
    "English": "eng_Latn",
}

OCR_ENGINE_OPTIONS = [
    "Amharic + English (Tesseract - amh+eng)",
    "Amharic (Tesseract - amh)",
    "English (EasyOCR)",
]

TESSERACT_LANG_MAP = {
    "Amharic + English (Tesseract - amh+eng)": "amh+eng",
    "Amharic (Tesseract - amh)": "amh",
}

st.set_page_config(
    page_title="University Notice Translator AI",
    page_icon="📜",
    layout="centered",
    initial_sidebar_state="collapsed",
)


@st.cache_resource(show_spinner="Loading NLLB-200 translation model...")
def load_translation_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
    model.to(device)
    model.eval()
    return tokenizer, model, device


@st.cache_resource(show_spinner="Initializing EasyOCR reader...")
def load_easyocr_reader():
    return easyocr.Reader(["en"], gpu=torch.cuda.is_available())


def split_long_line(line: str, max_chars: int = 600) -> list[str]:
    if len(line) <= max_chars:
        return [line]
    words = line.split()
    chunks, current = [], []
    current_len = 0
    for word in words:
        if current_len + len(word) + 1 > max_chars and current:
            chunks.append(" ".join(current))
            current = [word]
            current_len = len(word)
        else:
            current.append(word)
            current_len += len(word) + 1
    if current:
        chunks.append(" ".join(current))
    return chunks


def translate_notice(text: str, direction: str) -> str:
    if not text.strip():
        return ""

    if direction == "Amharic -> English":
        src_lang, tgt_lang = LANG_CODES["Amharic"], LANG_CODES["English"]
    else:
        src_lang, tgt_lang = LANG_CODES["English"], LANG_CODES["Amharic"]

    tokenizer, model, device = load_translation_model()
    tokenizer.src_lang = src_lang
    forced_bos_token_id = tokenizer.convert_tokens_to_ids(tgt_lang)

    translated_lines = []
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            translated_lines.append("")
            continue

        chunk_translations = []
        for chunk in split_long_line(stripped):
            inputs = tokenizer(
                chunk,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            ).to(device)
            with torch.no_grad():
                generated = model.generate(
                    **inputs,
                    forced_bos_token_id=forced_bos_token_id,
                    max_new_tokens=512,
                    num_beams=4,
                    early_stopping=True,
                )
            decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)[0]
            chunk_translations.append(decoded.strip())

        translated_lines.append(" ".join(chunk_translations))

    return "\n".join(translated_lines)


def preprocess_for_tesseract(pil_img: Image.Image) -> Image.Image:
    """Fix EXIF orientation, convert to grayscale, upscale small scans, and enhance contrast/sharpness."""
    img = ImageOps.exif_transpose(pil_img).convert("L")
    if img.width < 1200:
        scale = 1200 / img.width
        img = img.resize(
            (int(img.width * scale), int(img.height * scale)),
            Image.Resampling.LANCZOS,
        )
    img = ImageOps.autocontrast(img, cutoff=1)
    img = ImageEnhance.Contrast(img).enhance(1.5)
    img = ImageEnhance.Sharpness(img).enhance(1.5)
    return img


def check_tesseract_status(ocr_engine: str) -> tuple[bool, str]:
    """Verify Tesseract binary and required traineddata (amh/eng) are installed."""
    if ocr_engine not in TESSERACT_LANG_MAP:
        return True, ""

    lang_code = TESSERACT_LANG_MAP[ocr_engine]
    try:
        available_langs = set(pytesseract.get_languages(config=""))
    except pytesseract.TesseractNotFoundError:
        return False, (
            "Tesseract binary (`tesseract`) was not found on this system. "
            "Ensure `tesseract-ocr` and `tesseract-ocr-amh` are listed in `packages.txt` "
            "(or installed via `apt-get`) and redeploy/restart the app."
        )
    except Exception as exc:
        return False, f"Unable to query Tesseract languages: {exc}"

    missing = [part for part in lang_code.split("+") if part not in available_langs]
    if missing:
        return False, (
            f"Missing Tesseract traineddata for: {', '.join(missing)}. "
            "Ensure `tesseract-ocr-amh` is listed in `packages.txt` (or installed via `apt-get`) "
            "so `amh.traineddata` is available."
        )

    return True, ""


def extract_text_from_image(pil_img: Image.Image, ocr_engine: str) -> tuple[str, str]:
    if ocr_engine == "English (EasyOCR)":
        corrected_img = ImageOps.exif_transpose(pil_img).convert("RGB")
        reader = load_easyocr_reader()
        results = reader.readtext(np.array(corrected_img), detail=0, paragraph=True)
        return "\n".join(results).strip(), "EasyOCR (en)"

    ok, err_msg = check_tesseract_status(ocr_engine)
    if not ok:
        raise RuntimeError(err_msg)

    lang_code = TESSERACT_LANG_MAP[ocr_engine]
    processed_image = preprocess_for_tesseract(pil_img)
    extracted = pytesseract.image_to_string(processed_image, lang=lang_code)
    return extracted.strip(), f"Tesseract ({lang_code})"


def convert_audio_to_pcm_wav(audio_bytes: bytes, file_ext: str) -> bytes:
    """Convert uploaded or browser-recorded audio to 16 kHz mono PCM WAV for SpeechRecognition."""
    ext = (file_ext or "wav").lower().lstrip(".")
    ffmpeg_bin = shutil.which("ffmpeg")

    if not ffmpeg_bin:
        if ext == "wav":
            return audio_bytes
        raise RuntimeError(
            "`ffmpeg` is required to process non-WAV audio files (.mp3, .m4a, .ogg, .webm). "
            "Add `ffmpeg` to `packages.txt` or upload a PCM `.wav` file."
        )

    with tempfile.TemporaryDirectory() as tmpdir:
        input_path = os.path.join(tmpdir, f"input.{ext}")
        output_path = os.path.join(tmpdir, "converted.wav")
        with open(input_path, "wb") as f:
            f.write(audio_bytes)

        proc = subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-i",
                input_path,
                "-ac",
                "1",
                "-ar",
                "16000",
                "-sample_fmt",
                "s16",
                output_path,
            ],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0 or not os.path.exists(output_path):
            raise RuntimeError(
                f"Could not decode `.{ext}` audio file. Try another recording or `.wav`/`.mp3` file."
            )

        with open(output_path, "rb") as f:
            return f.read()


def transcribe_voice(audio_bytes: bytes, file_ext: str, speech_lang: str) -> str:
    wav_bytes = convert_audio_to_pcm_wav(audio_bytes, file_ext)
    recognizer = sr.Recognizer()
    with sr.AudioFile(io.BytesIO(wav_bytes)) as source:
        audio_data = recognizer.record(source)
    return recognizer.recognize_google(audio_data, language=speech_lang).strip()


def extract_text_from_document(uploaded_file) -> str:
    """Extract Amharic/English text from uploaded .txt, .docx, or .pdf files."""
    ext = os.path.splitext(uploaded_file.name)[1].lower().lstrip(".")
    raw_bytes = uploaded_file.getvalue()

    if ext == "txt":
        for encoding in ("utf-8-sig", "utf-8", "utf-16"):
            try:
                return raw_bytes.decode(encoding).strip()
            except UnicodeDecodeError:
                continue
        return raw_bytes.decode("latin-1", errors="replace").strip()

    if ext == "docx":
        doc = Document(io.BytesIO(raw_bytes))
        blocks = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(
                    cell.text.strip() for cell in row.cells if cell.text.strip()
                )
                if row_text:
                    blocks.append(row_text)
        return "\n".join(blocks).strip()

    if ext == "pdf":
        reader = PdfReader(io.BytesIO(raw_bytes))
        pages_text = []
        for page in reader.pages:
            page_txt = page.extract_text() or ""
            if page_txt.strip():
                pages_text.append(page_txt.strip())
        return "\n\n".join(pages_text).strip()

    raise ValueError(f"Unsupported document type: .{ext}")


@st.cache_data(show_spinner=False)
def synthesize_speech(text: str, target_lang: str) -> tuple[bytes | None, str | None]:
    if not text.strip():
        return None, None

    note = None
    chosen_lang = target_lang
    try:
        supported = tts_langs()
        if chosen_lang not in supported:
            note = (
                f"gTTS language '{chosen_lang}' is unavailable in this environment; "
                "falling back to English ('en')."
            )
            chosen_lang = "en"
    except Exception:
        pass

    for lang_try in ([chosen_lang, "en"] if chosen_lang != "en" else ["en"]):
        try:
            audio_fp = io.BytesIO()
            gTTS(text=text, lang=lang_try).write_to_fp(audio_fp)
            audio_fp.seek(0)
            if lang_try != target_lang and note is None:
                note = (
                    f"gTTS could not synthesize '{target_lang}'; "
                    f"used '{lang_try}' fallback."
                )
            return audio_fp.getvalue(), note
        except ValueError:
            continue
        except Exception as exc:
            return None, f"Could not generate audio: {exc}"

    return None, f"Text-to-speech is not supported for '{target_lang}'."


def sync_ocr_engine_with_direction() -> None:
    if st.session_state.get("direction") == "Amharic -> English":
        if st.session_state.get("ocr_engine") not in TESSERACT_LANG_MAP:
            st.session_state["ocr_engine"] = OCR_ENGINE_OPTIONS[0]
    else:
        st.session_state["ocr_engine"] = "English (EasyOCR)"


def reset_approval() -> None:
    st.session_state["staff_approved"] = False


def clear_translation_state() -> None:
    st.session_state["translated_text"] = ""
    st.session_state["draft_translation"] = ""
    st.session_state["translation_meta"] = ""
    st.session_state["staff_approved"] = False


def run_translation(notice_input: str, direction: str, device_label: str) -> None:
    start = time.time()
    with st.spinner("Translating with Meta NLLB-200..."):
        result = translate_notice(notice_input, direction)
    elapsed = time.time() - start
    st.session_state["translated_text"] = result
    st.session_state["draft_translation"] = result
    st.session_state["staff_approved"] = False
    st.session_state["translated_lang"] = (
        "en" if direction == "Amharic -> English" else "am"
    )
    st.session_state["translation_meta"] = (
        f"Translated in {elapsed:.2f}s using `{MODEL_NAME}` on {device_label}."
    )


def main():
    if "notice_text" not in st.session_state:
        st.session_state["notice_text"] = ""
    if "translated_text" not in st.session_state:
        st.session_state["translated_text"] = ""
    if "draft_translation" not in st.session_state:
        st.session_state["draft_translation"] = ""
    if "translated_lang" not in st.session_state:
        st.session_state["translated_lang"] = "en"
    if "translation_meta" not in st.session_state:
        st.session_state["translation_meta"] = ""
    if "staff_approved" not in st.session_state:
        st.session_state["staff_approved"] = False
    if "last_uploaded_doc" not in st.session_state:
        st.session_state["last_uploaded_doc"] = None

    device_label = "GPU (CUDA)" if torch.cuda.is_available() else "CPU"

    with st.container(border=True):
        st.title("📜 University Notice Translator AI")
        st.caption(
            f"Amharic ↔ English Campus Notice Translator (NLLB-200, Tesseract/EasyOCR & Voice) • Running on {device_label}"
        )

    direction = st.radio(
        "Translation Direction",
        options=["Amharic -> English", "English -> Amharic"],
        horizontal=True,
        key="direction",
        on_change=sync_ocr_engine_with_direction,
    )

    tab_ocr, tab_voice, tab_text = st.tabs(
        ["📷 Camera / Image OCR", "🎙️ Voice Input", "✍️ Text Input"]
    )

    with tab_ocr:
        ocr_engine = st.selectbox(
            "OCR Engine",
            options=OCR_ENGINE_OPTIONS,
            index=0,
            key="ocr_engine",
            help=(
                "Tesseract (`amh+eng` / `amh`) extracts Amharic Ethiopic text with Pillow "
                "grayscale + contrast/sharpness preprocessing. EasyOCR is for English-only notices."
            ),
        )

        tess_ok, tess_error = check_tesseract_status(ocr_engine)
        if not tess_ok:
            st.error(tess_error)

        input_method = st.radio(
            "Image Source",
            options=["Upload Image", "Use Camera"],
            horizontal=True,
        )

        if input_method == "Use Camera":
            image_file = st.camera_input("Take a photo of the university notice")
        else:
            image_file = st.file_uploader(
                "Upload notice image (PNG, JPG, JPEG, WEBP)",
                type=["png", "jpg", "jpeg", "webp"],
            )

        if image_file is not None:
            pil_image = Image.open(image_file)
            st.image(
                ImageOps.exif_transpose(pil_image),
                caption="Notice Preview",
                use_container_width=True,
            )
            if st.button("Extract Text with OCR", type="primary", use_container_width=True):
                with st.spinner("Preprocessing image & extracting text..."):
                    try:
                        extracted_text, engine_used = extract_text_from_image(
                            pil_image, ocr_engine
                        )
                        if extracted_text:
                            st.session_state["notice_text"] = extracted_text
                            clear_translation_state()
                            st.success(
                                f"Text extracted using {engine_used}. Review below and translate."
                            )
                        else:
                            st.warning(
                                "No readable text detected. Try a clearer, well-lit photo."
                            )
                    except Exception as exc:
                        st.error(f"OCR failed: {exc}")

    with tab_voice:
        speech_options = {
            "Amharic (am-ET)": "am-ET",
            "English (en-US)": "en-US",
        }
        default_speech_idx = 0 if direction == "Amharic -> English" else 1
        spoken_label = st.selectbox(
            "Spoken Language",
            options=list(speech_options.keys()),
            index=default_speech_idx,
        )

        st.info(
            "Tap the microphone below to record in your browser, or upload a text document below."
        )

        recorded_audio = None
        if hasattr(st, "audio_input"):
            recorded_audio = st.audio_input("Record your voice notice")
        else:
            st.warning(
                "Live browser microphone recording requires `streamlit>=1.40.0`."
            )

        if recorded_audio is not None:
            recorded_ext = (
                os.path.splitext(getattr(recorded_audio, "name", "mic.wav"))[1] or "wav"
            )
            col_v1, col_v2 = st.columns(2)
            with col_v1:
                transcribe_only = st.button(
                    "📝 Transcribe to Text", use_container_width=True
                )
            with col_v2:
                transcribe_and_translate = st.button(
                    "🎙️ Transcribe & Translate", type="primary", use_container_width=True
                )

            if transcribe_only or transcribe_and_translate:
                with st.spinner("Transcribing voice recording..."):
                    try:
                        transcript = transcribe_voice(
                            recorded_audio.getvalue(),
                            recorded_ext,
                            speech_options[spoken_label],
                        )
                        if transcript:
                            st.session_state["notice_text"] = transcript
                            clear_translation_state()
                            st.success("Voice transcribed into the notice editor below.")
                            if transcribe_and_translate:
                                run_translation(transcript, direction, device_label)
                        else:
                            st.warning(
                                "No speech detected in the recording. Please try again."
                            )
                    except sr.UnknownValueError:
                        st.warning(
                            "Could not understand the audio clearly. Speak closer to the mic and try again."
                        )
                    except sr.RequestError as exc:
                        st.error(f"Speech recognition service unavailable: {exc}")
                    except Exception as exc:
                        st.error(f"Voice transcription failed: {exc}")

        uploaded_doc = st.file_uploader(
            "Or upload a text file (TXT, DOCX, PDF)",
            type=["txt", "docx", "pdf"],
        )

        if uploaded_doc is None:
            st.session_state["last_uploaded_doc"] = None
        else:
            doc_sig = f"{uploaded_doc.name}:{uploaded_doc.size}"
            if st.session_state.get("last_uploaded_doc") != doc_sig:
                try:
                    extracted_doc_text = extract_text_from_document(uploaded_doc)
                    st.session_state["last_uploaded_doc"] = doc_sig
                    if extracted_doc_text:
                        st.session_state["notice_text"] = extracted_doc_text
                        clear_translation_state()
                        st.success(
                            f"Loaded text from `{uploaded_doc.name}` into the notice editor below."
                        )
                    else:
                        st.warning(
                            f"No embedded text found in `{uploaded_doc.name}`. "
                            "If this is a scanned PDF, take a photo/screenshot and use Camera / Image OCR."
                        )
                except Exception as exc:
                    st.error(f"Could not read `{uploaded_doc.name}`: {exc}")

    with tab_text:
        st.info(
            "Type or paste your Amharic or English university notice into the editor below, "
            "then tap **Translate Notice**."
        )

    st.divider()
    notice_input = st.text_area(
        "Notice Text (Editable before translation)",
        key="notice_text",
        height=210,
        placeholder="Paste or type your university notice here, or extract it from a photo or voice clip above...",
    )

    col_tr, col_clr = st.columns([3, 1])
    with col_tr:
        translate_clicked = st.button(
            "🌐 Translate Notice", type="primary", use_container_width=True
        )
    with col_clr:
        if st.button("Clear", use_container_width=True):
            st.session_state["notice_text"] = ""
            clear_translation_state()
            st.rerun()

    if translate_clicked:
        if not notice_input.strip():
            st.warning("Please enter notice text or extract text from an image/audio first.")
        else:
            run_translation(notice_input, direction, device_label)

    if st.session_state["translated_text"]:
        st.divider()
        st.subheader("AI Translation Result")
        if st.session_state["translation_meta"]:
            st.caption(st.session_state["translation_meta"])

        st.markdown("### 📝 Human-in-the-Loop Post-Editing & Staff Approval")
        draft_text = st.text_area(
            "Draft Translation",
            key="draft_translation",
            height=220,
            on_change=reset_approval,
            help="University staff can review and edit the AI draft above before approving.",
        )

        st.warning(
            "Nothing is published automatically — staff review and approval required."
        )

        approved = st.checkbox(
            "✅ Approve Final Translation (Staff Verified)",
            key="staff_approved",
        )

        if approved:
            if not draft_text.strip():
                st.warning("Draft Translation is empty. Please enter text before approving.")
            else:
                st.success("Approved for Official Publishing")

                st.markdown("**🔊 Listen to Translated Notice**")
                with st.spinner("Generating audio..."):
                    audio_bytes, tts_note = synthesize_speech(
                        draft_text,
                        st.session_state["translated_lang"],
                    )
                if audio_bytes:
                    st.audio(audio_bytes, format="audio/mp3")
                if tts_note:
                    st.caption(tts_note)

                st.markdown("**📋 Copy Approved Final Text**")
                st.code(draft_text, language=None)

                st.download_button(
                    label="⬇️ Download Approved Translation (.txt)",
                    data=draft_text.encode("utf-8"),
                    file_name="approved_translated_notice.txt",
                    mime="text/plain",
                    use_container_width=True,
                )


if __name__ == "__main__":
    main()
