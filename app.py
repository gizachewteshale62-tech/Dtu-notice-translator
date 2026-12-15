import io
import time
import easyocr
import numpy as np
import speech_recognition as sr
import streamlit as st
import torch
from gtts import gTTS
from gtts.lang import tts_langs
from PIL import Image, ImageEnhance, ImageOps
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

try:
    import pytesseract
    TESSERACT_AVAILABLE = True
except ImportError:
    TESSERACT_AVAILABLE = False

MODEL_NAME = "facebook/nllb-200-distilled-600M"

LANG_CODES = {
    "Amharic": "amh_Ethi",
    "English": "eng_Latn",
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
    img = ImageOps.exif_transpose(pil_img).convert("L")
    if img.width < 1200:
        scale = 1200 / img.width
        img = img.resize(
            (int(img.width * scale), int(img.height * scale)),
            Image.Resampling.LANCZOS,
        )
    return ImageEnhance.Contrast(img).enhance(1.5)


def tesseract_has_amharic() -> bool:
    if not TESSERACT_AVAILABLE:
        return False
    try:
        return "amh" in pytesseract.get_languages(config="")
    except Exception:
        return False


def extract_text_from_image(pil_img: Image.Image, ocr_engine: str) -> tuple[str, str]:
    corrected_img = ImageOps.exif_transpose(pil_img).convert("RGB")

    if ocr_engine == "English (EasyOCR)":
        reader = load_easyocr_reader()
        results = reader.readtext(np.array(corrected_img), detail=0, paragraph=True)
        return "\n".join(results).strip(), "EasyOCR (en)"

    if not TESSERACT_AVAILABLE:
        raise RuntimeError(
            "Tesseract (`pytesseract`) is not available in this environment. "
            "Switch OCR Engine to 'English (EasyOCR)' or paste Amharic text directly."
        )

    available_langs = pytesseract.get_languages(config="")
    if "amh" in available_langs and "eng" in available_langs:
        lang = "amh+eng"
    elif "amh" in available_langs:
        lang = "amh"
    else:
        lang = "eng"
        st.warning(
            "Tesseract Amharic pack (`amh`) was not found; falling back to English (`eng`)."
        )

    processed = preprocess_for_tesseract(corrected_img)
    extracted = pytesseract.image_to_string(processed, lang=lang, config="--psm 6")
    return extracted.strip(), f"Tesseract ({lang})"


def transcribe_voice(audio_bytes: bytes, speech_lang: str) -> str:
    recognizer = sr.Recognizer()
    with sr.AudioFile(io.BytesIO(audio_bytes)) as source:
        audio_data = recognizer.record(source)
    return recognizer.recognize_google(audio_data, language=speech_lang).strip()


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
        # Proceed directly with target_lang if fetching supported langs fails offline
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

    device_label = "GPU (CUDA)" if torch.cuda.is_available() else "CPU"

    with st.container(border=True):
        st.title("📜 University Notice Translator AI")
        st.caption(
            f"Amharic ↔ English Campus Notice Translator (NLLB-200, OCR & Voice) • Running on {device_label}"
        )

    direction = st.radio(
        "Translation Direction",
        options=["Amharic -> English", "English -> Amharic"],
        horizontal=True,
        key="direction",
    )

    tab_ocr, tab_voice, tab_text = st.tabs(
        ["📷 Camera / Image OCR", "🎙️ Voice Input", "✍️ Text Input"]
    )

    with tab_ocr:
        ocr_options = ["English (EasyOCR)"]
        if tesseract_has_amharic():
            ocr_options.insert(0, "Amharic + English (Tesseract)")

        ocr_engine = st.selectbox(
            "OCR Engine",
            options=ocr_options,
            help=(
                "EasyOCR reads English notices. Tesseract (`amh+eng`) appears automatically "
                "when Tesseract with the Amharic language pack is installed."
            ),
        )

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
                with st.spinner("Reading notice text from image..."):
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

        if hasattr(st, "audio_input"):
            audio_value = st.audio_input("Record your voice notice")
        else:
            audio_value = None
            st.warning(
                "Microphone recording requires `streamlit>=1.40.0`. Please upgrade Streamlit."
            )

        if audio_value is not None:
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
                            audio_value.getvalue(), speech_options[spoken_label]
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
                            "Could not understand the audio clearly. Please speak closer to the mic and try again."
                        )
                    except sr.RequestError as exc:
                        st.error(f"Speech recognition service unavailable: {exc}")
                    except Exception as exc:
                        st.error(f"Voice transcription failed: {exc}")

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
        placeholder="Paste or type your university notice here, or extract it from a photo above...",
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
            st.warning("Please enter notice text or extract text from an image first.")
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
