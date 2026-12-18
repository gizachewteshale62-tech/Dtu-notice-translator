import datetime
import io
import os
import re
import shutil
import subprocess
import tempfile
import time
from urllib.parse import quote
import easyocr
import numpy as np
import pypdfium2 as pdfium
import pytesseract
import speech_recognition as sr
import streamlit as st
import torch
from gtts import gTTS
from gtts.lang import tts_langs
from PIL import Image, ImageEnhance, ImageOps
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

SUPPORTED_AUDIO_TYPES = ["wav", "mp3", "m4a", "ogg", "webm"]
SUPPORTED_DOC_IMAGE_TYPES = ["png", "jpg", "jpeg", "webp", "bmp", "tiff", "pdf"]
MAX_PDF_PAGES = 10
MAX_HISTORY_ITEMS = 10
DEFAULT_OCR_CONTRAST = 1.5

DTU_GLOSSARY_AM_TO_EN = [
    ("ደብረ ታቦር ዩኒቨርሲቲ", "Debre Tabor University", ["debre tabor", "debre tabour"]),
    ("የሬጅስትራር ጽሕፈት ቤት", "Office of the Registrar", ["registrar's office", "office of registrar", "register office", "office of the register"]),
    ("የሬጅስትራር ጽህፈት ቤት", "Office of the Registrar", ["registrar's office", "office of registrar", "register office", "office of the register"]),
    ("ሬጅስትራር", "Registrar", ["register", "registry"]),
    ("የአካዳሚክ ጉዳዮች ዳይሬክቶሬት", "Academic Affairs Directorate", ["academic affairs directory", "directorate of academic"]),
    ("የተማሪዎች አገልግሎት ዳይሬክቶሬት", "Student Services Directorate", ["student service directory"]),
    ("ዲፓርትመንት", "Department", ["section", "division"]),
    ("ትምህርት ክፍል", "Department", ["education section", "education department", "teaching department", "study section", "class"]),
    ("ኮሌጅ", "College", ["collage"]),
    ("መደበኛ", "Regular", ["normal", "standard", "ordinary"]),
    ("ኤክስቴንሽን", "Extension", ["extended", "continuation"]),
    ("ተከታታይ", "Extension", ["continuous", "consecutive", "serial", "ongoing"]),
    ("ኮርስ መጨመርና መቀነስ", "Add & Drop", ["adding and subtracting courses", "add and subtract courses", "course addition and subtraction", "add and drop courses"]),
    ("መጨመርና መቀነስ", "Add & Drop", ["adding and subtracting", "add and subtract", "increase and decrease"]),
    ("የማጠቃለያ ፈተና", "Final Exam", ["concluding exam", "concluding test", "summary exam", "final examination", "ending exam"]),
    ("የመመረቂያ ጽሁፍ", "Senior Essay / Thesis", ["graduation paper", "graduation essay", "graduation writing", "graduation text"]),
    ("የመመረቂያ ጽሑፍ", "Senior Essay / Thesis", ["graduation paper", "graduation essay", "graduation writing", "graduation text"]),
    ("የቅድመ ምረቃ", "Undergraduate", ["pre-graduation", "before graduation", "pre-graduate"]),
    ("የድህረ ምረቃ", "Postgraduate", ["after graduation", "post-graduation"]),
    ("የውጤት መግለጫ", "Grade Report", ["result statement", "result description", "score report"]),
    ("መታወቂያ ካርድ", "ID Card", ["identity card", "identification card"]),
    ("ክሊራንስ", "Clearance", ["clearing"]),
    ("ዶርሚተሪ", "Dormitory", ["dorm"]),
    ("ማስታወቂያ", "Notice", ["announcement", "advertisement", "notification", "bulletin"]),
    ("ቀነ-ገደብ", "Deadline", ["date limit", "time limit", "due date"]),
    ("ቀነ ገደብ", "Deadline", ["date limit", "time limit", "due date"]),
]

DTU_GLOSSARY_EN_TO_AM = [
    ("Debre Tabor University", "ደብረ ታቦር ዩኒቨርሲቲ", ["ደብረ ታቦር ዩንቨርሲቲ"]),
    ("Office of the Registrar", "የሬጅስትራር ጽሕፈት ቤት", ["የምዝገባ ቢሮ", "የመዝገብ ቤት"]),
    ("Registrar", "ሬጅስትራር", ["መዝጋቢ", "መዝገብ ቤት"]),
    ("Department", "ትምህርት ክፍል (ዲፓርትመንት)", ["ክፍል", "መምሪያ"]),
    ("College", "ኮሌጅ", ["ኮሌጁ"]),
    ("Regular", "መደበኛ", ["የተለመደ", "ዘወትር"]),
    ("Extension", "ተከታታይ (ኤክስቴንሽን)", ["ማራዘሚያ", "ቅጥያ"]),
    ("Add & Drop", "ኮርስ መጨመርና መቀነስ (Add & Drop)", ["መጨመር እና መጣል", "ጨምርና ጣል"]),
    ("Add and Drop", "ኮርስ መጨመርና መቀነስ (Add & Drop)", ["መጨመር እና መጣል", "ጨምርና ጣል"]),
    ("Final Exam", "የማጠቃለያ ፈተና", ["የመጨረሻ ፈተና"]),
    ("Senior Essay", "የመመረቂያ ጽሁፍ", ["የከፍተኛ ድርሰት", "የመጨረሻ ጽሁፍ"]),
    ("Thesis", "የመመረቂያ ጽሁፍ (Thesis)", ["መላምት", "ድርሰት"]),
    ("Undergraduate", "የቅድመ ምረቃ", ["የመጀመሪያ ዲግሪ"]),
    ("Postgraduate", "የድህረ ምረቃ", ["ከምረቃ በኋላ"]),
    ("Deadline", "ቀነ-ገደብ", ["የመጨረሻ ቀን", "የጊዜ ገደብ"]),
    ("Notice", "ማስታወቂያ", ["ማሳሰቢያ", "ልብ ይበሉ"]),
]

ETH_EPOCH_JDN = 1724221  # Meskerem 1, 0001 E.C.

ETHIOPIAN_MONTHS = {
    "መስከረም": (1, "Meskerem"),
    "ጥቅምት": (2, "Tikimt"),
    "ኅዳር": (3, "Hidar"),
    "ህዳር": (3, "Hidar"),
    "ታኅሣሥ": (4, "Tahsas"),
    "ታህሳስ": (4, "Tahsas"),
    "ታሕሣሥ": (4, "Tahsas"),
    "ታህሣሥ": (4, "Tahsas"),
    "ጥር": (5, "Tir"),
    "የካቲት": (6, "Yekatit"),
    "መጋቢት": (7, "Megabit"),
    "ሚያዝያ": (8, "Miyazia"),
    "ሚያዚያ": (8, "Miyazia"),
    "ግንቦት": (9, "Ginbot"),
    "ሰኔ": (10, "Sene"),
    "ሐምሌ": (11, "Hamle"),
    "ሀምሌ": (11, "Hamle"),
    "ሓምሌ": (11, "Hamle"),
    "ነሐሴ": (12, "Nehase"),
    "ነሀሴ": (12, "Nehase"),
    "ነሓሴ": (12, "Nehase"),
    "ጳጉሜን": (13, "Pagume"),
    "ጳጉሜ": (13, "Pagume"),
    "ጷጉሜን": (13, "Pagume"),
    "ጷጉሜ": (13, "Pagume"),
}

GREGORIAN_MONTHS = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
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


def preprocess_for_tesseract(
    pil_img: Image.Image, contrast: float = DEFAULT_OCR_CONTRAST
) -> Image.Image:
    """Convert to grayscale, upscale small scans, and enhance contrast/sharpness."""
    img = pil_img.convert("L")
    if img.width < 1200:
        scale = 1200 / img.width
        img = img.resize(
            (int(img.width * scale), int(img.height * scale)),
            Image.Resampling.LANCZOS,
        )
    img = ImageOps.autocontrast(img, cutoff=1)
    img = ImageEnhance.Contrast(img).enhance(contrast)
    img = ImageEnhance.Sharpness(img).enhance(1.5)
    return img


def apply_image_adjustments(
    pil_img: Image.Image, angle: int = 0, contrast: float = DEFAULT_OCR_CONTRAST
) -> tuple[Image.Image, Image.Image]:
    """Return (rotated_upright_image, contrast_preview_image) using EXIF correction."""
    rotated = ImageOps.exif_transpose(pil_img)
    if angle in (90, 180, 270):
        rotated = rotated.rotate(-angle, expand=True)
    preview = ImageEnhance.Contrast(rotated.convert("RGB")).enhance(contrast)
    return rotated, preview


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


def extract_text_from_image(
    pil_img: Image.Image,
    ocr_engine: str,
    contrast: float = DEFAULT_OCR_CONTRAST,
) -> tuple[str, str]:
    if ocr_engine == "English (EasyOCR)":
        corrected_img = ImageEnhance.Contrast(
            ImageOps.exif_transpose(pil_img).convert("RGB")
        ).enhance(contrast)
        reader = load_easyocr_reader()
        results = reader.readtext(np.array(corrected_img), detail=0, paragraph=True)
        return "\n".join(results).strip(), "EasyOCR (en)"

    ok, err_msg = check_tesseract_status(ocr_engine)
    if not ok:
        raise RuntimeError(err_msg)

    lang_code = TESSERACT_LANG_MAP[ocr_engine]
    processed_image = preprocess_for_tesseract(pil_img, contrast=contrast)
    extracted = pytesseract.image_to_string(processed_image, lang=lang_code)
    return extracted.strip(), f"Tesseract ({lang_code})"


def render_pdf_pages(pdf_bytes: bytes, max_pages: int = MAX_PDF_PAGES) -> tuple[list[Image.Image], int]:
    """Render up to max_pages of a PDF to PIL images using pypdfium2."""
    pdf_doc = pdfium.PdfDocument(pdf_bytes)
    try:
        total_pages = len(pdf_doc)
        pages_to_render = min(total_pages, max_pages)
        rendered: list[Image.Image] = []
        for idx in range(pages_to_render):
            page = pdf_doc[idx]
            try:
                bitmap = page.render(scale=200 / 72)
                rendered.append(bitmap.to_pil().convert("RGB"))
            finally:
                page.close()
        return rendered, total_pages
    finally:
        pdf_doc.close()


def ethiopian_to_gregorian(year: int, month: int, day: int) -> datetime.date | None:
    """Convert an Ethiopian calendar date (E.C.) to a Gregorian datetime.date."""
    if not (1900 <= year <= 2150 and 1 <= month <= 13):
        return None
    max_day = 6 if (month == 13 and year % 4 == 3) else (5 if month == 13 else 30)
    if not (1 <= day <= max_day):
        return None

    jdn = ETH_EPOCH_JDN + 365 * (year - 1) + (year // 4) + 30 * (month - 1) + (day - 1)
    a = jdn + 32044
    b = (4 * a + 3) // 146097
    c = a - (146097 * b) // 4
    d = (4 * c + 3) // 1461
    e = c - (1461 * d) // 4
    m = (5 * e + 2) // 153
    g_day = e - (153 * m + 2) // 5 + 1
    g_month = m + 3 - 12 * (m // 10)
    g_year = 100 * b + d - 4800 + (m // 10)
    try:
        return datetime.date(g_year, g_month, g_day)
    except ValueError:
        return None


def format_ethiopian_time(hour: int, minute: int, period: str) -> str:
    """Convert Ethiopian local time (+6h offset) to standard 12-hour clock display."""
    if not (1 <= hour <= 12 and 0 <= minute <= 59):
        return ""
    std_hour = (hour + 6) % 12 or 12
    period_clean = period.strip()

    if any(k in period_clean for k in ("ጠዋት", "ጥዋት", "ከጠዋቱ", "ንጋት", "ረፋድ")):
        ampm = "PM" if hour == 6 else "AM"
    elif any(k in period_clean for k in ("ከሰዓት", "ከሰአት", "ቀን", "ከቀኑ")):
        ampm = "PM"
    elif any(k in period_clean for k in ("ምሽት", "ከምሽቱ", "ማታ", "ከማታው")):
        ampm = "AM" if 6 <= hour <= 11 else "PM"
    elif any(k in period_clean for k in ("ሌሊት", "ለሊት", "ከሌሊቱ")):
        ampm = "AM"
    else:
        ampm = "AM/PM"

    return f"{std_hour}:{minute:02d} {ampm}"


def ethiopian_time_to_24h(hour: int, minute: int, period: str) -> tuple[int, int] | None:
    """Convert Ethiopian local time (+6h offset) to 24-hour (hour, minute) for calendar export."""
    if not (1 <= hour <= 12 and 0 <= minute <= 59):
        return None
    std_12 = (hour + 6) % 12
    period_clean = period.strip()
    if any(k in period_clean for k in ("ጠዋት", "ጥዋት", "ከጠዋቱ", "ንጋት", "ረፋድ")):
        h24 = 12 if hour == 6 else std_12
    elif any(k in period_clean for k in ("ከሰዓት", "ከሰአት", "ቀን", "ከቀኑ")):
        h24 = std_12 + 12
    elif any(k in period_clean for k in ("ምሽት", "ከምሽቱ", "ማታ", "ከማታው")):
        h24 = std_12 if 6 <= hour <= 11 else std_12 + 12
    elif any(k in period_clean for k in ("ሌሊት", "ለሊት", "ከሌሊቱ")):
        h24 = std_12
    else:
        h24 = (hour + 6) % 24
    return (h24, minute)


def extract_dates_and_times(source_text: str, translated_text: str) -> dict:
    """Extract Ethiopian dates (with Gregorian conversion), Gregorian dates, and Ethiopian local times."""
    combined = f"{source_text}\n{translated_text}"
    ethiopian_items: list[str] = []
    gregorian_items: list[str] = []
    time_items: list[str] = []
    calendar_events: list[tuple[datetime.date, str]] = []
    detected_24h_times: list[tuple[int, int]] = []
    converted_greg_dates: set[datetime.date] = set()
    seen_cal_dates: set[datetime.date] = set()
    seen_eth: set[str] = set()
    seen_greg: set[str] = set()
    seen_time: set[str] = set()

    def register_cal_date(g_date: datetime.date, label: str) -> None:
        if g_date not in seen_cal_dates:
            seen_cal_dates.add(g_date)
            calendar_events.append((g_date, label))

    month_alternation = "|".join(
        sorted(ETHIOPIAN_MONTHS.keys(), key=len, reverse=True)
    )

    # 1a. Ethiopian date ranges: ከመጋቢት 10 እስከ መጋቢት 14 ቀን 2018 ዓ.ም
    range_pattern = re.compile(
        rf"ከ\s*({month_alternation})\s+(\d{{1,2}})\s+እስከ\s+({month_alternation})\s+(\d{{1,2}})(?:\s*ቀን)?\s*[,/፣\-]?\s*(\d{{4}})\s*(?:ዓ\.?\s*ም\.?|ዓ/ም)?",
        re.UNICODE,
    )
    for m in range_pattern.finditer(combined):
        m1_name, d1_s, m2_name, d2_s, y_s = m.groups()
        y = int(y_s)
        m1_num, _ = ETHIOPIAN_MONTHS[m1_name]
        m2_num, _ = ETHIOPIAN_MONTHS[m2_name]
        d1, d2 = int(d1_s), int(d2_s)
        g1 = ethiopian_to_gregorian(y, m1_num, d1)
        g2 = ethiopian_to_gregorian(y, m2_num, d2)
        if g1 and g2:
            converted_greg_dates.update([g1, g2])
            label = (
                f"{m1_name} {d1} – {m2_name} {d2}, {y} ዓ.ም → "
                f"{g1.strftime('%b %d, %Y')} – {g2.strftime('%b %d, %Y')}"
            )
            if label not in seen_eth:
                seen_eth.add(label)
                ethiopian_items.append(label)
            register_cal_date(g1, label)

    # 1b. Single Ethiopian month-name dates: ታህሳስ 15/2019 ዓ.ም, መጋቢት 14 ቀን 2018 ዓ.ም
    eth_name_pattern = re.compile(
        rf"({month_alternation})\s+(\d{{1,2}})(?:\s*ቀን)?\s*[,/፣\-\s]+(\d{{4}})\s*(?:ዓ\.?\s*ም\.?|ዓ/ም|E\.?\s*C\.?)?",
        re.UNICODE,
    )
    for m in eth_name_pattern.finditer(combined):
        m_name, d_s, y_s = m.groups()
        m_num, _ = ETHIOPIAN_MONTHS[m_name]
        d, y = int(d_s), int(y_s)
        g_date = ethiopian_to_gregorian(y, m_num, d)
        if g_date:
            converted_greg_dates.add(g_date)
            label = f"{m_name} {d}/{y} ዓ.ም → {g_date.strftime('%B %d, %Y')} ({g_date.isoformat()})"
            if label not in seen_eth:
                seen_eth.add(label)
                ethiopian_items.append(label)
            register_cal_date(g_date, label)

    # 1c. Numeric Ethiopian dates marked with ዓ.ም / ዓ/ም / E.C. (DD/MM/YYYY)
    eth_num_pattern = re.compile(
        r"\b(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{4})\s*(?:ዓ\.?\s*ም\.?|ዓ/ም|E\.?\s*C\.?)\b"
    )
    for m in eth_num_pattern.finditer(combined):
        d_s, m_s, y_s = m.groups()
        d, m_num, y = int(d_s), int(m_s), int(y_s)
        g_date = ethiopian_to_gregorian(y, m_num, d)
        if g_date:
            converted_greg_dates.add(g_date)
            label = f"{d:02d}/{m_num:02d}/{y} ዓ.ም → {g_date.strftime('%B %d, %Y')} ({g_date.isoformat()})"
            if label not in seen_eth:
                seen_eth.add(label)
                ethiopian_items.append(label)
            register_cal_date(g_date, label)

    # 2. Gregorian dates
    greg_month_alt = "|".join(sorted(GREGORIAN_MONTHS.keys(), key=len, reverse=True))
    greg_name_1 = re.compile(
        rf"\b({greg_month_alt})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})\b",
        re.IGNORECASE,
    )
    for m in greg_name_1.finditer(combined):
        m_str, d_s, y_s = m.groups()
        try:
            gd = datetime.date(int(y_s), GREGORIAN_MONTHS[m_str.lower()], int(d_s))
            if gd not in converted_greg_dates:
                lbl = f"{gd.strftime('%B %d, %Y')} ({gd.isoformat()})"
                if lbl not in seen_greg:
                    seen_greg.add(lbl)
                    gregorian_items.append(lbl)
                register_cal_date(gd, lbl)
        except ValueError:
            pass

    greg_name_2 = re.compile(
        rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({greg_month_alt})\.?,?\s+(\d{{4}})\b",
        re.IGNORECASE,
    )
    for m in greg_name_2.finditer(combined):
        d_s, m_str, y_s = m.groups()
        try:
            gd = datetime.date(int(y_s), GREGORIAN_MONTHS[m_str.lower()], int(d_s))
            if gd not in converted_greg_dates:
                lbl = f"{gd.strftime('%B %d, %Y')} ({gd.isoformat()})"
                if lbl not in seen_greg:
                    seen_greg.add(lbl)
                    gregorian_items.append(lbl)
                register_cal_date(gd, lbl)
        except ValueError:
            pass

    greg_iso = re.compile(r"\b(20\d{2})-(\d{2})-(\d{2})\b")
    for m in greg_iso.finditer(combined):
        try:
            gd = datetime.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            if gd not in converted_greg_dates:
                lbl = f"{gd.strftime('%B %d, %Y')} ({gd.isoformat()})"
                if lbl not in seen_greg:
                    seen_greg.add(lbl)
                    gregorian_items.append(lbl)
                register_cal_date(gd, lbl)
        except ValueError:
            pass

    # 3. Ethiopian local times (+6h offset)
    time_periods = r"(?:ከጠዋቱ|ጠዋት|ጥዋት|ረፋድ|ንጋት|ከሰዓት\s*በኋላ|ከሰአት\s*በኋላ|ከሰዓት|ከሰአት|ከቀኑ|ቀን|ከምሽቱ|ምሽት|ከማታው|ማታ|ከሌሊቱ|ሌሊት|ለሊት)"
    time_pattern_before = re.compile(
        rf"({time_periods})\s*(?:በ)?\s*(\d{{1,2}})(?:[:፡](\d{{2}}))?(?:\s*ሰዓት)?",
        re.UNICODE,
    )
    time_pattern_after = re.compile(
        rf"\b(\d{{1,2}})(?:[:፡](\d{{2}}))?\s*(?:ሰዓት\s*)?({time_periods})",
        re.UNICODE,
    )
    time_pattern_lt = re.compile(
        r"\b(\d{1,2}):(\d{2})\s*(?:local\s*time|LT|Ethiopian\s*time)\b",
        re.IGNORECASE,
    )
    time_pattern_ampm = re.compile(r"\b(1[0-2]|0?[1-9]):([0-5]\d)\s*(AM|PM)\b", re.IGNORECASE)

    for m in time_pattern_before.finditer(combined):
        period, h_s, min_s = m.groups()
        h, mins = int(h_s), int(min_s or 0)
        std = format_ethiopian_time(h, mins, period)
        if std:
            lbl = f"{period} {h}:{mins:02d} (Ethiopian) → {std}"
            if lbl not in seen_time:
                seen_time.add(lbl)
                time_items.append(lbl)
            t24 = ethiopian_time_to_24h(h, mins, period)
            if t24:
                detected_24h_times.append(t24)

    for m in time_pattern_after.finditer(combined):
        h_s, min_s, period = m.groups()
        h, mins = int(h_s), int(min_s or 0)
        std = format_ethiopian_time(h, mins, period)
        if std:
            lbl = f"{period} {h}:{mins:02d} (Ethiopian) → {std}"
            if lbl not in seen_time:
                seen_time.add(lbl)
                time_items.append(lbl)
            t24 = ethiopian_time_to_24h(h, mins, period)
            if t24:
                detected_24h_times.append(t24)

    for m in time_pattern_lt.finditer(combined):
        h, mins = int(m.group(1)), int(m.group(2))
        std = format_ethiopian_time(h, mins, "")
        if std:
            lbl = f"{h}:{mins:02d} Local Time → {std}"
            if lbl not in seen_time:
                seen_time.add(lbl)
                time_items.append(lbl)
            t24 = ethiopian_time_to_24h(h, mins, "")
            if t24:
                detected_24h_times.append(t24)

    if not detected_24h_times:
        ampm_match = time_pattern_ampm.search(combined)
        if ampm_match:
            h12, mins, ampm = int(ampm_match.group(1)), int(ampm_match.group(2)), ampm_match.group(3).upper()
            h24 = (h12 % 12) + (12 if ampm == "PM" else 0)
            detected_24h_times.append((h24, mins))

    event_time = detected_24h_times[0] if detected_24h_times else (9, 0)

    return {
        "ethiopian_dates": ethiopian_items,
        "gregorian_dates": gregorian_items,
        "times": time_items,
        "calendar_events": calendar_events,
        "event_time": event_time,
    }


def _truncate_line(text: str, max_len: int = 180) -> str:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 1].rstrip() + "…"


def _extract_sentences(text: str) -> list[str]:
    lines: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("--- Page "):
            continue
        parts = re.split(r"(?<=[.!?።])\s+", line)
        for p in parts:
            p = p.strip()
            if len(p) >= 4:
                lines.append(p)
    return lines


def build_notice_summary(
    source_text: str, translated_text: str, extracted_schedule: dict[str, list[str]]
) -> dict[str, str]:
    """Generate a lightweight bilingual 3-bullet summary (Who, When/Deadline, Where/Action)."""
    src_lines = _extract_sentences(source_text)
    tgt_lines = _extract_sentences(translated_text)
    all_lines = tgt_lines + src_lines

    who_keywords = (
        "student", "students", "undergraduate", "postgraduate", "graduate",
        "staff", "faculty", "instructor", "lecturer", "applicant", "candidate",
        "all ", "freshman", "senior", "dormitory", "department",
        "ተማሪ", "ተማሪዎች", "ለሁሉም", "መምህራን", "ሰራተኞች", "ሠራተኞች", "አመልካቾች", "ቅድመ ምረቃ", "ድህረ ምረቃ",
    )
    when_keywords = (
        "deadline", "due", "until", "before", "starting", "from ", "between",
        "date", "schedule", "exam", "a.m.", "p.m.", "o'clock",
        "ቀነ-ገደብ", "ቀነ ገደብ", "መጨረሻ", "እስከ", "ከ", "ድረስ", "ዓ.ም", "ቀን", "ሰዓት", "ጠዋት", "ከሰዓት",
    )
    where_action_keywords = (
        "submit", "register", "registration", "apply", "bring", "report", "attend",
        "pay", "complete", "clearance", "portal", "office", "hall", "room",
        "library", "registrar", "directorate", "must ", "required", "please",
        "ምዝገባ", "መመዝገብ", "ማቅረብ", "ማመልከት", "መገኘት", "ማሟላት", "ማስረከብ",
        "ጽሕፈት ቤት", "ጽህፈት ቤት", "ቢሮ", "አዳራሽ", "ቤተ-መጻሕፍት", "ሬጅስትራር", "ይኖርባቸዋል", "ግዴታ",
    )

    def pick_match(keywords: tuple[str, ...], fallback_idx: int) -> str:
        for candidate in tgt_lines:
            low = candidate.lower()
            if any(kw in low for kw in keywords):
                return _truncate_line(candidate)
        for candidate in src_lines:
            low = candidate.lower()
            if any(kw in low for kw in keywords):
                return _truncate_line(candidate)
        if all_lines:
            idx = min(fallback_idx, len(all_lines) - 1)
            return _truncate_line(all_lines[idx])
        return "Not specified in notice."

    who_text = pick_match(who_keywords, 0)

    schedule_parts = (
        extracted_schedule["ethiopian_dates"]
        + extracted_schedule["gregorian_dates"]
        + extracted_schedule["times"]
    )
    if schedule_parts:
        when_text = _truncate_line(" | ".join(schedule_parts[:3]), max_len=210)
    else:
        when_text = pick_match(when_keywords, 1)

    where_action_text = pick_match(where_action_keywords, 2)

    return {
        "who": who_text,
        "when": when_text,
        "where_action": where_action_text,
    }


def format_share_bundle(summary: dict[str, str], translation_text: str) -> str:
    """Combine summary key points and full translation into a clean UTF-8 text bundle."""
    return (
        "📌 Key Points / ዋና ነጥቦች\n"
        f"• Who it applies to (ማንን ይመለከታል): {summary['who']}\n"
        f"• When / Deadline (መቼ ነው / ቀነ-ገደብ): {summary['when']}\n"
        f"• Where / Action required (የት ነው / ምን መደረግ አለበት): {summary['where_action']}\n\n"
        "📜 Translated Notice\n"
        f"{translation_text.strip()}"
    )


def apply_dtu_glossary(
    source_text: str, translated_text: str, direction: str
) -> tuple[str, list[str]]:
    """Normalize Debre Tabor University academic terms in translation output."""
    if not translated_text.strip():
        return translated_text, []

    updated = translated_text
    applied: list[str] = []

    if direction == "Amharic -> English":
        for amh_term, en_term, variants in DTU_GLOSSARY_AM_TO_EN:
            if amh_term not in source_text:
                continue
            matched = False
            for variant in variants:
                pattern = re.compile(rf"\b{re.escape(variant)}\b", re.IGNORECASE)
                if pattern.search(updated):
                    updated = pattern.sub(en_term, updated)
                    matched = True
            if re.search(rf"\b{re.escape(en_term)}\b", updated, re.IGNORECASE):
                matched = True
            if matched and en_term not in applied:
                applied.append(en_term)
    else:
        src_low = source_text.lower()
        for en_term, amh_term, variants in DTU_GLOSSARY_EN_TO_AM:
            if en_term.lower() not in src_low:
                continue
            matched = False
            for variant in variants:
                if variant in updated:
                    updated = updated.replace(variant, amh_term)
                    matched = True
            if amh_term in updated:
                matched = True
            if matched and amh_term not in applied:
                applied.append(amh_term)

    return updated, applied


def _escape_ics_text(text: str) -> str:
    return (
        text.replace("\\", "\\\\")
        .replace(";", "\\;")
        .replace(",", "\\,")
        .replace("\r\n", "\\n")
        .replace("\n", "\\n")
    )


def build_ics_calendar(
    schedule_info: dict, summary_info: dict[str, str], notice_title: str, translation_text: str
) -> bytes | None:
    """Generate a standards-compliant UTF-8 .ics calendar file for detected notice dates."""
    events: list[tuple[datetime.date, str]] = schedule_info.get("calendar_events", [])
    if not events:
        return None

    hour_24, minute = schedule_info.get("event_time", (9, 0))
    now_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    clean_title = _truncate_line(notice_title or "DTU Notice Deadline", max_len=70)

    desc_body = (
        f"Who: {summary_info.get('who', '')}\n"
        f"When: {summary_info.get('when', '')}\n"
        f"Action: {summary_info.get('where_action', '')}\n\n"
        f"{_truncate_line(translation_text, max_len=500)}"
    )

    lines = [
        "BEGIN:VCALENDAR",
        "VERSION:2.0",
        "PRODID:-//DTU Notice Translator AI//EN",
        "CALSCALE:GREGORIAN",
        "METHOD:PUBLISH",
        "BEGIN:VTIMEZONE",
        "TZID:Africa/Addis_Ababa",
        "BEGIN:STANDARD",
        "DTSTART:19700101T000000",
        "TZOFFSETFROM:+0300",
        "TZOFFSETTO:+0300",
        "TZNAME:EAT",
        "END:STANDARD",
        "END:VTIMEZONE",
    ]

    for idx, (ev_date, ev_label) in enumerate(events[:5], start=1):
        start_dt = datetime.datetime(ev_date.year, ev_date.month, ev_date.day, hour_24, minute, 0)
        end_dt = start_dt + datetime.timedelta(hours=1)
        uid = f"dtu-notice-{ev_date.strftime('%Y%m%d')}-{idx}-{int(time.time())}@dtu-notice-translator"
        ev_summary = f"DTU Notice: {clean_title}"
        ev_desc = f"Detected Date: {ev_label}\n{desc_body}"
        lines.extend(
            [
                "BEGIN:VEVENT",
                f"UID:{uid}",
                f"DTSTAMP:{now_utc}",
                f"DTSTART;TZID=Africa/Addis_Ababa:{start_dt.strftime('%Y%m%dT%H%M%S')}",
                f"DTEND;TZID=Africa/Addis_Ababa:{end_dt.strftime('%Y%m%dT%H%M%S')}",
                f"SUMMARY:{_escape_ics_text(ev_summary)}",
                f"DESCRIPTION:{_escape_ics_text(ev_desc)}",
                "END:VEVENT",
            ]
        )

    lines.append("END:VCALENDAR")
    return ("\r\n".join(lines) + "\r\n").encode("utf-8")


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
    st.session_state["glossary_applied"] = []
    st.session_state["staff_approved"] = False


def save_to_history(
    source_text: str,
    translated_text: str,
    direction: str,
    meta: str,
    glossary_terms: list[str],
) -> None:
    first_line = next(
        (ln.strip() for ln in source_text.splitlines() if ln.strip() and not ln.strip().startswith("--- Page ")),
        "Untitled Notice",
    )
    entry = {
        "timestamp": datetime.datetime.now().strftime("%b %d %H:%M"),
        "title": _truncate_line(first_line, max_len=36),
        "direction": direction,
        "source_text": source_text,
        "translated_text": translated_text,
        "translation_meta": meta,
        "glossary_applied": glossary_terms,
    }
    history = [
        item
        for item in st.session_state.get("notice_history", [])
        if not (
            item.get("source_text") == source_text
            and item.get("direction") == direction
        )
    ]
    history.insert(0, entry)
    st.session_state["notice_history"] = history[:MAX_HISTORY_ITEMS]


def restore_history_item(item: dict) -> None:
    st.session_state["notice_text"] = item["source_text"]
    st.session_state["translated_text"] = item["translated_text"]
    st.session_state["draft_translation"] = item["translated_text"]
    st.session_state["direction"] = item["direction"]
    st.session_state["translated_lang"] = (
        "en" if item["direction"] == "Amharic -> English" else "am"
    )
    st.session_state["translation_meta"] = item.get("translation_meta", "")
    st.session_state["glossary_applied"] = item.get("glossary_applied", [])
    st.session_state["staff_approved"] = False


def clear_history() -> None:
    st.session_state["notice_history"] = []


def run_translation(
    notice_input: str,
    direction: str,
    device_label: str,
    use_glossary: bool = True,
) -> None:
    start = time.time()
    with st.spinner("Translating with Meta NLLB-200..."):
        result = translate_notice(notice_input, direction)
    applied_terms: list[str] = []
    if use_glossary:
        result, applied_terms = apply_dtu_glossary(notice_input, result, direction)
    elapsed = time.time() - start
    meta = f"Translated in {elapsed:.2f}s using `{MODEL_NAME}` on {device_label}."
    st.session_state["translated_text"] = result
    st.session_state["draft_translation"] = result
    st.session_state["staff_approved"] = False
    st.session_state["translated_lang"] = (
        "en" if direction == "Amharic -> English" else "am"
    )
    st.session_state["translation_meta"] = meta
    st.session_state["glossary_applied"] = applied_terms
    save_to_history(notice_input, result, direction, meta, applied_terms)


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
    if "notice_history" not in st.session_state:
        st.session_state["notice_history"] = []
    if "glossary_applied" not in st.session_state:
        st.session_state["glossary_applied"] = []

    with st.sidebar:
        st.subheader("🕒 Saved Notice History")
        history_items = st.session_state["notice_history"]
        if not history_items:
            st.caption("Your last 10 translated notices will appear here.")
        else:
            st.button(
                "🗑️ Clear history",
                on_click=clear_history,
                use_container_width=True,
            )
            st.divider()
            for idx, item in enumerate(history_items):
                dir_badge = "AM→EN" if item["direction"] == "Amharic -> English" else "EN→AM"
                st.button(
                    f"[{dir_badge}] {item['title']} • {item['timestamp']}",
                    key=f"history_item_{idx}",
                    on_click=restore_history_item,
                    args=(item,),
                    use_container_width=True,
                )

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
            "Image / PDF Source",
            options=["Upload Image / PDF", "Use Camera"],
            horizontal=True,
        )

        if input_method == "Use Camera":
            uploaded_visual = st.camera_input("Take a photo of the university notice")
        else:
            uploaded_visual = st.file_uploader(
                "Upload notice image or scanned PDF (PNG, JPG, JPEG, WEBP, PDF)",
                type=SUPPORTED_DOC_IMAGE_TYPES,
            )

        if uploaded_visual is not None:
            is_pdf = getattr(uploaded_visual, "name", "").lower().endswith(".pdf") or (
                getattr(uploaded_visual, "type", "") == "application/pdf"
            )

            if is_pdf:
                pdf_bytes = uploaded_visual.getvalue()
                try:
                    preview_pages, total_pages = render_pdf_pages(pdf_bytes, max_pages=1)
                    if total_pages > MAX_PDF_PAGES:
                        st.info(
                            f"PDF has {total_pages} pages. OCR will process the first {MAX_PDF_PAGES} pages."
                        )
                    else:
                        st.caption(f"PDF loaded: {total_pages} page(s).")
                    if preview_pages:
                        st.image(
                            preview_pages[0],
                            caption=f"Page 1 of {total_pages} Preview",
                            use_container_width=True,
                        )
                except Exception as exc:
                    st.error(f"Could not read PDF: {exc}")
                    preview_pages = []
                    total_pages = 0

                if total_pages > 0 and st.button(
                    "Extract Text from PDF with OCR",
                    type="primary",
                    use_container_width=True,
                ):
                    progress_bar = st.progress(0, text="Rendering PDF pages...")
                    try:
                        pages, _ = render_pdf_pages(pdf_bytes, max_pages=MAX_PDF_PAGES)
                        page_texts: list[str] = []
                        engine_used = ocr_engine
                        for idx, page_img in enumerate(pages, start=1):
                            progress_bar.progress(
                                idx / len(pages),
                                text=f"Running OCR on page {idx} of {len(pages)}...",
                            )
                            page_text, engine_used = extract_text_from_image(
                                page_img, ocr_engine
                            )
                            page_body = page_text if page_text else "[No readable text detected]"
                            page_texts.append(f"--- Page {idx} ---\n{page_body}")

                        progress_bar.empty()
                        combined_pdf_text = "\n\n".join(page_texts).strip()
                        if combined_pdf_text:
                            st.session_state["notice_text"] = combined_pdf_text
                            clear_translation_state()
                            st.success(
                                f"Extracted {len(pages)} page(s) using {engine_used}. Review below and translate."
                            )
                        else:
                            st.warning("No readable text detected in the PDF pages.")
                    except Exception as exc:
                        progress_bar.empty()
                        st.error(f"PDF OCR failed: {exc}")
            else:
                pil_image = Image.open(uploaded_visual)
                col_rot, col_con = st.columns(2)
                with col_rot:
                    rotate_angle = st.selectbox(
                        "Rotate Image",
                        options=[0, 90, 180, 270],
                        format_func=lambda deg: f"{deg}°",
                        index=0,
                    )
                with col_con:
                    contrast_level = st.slider(
                        "Contrast",
                        min_value=0.8,
                        max_value=2.5,
                        value=DEFAULT_OCR_CONTRAST,
                        step=0.1,
                    )

                rotated_image, preview_image = apply_image_adjustments(
                    pil_image, angle=rotate_angle, contrast=contrast_level
                )
                st.image(
                    preview_image,
                    caption=f"Adjusted Notice Preview ({rotate_angle}°, Contrast {contrast_level:.1f}x)",
                    use_container_width=True,
                )
                if st.button("Extract Text with OCR", type="primary", use_container_width=True):
                    with st.spinner("Preprocessing image & extracting text..."):
                        try:
                            extracted_text, engine_used = extract_text_from_image(
                                rotated_image, ocr_engine, contrast=contrast_level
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
            "Tap the microphone below to record in your browser. If your browser or mobile app "
            "WebView denies microphone permission, upload an audio recording instead."
        )

        recorded_audio = None
        if hasattr(st, "audio_input"):
            recorded_audio = st.audio_input("Record your voice notice")
        else:
            st.warning(
                "Live browser microphone recording requires `streamlit>=1.40.0`. "
                "Use the audio file upload fallback below."
            )

        uploaded_audio = st.file_uploader(
            "Or upload an audio file (WAV, MP3, M4A, OGG, WEBM)",
            type=SUPPORTED_AUDIO_TYPES,
        )

        active_audio = None
        active_ext = "wav"
        if recorded_audio is not None and uploaded_audio is not None:
            audio_choice = st.radio(
                "Both a recording and an uploaded file are present — choose which to transcribe:",
                options=["Microphone Recording", "Uploaded Audio File"],
                horizontal=True,
            )
            if audio_choice == "Microphone Recording":
                active_audio = recorded_audio
                active_ext = (
                    os.path.splitext(getattr(recorded_audio, "name", "mic.wav"))[1]
                    or "wav"
                )
            else:
                active_audio = uploaded_audio
                active_ext = os.path.splitext(uploaded_audio.name)[1] or "wav"
        elif recorded_audio is not None:
            active_audio = recorded_audio
            active_ext = (
                os.path.splitext(getattr(recorded_audio, "name", "mic.wav"))[1] or "wav"
            )
        elif uploaded_audio is not None:
            active_audio = uploaded_audio
            active_ext = os.path.splitext(uploaded_audio.name)[1] or "wav"

        if active_audio is not None:
            st.audio(active_audio)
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
                with st.spinner("Transcribing audio..."):
                    try:
                        transcript = transcribe_voice(
                            active_audio.getvalue(),
                            active_ext,
                            speech_options[spoken_label],
                        )
                        if transcript:
                            st.session_state["notice_text"] = transcript
                            clear_translation_state()
                            st.success("Audio transcribed into the notice editor below.")
                            if transcribe_and_translate:
                                run_translation(
                                    transcript,
                                    direction,
                                    device_label,
                                    st.session_state.get("use_dtu_glossary", True),
                                )
                        else:
                            st.warning(
                                "No speech detected in the audio. Please try again."
                            )
                    except sr.UnknownValueError:
                        st.warning(
                            "Could not understand the audio clearly. Speak closer to the mic or upload a clearer clip."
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
        placeholder="Paste or type your university notice here, or extract it from a photo or voice clip above...",
    )

    use_glossary = st.toggle(
        "Apply DTU Academic Glossary",
        value=True,
        key="use_dtu_glossary",
        help="Normalizes Debre Tabor University terms (Registrar, Department, Regular, Extension, Add & Drop, Final Exam, Senior Essay / Thesis, Notice, Deadline).",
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
            run_translation(notice_input, direction, device_label, use_glossary)

    if st.session_state["translated_text"]:
        st.divider()
        st.subheader("AI Translation Result")
        if st.session_state["translation_meta"]:
            st.caption(st.session_state["translation_meta"])
        if st.session_state.get("glossary_applied"):
            st.caption(
                "📚 DTU Glossary normalized: "
                + ", ".join(st.session_state["glossary_applied"])
            )

        current_translation = st.session_state.get(
            "draft_translation", st.session_state["translated_text"]
        )
        schedule_info = extract_dates_and_times(notice_input, current_translation)
        summary_info = build_notice_summary(
            notice_input, current_translation, schedule_info
        )

        with st.container(border=True):
            st.markdown("**📅 Dates & Deadlines**")
            has_schedule = bool(
                schedule_info["ethiopian_dates"]
                or schedule_info["gregorian_dates"]
                or schedule_info["times"]
            )
            if not has_schedule:
                st.caption("No explicit Ethiopian/Gregorian dates or times detected in this notice.")
            else:
                if schedule_info["ethiopian_dates"]:
                    st.markdown("**Ethiopian → Gregorian Dates:**")
                    for item in schedule_info["ethiopian_dates"]:
                        st.markdown(f"- {item}")
                if schedule_info["gregorian_dates"]:
                    st.markdown("**Gregorian Dates:**")
                    for item in schedule_info["gregorian_dates"]:
                        st.markdown(f"- {item}")
                if schedule_info["times"]:
                    st.markdown("**Ethiopian Local Time → Standard 12-Hour (+6h):**")
                    for item in schedule_info["times"]:
                        st.markdown(f"- {item}")

                notice_title = next(
                    (ln.strip() for ln in notice_input.splitlines() if ln.strip()),
                    "DTU Notice Deadline",
                )
                ics_bytes = build_ics_calendar(
                    schedule_info, summary_info, notice_title, current_translation
                )
                if ics_bytes is not None:
                    st.download_button(
                        label="📅 Add to Calendar (.ics)",
                        data=ics_bytes,
                        file_name="dtu_notice_deadline.ics",
                        mime="text/calendar; charset=utf-8",
                        use_container_width=True,
                    )

        with st.container(border=True):
            st.markdown("**📌 Key Points / ዋና ነጥቦች**")
            st.markdown(f"- **Who it applies to (`ማንን ይመለከታል`):** {summary_info['who']}")
            st.markdown(f"- **When / Deadline (`መቼ ነው / ቀነ-ገደብ`):** {summary_info['when']}")
            st.markdown(
                f"- **Where / Action required (`የት ነው / ምን መደረግ አለበት`):** {summary_info['where_action']}"
            )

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

        st.markdown("### 📤 Copy, Download & Share")
        share_bundle = format_share_bundle(summary_info, draft_text or current_translation)
        st.caption("Click the copy icon in the top-right corner of the box below to copy both Key Points and the Translation.")
        st.code(share_bundle, language=None)

        st.download_button(
            label="⬇️ Download (.txt)",
            data=share_bundle.encode("utf-8"),
            file_name="dtu_translated_notice.txt",
            mime="text/plain; charset=utf-8",
            use_container_width=True,
        )

        share_text = share_bundle
        if len(share_text) > 1500:
            share_text = share_text[:1480].rstrip() + "\n… [truncated]"
        encoded_text = quote(share_text, safe="")
        app_url_encoded = quote("https://dtu-notice-translator.streamlit.app", safe="")
        telegram_url = f"https://t.me/share/url?url={app_url_encoded}&text={encoded_text}"
        whatsapp_url = f"https://wa.me/?text={encoded_text}"

        col_tg, col_wa = st.columns(2)
        with col_tg:
            st.link_button(
                "✈️ Share on Telegram",
                telegram_url,
                use_container_width=True,
            )
        with col_wa:
            st.link_button(
                "💬 Share on WhatsApp",
                whatsapp_url,
                use_container_width=True,
            )


if __name__ == "__main__":
    main()
