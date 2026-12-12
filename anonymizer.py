# anonymizer.py
import re
from pathlib import Path

import streamlit as st
# transformers / huggingface_hub are imported lazily inside load_ner_model(),
# so English mode and app start-up never load PyTorch into memory.

# ====== ค่าตัวแทนเมื่อปกปิดข้อมูล / Replacement tokens ======
ENTITY_TO_ANONYMIZED_TOKEN_MAP = {
    "HN": "[HN_NUMBER]",
    "PERSON": "[PERSON]",
    "LOCATION": "[LOCATION]",
    "ORGANIZATION": "[ORGANIZATION]",
}
NER_GROUPS = {"PERSON", "LOCATION", "ORGANIZATION"}

# ====== Privacy regex rules ======
# ห้ามใช้ \b หน้า HN เพราะภาษาไทยเป็น Unicode word character
# เช่น "ผู้ป่วยHN 123456" จะไม่ match ถ้าใช้ \b
#
# รองรับ:
# HN123456
# HN 123456
# HN.123456
# HN:123456
# HN-123456
# H.N.123456
# ผู้ป่วยHN 123456
# HN No. 123456
# HN NUMBER 123456
# รวมถึง zero-width spaces บางชนิด

_HN_SEP = r"[\s ​‌‍\._:#/\\\-–—]*"

HN_PATTERN = re.compile(
    rf"(?:H{_HN_SEP}N|เอช{_HN_SEP}เอ็น)"
    rf"{_HN_SEP}(?:(?:เลข(?:ที่)?|NO\.?|NUMBER){_HN_SEP})?"
    rf"\d{{3,}}",
    re.IGNORECASE,
)

# Placeholders such as [HN_NUMBER], [PERSON], [NAME]
PLACEHOLDER_PATTERN = re.compile(r"\[[A-Z_]+\]")

# Broken / nested placeholders, e.g. "[HN[ORGANIZATION]MBER]".
# These appeared when NER character offsets did not line up with the text.
BROKEN_PLACEHOLDER_PATTERN = re.compile(r"\[(?:[A-Z_]*\[)+[A-Z_]*\](?:[A-Z_]*\])*")

# ====== English rule-based name masking (no ML model) ======
# Masks person names that follow a title: Mr./Mrs./Ms./Miss/Dr./Prof./Nurse ...
# Names without a title are NOT detected.
EN_NAME_PATTERN = re.compile(
    r"\b(Mr|Mrs|Ms|Miss|Mx|Dr|Prof|Professor|Doctor|Nurse|Sir|Madam)(\.?)\s+"
    r"(?!\[)"                                              # already masked
    r"([A-Z][A-Za-z'\-]+(?:\s+[A-Z][A-Za-z'\-]+){0,2})"    # 1-3 capitalized words
)


def _ui_lang() -> str:
    """Language of status messages, following the app's Thai/English toggle."""
    try:
        return "en" if st.session_state.get("ui_lang_choice") == "English" else "th"
    except Exception:
        return "th"


_STATUS = {
    "loading": {"th": "🚀 กำลังโหลดโมเดล NER...", "en": "🚀 Loading the NER model..."},
    "downloading": {"th": "🔽 กำลังดาวน์โหลดโมเดลจาก Hugging Face...", "en": "🔽 Downloading the model from Hugging Face..."},
    "to_memory": {"th": "⚙️ กำลังโหลดโมเดลเข้าหน่วยความจำ...", "en": "⚙️ Loading the model into memory..."},
    "loaded": {"th": "✅ โหลด NER pipeline เรียบร้อยแล้ว", "en": "✅ NER pipeline loaded"},
    "load_fail": {"th": "❌ โหลดโมเดลล้มเหลว", "en": "❌ Failed to load the model"},
    "anonymizing": {"th": "🔒 กำลังปกปิดข้อมูลส่วนบุคคล…", "en": "🔒 Anonymizing personal data…"},
    "residual": {"th": "❌ Privacy check failed: พบ HN คงเหลือ {n} รายการ",
                 "en": "❌ Privacy check failed: {n} residual HN found"},
    "done": {"th": "✅ ปกปิดข้อมูลส่วนบุคคลเรียบร้อย", "en": "✅ Personal data anonymized"},
}


def _s(key: str) -> str:
    return _STATUS[key][_ui_lang()]


def redact_hn(text):
    """
    Redact HN in all supported formats.
    Safe to call repeatedly.
    """
    if not isinstance(text, str) or not text:
        return text

    return HN_PATTERN.sub(
        ENTITY_TO_ANONYMIZED_TOKEN_MAP["HN"],
        text
    )


def has_residual_hn(text) -> bool:
    """
    ตรวจว่าข้อความยังมี HN-like identifier เหลืออยู่หรือไม่
    """
    if not isinstance(text, str) or not text:
        return False

    return HN_PATTERN.search(text) is not None


def repair_placeholders(text):
    """Replace broken/nested placeholders (e.g. "[HN[ORGANIZATION]MBER]") with one clean token."""
    if not isinstance(text, str) or not text:
        return text
    return BROKEN_PLACEHOLDER_PATTERN.sub("[REDACTED]", text)


def redact_hn_dataframe(df):
    """
    Defense-in-depth:
    ปิด HN ในทุกคอลัมน์ประเภทข้อความ
    ไม่ใช่เฉพาะ 'รายละเอียดการเกิด'
    """
    safe = df.copy()

    for col in safe.select_dtypes(include=["object", "string"]).columns:
        safe[col] = safe[col].map(
            lambda value: redact_hn(value)
            if isinstance(value, str)
            else value
        )

    return safe


def residual_hn_locations(df, max_items: int = 25):
    """
    Scan ทุก text column เพื่อหา HN ที่อาจยังหลงเหลือ

    คืนเฉพาะชื่อคอลัมน์และ row index
    โดยไม่คืนข้อความจริงที่อาจเป็น PHI
    """
    hits = []

    for col in df.select_dtypes(include=["object", "string"]).columns:
        mask = df[col].map(has_residual_hn)

        for idx in df.index[mask]:
            hits.append({
                "column": str(col),
                "row": str(idx)
            })

            if len(hits) >= max_items:
                return hits

    return hits


@st.cache_resource
def load_ner_model():
    """
    ดาวน์โหลด (ครั้งแรก) และโหลดโมเดล NER จาก Hugging Face
    แสดงสถานะด้วยกล่องเดียว (st.status)
    """
    with st.status(
        _s("loading"),
        expanded=True
    ) as status:

        try:
            from huggingface_hub import snapshot_download
            from transformers import pipeline, AutoTokenizer, AutoModelForTokenClassification

            local_dir = Path("model")

            if (
                not local_dir.exists()
                or not any(local_dir.iterdir())
            ):
                st.write(_s("downloading"))

                snapshot_download(
                    repo_id="pythainlp/thainer-corpus-v2-base-model",
                    local_dir=local_dir,
                    local_dir_use_symlinks=False,
                )

            st.write(_s("to_memory"))

            tokenizer = AutoTokenizer.from_pretrained(
                str(local_dir)
            )

            model = AutoModelForTokenClassification.from_pretrained(
                str(local_dir)
            )

            ner_pipeline = pipeline(
                "token-classification",
                model=model,
                tokenizer=tokenizer,
                device=-1,
                aggregation_strategy="simple",
            )

            status.update(
                label=_s("loaded"),
                state="complete"
            )

            return ner_pipeline

        except Exception as e:
            status.update(
                label=f"{_s('load_fail')}: {e}",
                state="error"
            )

            return None


def _clean_word(word: str) -> str:
    """NER 'word' output may contain sentencepiece markers (▁) or extra spaces."""
    return (word or "").replace("▁", " ").strip()


def _compact(s: str) -> str:
    return re.sub(r"[\s▁]+", "", s or "")


def _overlaps(a, b) -> bool:
    return not (a[1] <= b[0] or b[1] <= a[0])


def _entity_spans(text: str, ent: dict):
    """
    Return the character span(s) to replace for one NER entity.

    The Thai tokenizer can shift NER offsets (start/end) relative to the original text,
    which previously cut placeholders apart (e.g. "[HN[ORGANIZATION]..."). Each offset is
    therefore checked against the entity's own text. If it does not match, the entity text
    is searched for in the string instead (so a detected name is still removed).
    """
    start, end = int(ent.get("start", 0)), int(ent.get("end", 0))
    word = _clean_word(ent.get("word", ""))
    if not word:
        return []

    # 1) offsets are correct
    if 0 <= start < end <= len(text) and _compact(text[start:end]) == _compact(word):
        return [(start, end)]

    # 2) offsets drifted: find the entity text itself (skip 1-character fragments)
    if len(_compact(word)) < 2:
        return []
    return [(m.start(), m.end()) for m in re.finditer(re.escape(word), text)]


def anonymize_text(text: str, ner_model):
    """
    ปกปิดข้อมูลในหนึ่งข้อความแบบ defense-in-depth

    ขั้นตอน:
    1) deterministic HN redaction
    2) NER สำหรับ PERSON / LOCATION / ORGANIZATION
       (ตรวจตำแหน่งที่ NER ให้มาก่อนแทนที่ และไม่แทนที่ทับ placeholder)
    3) ซ่อม placeholder ที่เสีย + deterministic HN redaction ซ้ำอีกครั้งก่อนคืนค่า

    ข้อสำคัญ:
    ต่อให้ NER fail ก็ยังต้องปิด HN ได้
    """

    if not isinstance(text, str) or not text.strip():
        return text

    # ---------- Pass 1: deterministic HN redaction ----------
    anonymized = redact_hn(text)

    # ต่อให้ NER โหลดไม่ได้ ก็ต้องคืนข้อความที่ปิด HN แล้ว
    if not ner_model:
        return redact_hn(anonymized)

    try:
        placeholder_spans = [
            (m.start(), m.end())
            for m in PLACEHOLDER_PATTERN.finditer(anonymized)
        ]

        ner_results = ner_model(anonymized) or []

        # Collect replacements in ORIGINAL coordinates first
        candidates = []
        for ent in ner_results:
            group = ent.get("entity_group")
            if group not in NER_GROUPS:
                continue
            for span in _entity_spans(anonymized, ent):
                if any(_overlaps(span, ps) for ps in placeholder_spans):
                    continue
                candidates.append((span[0], span[1], ENTITY_TO_ANONYMIZED_TOKEN_MAP[group]))

        # Keep non-overlapping spans (longer span wins when two overlap)
        chosen = []
        for c in sorted(candidates, key=lambda x: (-(x[1] - x[0]), x[0])):
            if not any(_overlaps((c[0], c[1]), (k[0], k[1])) for k in chosen):
                chosen.append(c)

        # Replace from the end of the text backwards so earlier offsets stay valid
        for start, end, token in sorted(chosen, key=lambda x: x[0], reverse=True):
            anonymized = anonymized[:start] + token + anonymized[end:]

        # ---------- Pass 2: clean-up + deterministic HN redaction ----------
        return redact_hn(repair_placeholders(anonymized))

    except Exception:
        # ถ้า NER error ต้องไม่ทำให้ HN หลุด
        return redact_hn(repair_placeholders(anonymized))


def anonymize_text_en(text):
    """
    Rule-based de-identification for ENGLISH text (no ML model):
    HN numbers + person names that follow a title (Mr./Mrs./Ms./Dr./Nurse ...).
    """
    if not isinstance(text, str) or not text.strip():
        return text
    s = redact_hn(text)
    s = EN_NAME_PATTERN.sub(
        lambda m: f"{m.group(1)}{m.group(2)} {ENTITY_TO_ANONYMIZED_TOKEN_MAP['PERSON']}", s
    )
    return redact_hn(s)


def anonymize_column(
    df,
    text_col: str,
    ner_model,
    out_col: str = "รายละเอียดการเกิด_Anonymized",
    mode: str = "thai_ner",
):
    """
    ปกปิดทั้งคอลัมน์ พร้อม progress bar

    mode:
      "thai_ner"      - HN rules + Thai NER model (default, for HRMS exports in Thai)
      "english_rules" - HN rules + English title-based name rules (no ML model)
    """

    if text_col not in df.columns:
        df[out_col] = df.get(text_col, "")
        return df

    with st.status(
        _s("anonymizing"),
        expanded=True
    ) as status:

        n = len(df)
        pbar = st.progress(0)

        texts = df[text_col].astype(str).tolist()

        out = []

        for i, txt in enumerate(
            texts,
            start=1
        ):
            if mode == "english_rules":
                out.append(anonymize_text_en(txt))
            else:
                out.append(anonymize_text(txt, ner_model))

            pbar.progress(
                int(
                    i * 100
                    / max(n, 1)
                )
            )

        df[out_col] = out

        # ---------- Privacy verification ----------
        residual_mask = df[out_col].map(
            has_residual_hn
        )

        residual_count = int(
            residual_mask.sum()
        )

        if residual_count > 0:
            status.update(
                label=_s("residual").format(n=residual_count),
                state="error"
            )

            raise ValueError(
                "Residual HN detected after anonymization"
            )

        status.update(
            label=_s("done"),
            state="complete"
        )

        return df
