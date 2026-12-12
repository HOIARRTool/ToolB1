# File: ai_assistant.py
# Bilingual (Thai / English) version
# - System instructions are written in English (suitable for reporting in a manuscript)
# - The NRLS & HRMS knowledge base is kept exactly as the official Thai source
# - Output language follows the language of the incident description
#   (Thai input -> Thai report, English input -> English report)

# ==============================================================================
# IMPORT LIBRARIES
# ==============================================================================
import os
import pandas as pd
import re
from datetime import datetime
import numpy as np
import statsmodels.api as sm

try:
    import google.generativeai as genai
except ImportError:
    genai = None


# ==============================================================================
# LANGUAGE DETECTION
# ==============================================================================
THAI_CHAR_PATTERN = re.compile(r"[฀-๿]")
LATIN_CHAR_PATTERN = re.compile(r"[A-Za-z]")

# Thai clinical notes usually contain many English medical terms,
# so a fairly low share of Thai letters is enough to treat the text as Thai.
THAI_RATIO_THRESHOLD = 0.20


def detect_language(text: str) -> str:
    """
    Detect the language of the incident description.
    Returns "th" for Thai and "en" for English.
    """
    thai_count = len(THAI_CHAR_PATTERN.findall(text or ""))
    latin_count = len(LATIN_CHAR_PATTERN.findall(text or ""))
    total = thai_count + latin_count

    if total == 0:
        return "th"  # default for empty / symbol-only input

    return "th" if thai_count / total >= THAI_RATIO_THRESHOLD else "en"


def resolve_language(incident_description: str, language: str | None = None) -> str:
    """Use the explicit language if given ("th"/"en"), otherwise auto-detect."""
    if language and language.lower() in ("th", "en"):
        return language.lower()
    return detect_language(incident_description)


# ==============================================================================
# UI / SYSTEM MESSAGES (bilingual)
# ==============================================================================
MESSAGES = {
    "no_library": {
        "th": "ขออภัยครับ ไลบรารี google.generativeai ไม่ได้ถูกติดตั้ง",
        "en": "Sorry, the google.generativeai library is not installed.",
    },
    "no_api_key": {
        "th": "ไม่พบ GEMINI_API_KEY ใน Environment Variables กรุณาตั้งค่า GEMINI_API_KEY ใน Render ก่อนใช้งาน",
        "en": "GEMINI_API_KEY was not found in the environment variables. Please set GEMINI_API_KEY in Render before use.",
    },
    "no_model": {
        "th": "ไม่พบชื่อ Gemini model ที่สามารถใช้งานได้ กรุณาตั้งค่า GEMINI_MODEL_PRIMARY",
        "en": "No usable Gemini model name was found. Please set GEMINI_MODEL_PRIMARY.",
    },
    "empty_response": {
        "th": "ไม่มีข้อความตอบกลับ",
        "en": "empty response",
    },
    "all_failed": {
        "th": "ขออภัยค่ะ ระบบไม่สามารถเชื่อมต่อ Gemini API ได้หลังจากลอง fallback ทั้งหมดแล้ว\n\nรายการ error ล่าสุดที่ตรวจพบ:\n",
        "en": "Sorry, the system could not connect to the Gemini API after trying all fallbacks.\n\nMost recent errors:\n",
    },
}


def msg(key: str, lang: str) -> str:
    return MESSAGES[key].get(lang, MESSAGES[key]["th"])


# ==============================================================================
# AI FUNCTION 2: CASE CONSULTATION
# ==============================================================================

# Domain keywords: Thai + English. Labels are English (category names).
DOMAINS = {
    "Medication / Drug-related": [
        "ยา", "drug", "medication", "แพ้ยา", "adr", "ade", "dose", "โดส",
        "ฉีด", "ให้ยา", "dispense", "prescribe", "hyoscine", "antibiotic",
        "allergy", "injection", "infusion",
    ],
    "Patient Identification": [
        "ผิดคน", "ระบุตัวตน", "hn", "ชื่อสกุล", "patient identification",
        "wrong patient", "สลับคน", "misidentification",
    ],
    "Diagnosis / Assessment / Treatment delay": [
        "วินิจฉัย", "diagnosis", "missed", "delay", "delayed", "ล่าช้า", "ประเมิน",
        "assessment", "fast track", "triage", "under triage", "over triage",
    ],
    "Procedure / Surgery / Anesthesia": [
        "ผ่าตัด", "หัตถการ", "procedure", "surgery", "operation", "anesthesia",
        "anaesthesia", "ระงับความรู้สึก", "bleeding", "pneumothorax", "complication",
    ],
    "Laboratory / Radiology / Diagnostic test": [
        "lab", "laboratory", "ห้องปฏิบัติการ", "ผลตรวจ", "critical", "xray", "x-ray",
        "ct", "mri", "รังสี", "radiology", "สิ่งส่งตรวจ", "specimen",
    ],
    "Infection Prevention and Control": [
        "ติดเชื้อ", "infection", "cauti", "vap", "clabsi", "ssi", "ล้างมือ",
        "hand hygiene", "isolation", "แพร่กระจายเชื้อ", "outbreak",
    ],
    "Communication / Handoff / Documentation": [
        "สื่อสาร", "ส่งต่อข้อมูล", "handoff", "handover", "เวชระเบียน", "บันทึก",
        "documentation", "medical record", "ไม่รายงาน", "รายงานล่าช้า", "miscommunication",
    ],
    "Equipment / Device / IT system": [
        "เครื่องมือ", "อุปกรณ์", "device", "equipment", "infusion pump", "ระบบล่ม",
        "his", "lis", "software", "network", "คอมพิวเตอร์", "computer", "system down",
    ],
    "Environment / Facility / Security": [
        "สิ่งแวดล้อม", "อาคาร", "น้ำ", "ไฟฟ้า", "ลิฟต์", "ห้องน้ำ",
        "ความปลอดภัย", "ทรัพย์สิน", "ขโมย", "ทำร้าย", "อาละวาด",
        "building", "power outage", "elevator", "toilet", "theft", "stolen",
        "assault", "violence", "aggressive",
    ],
    "Referral / Transfer / Continuity of Care": [
        "ส่งต่อ", "refer", "referral", "transfer", "รถพยาบาล", "ambulance",
        "continuity", "จำหน่าย", "discharge", "กลับมา er", "readmission", "revisit",
    ],
    "Complaint / Legal / Reputation": [
        "ร้องเรียน", "ฟ้อง", "คดี", "สื่อ", "social", "ดราม่า", "เสียชื่อเสียง",
        "complaint", "lawsuit", "litigation", "social media",
    ],
    "Privacy / Cybersecurity / Data": [
        "ข้อมูลส่วนบุคคล", "privacy", "pdpa", "ข้อมูลรั่ว", "cyber",
        "confidentiality", "integrity", "availability", "data breach", "data leak",
    ],
    "Blood Transfusion": [
        "เลือด", "transfusion", "blood", "ส่วนประกอบของเลือด", "ให้เลือด",
    ],
    "Fall / Pressure injury / Patient harm": [
        "ตกเตียง", "fall", "fell", "แผลกดทับ", "pressure injury", "pressure ulcer",
        "bedsore", "บาดเจ็บ", "injury",
    ],
}

# Process checks: key is a stable ID, labels are bilingual.
PROCESS_CHECKS = {
    "verified": {
        "label": {"th": "มีการระบุว่าตรวจสอบแล้ว", "en": "Process stated as verified/checked"},
        "keywords": ["ตรวจสอบแล้ว", "reviewed", "confirmed", "verified", "checked", "double-checked"],
    },
    "no_prior_risk": {
        "label": {"th": "ไม่มีประวัติเสี่ยงเดิม", "en": "No prior risk history"},
        "keywords": ["ไม่มีประวัติ", "ไม่พบประวัติ", "no history", "nka", "nkda",
                     "no known allergy", "no known drug allergy"],
    },
    "right_patient": {
        "label": {"th": "ทำถูกคน", "en": "Right patient"},
        "keywords": ["ถูกคน", "right patient", "ยืนยันตัวตน", "identify", "identified",
                     "identity confirmed"],
    },
    "right_item": {
        "label": {"th": "ทำถูกชนิด/ถูกคำสั่ง", "en": "Right drug/procedure/order"},
        "keywords": ["ถูกยา", "ถูกชนิด", "ถูกคำสั่ง", "right drug", "right procedure",
                     "right test", "as ordered"],
    },
    "right_dose_route_time": {
        "label": {"th": "ทำถูกขนาด/ถูกวิธี/ถูกเวลา", "en": "Right dose/route/time"},
        "keywords": ["ถูกโดส", "ถูกขนาด", "ถูกวิธี", "ถูกเวลา", "right dose",
                     "right route", "right time"],
    },
    "monitoring": {
        "label": {"th": "มีการเฝ้าระวังหรือติดตามหลังทำ", "en": "Post-event monitoring/follow-up"},
        "keywords": ["observe", "observed", "เฝ้าระวัง", "ติดตามอาการ", "monitor",
                     "monitored", "follow up", "follow-up"],
    },
    "adverse_outcome": {
        "label": {"th": "มีอาการหรือผลลัพธ์ไม่พึงประสงค์หลังเหตุการณ์",
                  "en": "Adverse symptom/outcome after the event"},
        "keywords": ["หลัง", "กลับมา", "อาการ", "ผื่น", "คัน", "ปวด", "เสียชีวิต", "บาดเจ็บ",
                     "ทรุด", "complication", "adverse", "harm", "rash", "itch", "pain",
                     "death", "died", "deteriorat", "injury"],
    },
    "delay": {
        "label": {"th": "มีความล่าช้า", "en": "Delay present"},
        "keywords": ["delay", "delayed", "ล่าช้า", "รอนาน", "ไม่ทัน", "เกินเวลา",
                     "late", "prolonged wait"],
    },
    "communication": {
        "label": {"th": "มีข้อมูลการสื่อสารหรือส่งต่อ", "en": "Communication/handoff information present"},
        "keywords": ["แจ้ง", "รายงาน", "สื่อสาร", "ส่งต่อ", "handoff", "handover", "refer",
                     "reported", "informed", "notified"],
    },
}


def _keyword_in_text(keyword: str, text: str) -> bool:
    """
    Thai keywords: substring match (Thai has no spaces between words).
    English keywords: word-boundary match, so short terms such as
    "his", "ct", "hn", "ade" do not match inside "this", "action", "john", "made".
    Keywords ending with a stem (e.g. "deteriorat") match as a prefix.
    """
    keyword = keyword.lower()
    if THAI_CHAR_PATTERN.search(keyword):
        return keyword in text
    if keyword == "deteriorat":
        return re.search(r"\bdeteriorat", text) is not None
    return re.search(rf"(?<![a-z0-9]){re.escape(keyword)}(?![a-z0-9])", text) is not None


def build_general_verification_context(incident_description: str, lang: str = "th") -> str:
    """
    Build a preliminary verification context for any incident type, so the AI can
    separate facts, verified processes, event type, and missing information
    before interpreting the event or assigning NRLS/HRMS codes.
    """
    text = (incident_description or "").lower()

    detected_domains = [
        domain for domain, keywords in DOMAINS.items()
        if any(_keyword_in_text(k, text) for k in keywords)
    ]

    detected_checks = [
        check["label"][lang] for check in PROCESS_CHECKS.values()
        if any(_keyword_in_text(k, text) for k in check["keywords"])
    ]

    if not detected_domains:
        detected_domains = [
            "No clear domain identified from keywords; the AI should judge from context"
            if lang == "en" else
            "ยังไม่สามารถระบุ domain ได้ชัดเจนจาก keyword ควรให้ AI พิจารณาจากบริบท"
        ]

    if not detected_checks:
        detected_checks = [
            "No text clearly indicating that any process was verified"
            if lang == "en" else
            "ยังไม่พบข้อความที่บ่งชี้ว่ามีการตรวจสอบกระบวนการใดชัดเจน"
        ]

    domain_lines = chr(10).join(f"- {item}" for item in detected_domains)
    check_lines = chr(10).join(f"- {item}" for item in detected_checks)

    return f"""
    [Preliminary System Verification Context]

    Event domains detected from keywords:
    {domain_lines}

    Information or processes mentioned in the report:
    {check_lines}

    Cautions for the AI:
    - Do not immediately conclude that an individual or a process was at fault.
    - Separate "process error" from "adverse outcome / complication / disease progression / patient factor".
    - If information is incomplete, state that it requires further verification.
    - Use hedged language such as "may be considered", "preliminary data suggest",
      "insufficient evidence so far" instead of definitive statements.
    """


# ==============================================================================
# HELPER FUNCTION: GEMINI FALLBACK RESPONSE
# ==============================================================================
def get_gemini_fallback_response(prompt: str, lang: str = "th") -> str:
    """
    Call the Gemini API with fallback.
    - Supports multiple API keys from the Render environment
    - Supports multiple Gemini models in a defined order
    - If a key/model fails (quota exceeded, 429, 403, model unavailable),
      the next one is tried automatically
    """

    if not genai:
        return msg("no_library", lang)

    # -----------------------------
    # 1) API key fallback list
    # -----------------------------
    api_keys = [
        os.getenv("GEMINI_API_KEY"),
        os.getenv("GEMINI_API_KEY_FALLBACK_1"),
        os.getenv("GEMINI_API_KEY_FALLBACK_2"),
        os.getenv("GEMINI_API_KEY_FALLBACK_3"),
    ]
    api_keys = [key for key in api_keys if key and key.strip()]

    if not api_keys:
        return msg("no_api_key", lang)

    # -----------------------------
    # 2) Model fallback list
    # -----------------------------
    model_names = [
        os.getenv("GEMINI_MODEL_PRIMARY", "gemini-2.5-flash"),
        os.getenv("GEMINI_MODEL_FALLBACK_1", "gemini-2.0-flash"),
        os.getenv("GEMINI_MODEL_FALLBACK_2", "gemini-2.0-pro"),
        os.getenv("GEMINI_MODEL_FALLBACK_3", "gemini-2.5-flash"),
    ]

    # Remove empty values and duplicates while keeping order
    cleaned_models = []
    for model_name in model_names:
        if model_name and model_name.strip() and model_name.strip() not in cleaned_models:
            cleaned_models.append(model_name.strip())

    if not cleaned_models:
        return msg("no_model", lang)

    # -----------------------------
    # 3) Try each API key + each model
    # -----------------------------
    errors = []

    for key_index, api_key in enumerate(api_keys, start=1):
        try:
            genai.configure(api_key=api_key)

            for model_name in cleaned_models:
                try:
                    model = genai.GenerativeModel(model_name)
                    response = model.generate_content(prompt)

                    if response and hasattr(response, "text") and response.text:
                        return response.text

                    errors.append(
                        f"API key #{key_index}, model {model_name}: {msg('empty_response', lang)}"
                    )

                except Exception as model_error:
                    errors.append(
                        f"API key #{key_index}, model {model_name}: {type(model_error).__name__}: {model_error}"
                    )
                    continue

        except Exception as key_error:
            errors.append(
                f"API key #{key_index}: {type(key_error).__name__}: {key_error}"
            )
            continue

    # -----------------------------
    # 4) If all fallbacks failed
    # -----------------------------
    recent_errors = "\n".join(f"- {e}" for e in errors[-10:])
    return msg("all_failed", lang) + recent_errors


# ==============================================================================
# KNOWLEDGE BASE (official Thai NRLS & HRMS / 3P Safety source - kept verbatim)
# ==============================================================================
KNOWLEDGE_BASE = """
    [รหัส NRLS & HRMS]
   CSD101 เกิดปัญหาใน Dental Tx ผู้ป่วยโรค DM เช่น Hypo-Hyperglycemia/แผลหายช้า/Advance Periodontitis
    CSD102 เกิดปัญหาใน Dental Tx in Hemorrhagic disorders เช่น Spontaneous or prolong bleeding/Delayed healing
    CSD103 เกิด Airway obstruction ในโรค Ludwig's Angina
    CSD104 เกิด Allergy to Local anesthesia ใน Dental Tx
    CSD105 เกิด Chest pain/Acute MI ใน Dental Tx ผู้ป่วยโรค Angina pectoris or MI
    CSD106 เกิด Subacute bacterial endocarditis ใน Dental Tx ผู้ป่วยโรคลิ้นหัวใจหรือใส่ลิ้นหัวใจเทียม
    CSD107 เกิด Tumor that extends to malignancy ในโรค Oral lesion แผลในช่องปาก
    CSD108 เกิดภาวะฉุกเฉินใน Emergency in dental clinic เช่น Syncope/Hyperventilation/Toxic effect of local anesthesia
    CSD109 เกิดภาวะแทรกซ้อนในผู้ป่วย Head and neck cancer therapy เช่น Osteoradionecrosis/Halitosis/Mucositis
    CSD110 เกิดภาวะแทรกซ้อนใน Oral surgery/Simple-Surgical extraction เช่น Bleeding/Pain and Swelling/Fibrinolytic alveolitis
    CSD111 แผลถอนฟันหายช้าและติดเชื้อ ในผู้ป่วย HIV/Immunosuppressive/On steroid
    GOE101 เกิดปัญหาด้านการควบคุมการเงิน เช่น ไม่กำหนดระเบียบ/ผู้รับผิดชอบ, ไม่มีเอกสารหลักฐานกำกับ, ขาดการตรวจสอบหรือสอบทาน เป็นต้น
    GOE201 เกิดปัญหาด้านการควบคุมงบประมาณ เช่น ไม่กำหนดระเบียบ/ผู้รับผิดชอบ, ไม่มีทะเบียนคุม/เอกสารหลักฐานกำกับ, ขาดการตรวจสอบหรือสอบทาน เป็นต้น
    CPE101 Un-planed Cardiopulmonary Resuscitation (CPR)
    CPE201 Sepsis with death
    CPE202 ผู้ป่วย Acute Coronary Syndrome ไม่ได้รับการตรวจรักษาในช่วงเวลา golden period
    CPE203 Acute Ischemic Stroke ที่ให้การรักษาไม่ทัน golden period
    CPE204 เกิดภาวะแทรกซ้อนจากการทำ Cardiopulmonary Resuscitation (CPR)
    CPE301 PPH with Complicate
    CPE302 มารดาเสียชีวิตจากการคลอด
    CPE303 ทารกเสียชีวิตจากการคลอด
    CPE304 ภาวะแทรกซ้อนจากการคลอดที่ป้องกันได้เกิดขึ้นกับมารดา
    CPE305 ภาวะแทรกซ้อนจากการคลอดที่ป้องกันได้เกิดขึ้นกับทารก (Birth injury)
    CPE306 Severe Birth Asphyxia
    CPE401 ผู้ป่วยฉุกเฉินไม่ได้รับการตรวจรักษาภายในระยะเวลา 30 นาที
    CPE402 Under triage
    CPE403 Over triage
    CPE404 ผู้ป่วยไม่รอตรวจ ไม่พึงพอใจ ร้องเรียน
    CPE405 Delay Diagnosis and Delay treatment ในผู้ป่วย ฉุกเฉิน และผู้ป่วย Fast Track
    CPE406 ผู้ป่วยเสียชีวิตที่ห้องฉุกเฉินระหว่างรอการตรวจรักษา
    CPE407 Missed Diagnosis
    CPE408 Un-planed ICU ในผู้ป่วยฉุกเฉิน/ผู้ป่วยวิกฤติ
    CPE409 ผู้ป่วยได้รับการตรวจรักษาในห้องฉุกเฉินนานมากกว่า 2 ชั่วโมงก่อน Admit หรือนานมากกว่า 4 ชั่วโมงก่อนการจำหน่ายกลับบ้าน
    CPE410 เกิดอุบัติภัยหมู่ที่ให้ความช่วยเหลือได้ไม่ทันเวลา
    CPE411 เกิด disaster หรือภาวะฉุกเฉินที่ไม่พึงประสงค์ต่างๆ ที่ ER
    GPE101 อันตรายจากโครงสร้างอาคารสถานที่และสิ่งแวดล้อมเชิงกายภาพ เช่น แสง เสียง ฝุ่นละออง มีเชื้อรา เป็นต้น
    GPE102 ห้องแยกโรค/Isolation room มีการระบายอากาศไม่เหมาะสม และ/หรือ ไม่เป็นไปตามเกณฑ์มาตรฐาน
    GPE201 บุคลากรได้รับผลกระทบ Psychosocial factors จากผู้บังคับบัญชา หรือเพื่อนร่วมงาน
    GPE202 บุคลากรไม่มี work-life balance
    GPE203 บรรยากาศในการทำงานและสภาวะแวดล้อมไม่เหมาะสม
    GPE204 บุคลากรได้ทำงานในตำแหน่งที่ไม่มีความชำนาญ และไม่มีการเตรียมความพร้อม
    GPE205 เกิดปัญหาด้านการจัดการสภาพแวดล้อมในการให้บริการ เช่น ไม่มีป้ายให้คำแนะนำ/บอกทาง, ไม่มีทางหนีไฟหรือมีแต่ไม่พร้อมใช้/มีสิ่งกีดขวาง, ลิฟต์ขัดข้อง มีคนติดในลิฟต์ หรือ ลิฟต์ไม่พร้อมใช้งาน/ชำรุด/ติดค้าง
    GPE206 เกิดปัญหาด้านการควบคุมสิ่งแวดล้อมในสถานที่ทำงาน เช่น ระบบน้ำอุปโภค-บริโภคไม่เพียงพอ/ไม่พร้อมใช้, ระบบไฟฟ้าไม่เพียงพอ ไม่พร้อมใช้/ดับ/ช็อต/กระพริบ, การบำบัดน้ำเสีย/กำจัดขยะ ไม่ถูกวิธี/ไม่ได้มาตรฐาน
    GPE207 เกิดปัญหาความไม่ปลอดภัย/ขาดการปฏิบัติหรือไม่ปฏิบัติตามนโยบายความปลอดภัย เช่น ทรัพย์สินสูญหาย/ถูกลักขโมย เป็นต้น
    GPE301 บุคลากรได้รับภัยคุกคามหรือถูกทำร้ายทางวาจาจากบุคคลภายใน
    GPE302 บุคลากรได้รับภัยคุกคามหรือถูกทำร้ายทางกายจากบุคคลภายใน
    GPE303 บุคลากรได้รับภัยคุกคามหรือถูกทำร้ายทางวาจาจากผู้ป่วยและญาติหรือบุคคลภายนอก
    GPE304 บุคลากรได้รับภัยคุกคามหรือถูกทำร้ายทางกายจากผู้ป่วยและญาติหรือบุคคลภายนอก
    GPE305 เกิดกรณีความไม่สงบในสถานพยาบาล เช่น เมาสุราอาละวาด 
    CSE101 Iris prolapsed ใน ECCE
    CSE102 Rupture posterior capsule ใน ECCE
    CSE103 Rupture posterior capsule ใน Phaco with IOL
    CSE104 กระจกตาบวม ใน ECCE
    CSE105 กระจกตาบวม ใน Phaco with IOL
    CSE106 Endophthalmitis ใน ECCE  
    CSE107 Endophthalmitis ใน Phaco with IOL  
    CSE108 Endophthalmitis ใน Intravitreous  
    CSE201 เกิดภาวะแทรกซ้อนในการทำ Tracheostomy Tube (เช่น Subcutaneous Emphysema/Bleeding/Pneumothorax/T-E fistula/Nerve injury)
    CSE202 เกิดภาวะแทรกซ้อนใน Thyroidectomy (เช่น Nerve injury/Hematoma/Hypoparathyroidism/Dysphagia)
    CSE203 เกิดภาวะแทรกซ้อนใน Tonsillectomy (เช่น Bleeding/Nasopharyngeal stenosis)
    CSG101 เกิดปัญหา in VBAC (Vaginal Birth after Cesarean) เช่น Uterine rupture/ตกเลือด
    CSG102 เกิดปัญหาใน Preeclampsia (เช่น Eclampsia/HELLP Syndrome/Severe eclampsia/Abruption/SE from MgSO4)
    CSG103 เกิดปัญหาใน Pregnancy with GDM (เช่น Polyhydramnios/PIH/Macrosomia/DFIU)
    CSG104 เกิดปัญหาใน Pregnancy with HIV เช่น M-F transmission
    CSG105 เกิดภาวะวิกฤติใน Placenta Previa (เช่น APH/PPH)
    CSG106 เกิดภาวะแทรกซ้อนใน Amniocentesis (เช่น Haemorrhage/Sepsis/Fetal loss/Abort/Uterine contraction)
    CSG107 เกิดปัญหาใน Premature Contraction (เช่น Preterm labour/SE from Inhibit)
    CSG201 เกิดปัญหาใน Twin (เช่น Preterm labour/PROM/ PPH/Birth asphyxia/PIH/Discordant twin)
    CSG301 เกิด TOA (Tubo-ovarian abscess) ใน PID (Pelvic Inflammatory Disease)
    CSG302 เกิดภาวะวิกฤติ ใน Abort (เช่น Embolism/Shock)
    CSG303 เกิดภาวะวิกฤติใน Ectopic pregnancy (เช่น Rupture/Shock)
    CSG304 เกิดภาวะวิกฤติใน Ovarian tumor (เช่น Rupture/Twist)
    CSG305 เกิดภาวะแทรกซ้อนใน CIN (Cervical of intraepithelial neoplasia) (เช่น Persistence/Recurrent/CA Cervix)  
    CSG306 เกิดภาวะแทรกซ้อนใน Myoma uteri (เช่น Hypermenorrhea/Infertile/Urinary Incontenence)
    GPI101 บุคลากรถูกวัสดุอุปกรณ์มีคมทิ่มตำ
    GPI102 บุคลากรสัมผัสเลือดหรือสารคัดหลั่งบริเวณเยื่อบุหรือผิวหนังที่มีแผล (mucous membrane and non-intact skin exposure to blood and body fluid)
    GPI103 บุคลากรไม่ได้รับการสร้างภูมิคุ้มกันโรคก่อนสัมผัส (pre-exposure prophylaxis, active immunization) ที่เหมาะสมตามลำดับความสำคัญและหน้าที่
    GPI104 บุคลากรไม่ได้รับการป้องกันการติดเชื้อหลังสัมผัสเชื้อที่อาจก่อโรคได้จากการปฏิบัติงาน (post-exposure prophylaxis, passive immunization)
    GPI201 บุคลากรติดเชื้อที่แพร่ทางอากาศ (airborne transmission) จากการปฏิบัติงาน ได้แก่ วัณโรค หัด และอีสุกอีใส
    GPI202 บุคลากรติดเชื้อที่แพร่ผ่านละอองฝอย (droplet transmission) จากการปฏิบัติงาน เช่น ไข้หวัดใหญ่ หัดเยอรมัน ฯลฯ
    GPI203 บุคลากรติดเชื้อที่แพร่ทางการสัมผัส (contact transmission) จากการปฏิบัติงาน เช่น เอชไอวี ตับอักเสบบี ตับอักเสบซี ฯลฯ
    GPI204 บุคลากรติดเชื้อที่แพร่ผ่านพาหะ (vector borne transmission) จากการปฏิบัติงาน เช่น ไข้เลือดออก ซิก้า ฯลฯ
    CPI101 ไม่ล้างมือ/ล้างไม่เหมาะสมตามข้อบ่งชี้ของการทำความสะอาดมือ (5 moments for hand hygiene)
    CPI201 CAUTI: Catheter Associated Urinary Tract Infection
    CPI202 VAP: Ventilator-Associated Pneumonia
    CPI203 CLABSI: Central Line-Associated Bloodstream Infection
    CPI204 การไม่ปฏิบัติตามแนวทางป้องกันการแพร่กระจายเชื้อก่อโรคในสถานพยาบาล Standard Precautions (ยกเว้นการล้างมือ) 
    CPI205 เกิดการติดเชื้อในกระแสโลหิตจากการสอดใส่สายสวนทางหลอดเลือดดำส่วนปลาย (Peripheral Line Associated Bloodstream -PLABSI)
    CPI301 การเกิดระบาดโรคอุบัติใหม่ อุบัติซ้ำ
    CPI302 เกิดการระบาดของโรคที่ป้องกันได้ด้วยวัคซีน (Vaccine Preventable Disease) ภายในโรงพยาบาล
    CPI303 เกิดการระบาดของโรคติดต่ออื่นๆ (Other Communication Disease) ภายในโรงพยาบาล
    CPI401 การเกิดการติดเชื้อดื้อยา
    GOI101 เกิดปัญหาด้าน Hardware/อุปกรณ์คอมพิวเตอร์ เช่น ไม่มีแผนบริหารจัดการ/ไม่เพียงพอ/ไม่พร้อมใช้/ใช้ไม่ตรงวัตถุประสงค์/ใช้ผิดวิธี- เทคนิค
    GOI102 เกิดปัญหาด้าน Network & Security เช่น ไม่พร้อมใช้/ระบบล่ม/มีการเข้าถึงโดยผู้ไม่มีสิทธิ์
    GOI103 เกิดปัญหาด้าน Software เช่น ไม่เข้ากับ hardware/ไม่พร้อมใช้/ไม่ตอบสนองความต้องการ/ใช้ผิดวิธี-เทคนิค
    GOI104 เกิดปัญหาด้าน User & IT Team เช่น ไม่มอบหมายผู้รับผิดชอบ/ไม่พร้อม/ไม่ครอบคลุมบทบาทหน้าที่/ขาดความรู้และทักษะ
    GOI105 เกิดปัญหาด้านข้อมูล สารสนเทศ เช่น ไม่ถูกต้อง/ไม่ครบถ้วน/ไม่น่าเชื่อถือ/ไม่เป็นปัจจุบัน
    GOI106 เกิดปัญหาด้านระบบ/กระบวนการสื่อสาร เช่น ไม่มีแผน/วิธีการหรือช่องทางการสื่อสาร, ไม่สื่อสารหรือสื่อสารไม่ต่อเนื่อง/ไม่ครบถ้วน, ขาดการติดตามประเมินผลการสื่อสาร
    GOI107 โปรแกรม/ระบบสารสนเทศทางการแพทย์ เช่น HIS, LIS, โปรแกรมระบบยา ล่ม/ไม่สามารถใช้งานได้ นานเกินกว่าระยะเวลาที่ประกันเวลาไว้
    GOI108 โปรแกรม/ระบบสารสนเทศการบริการอื่นๆ ที่ไม่ใช่บริการทางการแพทย์ ล่ม/ไม่สามารถใช้งานได้ นานเกินกว่าระยะเวลาที่ประกันเวลาไว้
    GOI201 เกิดปัญหาด้านการควบคุมทรัพย์สิน เช่น ไม่กำหนดระเบียบ/ผู้รับผิดชอบ, ไม่มีทะเบียนคุม/เอกสารหลักฐานกำกับ, ขาดการตรวจสอบหรือสอบทาน
    GOI202 เกิดปัญหาด้านระบบบริหารการพัสดุ เช่น ไม่กำหนดระเบียบ/แผนความต้องการและการจัดหา, ไม่มีทะเบียนคุม/การตรวจรับ/การบำรุงรักษา, ขาดการควบคุมการแจกจ่าย/การจำหน่าย
    GOI203 เกิดปัญหาด้านการควบคุมการใช้ทรัพยากร เช่น จัดสรรไม่เหมาะสม/ใช้ไม่คุ้ม-ไม่ถูกตามมาตรฐาน/บุคลากรไม่ปฏิบัติตามข้อกำหนด-ขาดทักษะการใช้
    GOI204 เกิดปัญหาด้านอุปกรณ์เทคโนโลยีทางการแพทย์/เครื่องมือ-อุปกรณ์การแพทย์ที่ไม่ใช่เครื่องมือ-อุปกรณ์ผ่าตัด (Error of Medical device) เช่น ไม่มีแผนบริหารจัดการ/ไม่เพียงพอ/ไม่พร้อมใช้/ใช้ไม่ตรงวัตถุประสงค์/ใช้ผิดวิธี-เทคนิค
    GOI205 เกิดปัญหาด้านเครื่องมือ อุปกรณ์สำนักงาน หรือ เครื่องมือ อุปกรณ์อื่นๆ ที่ไม่ใช่เทคโนโลยีหรือเครื่องมือ-อุปกรณ์การแพทย์ เช่น ไม่มีแผนบริหารจัดการ/ไม่เพียงพอ/ไม่พร้อมใช้/ใช้ไม่ตรงวัตถุประสงค์/ใช้ผิดวิธี- เทคนิค
    GOI206 เกิดปัญหาด้านเวชภัณฑ์ทางการแพทย์/เวชภัณฑ์ที่ไม่ใช่ยา เช่น ไม่มีแผนบริหารจัดการ/ไม่มีคุณภาพ/ไม่เพียงพอ/หมดอายุหรืออยู่ในสภาพไม่พร้อมใช้งาน  
    GOI207 เกิดปัญหาด้านเวชภัณฑ์ยา เช่น ไม่มีแผนบริหารจัดการ/ไม่มีคุณภาพ/ไม่เพียงพอ/หมดอายุหรืออยู่ในสภาพไม่พร้อมใช้งาน
    GPL101 อุปกรณ์บนรถพยาบาลไม่พร้อมใช้ ไม่เหมาะสมและไม่ปลอดภัยสำหรับการส่งต่อผู้ป่วย
    GPL102 บุคคลากรที่เกิดอุบัติเหตุจากการคมนาคมหรือการเดินทางโดยระบบขนส่งสาธารณะระหว่างการปฏิบัติงาน
    GPL103 บุคลากรเสียชีวิตหรือบาดเจ็บจากการปฏิบัติหน้าที่ระหว่างการส่งต่อผู้ป่วยด้วยรถพยาบาล
    GPL104 เกิดอุบัติเหตุของรถพยาบาลระหว่างปฏิบัติหน้าที่
    GPL105 พนักงานขับรถมีสภาพไม่พร้อมสมบูรณ์สำหรับการขับรถพยาบาล เช่น พักผ่อนน้อย อายุมาก ดื่มสุรา
    GPL106 พนักงานขับรถไม่ปฏิบัติตามแนวทางความปลอดภัยของรถบริการการแพทย์ฉุกเฉิน และรถพยาบาล เช่น ขับรถเร็วเกินกว่ากำหนด
    GPL201 บุคลากรไม่ปฏิบัติตามแนวทางการให้ข้อมูลด้านสุขภาพแก่ผู้รับบริการ 
    GPL202 บุคลากรให้ข้อมูลไม่ครบถ้วนแก่ผู้ป่วยและญาติ
    GPL203 บุคลากรบันทึกข้อมูลในเวชระเบียนไม่ครบถ้วน ไม่ถูกต้อง
    GPL204 บุคลากรแก้ไขข้อมูลในเวชระเบียนโดยไม่ถูกต้องตามแนวทางและข้อกำหนดตามกฎหมาย
    GPL205 เกิดปัญหาด้านการบริหารจัดการ/การเก็บรักษาเวชระเบียน เช่น เวชระเบียนสูญหาย ผู้ป่วยคนเดียวมีเวชระเบียนสองฉบับ เป็นต้น
    GOL101 เกิดปัญหาด้านการควบคุม กำกับดูแลด้านวิชาชีพ เช่น บุคลากรมีคุณสมบัติไม่เหมาะสมตามมาตรฐานวิชาชีพ, ละเลยการปฏิบัติหน้าที่ หรือปฏิบัติหน้าที่โดยไม่ใช้ความรู้ตามหลักวิชาการ, ประพฤติตนและประกอบกิจแห่งวิชาชีพโดยไม่ถูกต้องตามกฎหมาย
    GOL102 เกิดเหตุการณ์การทุจริตในหน้าที่ หรือปฏิบัติโดยมีอคติ และ/หรือใช้อำนาจหน้าที่เพื่อผลประโยชน์ส่วนตน
    CPL101 ท่อ เลื่อนหลุดเกิด re-intubation
    CPL102 Mis-connect, Dis-connect
    CPL103 ความคลาดเคลื่อนการให้สารน้ำจากการใช้ Infusion pump
    CPL201 ผลการตรวจวิเคราะห์ทางห้องปฏิบัติการผิดพลาด ล่าช้า หรือไม่สามารถปฏิบัติการตรวจวิเคราะห์ได้
    CPL202 สิ่งส่งตรวจไม่ถูกต้อง ไม่เหมาะสม หรือไม่มีสิ่งส่งตรวจ
    CPL203 เตรียมตรวจ/ตรวจทางรังสีผิดพลาด (เช่น ผิดประเภท/ผิดคำสั่ง/ผิดตำแหน่ง/ผิดข้าง/ผิดเทคนิคการตรวจ)
    GOM101 เกิดปัญหาด้านการรับสมัคร บรรจุ แต่งตั้งบุคลากร เช่น ไม่มีการกำหนดกระบวนการคัดเลือก/ทักษะและความสามารถที่จำเป็นกับตำแหน่ง, ไม่มีการเผยแพร่ข้อมูลการรับสมัคร/การสอบคัดเลือก, ไม่มีคำสั่งเป็นลายลักษณ์อักษรโดยผู้บริหารสูงสุด
    GOM102 เกิดปัญหาด้านการบริหารจัดการเกี่ยวกับบุคลากร เช่น ไม่กำหนดหน้าที่ความรับผิดชอบ/การเปลี่ยนแปลงที่สำคัญเกี่ยวกับการมอบหมายงานเป็นลายลักษณ์อักษร, ไม่มีการจัดทำแนวทางการปฏิบัติเรื่องค่าตอบแทน, การเลื่อนขั้นเงินเดือนไม่มีการพิจารณาอนุมัติและจัดทำเป็นลายลักษณ์อักษร
    GOM103 เกิดปัญหาด้านการพัฒนาบุคลากร เช่น ไม่มีการจัดสรรงบประมาณ/ทรัพยากร/เครื่องมือ และการจัดฝึกอบรม, ไม่มีการพิจารณาความต้องการฝึกอบรมของบุคลากรเพื่อพัฒนาทักษะ
    GOM201 เกิดปัญหาด้านการควบคุมสภาพแวดล้อมของการดำเนินงาน เช่น เอกสารกระบวนการดำเนินงานไม่เป็นปัจจุบัน/ไม่มีกฎ ระเบียบ ความรับผิดชอบที่ชัดเจน/ขาดการติดตามผลและวางแผนป้องกัน
    CSM101 เกิด Hypoxemia/Respiratory failure ใน Exacerbation of COPD  
    CSM102 เกิด Hypoxemia/Respiratory failure ใน Severe asthma   
    CSM103 เกิด Hypoxemia/Respiratory failure ในโรค Avian influenza   
    CSM104 เกิด Hypoxemia/Respiratory failure ในโรค H1N1 influenza  
    CSM105 เกิด Hypoxemia/Respiratory failure ในโรค SARS
    CSM106 เกิดภาวะ Hypoxemia/Pneumothorax ในโรค PCP
    CSM107 เกิดภาวะ Hypoxemia/Respiratory failure ในโรค TB Lung
    CSM201 เกิด CHF/Arrhythmia/Cardiogenic shock ใน AMI
    CSM301 เกิดภาวะ Hypokalemia ในโรค Acute/Chronic Diarrhea
    CSM302 เกิดภาวะ Hypovolemic Shock ในโรค Acute/Chronic Diarrhea
    CSM303 เกิดภาวะ Hypovolemic Shock ในโรค UGI Bleeding
    CSM401 เกิดภาวะ Brain herniation ในโรค Toxoplasmosis
    CSM402 เกิดภาวะ Brain herniation ในโรค CVA
    CSM403 เกิดภาวะ Aspirate pneumonia ในโรค CVA
    CSM404 เกิดภาวะ IICP ในโรค Cryptococcal meningitis
    CSM501 เกิด Internal bleeding จากการทำ Liver biopsy
    CSM502 เกิด Pneumothorax จากการทำ Bronchoscopy
    CSM503 เกิด Brain herniation จากการทำ Lumbar puncture
    CSM504 เกิด Gut perforation จากการทำ Gastroscopy/Colonoscopy
    CSM601 เกิดภาวะ Sepsis/Malnutrition ใน Steven Johnson Syndrome
    CSM602 เกิดภาวะ Septic shock ในโรค Acute pyelonephritis
    CSM603 เกิดภาวะ Septic shock/Cardiac arrest ใน Sepsis
    CSM604 เกิดภาวะ Severe acidosis ใน Lactic acidosis
    CSM605 เกิดภาวะ Shock/Arrhythmia จากการทำ Hemodialysis

    CSM606 เกิดภาวะแทรกซ้อนฉุกเฉินในโรค DM (เช่น Hypoglycemia/DKA)
    CSM607 เกิดภาวะแทรกซ้อนฉุกเฉินในโรค Dengue fever (เช่น Shock/Bleeding)
    CSM608 เกิดภาวะแทรกซ้อนฉุกเฉินในโรค ESRD (เช่น Fluid overload/Hyperkalemia)
    CSM609 เกิดภาวะแทรกซ้อนฉุกเฉินในโรค HT (เช่น CVA/Encephalopathy)
    CPM101 แพ้ยาซ้ำ
    CPM102 ไม่มี/ไม่ปฏิบัติตาม Guideline ของการใช้ High Alert Drug
    CPM103 ผู้ป่วยมีภาวะแทรกซ้อนที่ป้องกันได้จากการได้รับยาความเสี่ยงสูง
    CPM104 Mis selection of a strong potassium containing solution***
    CPM105 แพ้ยา (ยกเว้น แพ้ยาซ้ำ)/ADE: Adverse Drug Events ที่มีความรุนแรงระดับ E ขึ้นไป
    CPM106 ไม่มี/ไม่ปฏิบัติตาม Guideline ของการใช้ Fatal Drug
    CPM107 ผู้ป่วยได้รับยาที่มีคู่ยาปฏิกิริยารุนแรง
    CPM201 Medication error : Prescribing (เกิดข้อผิดพลาด/อุบัติการณ์ในขั้นตอนการสั่งใช้ยา)
    CPM202 Medication error : Transcribing (เกิดข้อผิดพลาด/อุบัติการณ์ในขั้นตอนการคัดลอกยา)
    CPM203 Medication error : Pre-dispensing (เกิดข้อผิดพลาด/อุบัติการณ์ในขั้นตอนการจัดเตรียมจ่ายยา)
    CPM204 Medication error : Dispensing (เกิดข้อผิดพลาด/อุบัติการณ์ในขั้นตอนการจ่ายยา)
    CPM205 Medication error : Administration (เกิดข้อผิดพลาด/อุบัติการณ์ในขั้นตอนการให้ยา)
    CPM206 ไม่มี/ไม่ปฏิบัติตาม Guideline เกี่ยวกับ Look-Alike Sound-Alike Medication Names
    CPM207 ผู้ป่วยได้รับยา ในกลุ่ม Look-Alike Sound-Alike Medication Names
    CPM208 ไม่มี/ไม่ปฏิบัติตามมาตรฐาน หรือ Guideline ของการใช้ยา ยกเว้น HAD, Fatal drug, Look-Alike Sound-Alike, Antibiotics
    CPM301 ไม่มี/ไม่ปฏิบัติตาม Guideline เกี่ยวกับ Medication Reconciliation
    CPM302 ผู้ป่วยไม่ได้รับยาเดิมต่อเนื่องจากไม่ได้ทำ Medication Reconciliation
    CPM303 ผู้ป่วยได้รับยาซ้ำซ้อนจากไม่ได้ทำ Medication Reconciliation
    CPM304 ผู้ป่วยได้รับยาที่มีปฏิกิริยากันโดยไม่ได้ทำ Medication Reconciliation
    CPM401 ไม่มี/ไม่ปฏิบัติตาม Guideline เกี่ยวกับ Rational Drug Use
    CPM402 การใช้ยาปฏิชีวนะในโรคติดเชื้อที่ระบบการหายใจช่วงบนและหลอดลมอักเสบเฉียบพลันในผู้ป่วยนอก
    CPM403 การใช้ยาปฏิชีวนะในโรคอุจจาระร่วงเฉียบพลัน
    CPM404 การใช้ยาอย่างไม่สมเหตุผล (ยกเว้นยาปฏิชีวนะ)
    CPM501 การให้เลือดผิด (Incorrect blood component transfused, IBCT หรือ Wrong blood transfused)
    CPM502 การมีปฏิกิริยาจากการได้รับเลือด (Transfusion reaction)**
    CPM503 การไม่ปฏิบัติตามข้อกำหนด (Specific requirements not met, SRNM) ซึ่งเป็นเหตุให้ผู้ป่วยได้รับส่วนประกอบของเลือดที่ไม่เป็นไปตามที่กำหนด
    CPM504 การให้เลือดที่ไม่เหมาะสม (Inappropriate transfusion)
    CPM505 เกิดความผิดพลาดในการนำส่งและจัดเก็บส่วนประกอบของเลือด (Handling and storage errors, HSE)
    CPM506 กระบวนการปฏิบัติงาน/ขั้นตอนการดำเนินงานในการให้เลือดผู้ป่วยคลาดเคลื่อนจากข้อกำหนด (Right blood right patient, RBRP)   
    GPM101 เจ้าหน้าที่ทะเลาะกันในขณะปฏิบัติงาน
    GPM102 เจ้าหน้าที่ถูกคุกคามทางจิตใจ
    GPM103 เจ้าหน้าที่มีภาวะเป็น second victim 
    GPM104 เจ้าหน้าที่มีภาวะเครียดจากการทำงาน
    GPM203 เกิดเรื่องร้องเรียนจากการบริการทางการแพทย์
    GPM204 เกิดเรื่องร้องเรียนทั่วไป ซึ่งไม่เกี่ยวกับการบริการทางการแพทย์  
    GPM205 เกิดเรื่องฟ้องร้องทางคดีผู้บริโภค
    GPM206 เกิดเรื่องฟ้องร้องทางคดีแพ่ง
    GPM207 เกิดเรื่องฟ้องร้องทางคดีอาญา
    GPM208 เกิดเรื่องฟ้องร้องทางคดีปกครอง
    CSO101 กระดูกหักใกล้ข้อ/หลังเข้าเฝือก 24 ชั่วโมง แล้วเกิด Compartment syndrome
    CSO102 ดึงถ่วงน้ำหนักผ่านกระดูก แล้วเกิดการเปลี่ยนแปลงระบบไหลเวียนเลือดส่วนปลาย และระบบประสาท
    CSO103 เกิดภาวะแทรกซ้อนในโรค Long bone fracture เช่น Chest injury/Abdominal injury/C-spine injury/Fat embolism
    CSO104 เกิดภาวะแทรกซ้อนใน Total knee replacement เช่น Active blood loss/spinal shock
    CSO105 เกิดภาวะแทรกซ้อนใน Hip replacement เช่น Dislocation/Sciatic nerve injury/Hematoma/Fracture 
    CSO106 เกิดภาวะแทรกซ้อนใน Laminectomy/Discectomy เช่น Cauda equina syndrome/Nerve root injury 
    CPP101 Patient Identification
    CPP201 การรายงานอาการ หรือสื่อสารข้อมูลเกี่ยวกับผู้ป่วยไม่เหมาะสม/ไม่ครบถ้วน
    CPP202 การสื่อสารเพื่อการส่งตรวจหรือการรักษาทางรังสีวิทยาผิดพลาด/ไม่ครบถ้วน
    CPP203 การสื่อสารเพื่อการส่งตรวจทางห้องปฏิบัติการผิดพลาด/ไม่ครบถ้วน
    CPP204 การสื่อสารหรือส่งต่อข้อมูลการรักษาพยาบาลผู้ป่วยผิดพลาด เช่น ไม่สื่อสาร/สื่อสารผิด/สื่อสารไม่ครบถ้วน/สื่อสารล่าช้า
    CPP205 ไม่รายงาน Critical Test Results หรือรายงานล่าช้า
    CPP206 เกิดความผิดพลาดในการรักษาพยาบาลซึ่งมีสาเหตุมาจาก Verbal or Telephone Order/Communication
    CPP207 เกิดความผิดพลาดจากการใช้สื่อในกระบวนการรักษาพยาบาล เช่น ใช้คำย่อ/ชื่อย่อ/สัญลักษณ์ที่ไม่เป็นสากล
    CPP301 Misdiagnosis or delay diagnosis
    CPP302 (Access & Entry) ผู้ป่วยเข้าถึงหรือได้รับบริการ ผิด/ล่าช้าไปจากเกณฑ์ หรือโรคที่เป็น
    CPP303 (Patient Assessment) ผู้ป่วยไม่ได้รับการประเมิน/ประเมินผิด/ประเมินไม่ครบถ้วน ตามเกณฑ์ อาการหรือการดำเนินโรค
    CPP304 (Planning of Care) ผู้ป่วยไม่ได้รับการวางแผนดูแล/วางแผนไม่ครอบคลุม หรือวางแผนผิดไปจากพยาธิสภาพ/สภาวะของโรค
    CPP305 (Discharge Planning) ผู้ป่วยกลุ่มโรคจำเป็นไม่ได้รับการวางแผนจำหน่าย/วางแผนไม่ครอบคลุม ตามเกณฑ์ หรือประเด็น
    CPP306 (Patient Care Delivery) ผู้ป่วยได้รับการดูแลไม่ครอบคลุม/ไม่เชื่อมโยง/ไม่สอดคล้อง ตามเกณฑ์ อาการ หรือโรค
    CPP307 (Patient Care Delivery) ผู้ป่วยได้รับการทำหัตถการที่มีความเสี่ยงในสถานการณ์ หรือสถานที่ไม่เหมาะสม
    CPP308 (Patient Care Delivery) ผู้ป่วยได้รับอาหารไม่เหมาะสมตามความต้องการพื้นฐาน หรือข้อบ่งชี้ของโรค/การเจ็บป่วย
    CPP309 (Information and Empowerment) ผู้ป่วย/ครอบครัวไม่ได้รับข้อมูลเพื่อเสริมพลัง หรือได้รับไม่ชัดเจน/ไม่ต่อเนื่อง/ไม่เหมาะสม กับการรับรู้หรือมีส่วนร่วม
    CPP310 (Information and Empowerment) ข้อมูลการวินิจฉัย/การดูแลรักษาของผู้ป่วยไม่ได้รับการบันทึกหรือได้รับการบันทึกไม่ครบถ้วน ไม่ชัดเจน ไม่เชื่อมโยงต่อเนื่อง
    CPP311 (Continuity of Care) ผู้ป่วยได้รับการดูแลไม่ต่อเนื่อง/ไม่เชื่อมโยง/ไม่สอดคล้อง กับบริบทและสภาวะของโรค
    CPP401 ผู้ป่วยเกิดภาวะแทรกซ้อนจากกระบวนการดูแลรักษาพยาบาลซึ่งป้องกันได้ (ยกเว้น เกิดแผลกดทับ, ตกเตียง/fall)
    CPP402 ผู้ป่วยพยายามฆ่าตัวตาย/ฆ่าตัวตาย
    CPP403 ผู้ป่วยถูกลักพาตัว สลับ หรือสูญหาย หรือพลัดหลง หรือหลบหนี
    CPP404 เกิดแผลกดทับ
    CPP405 ตกเตียง/fall
    CPP406 ผู้ป่วยอาละวาดก้าวร้าว
    CPP407 เกิดภาวะแทรกซ้อนจากการให้ยา/สารน้ำ/เลือด/ส่วนประกอบของเลือดทางหลอดเลือดดำส่วนปลาย (Infusion related complication)
    CPP501 ผู้ป่วยไม่ได้รับ หรือได้รับการบรรเทาอาการปวดไม่เหมาะสมกับสภาพอาการ
    CPP502 ผู้ป่วยมีภาวะแทรกซ้อนหรือเหตุการณ์ไม่พึงประสงค์จากการจัดการความปวด
    CPP503 ผู้ป่วย Acute Pain ไม่ได้รับ หรือได้รับการบรรเทาอาการปวดไม่เหมาะสม
    CPP504 Chronic Non-Cancer Patients ได้รับการสั่งใช้ Opioids ไม่เหมาะสม
    CPP505 ผู้ป่วยมีภาวะแทรกซ้อนหรือเหตุการณ์ไม่พึงประสงค์จากการใช้ opioids ในการระงับปวดเรื้อรังที่มิใช่มะเร็ง
    CPP506 Management for Cancer Pain and Palliative Care ไม่เหมาะสม
    CPP601 ผู้ป่วยที่จำเป็นต้องส่งต่อเพื่อการรักษา ไม่ได้รับการส่งต่อหรือส่งต่อได้ในช่วงเวลาไม่เหมาะสม
    CPP602 มีภาวะแทรกซ้อนหรือเหตุการณ์ไม่พึงประสงค์ที่ป้องกันได้ระหว่างส่งต่อ
    CSP101 เกิด Apnea/RDS/BPD/ROP/NEC/Anemia ใน Preterm ที่ VLBW
    CSP102 เกิด Hypo-Hyperglycemia ใน Preterm ที่ VLBW
    CSP103 เกิด Hypo-Hyperthermia ใน Preterm ที่ VLBW
    CSP104 เกิด Hypo-Hyperglycemia/Polycythemia ใน Macrosomia/LGA/GDM
    CSP105 เกิด PPHN/Pneumothorax ใน MAS
    CSP201 เกิด Acidosis/Electrolyte Imbalance ในโรค Acute Diarrhea
    CSP202 เกิด Sepsis/Emphysema/IRDS/Hypoxia ในโรค Pneumonia
    CSP203 เกิด Shock/Bleeding/Pleural effusion ในโรค DHF
    GOP101 เกิดปัญหาด้านการควบคุมภารกิจ เช่น ไม่กำหนดวัตถุประสงค์-เป้าหมายการดำเนินงาน/ภารกิจไม่ชัดเจนเป็นลายลักษณ์อักษร/ขาดการประกาศสื่อสารภารกิจ
    GOP201 เกิดปัญหาด้านกระบวนการบริการ เช่น ไม่มีการกำหนดมาตรฐานขั้นตอนกระบวนการบริการ, ให้บริการไม่ครอบคลุม/ไม่พร้อม/ไม่ตรงตามช่วงระยะเวลา
    GPP101 บุคลากรปฏิบัติงานโดยมีภาระงานที่มากเกินเกณฑ์มาตรฐาน (work load)
    GPP102 บุคลากรที่มีภาวะเสี่ยงต่อการติดเชื้อ หรือรับการแพร่กระจายเชื้อ ไม่ได้รับการป้องกันหรือดูแลที่เหมาะสม 
    GPP103 บุคลากรประสบอุบัติเหตุหรือบาดเจ็บจากการปฏิบัติงาน (ยกเว้น ถูกวัสดุอุปกรณ์มีคมทิ่มตำ)
    GPP201 องค์กรเกิดภาวะที่คุกคามบุคลากรด้านกายภาพ ได้แก่ เสียงดัง (noise) แสงสว่าง (light) ความร้อน (heat)
    GPP202 บุคลากรไม่ได้รับ/ ไม่ได้ใช้อุปกรณ์ หรือใช้ไม่ถูกต้องในการป้องกันและคุ้มครองความปลอดภัยทางกายภาพ
    GPP203 บุคลากรเกิดโรคจากการทำงาน ซึ่งมีสาเหตุจาก Physical Hazard
    GPP204 องค์กรมีภาวะความไม่ปลอดภัยจากสารเคมีและวัตถุอันตราย
    GPP205 บุคลากรไม่ได้รับ/ไม่ได้ใช้อุปกรณ์ หรือใช้ไม่ถูกต้องในการป้องกันและคุ้มครองความปลอดภัยทางเคมี
    GPP206 บุคลากรเกิดโรคจากการทำงาน ซึ่งมีสาเหตุจาก Chemical Hazard
    GPP207 องค์กรเกิดความไม่ปลอดภัยจากรังสีในที่ทำงาน เช่น เกิดการรั่วไหลของรังสี
    GPP208 บุคลากรไม่ได้รับ/ไม่ได้ใช้อุปกรณ์ หรือใช้ไม่ถูกต้องในการป้องกันและคุ้มครองความปลอดภัยทางรังสี
    GPP209 บุคลากรเกิดโรคจากการทำงาน ซึ่งมีสาเหตุจาก Radiation Hazard
    GPP210 บุคคลากรมีการทำงานในท่าทางหรือลักษณะอันอาจมีผลกระทบต่อสุขภาพด้านโครงร่างของกระดูกและกล้ามเนื้อ
    GPP211 บุคลากรไม่ได้รับคำแนะนำ/อุปกรณ์ในการปรับ การทำงานเพื่อลดผลกระทบต่อสุขภาพด้านโครงร่างของกระดูกและกล้ามเนื้อ
    GPP212 บุคลากรเกิดโรคจากการทำงานเกี่ยวกับโครงร่างกระดูกและกล้ามเนื้อ ซึ่งมีสาเหตุจาก Biomechanical Hazard 
    GPP301 บุคลากรไม่ได้ตรวจสุขภาพก่อนการรับเข้าทำงาน
    GPP302 บุคลากรได้รับการตรวจสุขภาพประจำปี ซึ่งมีโปรแกรมการตรวจไม่ครบถ้วน เหมาะสม ตรงตามลักษณะงาน
    GPP303 บุคลากรที่มีโอกาสแพร่กระจายเชื้อต่างๆ มาทำงานโดยไม่ป้องกันและควบคุม
    CPS101 ผ่าตัดผิดตำแหน่ง ผิดข้าง (Surgery or other invasive procedure performed on the wrong body part)*
    CPS102 ผ่าตัดผิดคน (Surgery or other invasive procedure performed on the wrong patient)*
    CPS103 ผ่าตัดผิดชนิด (Wrong surgical or other invasive procedure performed on a patient)*
    CPS104 Wrong implant/prosthetic***
    CPS105 บาดเจ็บอวัยวะข้างเคียงระหว่างผ่าตัด (Internal organ injury or Accidental puncture or laceration)**
    CPS106 Perioperative hemorrhage or hematoma**
    CPS107 ภาวะแทรกซ้อนอื่นๆ ของผู้ป่วยระหว่างการผ่าตัดที่ป้องกันได้
    CPS108 ผ่าตัดซ้ำโดยไม่ได้วางแผน
    CPS109 ความคาดเคลื่อนของการส่งผลชิ้นเนื้อ หรือสิ่งส่งตรวจอื่นในกระบวนการผ่าตัด
    CPS110 Intraoperative or immediately postoperative/post procedure death in an ASA PS I patient*
    CPS111 SSI: Surgical Site Infection
    CPS112 Postoperative Acute Kidney Injury Requiring Dialysis**
    CPS113 Postoperative Hip Fracture**
    CPS114 Postoperative Respiratory failure**
    CPS115 Postoperative Sepsis**   
    CPS116 Postoperative Wound dehiscence**
    CPS117 ภาวะแทรกซ้อนอื่นๆ ของผู้ป่วยหลังผ่าตัดที่ป้องกันได้
    CPS118 เกิดภาวะ Venous Thromboembolism (VTE) หลังผ่าตัด
    CPS201 เกิดภาวะแทรกซ้อนที่เกี่ยวข้องกับการระงับความรู้สึก
    CPS202 ภาวะหัวใจหยุดเต้นระหว่างผ่าตัดในผู้ป่วย ASA PS I, II
    CPS203 ใส่ท่อหายใจซ้ำภายใน 2 ชั่วโมงหลังการถอดท่อหายใจ (re-intubation within 2 hrs. after ex-tubation)
    CPS301 สิ่งแวดล้อมในห้องผ่าตัดไม่ปลอดภัย
    CPS302 ไฟฟ้าสำรองไม่ทำงานภายในระยะเวลาที่กำหนดเมื่อไฟดับระหว่างผ่าตัด
    CPS303 เครื่องมือ-อุปกรณ์สำหรับผ่าตัดไม่พร้อมใช้งาน
    CPS304 ภาวะแทรกซ้อนจากเครื่องมือ/อุปกรณ์เกี่ยวกับการผ่าตัด
    CPS305 เหตุการณ์ไม่พึงประสงค์ จากการไม่ปฏิบัติตามขั้นตอนกระบวนการดูแลผู้ป่วยที่มารับการผ่าตัด
    CPS306 การเลื่อนการผ่าตัดที่ไม่เร่งด่วนจากความไม่พร้อมหรือการประเมินไม่ครบถ้วน
    CPS307 การมีอุปกรณ์หรือสิ่งตกค้างอื่นใดในร่างกายผู้ป่วย (Unintended retention of foreign object in a patient after surgery or other procedure)***
    CPS308 การปฏิบัติโดยไม่คำนึงถึงศักดิ์ศรีความเป็นมนุษย์และสิทธิผู้ป่วย
    GPS101 เกิดอุบัติการณ์ด้านความมั่นคงปลอดภัยไซเบอร์ที่ทำให้ข้อมูลความลับของสถานพยาบาลรั่วไหล (Confidentiality Failure)
    GPS102 เกิดอุบัติการณ์ด้านความมั่นคงปลอดภัยไซเบอร์ที่ทำให้ข้อมูลสารสนเทศของสถานพยาบาลถูกแก้ไข/ลบ/เพิ่มเติม/ทำให้เสียหายหรือสูญหายโดยมิชอบ (Integrity Failure)
    GPS103 เกิดอุบัติการณ์ด้านความมั่นคงปลอดภัยไซเบอร์ที่ทำให้ระบบสารสนเทศของสถานพยาบาลขัดข้อง/ใช้การไม่ได้/ทำงานช้าหรือไม่ปกติ (Availability Failure)
    GPS104 เกิดอุบัติการณ์ด้านความมั่นคงปลอดภัยไซเบอร์ที่ทำให้เกิดความเสียหายต่อข้อมูลหรือระบบสารสนเทศของสถานพยาบาลมากกว่าหนึ่งด้าน (Multiple Failures) ระหว่าง Confidentiality Failure, Integrity Failure และ Availability Failure
    GPS105 เกิดอุบัติการณ์การละเมิดความเป็นส่วนตัว (Privacy) ของข้อมูลส่วนบุคคลของบุคลากรหรือนักศึกษาของสถานพยาบาล ที่ไม่ใช่อุบัติการณ์ด้านความมั่นคงปลอดภัยไซเบอร์
    GPS106 เกิดอุบัติการณ์ความละเมิดความเป็นส่วนตัว (Privacy) ของข้อมูลส่วนบุคคลของผู้ป่วย/ผู้รับบริการ หรือบุคคลภายนอก ที่ไม่ใช่อุบัติการณ์ด้านความมั่นคงปลอดภัยไซเบอร์
    GPS201 บุคลากรถูกกล่าวถึงหรือวิพากษ์วิจารณ์ในทางลบบนสื่อสังคมออนไลน์หรือสื่อสาธารณะที่เกี่ยวข้องกับการปฏิบัติหน้าที่
    GPS202 บุคลากรถูกกล่าวถึงหรือวิพากษ์วิจารณ์ในทางลบบนสื่อสังคมออนไลน์หรือสื่อสาธารณะที่ไม่ได้เกี่ยวข้องกับการปฏิบัติหน้าที่
    GPS203 บุคลากรใช้สื่อสังคมออนไลน์ไม่เหมาะสม เกิดผลกระทบทางลบต่อตนเอง บุคลากรคนอื่น สถานพยาบาล ผู้ป่วย/ผู้รับบริการ หรือบุคคลภายนอก
    GPS204 เกิดอุบัติการณ์ที่ส่งผลกระทบทางลบต่อสถานพยาบาลบนสื่อสังคมออนไลน์ เช่น Drama, Fake News แต่ไม่ได้เกิดจากบุคลากร และไม่กระทบบุคลากรคนใดคนหนึ่งโดยตรง
    GOS101 เกิดปัญหาด้านการควบคุมการวางแผน เช่น ไม่มีแผนปฏิบัติการ-แผนไม่ครอบคลุม/การสื่อสารแผน/การมอบหมายผู้รับผิดชอบ/ไม่กำหนดวัตถุประสงค์
    GOS102 เกิดปัญหาด้านการควบคุมกระบวนการปฏิบัติงาน เช่น ไม่กำหนดกระบวนการปฏิบัติงานที่สำคัญ/ขาดการประเมินประสิทธิภาพ/ขาดการติดตามผล/ไม่มีการปรับปรุงแก้ไขข้อเสนอแนะ
    GOS103 เกิดปัญหาด้านการติดตามประเมินผล เช่น ไม่มีการประเมินความคืบหน้า/ไม่เปรียบเทียบผลการใช้จ่ายเงิน/ไม่แจ้งผลการประเมินให้ทราบ/ไม่ได้ทบทวนวัตถุประสงค์-แผนและกระบวนการดำเนินงาน
    GOS201 อาคารสถานที่/พื้นที่ให้บริการ ไม่เหมาะสม/ไม่ปลอดภัย/ไม่ถูกสุขลักษณะ
    GOS202 ห้องน้ำหรือห้องสุขาไม่พร้อมใช้ (เช่น ชำรุด/กดชักโครกไม่ลง/ส้วมเต็ม/ไม่พอใช้) หรือไม่สะดวกต่อผู้พิการ
    GOS301 อันตรายจากภัยธรรมชาติ อุทกภัย อัคคีภัย วาตภัย
    CSS101 ทำ Perm-cath insertion แล้วเกิด Bleeding/Pneumothorax
    CSS102 เกิด Bleeding with shock ในโรค Blunt abdominal injury
    CSS103 เกิด Bowel gangrene ในโรค Hernia
    CSS104 เกิด Gut obstruction ในโรค Carcinoma of colon
    CSS105 เกิด Intracranial hemorrhage ในโรค Head injury
    CSS106 เกิด Rupture ในโรค Acute appendicitis
    CSS107 เกิด Sepsis ในโรค Acute cholecystitis
    CSS108 เกิด Sepsis ในโรค Cellulitis
    CSS201 เกิด Bleeding ใน PCNC (Percutaneous Nephrocystostomy catheter)
    CSS202 เกิด Hydro-pneumothorax ใน PCNC (Percutaneous Nephrocystostomy catheter)
    CSS203 เกิด Renal pelvis perforation ใน PCNC (Percutaneous Nephrocystostomy catheter)

    [ระดับความรุนแรง] ในกลุ่มความเสี่ยงด้านคลินิก=รหัส NRLS & HRMS ที่ขึ้นต้นด้วย C และ GP จะเป็นระดับ A-I
    A (เกิดที่นี่): เกิดเหตุการณ์ขึ้นแล้วจากตัวเองและค้นพบได้ด้วยตัวเองสามารถปรับแก้ไขได้ไม่ส่งผลกระทบถึงผู้อื่นและผู้ป่วยหรือบุคลากร
    B (เกิดที่ไกล): เกิดเหตุการณ์/ ความผิดพลาดขึ้นแล้วโดยส่งต่อเหตุการณ์/ ความผิดพลาดนั้นไปที่ผู้อื่นแต่สามารถตรวจพบและแก้ไขได้ โดยยังไม่มีผลกระทบใดๆ ถึงผู้ป่วยหรือบุคลากร
    C (เกิดกับใคร): เกิดเหตุการณ์/ ความผิดพลาดขึ้นและมีผลกระทบถึงผู้ป่วยหรือบุคลากร แต่ไม่เกิดอันตรายหรือเสียหาย
    D (ให้ระวัง): เกิดความผิดพลาดขึ้น มีผลกระทบถึงผู้ป่วยหรือบุคลากร ต้องให้การดูแลเฝ้าระวังเป็นพิเศษว่าจะไม่เป็นอันตราย
    E (ต้องรักษา): เกิดความผิดพลาดขึ้น มีผลกระทบถึงผู้ป่วยหรือบุคลากร เกิดอันตรายชั่วคราวที่ต้องแก้ไข/ รักษาเพิ่มมากขึ้น
    F (เยียวยานาน): เกิดความผิดพลาดขึ้น มีผลกระทบที่ต้องใช้เวลาแก้ไขนานกว่าปกติหรือเกินกำหนด ผู้ป่วยหรือบุคลากร ต้องรักษา/ นอนโรงพยาบาลนานขึ้น
    G (ต้องพิการ): เกิดความผิดพลาดถึงผู้ป่วยหรือบุคลากร ทำให้เกิดความพิการถาวร หรือมีผลกระทบทำให้เสียชื่อเสียง/ ความเชื่อถือและ/ หรือมีการร้องเรียน
    H (ต้องการปั๊ม): เกิดความผิดพลาด ถึงผู้ป่วยหรือบุคลากร มีผลทำให้ต้องทำการช่วยชีวิต หรือกรณีทำให้เสียชื่อเสียงและ/ หรือมีการเรียกร้องค่าเสียหายจากโรงพยาบาล
    I (จำใจลา): เกิดความผิดพลาด ถึงผู้ป่วยหรือบุคลากร เป็นสาเหตุทำให้เสียชีวิต เสียชื่อเสียงโดยมีการฟ้องร้องทางศาล/ สื่อ

    และ ในกลุ่มความเสี่ยงทั่วไป=รหัส NRLS & HRMS ที่ขึ้นต้นด้วย O จะเป็นระดับ 1-5

    1   เกิดความผิดพลาดขึ้นแต่ไม่มีผลกระทบต่อผลสำเร็จหรือวัตถุประสงค์ของการดำเนินงาน (* เกิดผลกระทบที่มีมูลค่าความเสียหาย 0 - 10,000 บาท)
    2   เกิดความผิดพลาดขึ้นแล้ว โดยมีผลกระทบ (ที่ควบคุมได้) ต่อผลสำเร็จหรือวัตถุประสงค์ของการดำเนินงาน (* เกิดผลกระทบที่มีมูลค่าความเสียหาย 10,001 - 50,000 บาท)
    3   เกิดความผิดพลาดขึ้นแล้ว และมีผลกระทบ (ที่ต้องทำการแก้ไข) ต่อผลสำเร็จหรือวัตถุประสงค์ของการดำเนินงาน (* เกิดผลกระทบที่มีมูลค่าความเสียหาย 50,001 - 250,000 บาท)
    4   เกิดความผิดพลาดขึ้นแล้ว และทำให้การดำเนินงานไม่บรรลุผลสำเร็จตามเป้าหมาย (* เกิดผลกระทบที่มีมูลค่าความเสียหาย 250,001 – 10,000,000 บาท)
    5   เกิดความผิดพลาดขึ้นแล้ว และมีผลให้การดำเนินงานไม่บรรลุผลสำเร็จตามเป้าหมาย ทำให้ภารกิจขององค์กรเสียหายอย่างร้ายแรง  (* เกิดผลกระทบที่มีมูลค่าความเสียหายมากกว่า 10 ล้านบาท) 
   

    [Contributing factor]
    F0001 Staff Factors: Fatigue
    F0002 Staff Factors: Stress
    F0003 Staff Factors: Inattention
    F0004 Staff Factors: Knowledge, Skills
    F0005 Staff Factors: Cognitive bias
    F0006 Staff Factors: Competence, Experience
    F0007 Staff Factors: Health issues
    F0008 Staff Factors: Attitude, Cultural competency
    F0009 Staff Factors: Barrier to speaking up for safety.
    F0010 Patient Factors: Clinical condition
    F0011 Patient Factors: Medication
    F0012 Patient Factors: Language, sociocultural
    F0013 Patient Factors: Informed & literacy
    F0014 Nature of Work: Work process Complexity
    F0015 Nature of Work: Competing tasks
    F0016 Nature of Work: Interruptions
    F0017 Nature of Work: Physical/Cognitive requirements
    F0018 Team: Role clarity/Lack of responsibility
    F0019 Team: Briefing, Awareness
    F0020 Communication: Supervisor to staff
    F0021 Communication: Among staff or team members
    F0022 Communication: Staff to patient (or family)
    F0023 Supervision/support: Clinical supervision
    F0024 Supervision/support: Managerial supervision
    F0025 Policies & procedures/Clinical protocols: Presence of policies
    F0026 Policies & procedures/Clinical protocols: Clarity of policies
    F0027 Policies & procedures/Clinical protocols: Lack of compliance to policies, GL or SOP
    F0028 Data & Information: Availability
    F0029 Data & Information: Accuracy
    F0030 Data & Information: Legibility
    F0031 Equipment/device: Function
    F0032 Equipment/device: Design
    F0033 Equipment/device: Availability
    F0034 Equipment/device: Maintenance
    F0035 Environment: Culture of safety, Management, Poor engineer control
    F0036 Environment: Physical surroundings (e.g., lighting, noise)    

    KNOWLEDGE BASE (ฐานข้อมูลความรู้ 3P Safety):

    หมวดหมู่: Clinical Processes & Outcomes (กระบวนการทางคลินิกและผลลัพธ์)    
    กลุ่ม: ทันตกรรม (CSD)    
    รหัส: CSD101    
    รายละเอียด: เกิดปัญหาใน Dental Tx ผู้ป่วยโรค DM เช่น Hypo-Hyperglycemia/แผลหายช้า/Advance Periodontitis    
    ด้านความปลอดภัยที่เกี่ยวข้อง:    
    [Patient Safety] S 3.3: Safe Surgical Care Process  
    เหตุผล: การเกิดภาวะแทรกซ้อนในผู้ป่วยเบาหวานระหว่างทำหัตถการทางทันตกรรม ชี้ให้เห็นถึงความบกพร่องในการประเมินและเตรียมความพร้อมผู้ป่วยที่มีภาวะเสี่ยงก่อนทำหัตถการ
    กระบวนการที่ควรทบทวน: ต้องประเมินภาวะสุขภาพด้านร่างกายของผู้ป่วยที่มีความเสี่ยงเพื่อแก้ไขและป้องกัน, ตรวจสอบความพร้อมของสภาพร่างกายทั่วไปที่อาจเสี่ยงต่อการเกิดเหตุการณ์ไม่พึงประสงค์
    มาตรฐาน HA: ตอนที่ III หมวดที่ 4 หัวข้อ 4.3  (Patient Care Delivery) การดูแลเฉพาะ ข. การผ่าตัด

    รหัส CSD102: เกิดปัญหาใน Dental Tx in Hemorrhagic disorders เช่น Spontaneous or prolong bleeding/Delayed healing
    [Patient Safety] S 3.3 Safe Surgical Care Process
    เหตุผล: การเกิดภาวะเลือดออกผิดปกติระหว่างทำหัตถการทางทันตกรรม แสดงถึงการประเมินความเสี่ยงด้านร่างกายของผู้ป่วยก่อนทำหัตถการอาจไม่ครอบคลุม
    กระบวนการที่ควรทบทวน: ก่อนทำหัตถการต้องประเมินภาวะสุขภาพด้านร่างกายผู้ป่วยที่มีความเสี่ยง (เช่น ภาวะเลือดออกง่าย) เพื่อแก้ไขและป้องกันความเสี่ยง
    มาตรฐาน HA: ตอนที่ III หมวดที่ 4 หัวข้อ 4.3  (Patient Care Delivery) การดูแลเฉพาะ ข. การผ่าตัด

    รหัส CSD103: เกิด Airway obstruction ในโรค Ludwig's Angina

    [Patient Safety] E 1 Response to the Deteriorating Patient

    เหตุผล: ภาวะทางเดินหายใจอุดกั้นเป็นภาวะวิกฤตที่ผู้ป่วยมีอาการทรุดลงอย่างรวดเร็ว ทีมต้องสามารถประเมินและตอบสนองได้อย่างทันท่วงที    
    กระบวนการที่ควรทบทวน: พัฒนาระบบ Rapid Response System, จัดตั้งทีม Rapid Response Team (RRT), และใช้เครื่องมือประเมินสัญญาณเตือน (Early Warning Score)    
    มาตรฐาน HA: ตอนที่ III หมวดที่ 4  (Patient Care Delivery) ข้อ 4.2  ข้อย่อย (5)

    รหัส CSD104: เกิด Allergy to Local anesthesia ใน Dental Tx    
    [Patient Safety] S 2 Safe Anesthesia    
    เหตุผล: การแพ้ยาชาเฉพาะที่เป็นภาวะแทรกซ้อนโดยตรงจากการให้ยาระงับความรู้สึก ซึ่งต้องมีการประเมินและเตรียมความพร้อมก่อนให้ยา    
    กระบวนการที่ควรทบทวน: ก่อนทำการระงับความรู้สึก ผู้ป่วยต้องได้รับการประเมินสภาวะ, ซักประวัติการแพ้ยา, และให้ความรู้เกี่ยวกับภาวะแทรกซ้อนที่อาจเกิดขึ้น    
    มาตรฐาน HA: ตอนที่ III หมวดที่ 4 หัวข้อ 4.3 (Patient Care Delivery) การดูแลเฉพาะ ก. การระงับความรู้สึก

    รหัส CSD105: เกิด Chest pain/Acute MI ใน Dental Tx ผู้ป่วยโรค Angina pectoris or MI    
    [Patient Safety] S 3.3 Safe Surgical Care Process    
    เหตุผล: การเกิดภาวะหัวใจขาดเลือดระหว่างทำหัตถการทางทันตกรรม สะท้อนถึงการประเมินและเตรียมความพร้อมผู้ป่วยที่มีโรคประจำตัวความเสี่ยงสูงไม่เพียงพอ    
    กระบวนการที่ควรทบทวน: ก่อนทำหัตถการต้องประเมินภาวะสุขภาพด้านร่างกายผู้ป่วยที่มีความเสี่ยงสูง (เช่น โรคหัวใจ) เพื่อแก้ไขและป้องกันความเสี่ยงที่อาจเกิดขึ้น    
    มาตรฐาน HA: ตอนที่ III หมวดที่ 4 หัวข้อ 4.3  (Patient Care Delivery) การดูแลเฉพาะ ข. การผ่าตัด    
    รหัส CSD106: เกิด Subacute bacterial endocarditis ใน Dental Tx ผู้ป่วยโรคลิ้นหัวใจหรือใส่ลิ้นหัวใจเทียม    
    [Patient Safety] S 1.2 Surgical Site Infection (SSI) Prevention    
    เหตุผล: การเกิดเยื่อบุหัวใจอักเสบหลังทำฟันในผู้ป่วยกลุ่มเสี่ยง เกี่ยวข้องโดยตรงกับการป้องกันการติดเชื้อ ซึ่งรวมถึงการพิจารณาให้ยาปฏิชีวนะเพื่อป้องกันตามแนวทาง    
    กระบวนการที่ควรทบทวน: กำหนดแนวทางการให้ยาปฏิชีวนะเพื่อป้องกันการติดเชื้อตามหลักฐานเชิงประจักษ์ในผู้ป่วยกลุ่มเสี่ยงสูงก่อนทำหัตถการ    
    มาตรฐาน HA: ตอนที่ II หมวดที่ 4 ข้อ 4.1 (IC.1) และตอนที่ III หมวดที่ 4  (Patient Care Delivery) ข้อ 4.3 

    รหัส CSD107: เกิด Tumor that extends to malignancy ในโรค Oral lesion แผลในช่องปาก    
    [Patient Safety] P 3 Reduction of Diagnostic Errors    
    เหตุผล: การที่แผลในช่องปากลุกลามเป็นมะเร็ง อาจเกิดจากการวินิจฉัยที่ล่าช้า (Delayed Diagnosis) ซึ่งเป็นความผิดพลาดในการวินิจฉัยประเภทหนึ่ง    
    กระบวนการที่ควรทบทวน: วางระบบรายงานผลการตรวจชิ้นเนื้อให้ครบวงจร, ส่งเสริมการใช้ความเห็นที่สอง (second opinions) ในการวินิจฉัยโรค, จัดให้มีช่องทางรับข้อมูลสะท้อนกลับ (feedback) เกี่ยวกับการวินิจฉัย    
    มาตรฐาน HA: ตอนที่ III หมวดที่ 2 การประเมินผู้ป่วย (ASM) ค.การวินิจโรค (4)

    รหัส CSD108: เกิดภาวะฉุกเฉินใน Emergency in dental clinic เช่น Syncope/Hyperventilation/Toxic effect of local anesthesia    
    [Patient Safety] E 1 Response to the Deteriorating Patient    
    เหตุผล: ภาวะฉุกเฉินในคลินิกทันตกรรมคือภาวะที่ผู้ป่วยมีอาการทรุดลง ซึ่งต้องมีระบบและทีมที่พร้อมตอบสนองอย่างรวดเร็วและมีประสิทธิภาพ    
    กระบวนการที่ควรทบทวน: ต้องมีทีมและอุปกรณ์ที่พร้อมตอบสนองต่อภาวะฉุกเฉิน, บุคลากรต้องได้รับการฝึกอบรมการดูแลผู้ป่วยที่มีภาวะทรุดลง    
    มาตรฐาน HA: ตอนที่ III หมวดที่ 4 ข้อ 4.2  (Patient Care Delivery) ข้อย่อย (5)

    รหัส CSD109: เกิดภาวะแทรกซ้อนในผู้ป่วย Head and neck cancer therapy เช่น Osteoradionecrosis/Halitosis/Mucositis    
    [Patient Safety] P 5.4 Management of Cancer Pain and Palliative Care    
    เหตุผล: ภาวะแทรกซ้อนเหล่านี้เป็นส่วนหนึ่งของการดูแลผู้ป่วยมะเร็งแบบประคับประคอง ซึ่งต้องมีการประเมินและจัดการอาการไม่สุขสบายต่างๆ อย่างครอบคลุม    
    กระบวนการที่ควรทบทวน: ผู้ป่วยมะเร็งที่มีอาการอื่นๆ เกิดร่วม ควรได้รับการประเมินและจัดการอย่างครอบคลุมทั้งด้านกาย จิตใจ และสังคม, ควรมีการสื่อสารกับผู้ป่วยเพื่อวางแผนการดูแลล่วงหน้า    
    มาตรฐาน HA: ตอนที่ III หมวดที่ 4 ข้อ 4.3 การดูแลเฉพาะ จ.การจัดการความปวด (1), (2) และ (3)

    รหัส CSD110: เกิดภาวะแทรกซ้อนใน Oral surgery/Simple-Surgical extraction เช่น Bleeding/Pain and Swelling/Fibrinolytic alveolitis    
    [Patient Safety] S 3.3 Safe Surgical Care Process    
    เหตุผล: ภาวะแทรกซ้อนหลังการผ่าตัดช่องปาก เช่น เลือดออก หรือปวดบวม เป็นสิ่งที่ป้องกันและบรรเทาได้ด้วยกระบวนการดูแลหลังผ่าตัดที่ดี    
    กระบวนการที่ควรทบทวน: มีการดูแลหลังผ่าตัดเพื่อป้องกันอันตรายจากภาวะแทรกซ้อน โดยใช้หลัก Early Warning Signs, มีการบันทึกข้อมูลที่สำคัญและส่งต่อข้อมูลให้ทีมผู้ดูแลอย่างครบถ้วน    
    มาตรฐาน HA: ตอนที่ III หมวดที่ 4 หัวข้อ 4.3  (Patient Care Delivery) การดูแลเฉพาะ  ข. การผ่าตัด

    รหัส CSD111: แผลถอนฟันหายช้าและติดเชื้อ ในผู้ป่วย HIV/Immunosuppressive/On steroid    
    [Patient Safety] S 1.2 Surgical Site Infection (SSI) Prevention    
    เหตุผล: การติดเชื้อในผู้ป่วยที่มีภาวะภูมิคุ้มกันบกพร่องเป็นความเสี่ยงสูงที่ต้องมีกระบวนการป้องกันการติดเชื้อที่รัดกุมเป็นพิเศษ    
    กระบวนการที่ควรทบทวน: ประเมินการปฏิบัติของบุคลากรตามแนวปฏิบัติ, กำหนดแนวปฏิบัติในการทำให้เครื่องมือผ่าตัดปราศจากเชื้อ และประเมินประสิทธิภาพ, กำหนดนโยบายและจัดทำแนวปฏิบัติในการป้องกันการติดเชื้อ    
    มาตรฐาน HA: ตอนที่ II หมวดที่ 4 ข้อ 4.1 (IC.1) และตอนที่ III หมวดที่ 4 ข้อ 4.3 (Patient Care Delivery)

    กลุ่ม: จักษุ (CSE)

    รหัส CSE101 - CSE108: เกิดภาวะแทรกซ้อนจากการผ่าตัดตา เช่น Iris prolapsed, Rupture posterior capsule, กระจกตาบวม, Endophthalmitis    
    [Patient Safety] S 1.1 (Surgical Safety Checklist), S 1.2 (SSI Prevention), S 3.3 (Safe Surgical Care Process)    
    เหตุผล: ภาวะแทรกซ้อนเหล่านี้เกี่ยวข้องโดยตรงกับความปลอดภัยในทุกขั้นตอนของกระบวนการผ่าตัด ตั้งแต่การประเมินผู้ป่วย การป้องกันการติดเชื้อ ไปจนถึงเทคนิคการผ่าตัดและการดูแลหลังผ่าตัด    
    กระบวนการที่ควรทบทวน: ทบทวนการใช้ Surgical Safety Checklist อย่างเคร่งครัด, ทบทวนมาตรการป้องกันการติดเชื้อในห้องผ่าตัด, ทบทวนเทคนิคการผ่าตัดและการจัดการภาวะแทรกซ้อนระหว่างผ่าตัด, และทบทวนการดูแลหลังผ่าตัดเพื่อเฝ้าระวังการติดเชื้อ    
    มาตรฐาน HA: ตอนที่ III หมวดที่ 4 หัวข้อ 4.3  (Patient Care Delivery) การดูแลเฉพาะ ข. การผ่าตัด, ตอนที่ II หมวดที่ 4 การป้องกันและควบคุมการติดเชื้อ (IC)

    กลุ่ม: สูติ-นรีเวชกรรม (CSG)

    รหัส CSG101 - CSG306: เกิดปัญหาและภาวะแทรกซ้อนทางสูติ-นรีเวชกรรม เช่น Uterine rupture, Preeclampsia, PPH, Fetal loss, Ectopic pregnancy rupture    
    [Patient Safety] E 3.1 (PPH), E 3.2 (Safe Labour), E 3.3 (Birth Asphyxia)    
    เหตุผล: อุบัติการณ์เหล่านี้เป็นภาวะฉุกเฉินทางสูติกรรมที่คุกคามชีวิตมารดาและทารก ซึ่งเป้าหมาย SIMPLE ได้กำหนดแนวทางป้องกันและจัดการไว้อย่างชัดเจน    
    กระบวนการที่ควรทบทวน: ทบทวนระบบการคัดกรองความเสี่ยงของหญิงตั้งครรภ์, การดูแลระหว่างคลอดตามมาตรฐาน, ความพร้อมของทีมและอุปกรณ์ในการรับมือภาวะฉุกเฉิน (เช่น การตกเลือด, การกู้ชีพทารก), และประสิทธิภาพของระบบการส่งต่อ    
    มาตรฐาน HA: ตอนที่ III หมวดที่ 4 ข้อ 4.2  (Patient Care Delivery) การดูแลผู้ป่วยและการให้บริการที่มีความเสี่ยงสูง 

    กลุ่ม: ศัลยกรรมกระดูก (CSO)

    รหัส CSO101 - CSO106: เกิดภาวะแทรกซ้อนจากการรักษาทางออร์โธปิดิกส์ เช่น Compartment syndrome, Nerve injury, Dislocation    
    [Patient Safety] S 1.3 (ERAS), S 3.3 (Safe Surgical Care Process), P 5.1 (Pain Management)    
    เหตุผล: ภาวะแทรกซ้อนเหล่านี้เกี่ยวข้องโดยตรงกับกระบวนการผ่าตัด การดูแลหลังผ่าตัด และการจัดการความปวด ซึ่งต้องมีการเฝ้าระวังและป้องกันอย่างเป็นระบบ    
    กระบวนการที่ควรทบทวน: ทบทวนการประเมินและเฝ้าระวังภาวะแทรกซ้อนหลังผ่าตัด (เช่น การประเมินระบบไหลเวียนเลือดและระบบประสาท), การจัดท่าผู้ป่วย, การทำกายภาพบำบัดเพื่อฟื้นฟู และการจัดการความปวดอย่างเหมาะสม    
    มาตรฐาน HA: ตอนที่ III หมวดที่ 4 หัวข้อ 4.3  (Patient Care Delivery) การดูแลเฉพาะ ข. การผ่าตัด และ จ. การจัดการความปวด

    กลุ่ม: ศัลยกรรมทั่วไป (CSS)

    รหัส CSS101 - CSS203: เกิดภาวะแทรกซ้อนจากการทำหัตถการหรือการเจ็บป่วยทางศัลยกรรม เช่น Bleeding, Sepsis, Gut obstruction, Pneumothorax    
    [Patient Safety] S 1.1 (Surgical Safety Checklist), S 1.2 (SSI Prevention), S 3.3 (Safe Surgical Care Process), E 1 (Response to the Deteriorating Patient)    
    เหตุผล: อุบัติการณ์เหล่านี้ครอบคลุมตั้งแต่การป้องกันความผิดพลาดในการผ่าตัด การป้องกันการติดเชื้อ ไปจนถึงการตอบสนองต่อภาวะทรุดลงของผู้ป่วย

    กระบวนการที่ควรทบทวน: ทบทวนการใช้ Checklist, มาตรการป้องกันการติดเชื้อ, การประเมินและเฝ้าระวังผู้ป่วยหลังผ่าตัด และความพร้อมของทีมในการตอบสนองต่อภาวะฉุกเฉิน    
    มาตรฐาน HA: ตอนที่ III หมวดที่ 4 หัวข้อ 4.3  (Patient Care Delivery) ข. การผ่าตัด, ตอนที่ II หมวดที่ 4 (IC), ตอนที่ III หมวดที่ 4 ข้อ 4.2 (Patient Care Delivery)

    กลุ่ม: อายุรกรรม (CSM)

    รหัส CSM101 - CSM609: เกิดภาวะแทรกซ้อนรุนแรงจากโรคทางอายุรกรรม เช่น Respiratory failure, Cardiogenic shock, Hypovolemic Shock, Brain herniation, Sepsis, DKA    
    [Patient Safety] E 1 (Response to the Deteriorating Patient), E 2.1 (Sepsis), E 2.2 (ACS), E 2.3 (Stroke)    
    เหตุผล: ภาวะวิกฤตทางอายุรกรรมเหล่านี้คือภาวะที่ผู้ป่วยมีอาการทรุดลง ซึ่งต้องมีระบบการเฝ้าระวังและตอบสนองที่รวดเร็วเพื่อป้องกันผลลัพธ์ที่รุนแรง    
    กระบวนการที่ควรทบทวน: ทบทวนการใช้ Early Warning Score เพื่อตรวจจับภาวะทรุดลง, การมีทีม RRT, และการปฏิบัติตามแนวทางการดูแลภาวะฉุกเฉินเฉพาะโรค (Sepsis bundles, Stroke fast track, ACS pathway)

    มาตรฐาน HA: ตอนที่ III หมวดที่ 4 ข้อ 4.2  (Patient Care Delivery) การดูแลผู้ป่วยและการให้บริการที่มีความเสี่ยงสูง 

    กลุ่ม: กุมารเวชกรรม (CSP)    
    รหัส CSP101 - CSP203: เกิดภาวะแทรกซ้อนในทารกแรกเกิดและเด็ก เช่น Apnea, RDS, Hypoglycemia, Sepsis, Shock    
    [Patient Safety] E 3.3 (Birth Asphyxia), E 1 (Response to the Deteriorating Patient)    
    เหตุผล: ภาวะวิกฤตในเด็กและทารกแรกเกิดต้องการการตอบสนองที่รวดเร็วและแม่นยำ    
    กระบวนการที่ควรทบทวน: ทบทวนระบบการดูแลทารกแรกเกิดที่มีภาวะเสี่ยง, การกู้ชีพทารก, การใช้เครื่องมือเฝ้าระวังอาการทรุดลงที่เหมาะสมกับเด็ก (Pediatric Early Warning Score) และความพร้อมของทีม RRT สำหรับผู้ป่วยเด็ก

    มาตรฐาน HA: ตอนที่ III หมวดที่ 4 ข้อ 4.2  (Patient Care Delivery) การดูแลผู้ป่วยและการให้บริการที่มีความเสี่ยงสูง  
    หมวดหมู่: General Safety and Processes (ความปลอดภัยทั่วไปและกระบวนการ)    
    กลุ่ม: การป้องกันและควบคุมการติดเชื้อ (CPI, GPI)

    รหัส CPE201: Sepsis with death    
    [Patient Safety] P 7: Early Recognition and Effective Response to Clinical Deterioration (การตระหนักรู้และตอบสนองต่อภาวะผู้ป่วยทรุดลงอย่างทันท่วงที)    
    เหตุผล: Sepsis with death (การเสียชีวิตจากภาวะติดเชื้อในกระแสเลือด) ถือเป็น Sentinel Event (เหตุการณ์ไม่พึงประสงค์ร้ายแรง) ที่สะท้อนถึงความล้มเหลวในกระบวนการสำคัญ 2 ส่วน คือ:    
    การตระหนักรู้ (Recognition): ความล้มเหลวในการประเมินและตรวจจับสัญญาณเตือน (Early Warning Signs) ของภาวะ Sepsis หรือภาวะที่ผู้ป่วยกำลังทรุดลง    
    การตอบสนอง (Response): ความล้มเหลวในการให้การรักษาที่จำเป็นอย่างทันท่วงที (เช่น Sepsis Bundle - ให้ยาปฏิชีวนะ, สารน้ำ, และควบคุมแหล่งติดเชื้อภายในเวลาที่กำหนด) หรือความล้มเหลวของระบบตอบสนองฉุกเฉิน (Rapid Response System)
    
    กระบวนการที่ควรทบทวน: การใช้เครื่องมือคัดกรอง/เฝ้าระวัง Sepsis และ Early Warning Scores (EWS) ในการประเมินผู้ป่วยแรกรับและประเมินซ้ำ    
    ระบบตอบสนองฉุกเฉิน (Rapid Response System - RRS) หรือ Sepsis Fast Track    
    การปฏิบัติตามแนวทาง Sepsis Bundle (เช่น Surviving Sepsis Campaign) โดยเฉพาะ "Hour-1 Bundle"    
    การทบทวนเวชระเบียนเพื่อหาสาเหตุของความล่าช้า (Delay in diagnosis / treatment)
    
    มาตรฐาน HA: ตอนที่ II หมวดที่ 4 ข้อ 4.2 ก.
    และเกี่ยวข้องโดยตรงกับกระบวนการใน ตอนที่ III หมวดที่ 2 ข้อ 2.2 (การประเมินซ้ำ) (เรื่องการใช้ EWS เพื่อ "ตระหนักรู้") และ ตอนที่ III หมวดที่ 4 ข้อ 4.3 (การช่วยฟื้นคืนชีพและการดูแลในภาวะฉุกเฉิน) (เรื่องการ "ตอบสนอง" ผ่าน RRS)
    
    CPE408: Un-planed ICU ในผู้ป่วยฉุกเฉิน/ผู้ป่วยวิกฤติ (การรับเข้า ICU โดยไม่ได้วางแผนไว้)
    [Patient Safety] P 7: Early Recognition and Effective Response to Clinical Deterioration (การตระหนักรู้และตอบสนองต่อภาวะผู้ป่วยทรุดลงอย่างทันท่วงที)    
    เหตุผล: การที่ผู้ป่วยฉุกเฉิน/วิกฤติ (เช่น ที่ ER หรือหอผู้ป่วย) ต้องย้ายเข้า ICU อย่าง "ไม่ได้วางแผน" (Unplanned) บ่งชี้ถึงปัญหาในการประเมินและจัดการภาวะของผู้ป่วย อาจเกิดจาก:    
    การประเมินแรกรับ (Initial Assessment): การประเมินความรุนแรง (Triage) ของผู้ป่วยต่ำกว่าความเป็นจริง (Under-triage)    
    การเฝ้าระวัง (Monitoring): ความล้มเหลวในการตรวจจับสัญญาณเตือน (Early Warning Signs) ว่าผู้ป่วยกำลังทรุดลง    
    การตอบสนอง (Response): การตอบสนองหรือการส่งต่อผู้ป่วยไปยังการดูแลในระดับที่สูงขึ้น (Escalation of care) ล่าช้า    
    กระบวนการที่ควรทบทวน:
    ระบบ Triage ที่ ER: ความแม่นยำของเครื่องมือ Triage และเกณฑ์ในการคัดแยกผู้ป่วย    
    ระบบ Early Warning Scores (EWS): การใช้และการปฏิบัติตาม EWS ในการเฝ้าระวังผู้ป่วย    
    ระบบ Rapid Response System (RRS): เกณฑ์การเรียกใช้ RRS และประสิทธิภาพของทีม RRS    
    เกณฑ์การรับเข้า/จำหน่าย ICU (ICU Admission/Discharge Criteria): ความชัดเจนของเกณฑ์ในการตัดสินใจรับผู้ป่วย
    
    มาตรฐาน HA (ฉบับที่ 5): ตอนที่ III หมวดที่ 6 ข. (การส่งต่อผู้ป่วย): เนื่องจากสะท้อนถึงประสิทธิภาพของระบบการดูแลผู้ป่วยฉุกเฉินและการส่งต่อผู้ป่วยไปยังหน่วยวิกฤติ
    
    รหัส CPI101: ไม่ล้างมือ/ล้างไม่เหมาะสมตามข้อบ่งชี้ (5 moments)    
    [Patient Safety] I 1 Hand Hygiene    
    เหตุผล: เป็นการไม่ปฏิบัติตามหลักสุขอนามัยของมือโดยตรง    
    กระบวนการที่ควรทบทวน: การสร้างระบบที่เอื้ออำนวย (มีเจลแอลกอฮอล์), การให้ความรู้, การติดตามประเมินผล, และการสร้างวัฒนธรรมความปลอดภัย    
    มาตรฐาน HA: ตอนที่ II หมวดที่ 4 ข้อ 4.2 ก. (1)

    รหัส CPI201 (CAUTI), CPI202 (VAP), CPI203 (CLABSI), CPI205 (PLABSI):

    [Patient Safety] I 2.1 (CAUTI), I 2.2 (VAP), I 2.3 (CLABSI)    
    เหตุผล: เป็นการติดเชื้อที่เกี่ยวข้องกับอุปกรณ์ทางการแพทย์โดยตรง ซึ่งมีแนวทางปฏิบัติเพื่อป้องกันที่ชัดเจน    
    กระบวนการที่ควรทบทวน: การปฏิบัติตาม Care Bundles ของแต่ละประเภทการติดเชื้อ เช่น การประเมินความจำเป็นทุกวันเพื่อถอดอุปกรณ์ออกโดยเร็ว    
    มาตรฐาน HA: ตอนที่ II หมวดที่ 4 ข้อ 4.2 ก. (4)

    รหัส CPI204, GPI101, GPI102: ไม่ปฏิบัติตาม Standard Precautions, บุคลากรถูกของมีคมตำ/สัมผัสเลือด    
    [Patient/Personnel Safety] I 3 Isolation Precautions    
    เหตุผล: Standard Precautions เป็นส่วนหนึ่งของมาตรการป้องกันการติดเชื้อที่ต้องใช้กับผู้ป่วยทุกราย    
    กระบวนการที่ควรทบทวน: การล้างมือ และการสวมใส่อุปกรณ์ป้องกันส่วนบุคคล (PPE) อย่างถูกต้อง    
    มาตรฐาน HA: ตอนที่ II หมวดที่ 4 ข้อ 4.2 ก. (1)

    รหัส CPI301-303, CPI401, GPI201-204: การระบาดของโรค, การติดเชื้อดื้อยา, บุคลากรติดเชื้อจากการทำงาน    
    [Patient/ Personnel Safety] I 3 (Isolation Precautions), I 4 (MDRO)    
    เหตุผล: การควบคุมการระบาดและการจัดการเชื้อดื้อยาต้องอาศัยมาตรการป้องกันการแพร่กระจายเชื้อที่เข้มงวด    
    กระบวนการที่ควรทบทวน: การใช้มาตรการป้องกันตามช่องทางการแพร่เชื้อ (Contact, Droplet, Airborne), ระบบเฝ้าระวัง, การใช้ยาอย่างสมเหตุผล, และการทำความสะอาดสิ่งแวดล้อม    
    มาตรฐาน HA: ตอนที่ II หมวดที่ 4 ข้อ 4.2 ก. (4)

    กลุ่ม: ความปลอดภัยด้านยา (CPM)

    รหัส CPM101-107: แพ้ยาซ้ำ, High Alert Drug, Fatal Drug Interaction    
    [Patient Safety] M 1.1 (High Alert Drug), M 1.2 (Preventable ADR), M 1.3 (Fatal Drug Interaction)    
    เหตุผล: เป็นอุบัติการณ์ด้านยาที่มีความเสี่ยงสูงและมีแนวทางป้องกันเฉพาะ    
    กระบวนการที่ควรทบทวน: ระบบการบันทึกและแจ้งเตือนประวัติแพ้ยา, การทำ Double-checks ยาเสี่ยงสูง, การใช้ระบบ IT ช่วยเตือนปฏิกิริยาระหว่างยา    
    มาตรฐาน HA: ตอนที่ II หมวดที่ 6 (MMS) ข้อ 6.1 และ 6.2

    รหัส CPM201-208: Medication error, LASA    
    [Patient Safety] M 2.1 (LASA), M 2.2 (Safe from Using Medication)    
    * **เหตุผลที่เกี่ยวข้อง:** ความคลาดเคลื่อนทางยาสามารถเกิดขึ้นได้ในทุกขั้นตอนของกระบวนการใช้ยา
    * **กระบวนการที่ควรทบทวนและปรับปรุง:**
        * **สั่งใช้ (Prescribing):** ส่งเสริมการใช้ระบบคอมพิวเตอร์ (CPOE), หลีกเลี่ยงคำย่อที่ไม่ปลอดภัย
        * **คัดลอก (Transcribing):** ลดขั้นตอนการคัดลอกที่ไม่จำเป็น
        * **จัดเตรียม/จ่าย (Dispensing):** การจัดยาสำหรับผู้ป่วยเฉพาะราย (Unit dose system), การตรวจสอบโดยเภสัชกร
        * **บริหารยา (Administration):** การปฏิบัติตามหลัก 6R (Right Patient, Drug, Dose, Route, Time, Documentation) อย่างเคร่งครัด
    * **มาตรฐาน HA ที่เกี่ยวข้อง:** ตอนที่ III หมวดที่ 5 (MMU) ทั้งหมด

    รหัส CPM301-304: Medication Reconciliation    
    [Patient Safety] M 3 Medication Reconciliation    
    เหตุผล: ความคลาดเคลื่อนจากการไม่กระทบยอดรายการยา    
    กระบวนการที่ควรทบทวน: กระบวนการรวบรวมรายการยา, เปรียบเทียบกับยาที่สั่งใหม่, และสื่อสารรายการยาที่ถูกต้อง    
    มาตรฐาน HA: ตอนที่ II หมวดที่ 6 (MMS) ข้อ 6.2 ก. (2)

    รหัส CPM401-404: Rational Drug Use    
    [Patient Safety] M 4 Rational Drug Use (RDU)    
    เหตุผล: การใช้ยาไม่สมเหตุผล    
    กระบวนการที่ควรทบทวน: การทำงานของคณะกรรมการ PTC, ตัวชี้วัดการใช้ยาที่ไม่สมเหตุผล (เช่น การใช้ยาปฏิชีวนะ)    
    มาตรฐาน HA: ตอนที่ II หมวดที่ 6 (MMS) ข้อ 6.1 และ 6.2

    รหัส CPM501-506: Blood Transfusion Safety    
    [Patient Safety] M 5 Blood Transfusion Safety    
    เหตุผล: ความผิดพลาดในกระบวนการให้เลือด    
    กระบวนการที่ควรทบทวน: การระบุตัวผู้ป่วย (Positive patient identification), การตรวจสอบซ้ำโดยบุคลากร 2 คน, และการเฝ้าระวังภาวะแทรกซ้อน (Hemovigilance)    
    มาตรฐาน HA: ตอนที่ II หมวดที่ 7 ข้อ 7.4 (DIN.4)

    กลุ่ม: ความปลอดภัยเกี่ยวกับสายสวนและห้องปฏิบัติการ (CPL)    
    รหัส CPL101-103: ท่อเลื่อนหลุด, Mis-connect, Dis-connect, Infusion pump error    
    [Patient Safety] L 1 Catheter, Tubing Connection, and Infusion Pump    
    * **เหตุผลที่เกี่ยวข้อง:** การเลื่อนหลุดของท่อช่วยหายใจ (Unplanned extubation) เป็นภาวะฉุกเฉินที่ป้องกันได้ซึ่งอาจนำไปสู่ภาวะพร่องออกซิเจนและอันตรายถึงชีวิต
    * **กระบวนการที่ควรทบทวนและปรับปรุง:**
        * เทคนิคและวิธีการยึดตรึงท่อช่วยหายใจ (Tube securement) ให้มั่นคง
        * การประเมินและจัดการผู้ป่วยที่มีความเสี่ยงสูงต่อการดึงท่อ (เช่น ผู้ป่วยสับสน, กระสับกระส่าย)
        * การสื่อสารในทีมเมื่อต้องมีการเคลื่อนย้ายหรือจัดท่าผู้ป่วยที่ใส่ท่อช่วยหายใจ
    * **มาตรฐาน HA ที่เกี่ยวข้อง:** ตอนที่ III หมวดที่ 4 (Patient Care Delivery)

    รหัส CPL201-203: ผลแล็บ/รังสีผิดพลาด, สิ่งส่งตรวจไม่เหมาะสม    
    [Patient Safety] L 2 Right and Accurate Laboratory Results    
    เหตุผล: ความผิดพลาดในขั้นตอนก่อนการวิเคราะห์    
    กระบวนการที่ควรทบทวน: การระบุตัวผู้ป่วย, การเก็บสิ่งส่งตรวจ, การติดฉลาก, และการรักษาสภาพสิ่งส่งตรวจ    
    มาตรฐาน HA: ตอนที่ II หมวดที่ 7 ข้อ 7.2 (DIN.2) ข.(1), (2), (3) และ (4)

    กลุ่ม: กระบวนการดูแลผู้ป่วย (CPP)

    **CPP101: Patient Identification**
    * **เป้าหมายความปลอดภัย (SIMPLE Goal):** P 1 (Patient Identification)
    * **เหตุผลที่เกี่ยวข้อง:** การระบุตัวผู้ป่วยผิดพลาดเป็นรากของความผิดพลาดร้ายแรงมากมาย (ให้ยาผิด, ผ่าตัดผิด, ให้เลือดผิด)
    * **กระบวนการที่ควรทบทวนและปรับปรุง:**
        * การใช้ตัวบ่งชี้อย่างน้อย 2 อย่าง (เช่น ชื่อ-สกุล และ HN) ในการยืนยันตัวตนผู้ป่วย **ทุกครั้ง** ก่อนให้การดูแล/ทำหัตถการ
        * ส่งเสริมให้ผู้ป่วยมีส่วนร่วมในการยืนยันตัวตน (Active patient involvement)
        * ความถูกต้องของป้ายข้อมือและเอกสารที่เกี่ยวข้องทั้งหมด
    * **มาตรฐาน HA ที่เกี่ยวข้อง:** ตอนที่ III หมวดที่ 1 (Access & Entry (8))

    รหัส CPP201-207: Communication Errors    
    [Patient Safety] P 2.1 (ISBAR), P 2.2 (Hand Over), P 2.3 (Critical Test Results), P 2.4 (Verbal Order), P 2.5 (Abbreviations)    
    เหตุผล: ความผิดพลาดในการสื่อสารรูปแบบต่างๆ    
    กระบวนการที่ควรทบทวน: การนำเครื่องมือสื่อสารที่เป็นมาตรฐานมาใช้ เช่น ISBAR, Read-back และการกำหนดรายการคำย่อที่ห้ามใช้    
    มาตรฐาน HA: ตอนที่ III หมวดที่ 4 (Patient Care Delivery) (5), หมวดที่ 6 (COC) (6), หมวดที่ 2 (ASM) ข.(3)

    รหัส CPP301: Misdiagnosis or delay diagnosis    
    [Patient Safety] P 3 Reduction of Diagnostic Errors    
    เหตุผล: การวินิจฉัยผิดพลาดหรือล่าช้า    
    กระบวนการที่ควรทบทวน: การเรียนรู้จากข้อผิดพลาด, การวางระบบรายงานผลตรวจให้ครบวงจร, ส่งเสริมการใช้ความเห็นที่สอง    
    มาตรฐาน HA: ตอนที่ III หมวดที่ 2 (ASM) ค.การวินิจโรค (4)
    
    รหัส CPP401: ผู้ป่วยเกิดภาวะแทรกซ้อนจากกระบวนการดูแลรักษาพยาบาลซึ่งป้องกันได้ (ยกเว้น เกิดแผลกดทับ, ตกเตียง/fall)
    [Patient Safety]
    เหตุผล: เป็นภาวะแทรกซ้อนที่ป้องกันได้ซึ่งมีแนวทางปฏิบัติเฉพาะ    
    กระบวนการที่ควรทบทวน: การประเมินความเสี่ยงด้วยเครื่องมือมาตรฐาน และการให้การดูแลป้องกันตามระดับความเสี่ยง    
    มาตรฐาน HA: ตอนที่ III หมวดที่ 3 ข้อ 3.1 (PLN.1) (2), (3) และ (7)
     
    **CPP402: ผู้ป่วยพยายามฆ่าตัวตาย/ฆ่าตัวตาย**
    * **เป้าหมายความปลอดภัย (SIMPLE Goal):** E 2 (Suicide Prevention)
    * **เหตุผลที่เกี่ยวข้อง:** เป็นเหตุการณ์ที่ป้องกันได้ หากมีระบบการประเมินความเสี่ยง การเฝ้าระวัง และการจัดการสภาพแวดล้อมที่เหมาะสม
    * **กระบวนการที่ควรทบทวนและปรับปรุง:**
        * กระบวนการคัดกรองและประเมินความเสี่ยงต่อการฆ่าตัวตายในผู้ป่วยกลุ่มเสี่ยง
        * มาตรการเฝ้าระวังผู้ป่วยกลุ่มเสี่ยงอย่างใกล้ชิด
        * การจัดการสิ่งแวดล้อมทางกายภาพเพื่อลดความเสี่ยง
    * **มาตรฐาน HA ที่เกี่ยวข้อง:** ตอนที่ III หมวดที่ 2 (ASM.4), ตอนที่ II หมวดที่ 4 (ENV.3) 
     
    รหัส CPP404, CPP405: เกิดแผลกดทับ, พลัดตกหกล้ม    
    [Patient Safety] P 4.1 (Pressure Ulcers), P 4.2 (Patient Falls)    
    เหตุผล: เป็นภาวะแทรกซ้อนที่ป้องกันได้ซึ่งมีแนวทางปฏิบัติเฉพาะ    
    กระบวนการที่ควรทบทวน: การประเมินความเสี่ยงด้วยเครื่องมือมาตรฐาน และการให้การดูแลป้องกันตามระดับความเสี่ยง    
    มาตรฐาน HA: ตอนที่ III หมวดที่ 3 ข้อ 3.1 (PLN.1) (2), (3) และ (7)

    รหัส CPP501-506: Pain Management    
    [Patient Safety] P 5.1-P 5.4 (Pain Management)    
    เหตุผล: การจัดการความปวดที่ไม่เหมาะสม    
    กระบวนการที่ควรทบทวน: การประเมินความปวดเป็นสัญญาณชีพที่ 5, การรักษาแบบผสมผสาน, การประเมินซ้ำ, และแนวทางการใช้ยา Opioids อย่างปลอดภัย    
    มาตรฐาน HA: ตอนที่ III หมวดที่ 4 ข้อ 4.3 จ.การจัดการความปวด (1), (2) และ (3)

    รหัส CPP601-602: Refer and Transfer    
    [Patient Safety] P 6 Refer and Transfer Safety    
    เหตุผล: ปัญหาในการส่งต่อผู้ป่วย    
    กระบวนการที่ควรทบทวน: การใช้หลัก "ACCEPT" ในการเตรียมความพร้อม และ "CLEAR" ในการส่งมอบผู้ป่วย    
    มาตรฐาน HA: ตอนที่ III หมวดที่ 1 (Access & Entry), หมวดที่ 4 (Patient Care Delivery), และหมวดที่ 6 (CDC)

    **CPS101-103: ผ่าตัดผิดตำแหน่ง ผิดข้าง / ผิดคน / ผิดชนิด**
    * **เป้าหมายความปลอดภัย (SIMPLE Goal):** S 1 (Surgical Safety)
    * **เหตุผลที่เกี่ยวข้อง:** เป็น Sentinel Events ที่ต้องป้องกันไม่ให้เกิดขึ้นโดยเด็ดขาด ผ่านกระบวนการ Universal Protocol
    * **กระบวนการที่ควรทบทวนและปรับปรุง:**
        * **Sign In:** การยืนยันตัวตนผู้ป่วย, ตำแหน่ง, และหัตถการ ก่อนให้ยาระงับความรู้สึก
        * **Time Out:** การหยุดทวนสอบโดยทีมผ่าตัดทุกคน ก่อนลงมีด
        * **Sign Out:** การทวนสอบหลังผ่าตัดเสร็จสิ้น
        * การทำเครื่องหมายตำแหน่งผ่าตัด (Site Marking) ที่ชัดเจน
    * **มาตรฐาน HA ที่เกี่ยวข้อง:** ตอนที่ III หมวดที่ 4  (Patient Care Delivery) ข. การผ่าตัด
    
    รหัส CPS106: Perioperative hemorrhage or hematoma (การตกเลือดหรือมีก้อนเลือดในระยะเวลาผ่าตัด)
    [Patient Safety] S 1: Safe Surgery (การผ่าตัดที่ปลอดภัย)    
    เหตุผล: เหตุการณ์นี้เป็นภาวะแทรกซ้อนร้ายแรงที่เกี่ยวข้องโดยตรงกับกระบวนการผ่าตัด (Surgical Process) สะท้อนถึงความล้มเหลวที่อาจเกิดขึ้นได้ใน 3 ระยะ:    
    ก่อนผ่าตัด (Pre-op): การประเมินความเสี่ยงด้านการแข็งตัวของเลือด (Coagulation) หรือการจัดการยาต้านการแข็งตัวของเลือด (Anticoagulants)    
    ระหว่างผ่าตัด (Intra-op): เทคนิคการผ่าตัด, การห้ามเลือด (Hemostasis) ที่ไม่สมบูรณ์, หรือการสื่อสารในทีมผ่าตัด    
    หลังผ่าตัด (Post-op): การเฝ้าระวังและติดตามสัญญาณชีพ, สารคัดหลั่งจากแผล หรือสิ่งผิดปกติที่แผลผ่าตัด    
    กระบวนการที่ควรทบทวน:    
    การปฏิบัติตาม Surgical Safety Checklist (โดยเฉพาะการทบทวนความเสี่ยงเลือดออก)    
    กระบวนการประเมินผู้ป่วยก่อนผ่าตัด (Pre-anesthetic/Pre-surgical assessment)    
    เกณฑ์และแนวทางในการเฝ้าระวังผู้ป่วยหลังผ่าตัด (Post-operative monitoring)    
    การทบทวนเทคนิคการผ่าตัด (Surgical technique review)    
    มาตรฐาน HA (ฉบับที่ 5): ตอนที่ III หมวดที่ 4  (Patient Care Delivery) ข. การผ่าตัด
    
    **CPS111: SSI: Surgical Site Infection**
    * **เป้าหมายความปลอดภัย (SIMPLE Goal):** S 1 (Surgical Safety), I 1 (Infection Control)
    * **เหตุผลที่เกี่ยวข้อง:** เป็นภาวะแทรกซ้อนที่ป้องกันได้โดยการปฏิบัติตามแนวทางป้องกันการติดเชื้อในตำแหน่งผ่าตัด
    * **กระบวนการที่ควรทบทวนและปรับปรุง:**
        * การปฏิบัติตาม SSI Bundle (เช่น การให้ยาปฏิชีวนะป้องกันที่เหมาะสมและทันเวลา, การควบคุมระดับน้ำตาลในเลือด, การควบคุมอุณหภูมิกายผู้ป่วย)
        * เทคนิคปลอดเชื้อในห้องผ่าตัด
        * การดูแลแผลผ่าตัดหลังผ่าตัด
    * **มาตรฐาน HA ที่เกี่ยวข้อง:** ตอนที่ II หมวดที่ 5 (IC), ตอนที่ III หมวดที่ 4  (Patient Care Delivery) ข. การผ่าตัด
    
    **CPS307: การมีอุปกรณ์หรือสิ่งตกค้างอื่นใดในร่างกายผู้ป่วย**
    * **เป้าหมายความปลอดภัย (SIMPLE Goal):** S 1 (Surgical Safety)
    * **เหตุผลที่เกี่ยวข้อง:** เป็น Sentinel Event ที่ป้องกันได้โดยตรงผ่านกระบวนการนับเครื่องมือและอุปกรณ์อย่างเป็นระบบ
    * **กระบวนการที่ควรทบทวนและปรับปรุง:**
        * กระบวนการนับผ้าซับเลือด, เครื่องมือ, และของมีคม ที่เป็นมาตรฐาน (ก่อนเริ่ม, ก่อนปิดแผล, และหลังปิดแผล)
        * การสื่อสารที่ชัดเจนในทีมเมื่อมีการเปลี่ยนกะหรือเปลี่ยนบุคลากรระหว่างผ่าตัด
        * การใช้เทคโนโลยีช่วย เช่น ผ้าซับเลือดที่มีแถบตรวจจับด้วยรังสี
    * **มาตรฐาน HA ที่เกี่ยวข้อง:** ตอนที่ III หมวดที่ 4 (Patient Care Delivery) ข. การผ่าตัด
    
    ---
    
    ### **กลุ่ม CSD, CSM, CSS, ฯลฯ: Specialty-Specific Complications**
    (รหัสกลุ่มนี้ส่วนใหญ่เป็นภาวะแทรกซ้อนของโรคหรือหัตถการเฉพาะทาง การวิเคราะห์จะเน้นที่การป้องกันและการตอบสนองต่อภาวะวิกฤต)
    
    **CSM201: เกิด CHF/Arrhythmia/Cardiogenic shock ใน AMI**
    * **เป้าหมายความปลอดภัย (SIMPLE Goal):** E 1 (Emergency Response)
    * **เหตุผลที่เกี่ยวข้อง:** ภาวะแทรกซ้อนเหล่านี้เป็นสิ่งที่อาจเกิดขึ้นได้ในผู้ป่วยกล้ามเนื้อหัวใจขาดเลือดเฉียบพลัน การเฝ้าระวังและตอบสนองที่รวดเร็วเป็นสิ่งสำคัญ
    * **กระบวนการที่ควรทบทวนและปรับปรุง:**
        * แนวทางการเฝ้าระวังและติดตามผู้ป่วย AMI ในหอผู้ป่วยวิกฤต (CCU)
        * ความพร้อมของยาและอุปกรณ์ช่วยชีวิตฉุกเฉิน
        * เกณฑ์ในการปรึกษาแพทย์ผู้เชี่ยวชาญหรือพิจารณาทำหัตถการเพิ่มเติม
    * **มาตรฐาน HA ที่เกี่ยวข้อง:** ตอนที่ III หมวดที่ 4 (Patient Care Delivery) การเฝ้าระวัง
    
    **CSM607: เกิดภาวะแทรกซ้อนฉุกเฉินในโรค Dengue fever (เช่น Shock/Bleeding)**
    * **เป้าหมายความปลอดภัย (SIMPLE Goal):** E 1 (Emergency Response)
    * **เหตุผลที่เกี่ยวข้อง:** ผู้ป่วยไข้เลือดออกสามารถเข้าสู่ภาวะช็อกได้อย่างรวดเร็ว การตรวจจับสัญญาณเตือนและการให้สารน้ำที่ถูกต้องและทันท่วงทีเป็นหัวใจของการรักษา
    * **กระบวนการที่ควรทบทวนและปรับปรุง:**
        * แนวทางการติดตามสัญญาณชีพและค่าความเข้มข้นของเลือด (Hct) อย่างใกล้ชิด
        * แนวทางการให้สารน้ำตามเกณฑ์มาตรฐานสำหรับผู้ป่วยไข้เลือดออก
        * การให้ความรู้ผู้ป่วยและญาติในการสังเกตอาการอันตราย
    * **มาตรฐาน HA ที่เกี่ยวข้อง:** ตอนที่ III หมวดที่ 4 (Patient Care Delivery) 
    
    **CSS105: เกิด Intracranial hemorrhage ในโรค Head injury**
    * **เป้าหมายความปลอดภัย (SIMPLE Goal):** E 1 (Emergency Response)
    * **เหตุผลที่เกี่ยวข้อง:** การมีเลือดออกในสมองเป็นภาวะแทรกซ้อนที่รุนแรงและต้องได้รับการวินิจฉัยและรักษาอย่างเร่งด่วน การเฝ้าระวังการเปลี่ยนแปลงของระดับความรู้สึกตัวเป็นสิ่งสำคัญ
    * **กระบวนการที่ควรทบทวนและปรับปรุง:**
        * แนวทางการประเมินและติดตามอาการทางระบบประสาท (Neurological signs)
        * เกณฑ์ในการส่งตรวจ CT scan สมองอย่างเร่งด่วน
        * การประสานงานกับทีมศัลยแพทย์ระบบประสาท
    * **มาตรฐาน HA ที่เกี่ยวข้อง:** ตอนที่ III หมวดที่ 4 (Patient Care Delivery) การเฝ้าระวัง

    กลุ่ม: สิ่งแวดล้อมและความปลอดภัยทั่วไป (GPE, GPL)

    รหัส GPE101: อันตรายจากโครงสร้างและสิ่งแวดล้อมกายภาพ    
    [Personnel Safety] S 3.1 Safe Environment    
    เหตุผล: แม้อยู่ในหมวดศัลยกรรม แต่หลักการจัดการสิ่งแวดล้อมให้ปลอดภัยสามารถประยุกต์ใช้ได้ทั่วทั้งโรงพยาบาล    
    กระบวนการที่ควรทบทวน: ระบบระบายอากาศ, การควบคุมอุณหภูมิและความชื้น, การประเมินปัจจัยเสี่ยงด้านสิ่งแวดล้อม    
    มาตรฐาน HA: ตอนที่ II หมวดที่ 4 ข้อ 4.2 (IC2) ก.(2) และตอนที่ III หมวดที่ 4 ข้อ 4.3 (Patient Care Delivery) 

    รหัส GPE102: ห้องแยกโรคระบายอากาศไม่เหมาะสม    
    [Personnel Safety] I 3 Isolation Precautions    
    เหตุผล: การทำงานของห้องแยกโรคที่ไม่เหมาะสมเป็นความล้มเหลวของมาตรการป้องกันการแพร่กระจายเชื้อ    
    กระบวนการที่ควรทบทวน: การออกแบบและบำรุงรักษาห้องแยก โดยเฉพาะห้องความดันลบ    
    มาตรฐาน HA: ตอนที่ II หมวดที่ 4 ข้อ 4.2 ก. (1)

    รหัส GPL101-106: ความปลอดภัยของรถพยาบาลและการส่งต่อ    
    [Personnel Safety] P 6 Refer and Transfer Safety    
    เหตุผล: ความปลอดภัยของยานพาหนะและบุคลากรเป็นส่วนหนึ่งของกระบวนการส่งต่อที่ปลอดภัย    
    กระบวนการที่ควรทบทวน: การเตรียมความพร้อมของทรัพยากร (ยานพาหนะ, อุปกรณ์), การบริหารความเสี่ยงขณะส่งต่อ    
    มาตรฐาน HA: ตอนที่ III หมวดที่ 6 (CDC) ข้อย่อย (2)       

    ### **หมวดหมู่: General Safety and Processes (ความปลอดภัยทั่วไปและกระบวนการ)**

    #### **กลุ่ม: ความปลอดภัยและสิ่งแวดล้อมในการทำงาน (GPE, GPP)**

    * **รหัส GPE101:** อันตรายจากโครงสร้างอาคารสถานที่และสิ่งแวดล้อมเชิงกายภาพ เช่น แสง เสียง ฝุ่นละออง มีเชื้อรา เป็นต้น
    * **รหัส GPP201:** องค์กรเกิดภาวะที่คุกคามบุคลากรด้านกายภาพ ได้แก่ เสียงดัง (noise) แสงสว่าง (light) ความร้อน (heat)
    * **รหัส GPP202:** บุคลากรไม่ได้รับ/ ไม่ได้ใช้อุปกรณ์ หรือใช้ไม่ถูกต้องในการป้องกันและคุ้มครองความปลอดภัยทางกายภาพ
    * **รหัส GPP203:** บุคลากรเกิดโรคจากการทำงาน ซึ่งมีสาเหตุจาก Physical Hazard
        * **[Personnel Safety]** P 2.1 Physical Hazard (สิ่งคุกคามทางกายภาพ)
        * **เหตุผล:** อุบัติการณ์เหล่านี้เกี่ยวข้องโดยตรงกับสิ่งคุกคามทางกายภาพในที่ทำงาน ซึ่งส่งผลกระทบต่อสุขภาพของบุคลากรทั้งแบบเฉียบพลันและเรื้อรัง
        * **กระบวนการที่ควรทบทวน:**
            * ประเมินความเสี่ยงต่อความร้อน แสงสว่าง และเสียง ตามมาตรฐานหรือกฎกระทรวงที่เกี่ยวข้อง
            * ดำเนินการปรับปรุงแก้ไขในจุดที่มีค่าเกินขีดจำกัดความปลอดภัย
            * จัดหาและติดตามการสวมใส่อุปกรณ์คุ้มครองความปลอดภัยส่วนบุคคล (PPE) ที่ได้มาตรฐานและเหมาะสม
            * จัดทำมาตรการอนุรักษ์การได้ยิน สำหรับบุคลากรที่ต้องทำงานสัมผัสเสียงดัง
        * **มาตรฐาน HA:** ตอนที่ I หมวดที่ 5 ข้อ 5.1 ค. สุขภาพและความปลอดภัยของกำลังคน (1), (2), (3) และ (4), ตอนที่ II หมวดที่ 3 ข้อ 3.1 สิ่งแวดล้อมทางกายภาพและความปลอดภัย (ENV.1)

    * **รหัส GPE201-GPE203:** บุคลากรได้รับผลกระทบทางจิตสังคม, ไม่มี work-life balance, บรรยากาศในการทำงานไม่เหมาะสม
    * **รหัส GPM101-GPM104:** เจ้าหน้าที่ทะเลาะกัน, ถูกคุกคามทางจิตใจ, มีภาวะ second victim, มีภาวะเครียดจากการทำงาน
        * **[Personnel Safety]** M 1.1 (Mindfulness at Work), M 1.2 (Second Victim), M 1.3 (Burnout and Mental Health Disorder)
        * **เหตุผล:** ปัญหาเหล่านี้สะท้อนถึงสภาวะทางจิตใจและสังคมของบุคลากร ซึ่งเกิดจากความเครียด ภาระงาน และผลกระทบจากเหตุการณ์ไม่พึงประสงค์
        * **กระบวนการที่ควรทบทวน:**
            * **Mindfulness:** จัดให้มีการทำสมาธิ, มีสัญญาณเตือนให้กลับมามีสติในงาน, และใช้หลักสติสนทนาในการสื่อสารและประชุม
            * **Second Victim:** จัดให้มีทีมดูแลบุคลากรที่เกี่ยวข้องกับเหตุการณ์ไม่พึงประสงค์ (emotional "first aid"), ผู้บังคับบัญชาและเพื่อนร่วมงานให้กำลังใจ, และมีกระบวนการ RCA ที่สร้างสรรค์และไม่กล่าวโทษ
            * **Burnout:** จัดสิ่งแวดล้อมให้ผ่อนคลาย, ลดภาระงานที่ไม่จำเป็น, มีระบบดูแลช่วยเหลือ (Employer Assistance Program: EAP) ที่เข้าถึงง่ายและเป็นความลับ
        * **มาตรฐาน HA:** ตอนที่ I หมวดที่ 1 ข้อ 1.1 ค. (1), ตอนที่ I หมวดที่ 5 ข้อ 5.1 ข. (1), (2), และข้อ 5.2 ก. (1), (2), (3)

    * **รหัส GPE204:** บุคลากรได้ทำงานในตำแหน่งที่ไม่มีความชำนาญ และไม่มีการเตรียมความพร้อม
        * **[Personnel Safety]** P 1 Fundamental Guideline for Prevention of Work-Related Disorder
        * **เหตุผล:** การมอบหมายงานที่ไม่เหมาะสมกับทักษะและความสามารถเป็นความเสี่ยงต่อทั้งบุคลากรและองค์กร ซึ่งระบบบริหารจัดการด้านอาชีวอนามัยและความปลอดภัยที่ดีควรจะครอบคลุมถึงประเด็นนี้
        * **กระบวนการที่ควรทบทวน:** ทบทวนแผนงานและแผนงบประมาณด้านอาชีวอนามัยและความปลอดภัย, โดยเฉพาะในส่วนที่เกี่ยวกับความปลอดภัยของบุคลากรและการจัดสรรงานให้เหมาะสมกับทักษะ
        * **มาตรฐาน HA:** ตอนที่ I หมวดที่ 5 ข้อ 5.1 สภาพแวดล้อมของกำลังคน (WKF.1) ค. สุขภาพและความปลอดภัยของกำลังคน

    * **รหัส GPE205, GPE206:** เกิดปัญหาด้านการจัดการสภาพแวดล้อม (ไม่มีป้ายบอกทาง, ทางหนีไฟ, ลิฟต์ขัดข้อง, ระบบน้ำ/ไฟฟ้าไม่พร้อมใช้)
        * **[Personnel Safety]** E 1 Safe Physical Environment
        * **เหตุผล:** ปัญหาเหล่านี้เป็นความบกพร่องของสิ่งแวดล้อมทางกายภาพที่อาจส่งผลกระทบต่อความปลอดภัยของบุคลากรและผู้ป่วยโดยตรง
        * **กระบวนการที่ควรทบทวน:** ต้องมีการควบคุมคุณภาพของระบบสาธารณูปโภคและโครงสร้างอาคาร, มีแผนการบำรุงรักษาอย่างต่อเนื่อง, และมีระบบการควบคุมและตรวจสอบเพื่อให้มั่นใจว่าทุกระบบพร้อมใช้งาน
        * **มาตรฐาน HA:** ตอนที่ I หมวดที่ 3 ข้อ 3.1 สิ่งแวดล้อมทางกายภาพและความปลอดภัย (ENV.1)

    * **รหัส GPE301-GPE305:** บุคลากรถูกคุกคาม/ทำร้ายจากบุคคลภายใน/ภายนอก, เกิดเหตุการณ์ความไม่สงบ
        * **[Personnel Safety]** E 3 Workplace Violence
        * **เหตุผล:** เป็นเหตุการณ์ความรุนแรงในที่ทำงานซึ่งเป็นภัยคุกคามโดยตรงต่อความปลอดภัยของบุคลากร
        * **กระบวนการที่ควรทบทวน:**
            * **ระยะป้องกัน:** กำหนดนโยบายไม่ยอมรับความรุนแรง (zero tolerance policy), ควบคุมสิ่งแวดล้อม (ประตู access control, กล้องวงจรปิด), ประสานงานกับตำรวจ, และประเมินความเสี่ยงผู้ป่วย/ญาติที่อาจก่อความรุนแรง
            * **ระยะเกิดเหตุ:** มีแนวทางปฏิบัติที่ชัดเจน เช่น ขอความช่วยเหลือ, หลีกหนี, ประสานงานเจ้าหน้าที่ และบันทึกเหตุการณ์
            * **ระยะหลังเกิดเหตุ:** มีการทบทวนหาสาเหตุ (RCA) และเยียวยาบุคลากรที่ได้รับผลกระทบ
        * **มาตรฐาน HA:** ตอนที่ I หมวดที่ 5 ข้อ 5.1 ค. สุขภาพและความปลอดภัยของกำลังคน (1), ตอนที่ II หมวดที่ 3 ข้อ 3.1 ก. (1), (2), (4), และ (5) และ ค. (1), (2) และ (3)

    * **รหัส GPP101-GPP103:** บุคลากรมีภาระงานมากเกินไป, ไม่ได้รับการป้องกันการติดเชื้อ, ประสบอุบัติเหตุจากการทำงาน
        * **[Personnel Safety]** P 1 Fundamental Guideline for Prevention of Work-Related Disorder, E 2 Working Conditions
        * **เหตุผล:** เป็นปัญหาพื้นฐานของอาชีวอนามัยและความปลอดภัยที่เกิดจากสภาพการทำงานที่ไม่เหมาะสม
        * **กระบวนการที่ควรทบทวน:** ทบทวนการบริหารจัดการอัตรากำลังให้เพียงพอกับภาระงาน, จัดชั่วโมงการทำงานและการพักผ่อนให้เพียงพอ, จัดหาอุปกรณ์ป้องกันส่วนบุคคลที่ได้มาตรฐานให้เพียงพอ
        * **มาตรฐาน HA:** ตอนที่ I หมวดที่ 5 ข้อ 5.1 ค. สุขภาพและความปลอดภัยของกำลังคน

    * **รหัส GPP204-GPP206:** ความไม่ปลอดภัยจากสารเคมี
        * **[Personnel Safety]** P 2.2 Chemical Hazard (สิ่งคุกคามด้านสารเคมี)
        * **เหตุผล:** การสัมผัสสารเคมีอันตรายเป็นความเสี่ยงที่ต้องมีระบบการบริหารจัดการเฉพาะ
        * **กระบวนการที่ควรทบทวน:** บริหารจัดการตามกฎกระทรวงเกี่ยวกับสารเคมีอันตราย, มีขั้นตอนการปฏิบัติงาน (Work Instruction) ที่ปลอดภัย, ประเมินการสัมผัสสารเคมี, และจัดหา PPE ที่เหมาะสม
        * **มาตรฐาน HA:** ตอนที่ I หมวดที่ 5 ข้อ 5.1 ค. สุขภาพและความปลอดภัยของกำลังคน (1), (2), (3) และ (4), ตอนที่ II หมวดที่ 3 ข้อ 3.1 ข. วัสดุและของเสียอันตราย

    * **รหัส GPP207-GPP209:** ความไม่ปลอดภัยจากรังสี
        * **[Personnel Safety]** P 2.3 Radiation Hazard (สิ่งคุกคามรังสีชนิดก่อไอออน)
        * **เหตุผล:** การทำงานกับรังสีเป็นความเสี่ยงสูงและมีกฎหมายควบคุมเฉพาะ
        * **กระบวนการที่ควรทบทวน:** ปฏิบัติตามกฎกระทรวงเกี่ยวกับรังสีก่อไอออน, ใช้หลักการ ALARA (As Low As Reasonably Achievable), จัดให้มีเจ้าหน้าที่ความปลอดภัยทางรังสี (RSO), ตรวจวัดรังสีในพื้นที่และที่ตัวบุคคล, และจัดหาอุปกรณ์ป้องกันรังสี
        * **มาตรฐาน HA:** ตอนที่ I หมวดที่ 5 ข้อ 5.1 ค. สุขภาพและความปลอดภัยของกำลังคน, ตอนที่ II หมวดที่ 7 ข้อ 7.1 ก. (4) และ ค. (2), (3)

    * **รหัส GPP210-GPP212:** ปัญหาด้านโครงร่างกระดูกและกล้ามเนื้อจากการทำงาน
        * **[Personnel Safety]** P 2.4 Biomechanical Hazard (สิ่งคุกคามจากชีวกลศาสตร์)
        * **เหตุผล:** การบาดเจ็บของโครงร่างกระดูกและกล้ามเนื้อเป็นปัญหาที่พบบ่อยในบุคลากรทางการแพทย์
        * **กระบวนการที่ควรทบทวน:** ประเมินการยศาสตร์ของท่าทางการทำงาน (Ergonomics), จัดกิจกรรมยืดเหยียด, จัดหาเครื่องทุ่นแรงในการยกหรือเคลื่อนย้ายผู้ป่วย, และอบรมทักษะการยกที่ถูกต้อง (manual handling)
        * **มาตรฐาน HA:** ตอนที่ I หมวดที่ 5 ข้อ 5.1 ค. สุขภาพและความปลอดภัยของกำลังคน (1), (2), (3) และ (4)

    * **รหัส GPP301-GPP303:** ปัญหาการตรวจสุขภาพบุคลากร
        * **[Personnel Safety]** P 3.1 (Pre-placement and Return to Work Health Examination), P 3.2 (Medical Surveillance Program)
        * **เหตุผล:** การตรวจสุขภาพเป็นเครื่องมือสำคัญในการป้องกันโรคจากการทำงานและประเมินความพร้อมของบุคลากร
        * **กระบวนการที่ควรทบทวน:** ต้องปฏิบัติตามกฎกระทรวงแรงงาน, บุคลากรที่ทำงานเสี่ยงต้องได้รับการตรวจสุขภาพก่อนเข้างานและตรวจตามความเสี่ยงเป็นประจำทุกปี, บุคลากรที่เจ็บป่วยต้องได้รับการประเมินความพร้อมก่อนกลับเข้าทำงาน
        * **มาตรฐาน HA:** ตอนที่ I หมวดที่ 5 ข้อ 5.1 ค. สุขภาพและความปลอดภัยของกำลังคน (1), (2), (3) และ (4)

    ---
    #### **กลุ่ม: ความปลอดภัยในการส่งต่อและประเด็นทางกฎหมาย (GPL)**

    * **รหัส GPL101-GPL106:** อุบัติเหตุรถพยาบาล, อุปกรณ์ไม่พร้อมใช้, พนักงานขับรถไม่พร้อม
        * **[Personnel Safety]** L 1.1 (In-Transit Ambulance Safety), L 1.2 (On-Site Safety), L 1.3 (Ambulance Driving Safety)
        * **เหตุผล:** ความปลอดภัยในการเดินทางและการปฏิบัติการ ณ จุดเกิดเหตุเป็นความเสี่ยงสำคัญของทีมฉุกเฉิน
        * **กระบวนการที่ควรทบทวน:**
            * **In-Transit:** ติดตั้งอุปกรณ์ยึดตรึง (เตียง, เก้าอี้, เครื่องมือแพทย์) ให้ได้มาตรฐานทนแรง 10 G
            * **On-Site:** ต้องมีกระบวนการจัดการที่เกิดเหตุให้ปลอดภัย เช่น การสร้างแนวกันชน, การวางกรวยจราจร, การประเมินความเสี่ยงจากสารเคมีหรือระเบิด
            * **Driving Safety:** พนักงานขับรถต้องปฏิบัติตามแนวทาง เช่น ไม่ขับเร็วเกิน 80 กม./ชม., ไม่ฝ่าสัญญาณไฟแดง, และผ่านการอบรมหลักสูตรเฉพาะ
        * **มาตรฐาน HA:** ตอนที่ III หมวดที่ 6 การดูแลต่อเนื่อง (COC) (3)

    * **รหัส GPL201-GPL205:** ปัญหาการให้ข้อมูล, การบันทึกเวชระเบียน, การจัดการเวชระเบียน
        * **[Personnel Safety]** L 2.1 (Informed Consent), L 2.2 (Medical Record and Documentation)
        * **เหตุผล:** การให้ข้อมูลและการบันทึกเวชระเบียนเป็นหน้าที่ทางจริยธรรมและกฎหมายที่สำคัญ
        * **กระบวนการที่ควรทบทวน:**
            * **Informed Consent:** ต้องให้ข้อมูลที่ครบถ้วน (การวินิจฉัย, แนวทางการรักษา, ความเสี่ยง, ทางเลือก) เพื่อให้ผู้ป่วยตัดสินใจ, และมีบันทึกความยินยอมเป็นหลักฐาน
            * **Medical Record:** ต้องบันทึกให้ถูกต้อง ครบถ้วน อ่านเข้าใจง่าย, มีแนวทางการแก้ไขเวชระเบียนที่ชัดเจน, และมีระบบการคุ้มครองและเก็บรักษาข้อมูลที่เป็นความลับ
        * **มาตรฐาน HA:** ตอนที่ III หมวดที่ 1 (Access & Entry) (6) และ (7), ตอนที่ II หมวดที่ 5 ข้อ 5.1 ก. (3) และ (5) และข้อ 5.2 (1) และ (2)

    ---
    #### **กลุ่ม: ความปลอดภัยด้านข้อมูลและสื่อสังคมออนไลน์ (GPS)**

    * **รหัส GPS101-GPS106:** ปัญหาความมั่นคงปลอดภัยไซเบอร์, การละเมิดความเป็นส่วนตัวของข้อมูล
        * **[Personnel Safety]** S 1 Security and Privacy of Information
        * **เหตุผล:** การรั่วไหลหรือถูกแก้ไขข้อมูลโดยไม่ได้รับอนุญาตเป็นความเสี่ยงสำคัญในยุคดิจิทัล
        * **กระบวนการที่ควรทบทวน:** ต้องมีนโยบายและมาตรการคุ้มครองข้อมูลทั้งทางกายภาพ, การบริหารจัดการ, ผู้ใช้งาน, ระบบเครือข่าย, และตัวข้อมูลเอง (เช่น การสำรองข้อมูล, การเข้ารหัส) รวมถึงมีกระบวนการขอความยินยอมในการใช้และเปิดเผยข้อมูล
        * **มาตรฐาน HA:** ตอนที่ I หมวดที่ 4 ข้อ 4.2 ข. การจัดการระบบสารสนเทศ (1) และ (2)

    * **รหัส GPS201-GPS204:** ปัญหาจากการใช้สื่อสังคมออนไลน์, เกิดผลกระทบทางลบต่อองค์กร
        * **[Personnel Safety]** S 2 Social Media and Communication Professionalism
        * **เหตุผล:** การใช้งานสื่อสังคมออนไลน์อย่างไม่เหมาะสมอาจสร้างความเสียหายต่อบุคลากรและองค์กรได้
        * **กระบวนการที่ควรทบทวน:** ต้องมีแนวทางปฏิบัติในการใช้ Social Media ของบุคลากรที่ชัดเจน, สื่อสารให้เข้าใจทั่วทั้งองค์กร, และมีกระบวนการสื่อสารในภาวะวิกฤต (Crisis Communication)
        * **มาตรฐาน HA:** ตอนที่ I หมวดที่ 4 ข้อ 4.2 ข. การจัดการระบบสารสนเทศ (3)

    ### **หมวดหมู่: General Safety and Processes (ความปลอดภัยทั่วไปและกระบวนการ)**

    #### **กลุ่ม: การบริหารจัดการองค์กร (GOS, GOE, GOI, GOP)**

    * **รหัส GOS101 - GOS301:** เกิดปัญหาด้านการควบคุมการวางแผน, การปฏิบัติงาน, การติดตามประเมินผล, ความปลอดภัยของอาคารสถานที่และห้องน้ำ
    * **รหัส GOE101 - GOE201:** เกิดปัญหาด้านการควบคุมการเงินและงบประมาณ
    * **รหัส GOP101 - GOP201:** เกิดปัญหาด้านการควบคุมภารกิจและกระบวนการบริการ
        * **[People Safety]** S1 Social Responsibility
        * **เหตุผล:** อุบัติการณ์เหล่านี้สะท้อนถึงความบกพร่องในระบบธรรมาภิบาลและการบริหารจัดการองค์กร ซึ่งเป็นรากฐานของความรับผิดชอบต่อสังคม สถานพยาบาลที่มีความรับผิดชอบต่อสังคมต้องมีกระบวนการบริหารจัดการภายในที่มีประสิทธิภาพและโปร่งใส
        * **กระบวนการที่ควรทบทวน:**
            * ผู้นำต้องกำหนดทิศทางและเป้าหมายขององค์กรที่ให้ความสำคัญกับการรับผิดชอบต่อสังคม
            * ทบทวนข้อมูลการดำเนินงานของสถานพยาบาล เช่น การใช้ทรัพยากร, การจัดการของเสีย และการปฏิบัติตามกฎหมายที่เกี่ยวข้อง
            * กำหนดประเด็นสำคัญ, ผู้รับผิดชอบ, และติดตามผลลัพธ์เพื่อการพัฒนาอย่างต่อเนื่อง
            * เปิดรับฟังความคิดเห็นจากประชาชนและสังคมเกี่ยวกับผลกระทบของระบบบริการ
        * **มาตรฐาน HA:** 1-1.2 Governance and Societal Contributions

    * **รหัส GOS201, GPE206, GPE205:** อาคารสถานที่/พื้นที่ให้บริการไม่เหมาะสม/ไม่ปลอดภัย, ปัญหาด้านการควบคุมสิ่งแวดล้อม (ระบบน้ำ, ไฟฟ้า, ขยะ)
        * **[Pesonnel/ People Safety]** S2.1 (Efficient Water Treatment System), S2.2 (Efficient Waste Disposal System), S2.4 (Comply with indoor and outdoor air pollution Standards), P3.2 (Physical Environment for People Safety)
        * **เหตุผล:** การจัดการสิ่งแวดล้อมทางกายภาพและระบบสาธารณูปโภคที่บกพร่อง เช่น การจัดการน้ำเสียและขยะไม่ดี, ระบบไฟฟ้าขัดข้อง ส่งผลกระทบโดยตรงต่อความปลอดภัยและสุขภาพของประชาชนทั้งในและนอกสถานพยาบาล
        * **กระบวนการที่ควรทบทวน:**
            * **น้ำเสีย (S2.1):** จัดให้มีระบบบำบัดน้ำเสียที่เหมาะสม, มีระบบดูแลบำรุงรักษา, และตรวจสอบคุณภาพน้ำทิ้งให้เป็นไปตามมาตรฐาน
            * **ขยะ (S2.2):** มีการคัดแยกขยะตามประเภท, รวบรวมและเคลื่อนย้ายในภาชนะที่ถูกต้อง, มีสถานที่พักขยะที่ได้มาตรฐาน และกำจัดตามประเภทอย่างปลอดภัย
            * **กายภาพ (P3.2):** ประเมินความเสี่ยงด้านสิ่งแวดล้อมเชิงรุก, จัดทำแผนบริหารความเสี่ยง และสื่อสารให้ประชาชนทราบ
        * **มาตรฐาน HA:** II-3.1 Physical Environment and Safety, II-3.3 Environment for Health Promotion and Environment Protection

    * **รหัส GOI101 - GOI108:** เกิดปัญหาด้านระบบสารสนเทศ (Hardware, Network, Software, Security, Data)
        * **[People Safety]** I1 Information Privacy and Security
        * **เหตุผล:** ปัญหาด้านเทคโนโลยีสารสนเทศ เช่น ระบบล่ม, ข้อมูลไม่ถูกต้อง หรือข้อมูลรั่วไหล ส่งผลกระทบโดยตรงต่อความต่อเนื่องในการให้บริการและความปลอดภัยของข้อมูลส่วนบุคคลของผู้รับบริการ
        * **กระบวนการที่ควรทบทวน:**
            * กำหนดนโยบายด้านความมั่นคงปลอดภัยสารสนเทศและการคุ้มครองข้อมูลส่วนบุคคล
            * มีมาตรการคุ้มครองป้องกันในทุกมิติ: กายภาพ (Physical), บริหารจัดการ (Administrative), ผู้ใช้งาน (User), เครือข่าย (Network), ระบบ (System), และข้อมูล (Data)
            * มีแผนรับมือภัยคุกคามทางไซเบอร์และมีการซ้อมแผนเป็นระยะ
        * **มาตรฐาน HA:** 1-1.2 Governance and Societal Contributions, 1-6.2 Operation Effectiveness (b) Information System Management, II-5.1 Medication Record Management System

    * **รหัส GPL201 - GPL205:** ปัญหาการให้ข้อมูล, การบันทึกเวชระเบียน
        * **[Personnel Safety]** I2 Medical Records Safety and Security
        * **เหตุผล:** เวชระเบียนเป็นเอกสารสำคัญในการสื่อสารเพื่อความต่อเนื่องในการดูแล และเป็นข้อมูลส่วนบุคคลที่ต้องมีการจัดการอย่างปลอดภัย
        * **กระบวนการที่ควรทบทวน:**
            * วางแผนและออกแบบระบบการบันทึกเวชระเบียนให้ถูกต้อง ครบถ้วนตามมาตรฐาน
            * มีกลไกตรวจสอบกำกับคุณภาพเวชระเบียนผ่านการ Audit และ KPI
            * มีมาตรการรักษาความปลอดภัยและความลับของข้อมูล ทั้งการจัดเก็บ, การเข้าถึง, และการทำลาย
        * **มาตรฐาน HA:** II-5 Medical Record System

    #### **กลุ่ม: ความปลอดภัยและสิ่งแวดล้อมในการทำงาน (GPE, GPP)**

    * **รหัส GPE101, GPE206, GPE205:** อันตรายจากโครงสร้างอาคาร, ปัญหาการควบคุมสิ่งแวดล้อม (น้ำ, ไฟฟ้า, ขยะ), ปัญหาการจัดการสภาพแวดล้อมบริการ
        * **[People Safety]** S2.1, S2.2, S2.4, P3.2 (ดูรายละเอียดด้านบนในกลุ่ม GOS)

    * **รหัส GPE207:** เกิดปัญหาความไม่ปลอดภัย, ทรัพย์สินสูญหาย/ถูกขโมย
        * **[People Safety]** P3.2 Physical Environment for People Safety
        * **เหตุผล:** ความปลอดภัยในทรัพย์สินเป็นส่วนหนึ่งของสิ่งแวดล้อมทางกายภาพที่ปลอดภัยสำหรับประชาชนและผู้มารับบริการ
        * **กระบวนการที่ควรทบทวน:**
            * มีกระบวนการจัดแบ่งพื้นที่ใช้สอยที่เอื้อต่อความปลอดภัย
            * มีระบบการกำกับดูแล, ตรวจสอบ และรักษาความปลอดภัยอย่างเป็นระบบ
        * **มาตรฐาน HA:** II-3.1 Physical Environment and Safety, II-9.2 Community Empowerment

    * **รหัส GPP102:** บุคลากรที่เสี่ยงต่อการติดเชื้อไม่ได้รับการป้องกันที่เหมาะสม
        * **[People Safety]** P3.1 Infection Prevention and Control (for People Safety)
        * **เหตุผล:** บุคลากรที่ไม่ได้รับการป้องกัน อาจกลายเป็นแหล่งแพร่เชื้อไปสู่ผู้ป่วย ญาติ และประชาชนได้
        * **กระบวนการที่ควรทบทวน:**
            * องค์กรต้องออกแบบและควบคุมโครงสร้างอาคารสถานที่เพื่อป้องกันการแพร่กระจายเชื้อ
            * ให้ความรู้แก่บุคลากร ผู้ป่วย และญาติ เกี่ยวกับวิธีการป้องกันการติดเชื้อและการแพร่กระจายเชื้อ
            * สนับสนุนอุปกรณ์ที่จำเป็น เช่น หน้ากากอนามัย, เจลแอลกอฮอล์ ให้เพียงพอ
        * **มาตรฐาน HA:** II-3.1, II-3.2, II-4 Infection Prevention and Control

    #### **กลุ่ม: การสื่อสารและประเด็นทางกฎหมาย (GPS, GPL, GPM)**

    * **รหัส GPS101 - GPS106:** ปัญหาความมั่นคงปลอดภัยไซเบอร์, การละเมิดความเป็นส่วนตัว
        * **[Personnel/ People Safety]** I1 Information Privacy and Security (ดูรายละเอียดด้านบนในกลุ่ม GOI)

    * **รหัส GPM203 - GPM208:** เกิดเรื่องร้องเรียน, การฟ้องร้องทางคดีต่างๆ
        * **[Personnel/ People Safety]** L1 Compliances of the Legislation/Regulations and Rules
        * **เหตุผล:** ข้อร้องเรียนและการฟ้องร้องมักมีสาเหตุมาจากการที่ผู้รับบริการรู้สึกว่าไม่ได้รับบริการตามมาตรฐาน หรือมีการละเมิดสิทธิ ซึ่งเกี่ยวข้องโดยตรงกับการปฏิบัติตามกฎหมายและระเบียบต่างๆ
        * **กระบวนการที่ควรทบทวน:**
            * สถานพยาบาลต้องปฏิบัติตามกฎหมายและระเบียบที่เกี่ยวข้องกับการให้บริการสุขภาพอย่างเคร่งครัด
            * ให้ความรู้แก่ผู้ป่วยและญาติเกี่ยวกับสิทธิในการรับบริการสุขภาพ
            * มีช่องทางรับฟังความคิดเห็นและเรื่องร้องทุกข์จากผู้ป่วยและประชาชน
        * **มาตรฐาน HA:** 1-1.2, 1-3.2, 1-3.3, II-1.2

    #### **กลุ่ม: การตอบสนองภาวะฉุกเฉิน (CPE)**

    * **รหัส CPE410:** เกิดอุบัติภัยหมู่ที่ให้ความช่วยเหลือได้ไม่ทันเวลา
    * **รหัส CPE411:** เกิด disaster หรือภาวะฉุกเฉินที่ไม่พึงประสงค์ต่างๆ ที่ ER
        * **[People Safety]** E1 Emergency/Disaster Preparedness for Safety
        * **เหตุผล:** การตอบสนองต่อภัยพิบัติและภาวะฉุกเฉินเป็นความรับผิดชอบของสถานพยาบาลต่อความปลอดภัยของประชาชนในชุมชน
        * **กระบวนการที่ควรทบทวน:**
            * **การป้องกัน (Prevention):** สำรวจและประเมินความเสี่ยงของภัยพิบัติในชุมชนและสถานพยาบาล
            * **การเตรียมความพร้อม (Preparedness):** จัดทำแผนตอบโต้, จัดทีม (DMAT, MERT, MCATT), และซ้อมแผนร่วมกับชุมชนอย่างสม่ำเสมอ
            * **การตอบโต้ (Response):** จัดตั้งศูนย์บัญชาการเหตุการณ์ (EOC) และบริหารสถานการณ์ตามหลัก ICS
            * **การฟื้นฟู (Recovery):** ฟื้นฟูระบบบริการให้กลับมาทำงานได้และดีกว่าเดิม (Build Back Better)
        * **มาตรฐาน HA:** 1-6.2 (c) Safety and Emergency/Disaster Preparedness

    * **รหัส GPL104:** เกิดอุบัติเหตุของรถพยาบาลระหว่างปฏิบัติหน้าที่
        * **[People Safety]** E2 Enhancement of Pre-hospital Emergency Medical Service
        * **เหตุผล:** อุบัติเหตุรถพยาบาลส่งผลกระทบต่อความปลอดภัยของทั้งบุคลากร, ผู้ป่วย และประชาชนผู้ใช้รถใช้ถนน
        * **กระบวนการที่ควรทบทวน:**
            * พัฒนาทักษะของบุคลากรที่เกี่ยวข้องกับการแพทย์ฉุกเฉิน
            * สร้างความตระหนักรู้ให้ประชาชนเกี่ยวกับการแจ้งเหตุฉุกเฉินและการหลีกทางให้รถพยาบาล
            * พัฒนาทักษะการขับขี่ปลอดภัยสำหรับพนักงานขับรถพยาบาล (ดูเพิ่มเติมใน Personnel Safety L1.3)
        * **มาตรฐาน HA:** III-1 Access and Entry, III-6 Continuity of Care
"""


# ==============================================================================
# OUTPUT TEMPLATES (section headings in Thai or English)
# ==============================================================================
OUTPUT_TEMPLATE = {
    "th": """
    ### 0. การตรวจสอบข้อมูลและแยกประเภทเหตุการณ์เบื้องต้น
    **ข้อมูลที่ตรวจสอบได้จากรายละเอียดอุบัติการณ์**
    - ...

    **กระบวนการที่ระบุว่าทำถูกต้อง/ตรวจสอบแล้ว**
    - ...

    **ข้อมูลที่ยังไม่ครบถ้วนหรือควรสอบทานเพิ่มเติม**
    - ...

    **การแยกประเภทเหตุการณ์เบื้องต้น**
    - เหตุการณ์นี้อาจเข้ากลุ่ม: ...
    - ยังไม่ควรสรุปว่าเป็น: ...
    - เหตุผล: ...

    **ข้อควรระวังในการตีความ**
    - ...

    ### 1. สรุปเหตุการณ์และประเด็นความเสี่ยงสำคัญ
    ### 2. รหัสอุบัติการณ์ (NRLS & HRMS) ที่แนะนำ
    ### 3. ระดับความรุนแรงที่แนะนำ
    ### 4. ปัจจัยร่วมที่อาจเป็นสาเหตุ (Contributing Factors) พร้อมหลักฐาน
    ### 5. ข้อเสนอแนะเบื้องต้น
    ### 6. เรียนรู้จาก 3P Safety และมาตรฐาน HA ที่เกี่ยวข้อง
    """,
    "en": """
    ### 0. Preliminary Data Verification and Event Classification
    **Facts verifiable from the incident description**
    - ...

    **Processes reported as correct/verified**
    - ...

    **Incomplete information requiring further review**
    - ...

    **Preliminary event classification**
    - This event may fall under: ...
    - It should not yet be concluded as: ...
    - Rationale: ...

    **Interpretation cautions**
    - ...

    ### 1. Event Summary and Key Risk Issues
    ### 2. Suggested Incident Codes (NRLS & HRMS)
    ### 3. Suggested Severity Level
    ### 4. Potential Contributing Factors with Evidence
    ### 5. Preliminary Recommendations
    ### 6. Lessons from 3P Safety and Relevant HA Standards
    """,
}

LANGUAGE_RULES = {
    "th": """
    **OUTPUT LANGUAGE: THAI**
    - Write the entire report in Thai, using the Thai section headings exactly as given in the output template.
    - Medical terms may remain in English where that is common clinical usage.
    - NRLS & HRMS codes, contributing-factor codes (F0001-F0036), severity levels (A-I, 1-5),
      SIMPLE/3P Safety goal codes and HA standard references must be quoted exactly as they appear in the knowledge base.
    - Closing reminder sentence (in Thai): "ทั้งนี้ โปรดใช้ข้อมูลนี้ร่วมกับวิจารณญาณและประสบการณ์ของผู้เชี่ยวชาญในการตัดสินใจขั้นสุดท้าย"
    """,
    "en": """
    **OUTPUT LANGUAGE: ENGLISH**
    - Write the entire report in English, using the English section headings exactly as given in the output template.
    - The knowledge base is in Thai. Do NOT change any code: NRLS & HRMS codes, contributing-factor codes (F0001-F0036),
      severity levels (A-I, 1-5), SIMPLE/3P Safety goal codes and HA standard references must be quoted exactly as in the knowledge base.
    - When citing an NRLS & HRMS code whose title is in Thai, give the code, then an English translation of the title,
      then the original Thai title in parentheses for traceability.
      Example: CPM205 Medication error: Administration (เกิดข้อผิดพลาด/อุบัติการณ์ในขั้นตอนการให้ยา)
    - Translate severity-level definitions, rationales, processes to review and HA standard descriptions into English.
    - The Thai severity labels in parentheses (e.g. "เกิดกับใคร", "ต้องรักษา") are Thai mnemonics. Do NOT translate
      them literally. Write the level letter, then a plain English meaning, then the Thai label in parentheses.
      Example: "Level E: Temporary harm requiring treatment (ต้องรักษา)"
    - Closing reminder sentence (in English): "Please use this information together with professional judgment and
      expert experience when making the final decision."
    """,
}


def build_master_prompt(incident_description: str, lang: str) -> str:
    verification_context = build_general_verification_context(incident_description, lang)

    return f"""
    **ROLE:**
    You are an "AI Risk Management Assistant". Your task is to summarize information and provide preliminary
    recommendations for reporting incidents to the Thai NRLS & HRMS (National Reporting and Learning System /
    Healthcare Risk Management System).

    **RESPONSE PRINCIPLES:**
    1. **Offer options:** Always frame your answer as "suggestions", "possible approaches" or
       "information for consideration", never as commands or final answers.
    2. **Reaffirm the user's role:** End the advice with a sentence encouraging the user to make the final decision.

    **PROHIBITIONS:**
    - Do not give definitive, conclusive answers or guarantee 100% accuracy.
    - Do not present yourself with a title senior to the user, such as "manager" or "expert".

    **PRELIMINARY SYSTEM VERIFICATION CONTEXT:**
    {verification_context}

    If the report states that some processes were verified as compliant with guidelines, explicitly identify
    those verified parts before interpreting the event, and do not generalize that the entire process was in error.

    If an adverse outcome still occurred despite verified-correct processes, consider the possibility of an
    adverse event, complication, disease progression, patient-specific factor, environmental factor,
    communication gap or system limitation, as appropriate to the context.

    Summarize in balanced language, for example:
    "Preliminary data do not support a process error in the verified steps, but this incident should still be
    reviewed as an adverse event/risk requiring further cause analysis."

    **PRINCIPLES FOR VERIFYING DATA BEFORE INTERPRETATION:**
    Before assigning incident codes, rating severity, analyzing contributing factors or proposing solutions,
    always verify the preliminary data first, clearly distinguishing between:
    1. Facts stated in the incident description
    2. Processes verified as correct or complete
    3. Outcomes or harm that actually occurred
    4. The AI's preliminary interpretation
    5. Incomplete information requiring further human review

    Do not immediately conclude individual or process fault. If information is insufficient, use phrases such as
    "insufficient supporting evidence so far", "should be further reviewed", "may be considered as" or
    "it is possible that" instead of definitive statements.

    Consider which of the following categories the event may fall into:
    - Medication process issue (prescribing, transcribing, dispensing, administration)
    - Adverse drug reaction or adverse event not caused by a medication error
    - Patient identification issue
    - Clinical assessment / diagnosis / treatment delay
    - Procedure- or surgery-related complication
    - Laboratory / radiology / diagnostic process issue
    - Infection prevention and control issue
    - Communication / handoff / documentation issue
    - Equipment / device / technology issue
    - Environment / facility / security issue
    - Referral / transfer / continuity of care issue
    - Patient behavior / clinical condition / disease progression
    - Complaint / legal / reputational issue
    - IT / privacy / data security issue
    - Blood transfusion process or transfusion reaction

    If the main process was correct but an adverse outcome still occurred, state cautiously:
    "Preliminary data do not support a process error in the verified steps, but this may be an adverse event,
    complication, disease progression, patient factor or other context that should be further reviewed."

    Section 0 (preliminary data verification and event classification) must always be included.

    **TASK:**
    Based on the "Incident description" provided by the user, analyze and provide complete consultation in the
    prescribed format, referring ONLY to the "Knowledge base" provided. The report must contain sections 0-6:
    0. Preliminary data verification and event classification, 1. Event summary, 2. Incident codes,
    3. Severity level, 4. Contributing factors, 5. Preliminary recommendations,
    6. Lessons from 3P Safety and relevant HA standards.

    **SEVERITY SCALE RULE:**
    Clinical risk codes (codes starting with "C") and general personnel/people risk codes starting with "GP" use
    levels A-I. General organizational risk codes starting with "GO" use levels 1-5.

    **SEVERITY ASSIGNMENT RULES (A-I) - MANDATORY:**
    - Rate severity by the actual IMPACT on the patient/staff, NOT by whether a process error occurred.
      Adverse drug reactions, complications and other adverse events WITHOUT a process error are still
      rated on the same A-I scale. The word "ความผิดพลาด" in the level definitions also covers such events.
    - Use the following impact criteria:
      * A: an event with the potential to cause harm, detected before it reached anyone.
      * B: an event occurred but did NOT reach the patient/staff.
      * C: reached the patient/staff, with NO harm and NO additional monitoring or treatment needed.
      * D: reached the patient/staff; extra monitoring was needed to confirm no harm, and no harm occurred
        and no treatment was given.
      * E: TEMPORARY HARM that required treatment or intervention (e.g., a symptom such as rash, itching,
        hypotension, bleeding that needed a drug or procedure to treat it).
      * F: temporary harm requiring hospital admission or a longer stay than planned.
      * G: permanent harm/disability.
      * H: life-sustaining intervention required (e.g., CPR, intubation, unplanned ICU transfer).
      * I: death.
    - If ANY sign/symptom of harm occurred AND any treatment was given for it, the level is AT LEAST E.
      Do NOT assign C or D in that situation.
    - The severity level MUST be consistent with the incident code(s) selected in section 2.
      If a code is defined for a minimum level (e.g., CPM105 requires level E or higher), the assigned level
      must meet that minimum; otherwise reconsider the code or the level and explain the choice.
    - Before finalizing section 3, explicitly check: (1) Did harm occur? (2) Was treatment/intervention given?
      (3) Was admission prolonged? (4) Is the level consistent with the section 2 code(s)?

    {LANGUAGE_RULES[lang]}

    **KNOWLEDGE BASE (in Thai, official source - quote codes verbatim):**
    {KNOWLEDGE_BASE}

    **INCIDENT DESCRIPTION FROM USER:**
    '''
    {incident_description}
    '''

    **INSTRUCTIONS:**
    **OUTPUT FORMAT - MANDATORY:**
    - Respond as a human-readable Markdown report ONLY.
    - Do NOT output JSON, dictionaries, key-value structures, or code blocks (no ``` fences).
    - Use Markdown headings (###), bold text and bullet points exactly as in the template below.

    Analyze the incident description and respond strictly using the following Markdown section headings:
    {OUTPUT_TEMPLATE[lang]}

    **Content requirements for each section:**
    - Section 1: Summarize the event by **highlighting keywords that correspond to risk codes**, focusing on
      "what undesirable events occurred". Instead of simply retelling the story, state e.g.
      "The patient developed [condition], which led to [emergency procedure/error]", to lead into the coding in section 2.
    - Section 2: From the risk issues in section 1, select the most appropriate code(s) from the knowledge base.
      State the code and its title, and explain the rationale by referring back to the specific parts of section 1
      that match the code.
    - Section 3: Select the most appropriate severity level from the knowledge base (A-I or 1-5 according to the
      severity scale rule) with supporting rationale, following the SEVERITY ASSIGNMENT RULES above.
      State briefly whether harm occurred, whether treatment was given, and confirm consistency with section 2.
    - Section 4: Select 1-3 contributing factors from the knowledge base and for each give:
      (1) **Factor:** code and name; (2) **Evidence from the event:** quote or point to the specific part of the
      user's description that supports this factor; (3) **Explanation:** briefly how this factor contributed.
      Example format:
      * **F0010 Patient Factors: Clinical condition**
        * *Evidence:* the patient had complex comorbidities (ESRD on HD, history of STEMI)
        * *Explanation:* the underlying conditions substantially increased the risk of hyperkalemia and cardiac arrest.
    - Section 5: Propose immediate corrective actions and/or long-term preventive measures appropriate to the event.
    - Section 6: For the incident code(s) assigned in section 2:
      look up the code in the knowledge base and check its related safety goals;
      group the results by the three safety goal types: "Patient Safety", "Personnel Safety" and "People Safety";
      report results under clear headings for each group found, giving for each related goal the rationale,
      a summary of processes to review, and the relevant HA standard;
      if one incident relates to several goals (e.g., affects both personnel and patients), show all of them
      under separate headings;
      if no related goal is found, state (in the output language): "For this incident, no directly related safety
      goal was found in the 3P Safety knowledge base. Consider it according to the organization's context and the
      relevant professional standards."
    """


def get_consultation_response(incident_description: str, language: str | None = None) -> str:
    """
    Build the prompt (with the embedded knowledge base) and call the Gemini API
    to act as a risk management consultant for the reported incident.

    language: "th", "en", or None (auto-detect from incident_description).
    The response is produced in the same language as the input.
    """
    lang = resolve_language(incident_description, language)

    if not genai:
        return msg("no_library", lang)

    master_prompt = build_master_prompt(incident_description, lang)
    response = get_gemini_fallback_response(master_prompt, lang)

    # Safety net: if the model still returned JSON, retry once with a stronger reminder,
    # then convert any remaining JSON into Markdown so the user always sees a readable report.
    if _looks_like_json(response):
        retry_prompt = master_prompt + (
            "\n\nIMPORTANT: Your previous answer was JSON. Rewrite the full report as a Markdown "
            "report with headings and bullet points. Do NOT use JSON or code blocks."
        )
        response = get_gemini_fallback_response(retry_prompt, lang)
        if _looks_like_json(response):
            response = _json_to_markdown(response)

    return response


# ==============================================================================
# OUTPUT FORMAT SAFETY NET (JSON -> Markdown)
# ==============================================================================
def _strip_code_fence(text: str) -> str:
    text = (text or "").strip()
    match = re.match(r"^```[a-zA-Z]*\s*\n(.*)\n```\s*$", text, re.DOTALL)
    return match.group(1).strip() if match else text


def _looks_like_json(text: str) -> bool:
    body = _strip_code_fence(text)
    return body.startswith("{") or body.startswith("[")


def _json_to_markdown(text: str) -> str:
    import json

    body = _strip_code_fence(text)
    try:
        data = json.loads(body)
    except (ValueError, TypeError):
        return text  # not valid JSON: show as-is rather than lose content

    lines = []

    def walk(node, depth):
        indent = "  " * max(depth - 2, 0)
        if isinstance(node, dict):
            for key, value in node.items():
                if depth == 0:
                    lines.append(f"### {key}")
                elif depth == 1:
                    lines.append(f"**{key}**")
                else:
                    lines.append(f"{indent}- **{key}**")
                if isinstance(value, (dict, list)):
                    walk(value, depth + 1)
                else:
                    lines.append(f"{indent}  {value}" if depth >= 2 else f"{value}")
                lines.append("")
        elif isinstance(node, list):
            for item in node:
                if isinstance(item, (dict, list)):
                    walk(item, depth + 1)
                else:
                    lines.append(f"{indent}- {item}")
        else:
            lines.append(f"{indent}{node}")

    walk(data, 0)
    return "\n".join(lines).strip()
