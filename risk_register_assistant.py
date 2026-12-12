import pandas as pd

# Messages in Thai / English
MESSAGES = {
    "empty_query": {"th": "กรุณาป้อนรหัสหรือชื่ออุบัติการณ์ที่ต้องการค้นหา",
                    "en": "Please enter an incident code or name to search"},
    "not_found": {"th": "ในช่วงเวลาที่เลือก ยังไม่พบอุบัติการณ์ '{q}'",
                  "en": "No incident matching '{q}' was found in the selected period"},
    "not_specified": {"th": "ไม่ระบุ", "en": "Not specified"},
    "no_data": {"th": "ไม่มีข้อมูลระบุไว้", "en": "No data specified"},
}

# Columns in risk_mitigations.xlsx (Thai original + English translation)
MITIGATION_COLUMNS = {
    "prevention": {"th": "มาตรการป้องกันและถ่ายโอนความเสี่ยง", "en": "มาตรการป้องกันและถ่ายโอนความเสี่ยง_EN"},
    "monitor": {"th": "การติดตาม", "en": "การติดตาม_EN"},
}


def _msg(key: str, lang: str) -> str:
    return MESSAGES[key].get(lang, MESSAGES[key]["th"])


def _get_mitigation_text(mitigation_info: pd.DataFrame, kind: str, lang: str) -> str:
    """Return the measure text in the requested language; fall back to Thai if no English text exists."""
    if mitigation_info.empty:
        return _msg("no_data", lang)
    for col in (MITIGATION_COLUMNS[kind].get(lang), MITIGATION_COLUMNS[kind]["th"]):
        if col and col in mitigation_info.columns:
            value = mitigation_info[col].iloc[0]
            if pd.notna(value) and str(value).strip():
                return value
    return _msg("no_data", lang)


def get_risk_register_consultation(
        query: str,
        df: pd.DataFrame,
        risk_mitigation_df: pd.DataFrame,
        lang: str = "th"
):
    """
    Search for the specified incident and return the related information.
    lang: "th" or "en" - language of messages and of the mitigation/monitoring text.
    """
    if not query.strip():
        return {"error": _msg("empty_query", lang)}

    query = query.strip()

    # --- 1. Find matching incidents (plain-text match, so symbols like '(' or '+' do not cause errors) ---
    incident_df = df[
        df['รหัส'].str.contains(query, case=False, na=False, regex=False) |
        df['ชื่ออุบัติการณ์ความเสี่ยง'].str.contains(query, case=False, na=False, regex=False)
        ].copy()

    if incident_df.empty:
        return {"error": _msg("not_found", lang).format(q=query)}

    # --- 2. Statistics and risk ---
    incident_name = incident_df['ชื่ออุบัติการณ์ความเสี่ยง'].iloc[0]
    incident_code = incident_df['รหัส'].iloc[0]
    total_occurrences = len(incident_df)
    max_impact_level = incident_df['Impact Level'].max()
    frequency_level = incident_df['Frequency Level'].iloc[0]

    highest_risk_row = incident_df.loc[incident_df['Impact Level'] == max_impact_level]
    risk_category = highest_risk_row['Category Color'].iloc[0] if not highest_risk_row.empty else _msg("not_specified", lang)
    risk_level_code = f"{max_impact_level}{frequency_level}"

    # --- 2.1. Prevention and monitoring measures ---
    if risk_mitigation_df is not None and not risk_mitigation_df.empty and 'รหัส' in risk_mitigation_df.columns:
        mitigation_info = risk_mitigation_df[risk_mitigation_df['รหัส'].astype(str).str.strip() == str(incident_code).strip()]
    else:
        mitigation_info = pd.DataFrame()
    prevention_measure = _get_mitigation_text(mitigation_info, "prevention", lang)
    monitoring_metric = _get_mitigation_text(mitigation_info, "monitor", lang)

    # --- 3. Return results (no AI call) ---
    return {
        "incident_name": incident_name,
        "incident_code": incident_code,
        "total_occurrences": total_occurrences,
        "max_impact_level": max_impact_level,
        "frequency_level": frequency_level,
        "risk_level_code": risk_level_code,
        "risk_category": risk_category,
        "existing_prevention": prevention_measure,
        "existing_monitor": monitoring_metric,
        "incident_df": incident_df,
    }
