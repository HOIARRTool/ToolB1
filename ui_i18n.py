# ui_i18n.py
# ==============================================================================
# Display-time English translation layer for the HOIA-RR dashboard pages.
#
# How it works
# - The app keeps its internal Thai column names and labels (used for calculations).
# - When the user selects "English", the Streamlit display functions
#   (markdown, metric, expander, tabs, dataframe, plotly_chart, components.html ...)
#   translate Thai text right before it is shown, using the PHRASES dictionary below
#   (longest phrase first). Calculations and stored data are not changed.
# - When "ไทย" is selected nothing is changed.
# ==============================================================================
import re
import functools

import streamlit as st

# ------------------------------------------------------------------------------
# Thai -> English phrases (UI labels, headings, messages, chart labels)
# ------------------------------------------------------------------------------
PHRASES = {
    # ---------- PSG9 categories ----------
    "01 ผ่าตัดผิดคน ผิดข้าง ผิดตำแหน่ง ผิดหัตถการ": "01 Wrong-patient, wrong-side, wrong-site, wrong-procedure surgery",
    "02 บุคลากรติดเชื้อจากการปฏิบัติหน้าที่": "02 Staff infection from occupational exposure",
    "03 การติดเชื้อสำคัญ (SSI, VAP,CAUTI, CLABSI)": "03 Major healthcare-associated infections (SSI, VAP, CAUTI, CLABSI)",
    "04 การเกิด Medication Error และ Adverse Drug Event": "04 Medication Error and Adverse Drug Event",
    "05 การให้เลือดผิดคน ผิดหมู่ ผิดชนิด": "05 Blood transfusion to the wrong patient, wrong group, wrong type",
    "06 การระบุตัวผู้ป่วยผิดพลาด": "06 Patient misidentification",
    "07 ความคลาดเคลื่อนในการวินิจฉัยโรค": "07 Diagnostic error",
    "08 การรายงานผลการตรวจทางห้องปฏิบัติการ/พยาธิวิทยา คลาดเคลื่อน": "08 Laboratory/pathology result reporting error",
    "09 การคัดกรองที่ห้องฉุกเฉินคลาดเคลื่อน": "09 Emergency department triage error",
    "ไม่จัดอยู่ใน PSG9 Catalog": "Not in the PSG9 catalog",
    "ไม่สามารถระบุ (PSG9code.xlsx ไม่ได้โหลด/ข้อมูลไม่ครบถ้วน)": "Unidentifiable (PSG9code.xlsx not loaded/incomplete)",
    "ไม่สามารถระบุ (PSG9code.xlsx ไม่ได้โหลด/ว่างเปล่า)": "Unidentifiable (PSG9code.xlsx not loaded/empty)",
    "ไม่สามารถระบุ (PSG9code.xlsx ไม่ได้โหลด)": "Unidentifiable (PSG9code.xlsx not loaded)",
    "ไม่สามารถระบุ (เช็คคอลัมน์ใน PSG9code.xlsx)": "Unidentifiable (check the columns in PSG9code.xlsx)",
    "ไม่สามารถระบุ (Merge PSG9 ล้มเหลว - rename)": "Unidentifiable (PSG9 merge failed - rename)",
    "ไม่สามารถระบุ (Merge PSG9 ล้มเหลว - no col)": "Unidentifiable (PSG9 merge failed - no col)",
    "ไม่สามารถระบุ (Merge PSG9 ล้มเหลว)": "Unidentifiable (PSG9 merge failed)",

    # ---------- Safety goal categories / data placeholders ----------
    "P:Patient Safety Goals หรือ Common Clinical Risk Incident": "P:Patient Safety Goals or Common Clinical Risk Incident",
    "N/A (ไม่พบรหัสใน AllCode หรือค่าว่างใน AllCode)": "N/A (code not found or empty in AllCode)",
    "N/A (ข้อมูลจาก AllCode ไม่พร้อมใช้งาน)": "N/A (AllCode data unavailable)",
    "N/A (ไม่พบรหัสใน AllCode)": "N/A (code not found in AllCode)",

    # ---------- Months ----------
    "01 มกราคม": "01 January", "02 กุมภาพันธ์": "02 February", "03 มีนาคม": "03 March",
    "04 เมษายน": "04 April", "05 พฤษภาคม": "05 May", "06 มิถุนายน": "06 June",
    "07 กรกฎาคม": "07 July", "08 สิงหาคม": "08 August", "09 กันยายน": "09 September",
    "10 ตุลาคม": "10 October", "11 พฤศจิกายน": "11 November", "12 ธันวาคม": "12 December",

    # ---------- Common table columns ----------
    "รายละเอียดการเกิด_Anonymized": "Incident Details (Anonymized)",
    "ชื่ออุบัติการณ์ความเสี่ยง": "Incident Name",
    "รหัส | ชื่ออุบัติการณ์": "Code | Incident Name",
    "หมวดหมู่มาตรฐานสำคัญ": "PSG9 Category",
    "วันที่เกิดอุบัติการณ์": "Occurrence Date",
    "รหัส: เรื่องอุบัติการณ์": "Code: Incident Topic",
    "รายละเอียดการเกิด": "Incident Details",
    "รวม E-up": "Total E-up",
    "ร้อยละ E-up": "% E-up",
    "รวม A-I": "Total A-I",
    "รวม 1-5": "Total 1-5",
    "รวม 3-5": "Total 3-5",
    "ร้อยละ 3-5": "% 3-5",
    "รวมทั้งหมด": "Grand Total",
    "รวมทุกระดับ": "All Levels",
    "ไม่ระบุ LV": "Unspecified LV",
    "เฉพาะ PSG9": "PSG9 Only",
    "วันที่เกิด": "Occurrence Date",
    "หมวดหมู่": "Category",

    # ---------- Overview Dashboard ----------
    "สรุปภาพรวมอุบัติการณ์:": "Incident Overview:",
    "แสดง/ซ่อน ตารางข้อมูลอุบัติการณ์ทั้งหมด (Full Data Table)": "Show/Hide All Incident Data (Full Data Table)",
    "มาตรฐานสำคัญจำเป็นฯ 9 ข้อ": "9 Essential Safety Standards (PSG9)",
    "E-I & 3-5 [มาตรฐานสำคัญฯ] ที่ยังไม่ถูกแก้ไข": "E-I & 3-5 [PSG9] Unresolved",
    "E-I & 3-5 [all] ที่ยังไม่ถูกแก้ไข": "E-I & 3-5 [all] Unresolved",
    "E-I & 3-5 [มาตรฐานสำคัญฯ]": "E-I & 3-5 [PSG9]",
    "ดูรายละเอียด (": "View details (",
    "ภาพรวมอุบัติการณ์ทั้งหมดเทียบกับที่แก้ไขแล้ว": "All Incidents vs. Resolved Incidents",
    "จำนวนอุบัติการณ์ทั้งหมดที่เกิดขึ้นในแต่ละเดือน": "Total Number of Incidents per Month",
    "อุบัติการณ์ทั้งหมด": "All incidents",
    "ที่แก้ไขแล้ว": "Resolved",
    "จำนวนอุบัติการณ์": "Number of incidents",
    "เดือน-ปี": "Month-Year",

    # ---------- Monthly Heatmap ----------
    "Heatmap: จำนวนอุบัติการณ์รายเดือน": "Heatmap: Monthly Incident Counts",
    "💡 Heatmap นี้แสดงความถี่ของการเกิดอุบัติการณ์แต่ละรหัสในแต่ละเดือน สีที่เข้มกว่าหมายถึงจำนวนครั้งที่เกิดสูงกว่า ช่วยให้มองเห็นรูปแบบหรืออุบัติการณ์ที่เกิดบ่อยในช่วงเวลาต่างๆ ได้ง่ายขึ้น":
        "💡 This heatmap shows how often each incident code occurred in each month. Darker colors mean more occurrences, making it easier to see patterns or incidents that occur frequently in certain periods.",
    "ภาพรวมอุบัติการณ์ทั้งหมด (เลือกจำนวนที่แสดงได้)": "All Incidents Overview (adjustable number shown)",
    "ไม่สามารถสร้าง Heatmap ได้ เนื่องจากขาดคอลัมน์ที่จำเป็น:": "Cannot create the heatmap because required columns are missing:",
    "เลือกจำนวนอุบัติการณ์ (ตามความถี่) ที่ต้องการแสดงบน Heatmap รวม:": "Select the number of incidents (by frequency) to show on the overall heatmap:",
    "Heatmap ของอุบัติการณ์ Top": "Heatmap of the Top",
    "ที่เกิดบ่อยที่สุด": "most frequent incidents",
    "เกิดข้อผิดพลาดในการสร้าง Heatmap รวม:": "Error creating the overall heatmap:",
    "Heatmap แยกตามเป้าหมายความปลอดภัย (Safety Goal)": "Heatmap by Safety Goal",
    "ไม่พบข้อมูลสำหรับเป้าหมายนี้": "No data found for this goal",
    "ไม่มีข้อมูลอุบัติการณ์ที่บันทึกเป็นรายเดือนสำหรับเป้าหมายนี้": "No monthly incident data for this goal",
    "เกิดข้อผิดพลาดในการสร้าง Heatmap สำหรับ": "Error creating the heatmap for",
    "อุบัติการณ์": "Incident",

    # ---------- Sankey ----------
    "Sankey Diagram: มาตรฐานสำคัญจำเป็นต่อความปลอดภัย 9 ข้อ": "Sankey Diagram: 9 Essential Safety Standards (PSG9)",
    "Sankey Diagram: ภาพรวม": "Sankey Diagram: Overview",
    "ไม่พบคอลัมน์ที่จำเป็น (": "Required columns not found (",
    ") สำหรับการสร้าง Sankey diagram": ") for creating the Sankey diagram",
    "ไม่สามารถสร้าง Sankey Diagram ได้ เนื่องจากไม่มีข้อมูล": "Cannot create the Sankey diagram because there is no valid",
    "ที่ถูกต้องในช่วงเวลาที่เลือก": "data in the selected period",
    "ไม่สามารถสร้างลิงก์สำหรับ Sankey diagram ได้ (อาจไม่มีความเชื่อมโยงของข้อมูล)": "Cannot create links for the Sankey diagram (the data may not be linked)",
    "ไม่สามารถสร้างลิงก์สำหรับ Sankey diagram (PSG9) ได้": "Cannot create links for the Sankey diagram (PSG9)",
    "ไม่พบข้อมูลที่เกี่ยวข้องกับ PSG9 ในช่วงเวลาที่เลือก": "No PSG9-related data in the selected period",
    "แผนภาพ Sankey:": "Sankey diagram:",
    "แผนภาพ SANKEY:": "SANKEY diagram:",
    "หมวดหมู่ PSG9": "PSG9 category",
    "CP (หมวดตาม PSG9)": "CP (PSG9 category)",
    "GP (หมวดตาม PSG9)": "GP (PSG9 category)",
    "Impact: ไม่ระบุ A-I": "Impact: Unspecified A-I",
    "Level: ไม่ระบุ": "Level: Unspecified",
    "ไม่มีคำอธิบาย": "No description",
    "คำอธิบาย:": "Description:",
    "มีจำนวน: %": "count: %",
    "จำนวน: %": "Count: %",
    "จาก %": "From %",
    "ไปยัง %": "To %",
    "หมวด:": "Category:",
    "รหัส:": "Code:",
    "หมวด -": "Category -",
    "รหัส -": "Code -",

    # ---------- Incident Summary by Safety Goals ----------
    "สรุปอุบัติการณ์ตามเป้าหมาย (Safety Goals)": "Incident Summary by Safety Goals",
    "📊 เจาะลึกสัดส่วนอุบัติการณ์รุนแรง (% E-up) ในแต่ละหัวข้อ": "📊 Proportion of Severe Incidents (% E-up) by Topic",
    "ไม่พบอุบัติการณ์รุนแรง (E-up) ในหมวดหมู่นี้": "No severe incidents (E-up) in this category",
    "สัดส่วนอุบัติการณ์รุนแรงในหมวด": "Proportion of severe incidents in",
    "ร้อยละของอุบัติการณ์รุนแรง (%)": "Percentage of severe incidents (%)",
    "หัวข้ออุบัติการณ์": "Incident topic",
    "ไม่มีข้อมูลสำหรับ": "No data for",
    "ในช่วงเวลาที่เลือก": "in the selected period",

    # ---------- Incidents Analysis ----------
    "ไม่สามารถแสดงข้อมูลได้ เนื่องจากไม่พบคอลัมน์": "Cannot display data because a required column was not found:",
    "👁️ วิเคราะห์ตามมาตรฐานสำคัญจำเป็นฯ": "👁️ By Essential Safety Standards (PSG9)",
    "👁️ วิเคราะห์ตามกลุ่มหลัก (C/G)": "👁️ By Main Group (C/G)",
    "👁️ วิเคราะห์รายรหัส": "👁️ By Code",
    "👁️ อุบัติการณ์ที่รอการแก้ไข(ตามความรุนแรง)": "👁️ Pending Incidents (by Severity)",
    "👁️ วิเคราะห์ตามหมวดหมู่ Safety Goals": "👁️ By Safety Goal Category",
    "ภาพรวมอุบัติการณ์ตามมาตรฐานสำคัญจำเป็นต่อความปลอดภัย (PSG9)": "Incident Overview by Essential Safety Standards (PSG9)",
    "ไม่พบข้อมูลอุบัติการณ์ที่เกี่ยวข้องกับมาตรฐานสำคัญ 9 ข้อในช่วงเวลานี้": "No incidents related to the 9 essential standards in this period",
    "สถานะการแก้ไขในแต่ละหมวดหมู่มาตรฐานสำคัญจำเป็นฯ": "Resolution Status by PSG9 Category",
    "(ทั้งหมด:": "(Total:",
    "| แก้ไขแล้ว:": "| Resolved:",
    "| รอแก้ไข:": "| Pending:",
    "จำนวนทั้งหมด": "Total",
    "ดำเนินการแก้ไขแล้ว": "Resolved",
    "รอการแก้ไข": "Pending",
    "รายการที่แก้ไขแล้ว (": "Resolved items (",
    "รายการที่รอการแก้ไข (": "Pending items (",
    "ไม่มีรายการที่แก้ไขแล้วในหมวดนี้": "No resolved items in this category",
    "อุบัติการณ์ทั้งหมดในหมวดนี้ได้รับการแก้ไขแล้ว": "All incidents in this category have been resolved",
    "#### กลุ่มอุบัติการณ์ทางคลินิก (รหัสขึ้นต้นด้วย C)": "#### Clinical Incident Group (codes starting with C)",
    "#### กลุ่มอุบัติการณ์ทั่วไป (รหัสขึ้นต้นด้วย G)": "#### General Incident Group (codes starting with G)",
    "ไม่พบข้อมูลอุบัติการณ์กลุ่ม Clinical ในช่วงเวลานี้": "No Clinical incidents in this period",
    "ไม่พบข้อมูลอุบัติการณ์กลุ่ม General ในช่วงเวลานี้": "No General incidents in this period",
    "ภาพรวมอุบัติการณ์กลุ่ม Clinical": "Clinical Incident Overview",
    "ภาพรวมอุบัติการณ์กลุ่ม General": "General Incident Overview",
    "ไม่มีข้อมูลเพียงพอสำหรับสร้างตารางสรุป": "Not enough data to create the summary table",
    "เจาะลึกสถานะการแก้ไขตามหมวดย่อย (Clinical)": "Resolution Status by Sub-category (Clinical)",
    "เจาะลึกสถานะการแก้ไขตามหมวดย่อย (General)": "Resolution Status by Sub-category (General)",
    "ภาพรวมอุบัติการณ์จำแนกตามรหัส": "Incident Overview by Code",
    "แสดงตารางสรุปจำนวนอุบัติการณ์ในแต่ละระดับความรุนแรงตามรหัส และกราฟแสดงเฉพาะอุบัติการณ์รุนแรง (E-I) ที่พบบ่อย":
        "Summary table of incidents by severity level for each code, and a chart of frequent severe incidents (E-I)",
    "ไม่พบข้อมูลสำหรับสร้างตารางสรุปรายรหัส": "No data to create the summary table by code",
    "##### ตารางสรุปอุบัติการณ์รายรหัส": "##### Incident Summary Table by Code",
    "##### กราฟแสดงอุบัติการณ์รุนแรง (ระดับ E-I) ที่พบบ่อย": "##### Frequent Severe Incidents (E-I)",
    "ไม่พบอุบัติการณ์รุนแรง (E-I) ในช่วงข้อมูลที่เลือก": "No severe incidents (E-I) in the selected period",
    "เลือกจำนวนรหัสที่ต้องการแสดงบนกราฟ:": "Select the number of codes to show on the chart:",
    "รหัสอุบัติการณ์ที่มีความรุนแรงสูง (E-I) สะสม": "incident codes with high severity (E-I), cumulative",
    "จำนวนครั้งสะสม (E-I)": "Cumulative count (E-I)",
    "รหัสอุบัติการณ์": "Incident code",
    "สรุปเปอร์เซ็นต์การแก้ไขอุบัติการณ์รุนแรง (E-I & 3-5)": "Resolution Percentage of Severe Incidents (E-I & 3-5)",
    "1. จำนวนอุบัติการณ์รุนแรง E-I & 3-5": "1. Number of severe incidents E-I & 3-5",
    "2. อุบัติการณ์ E-I & 3-5 ที่ยังไม่ได้รับการแก้ไข": "2. Unresolved E-I & 3-5 incidents",
    "3. % อุบัติการณ์ E-I & 3-5 ที่ยังไม่ได้รับการแก้ไข": "3. % unresolved E-I & 3-5 incidents",
    "รายการอุบัติการณ์ที่รอการแก้ไข (ตามความรุนแรง)": "Pending Incidents (by Severity)",
    "🎉 ไม่พบรายการที่รอการแก้ไขในช่วงเวลานี้ ยอดเยี่ยมมากครับ!": "🎉 No pending items in this period. Excellent!",
    "จำนวนรายการที่รอการแก้ไขทั้งหมด": "Total pending items",
    "ระดับความรุนแรง:": "Severity level:",
    "ภาพรวมอุบัติการณ์จำแนกตาม Safety Goals": "Incident Overview by Safety Goals",
    "ตารางแสดงสถิติความรุนแรงแยกตามประเภทอุบัติการณ์ (Incident Type) ภายใต้แต่ละเป้าหมายความปลอดภัย":
        "Severity statistics by Incident Type under each safety goal",
    "ไม่พบข้อมูลสำหรับ": "No data found for",
    "รายละเอียด": "Details",
    "ทั้งหมด": "All",

    # ---------- Persistence Risk Index ----------
    "ดัชนีความเสี่ยงเรื้อรัง (Persistence Risk Index)": "Persistence Risk Index",
    "ตารางนี้ให้คะแนนอุบัติการณ์ที่เกิดขึ้นซ้ำและมีความเสี่ยงโดยเฉลี่ยสูง ซึ่งเป็นปัญหาเรื้อรังที่ควรได้รับการทบทวนเชิงระบบ":
        "This table scores incidents that recur and have a high average risk: chronic problems that should be reviewed at the system level",
    "ดัชนีความเสี่ยงเรื้อรัง": "Persistence Risk Index",
    "คำนวณจากความถี่และความรุนแรงเฉลี่ย ยิ่งสูงยิ่งเป็นปัญหาเรื้อรัง": "Calculated from frequency and average severity; higher means a more persistent problem",
    "##### กราฟวิเคราะห์ลักษณะของปัญหาเรื้อรัง": "##### Characteristics of Persistent Problems",
    "การกระจายตัวของปัญหาเรื้อรัง: ความถี่ vs ความรุนแรง": "Distribution of Persistent Problems: Frequency vs. Severity",
    "คะแนนความเสี่ยงเฉลี่ย (ยิ่งขวายิ่งรุนแรง)": "Average risk score (further right = more severe)",
    "อัตราการเกิดต่อเดือน (ยิ่งสูงยิ่งบ่อย)": "Incidents per month (higher = more frequent)",
    "อัตราการเกิด (ครั้ง/เดือน)": "Incident rate (per month)",
    "ไม่มีข้อมูลเพียงพอสำหรับวิเคราะห์ความเสี่ยงเรื้อรังในช่วงเวลานี้": "Not enough data to analyze persistent risk in this period",
    "ไม่มีข้อมูลเพียงพอสำหรับวิเคราะห์ความเสี่ยงเรื้อรัง": "Not enough data to analyze persistent risk",
    "ดัชนีความเรื้อรัง:": "Persistence index:",
    "ดัชนีความเรื้อรัง": "Persistence index",
    "คะแนนเสี่ยงเฉลี่ย": "Average risk score",
    "จำนวนครั้งทั้งหมด": "Total occurrences",
    "ความรุนแรงเฉลี่ย": "Average severity",
    "ความถี่เฉลี่ย": "Average frequency",

    # ---------- Early Warning ----------
    "Early Warning: อุบัติการณ์ที่มีแนวโน้มสูงขึ้น": "Early Warning: Rising Incidents",
    "ไม่พบฟังก์ชัน `prioritize_incidents_nb_logit_v2` ในโค้ด": "Function `prioritize_incidents_nb_logit_v2` not found in the code",
    "พยากรณ์ล่วงหน้า (เดือน):": "Forecast horizon (months):",
    "ขั้นต่ำเดือนที่ใช้วิเคราะห์:": "Minimum months analyzed:",
    "ขั้นต่ำจำนวนครั้งสะสม/รหัส:": "Minimum cumulative count per code:",
    "**น้ำหนักคะแนน (รวมกัน = 1 อัตโนมัติ)**": "**Score weights (automatically normalized to sum to 1)**",
    "คาดการณ์เหตุรุนแรง (ฐาน 0.7)": "Expected severe events (default 0.7)",
    "การเติบโตความถี่ (ฐาน 0.2)": "Frequency growth (default 0.2)",
    "การเติบโตความรุนแรง (ฐาน 0.1)": "Severity growth (default 0.1)",
    "เกิดข้อผิดพลาดระหว่างคำนวณลำดับความสำคัญ:": "Error while calculating priorities:",
    "ไม่มีข้อมูลเพียงพอสำหรับวิเคราะห์ Early Warning ในช่วงเวลานี้": "Not enough data for Early Warning analysis in this period",
    "แสดง Top-N:": "Show Top-N:",
    "แสดงเฉพาะรหัสที่มีนัยสำคัญ (ถี่↑ และ/หรือ รุนแรง↑)": "Show only significant codes (frequency↑ and/or severity↑)",
    "คาดการณ์ 'รุนแรง'": "Expected 'severe'",
    "คาดการณ์ทั้งหมด": "Expected total",
    "- **คาดการณ์ทั้งหมด / คาดการณ์ 'รุนแรง'": "- **Expected total / Expected 'severe'",
    ")**: คาดการณ์จำนวนเหตุการณ์ทั้งหมด และเหตุการณ์รุนแรง (ระดับ 3–5) ที่จะเกิดขึ้นในอีก":
        ")**: expected number of all events and of severe events (levels 3–5) in the next",
    "- **การจำกัดค่าพยากรณ์**: ใช้เส้นแนวโน้มเฉพาะเมื่อแนวโน้มความถี่มีนัยสำคัญ (p < 0.05) หากไม่มีนัยสำคัญจะใช้ค่าเฉลี่ยรายเดือนที่เกิดจริงแทน และค่าพยากรณ์แต่ละเดือนจะไม่เกินจำนวนสูงสุดต่อเดือนที่เคยเกิดจริง":
        "- **Forecast constraints**: the trend is extrapolated only when the frequency trend is statistically significant (p < 0.05); otherwise the observed mean monthly count is used, and each monthly forecast is capped at the highest monthly count observed",
    "เดือนที่วิเคราะห์": "Months analyzed",
    "ครั้งสะสม": "Cumulative count",
    "เท่าความถี่/เดือน": "Frequency factor/month",
    "Odds รุนแรง/เดือน": "Severe odds/month",
    "p(ถี่↑)": "p(freq↑)",
    "p(รุนแรง↑)": "p(severity↑)",
    "เกณฑ์ที่ใช้จัดอันดับ (อธิบายย่อ)": "Ranking criteria (brief explanation)",
    ")**: คาดการณ์จำนวนเหตุการณ์รุนแรง (ระดับ 3–5) ที่จะเกิดขึ้นในอีก": ")**: expected number of severe events (levels 3–5) in the next",
    "- **คาดการณ์": "- **Expected",
    "เดือนข้างหน้า": "months",
    "- **Priority Score**: คะแนนรวมที่ถ่วงน้ำหนักระหว่าง": "- **Priority Score**: a weighted combined score of",
    "การคาดการณ์เหตุรุนแรง": "expected severe events",
    "แนวโน้มความถี่ที่เพิ่มขึ้น": "rising frequency trend",
    "แนวโน้มสัดส่วนความรุนแรงที่เพิ่มขึ้น": "rising severity-proportion trend",
    "- **p(ถี่↑)** และ **p(รุนแรง↑)**: ค่า p-value ยิ่งน้อย (เช่น": "- **p(freq↑)** and **p(severity↑)**: the smaller the p-value (e.g.,",
    "0.05) ยิ่งหมายความว่าแนวโน้มที่เพิ่มขึ้นนั้นมีนัยสำคัญทางสถิติ": "0.05), the more statistically significant the rising trend",

    # ---------- Poisson trend chart ----------
    "คำนวณเส้นแนวโน้ม Poisson ไม่สำเร็จ:": "Poisson trend calculation failed:",
    "จำนวนครั้งที่เกิดจริง": "Actual occurrences",
    "แนวโน้มคาดหมาย (Poisson)": "Expected trend (Poisson)",
    "การกระจายตัวของอุบัติการณ์:": "Incident distribution:",
    "จำนวนครั้งที่เกิด": "Occurrences",
    "อัตราเปลี่ยนแปลง: N/A": "Rate of change: N/A",
    "อัตราเปลี่ยนแปลง: x": "Rate of change: x",
    "ต่อเดือน": "per month",

    # ---------- Executive Summary ----------
    "กำลังประมวลผลข้อมูล... กรุณารอสักครู่": "Processing data... please wait",
    "📌 คำแนะนำการอ่านรายงานสำหรับผู้บริหาร": "📌 How to read this report (for executives)",
    "ต้องเป็น 0 เสมอ หากมีเกิดขึ้นต้องรีบประชุมทบทวนทันที": "must always be 0; if any occur, hold a review meeting immediately",
    "ความรุนแรงสูง (E-I & 3-5):": "High severity (E-I & 3-5):",
    "โฟกัสรายการที่": "Focus on items that are",
    "เพื่อติดตามความคืบหน้า": "to track progress",
    "ความเสี่ยงเรื้อรัง & Early Warning:": "Persistent risk & Early Warning:",
    "(สามารถดูรายละเอียดเชิงลึกได้ในเมนูวิเคราะห์เฉพาะด้านบน Sidebar)": "(see the detailed analysis menus in the sidebar)",
    "ไม่พบ Sentinel Events ในช่วงเวลาที่เลือก": "No Sentinel Events in the selected period",
    "ไม่พบ Sentinel Events ในช่วงเวลานี้": "No Sentinel Events in this period",
    "ไม่พบข้อมูล PSG9 ในช่วงเวลานี้": "No PSG9 data in this period",
    "ไม่พบข้อมูล PSG9": "No PSG9 data",
    "ไม่มีข้อมูลสำหรับสรุปตามเป้าหมาย": "No data for the summary by goal",
    "เยี่ยมมาก! ไม่พบอุบัติการณ์รุนแรงค้างดำเนินการ": "Excellent! No unresolved severe incidents",
    "ไม่พบอุบัติการณ์รุนแรงที่ยังไม่ถูกแก้ไขในช่วงเวลานี้": "No unresolved severe incidents in this period",
    "บทสรุปสำหรับผู้บริหาร (Executive Summary)": "Executive Summary",
    "บทสรุปสำหรับผู้บริหาร": "Executive Summary",
    "✅ สร้างรายงานเรียบร้อยแล้ว": "✅ Report created",
    "🖨️ พิมพ์รายงานนี้ / บันทึกเป็น PDF": "🖨️ Print this report / Save as PDF",
    "พิมพ์เมื่อ:": "Printed on:",
    "ช่วงข้อมูลที่วิเคราะห์:": "Analysis period:",
    "ช่วงข้อมูล:": "Data period:",
    "จำนวนรวม:": "Total:",
    "จำนวนอุบัติการณ์ที่พบทั้งหมด:": "Total incidents found:",
    "1. แดชบอร์ดสรุปภาพรวม": "1. Overview Dashboard",
    "2. รายการ Sentinel Events (เหตุการณ์ไม่พึงประสงค์ร้ายแรง)": "2. Sentinel Events (serious adverse events)",
    "2. Risk Matrix และ Top 10 อุบัติการณ์": "2. Risk Matrix and Top 10 Incidents",
    "3. Top 10 อุบัติการณ์ที่พบบ่อยที่สุด": "3. Top 10 Most Frequent Incidents",
    "3. รายการ Sentinel Events": "3. Sentinel Events",
    "4. วิเคราะห์ตามมาตรฐานสำคัญ (PSG9)": "4. Analysis by Essential Safety Standards (PSG9)",
    "4. วิเคราะห์ตามหมวดหมู่ มาตรฐานสำคัญจำเป็นต่อความปลอดภัย 9 ข้อ": "4. Analysis by the 9 Essential Safety Standards",
    "5. สรุปอุบัติการณ์ตามเป้าหมาย (Safety Goals)": "5. Incident Summary by Safety Goals",
    "5. สรุปอุบัติการณ์ตาม Safety Goals": "5. Incident Summary by Safety Goals",
    "6. อุบัติการณ์รุนแรงค้างดำเนินการ": "6. Unresolved Severe Incidents",
    "6. สรุปอุบัติการณ์ที่เป็นปัญหาเรื้อรัง (Persistence Risk - Top 5)": "6. Persistent Problem Incidents (Persistence Risk - Top 5)",
    "7. Early Warning: อุบัติการณ์ที่มีแนวโน้มสูงขึ้น ใน 3 เดือนข้างหน้า (Top 5)": "7. Early Warning: Incidents Rising over the Next 3 Months (Top 5)",
    "8. รายการอุบัติการณ์รุนแรง (E-I & 3-5) ที่ยังไม่ถูกแก้ไข": "8. Unresolved Severe Incidents (E-I & 3-5)",
    "รุนแรง & ยังไม่แก้ไข": "Severe & unresolved",
    "ความรุนแรงสูง": "High severity",
    "รุนแรงสูง": "High severity",
    "ยังไม่แก้ไข": "Unresolved",
    "ไม่มีข้อมูล": "No data",
    "หมายเหตุ คำอธิบายความถี่ (Frequency)": "Note: Frequency definitions",
    "= Remote (น้อยกว่า 2 ครั้ง/เดือน)": "= Remote (fewer than 2 per month)",
    "= Uncommon (2-3 ครั้ง/เดือน)": "= Uncommon (2-3 per month)",
    "= Occasional (4-6 ครั้ง/เดือน)": "= Occasional (4-6 per month)",
    "= Probable (7-29 ครั้ง/เดือน)": "= Probable (7-29 per month)",
    "= Frequent (มากกว่าหรือเท่ากับ 30 ครั้ง/เดือน)": "= Frequent (30 or more per month)",
    "คาดการณ์เหตุรุนแรงใน 3 เดือน:": "Expected severe events in 3 months:",
    "คะแนนความสำคัญ:": "Priority score:",
    "(เกิดเฉลี่ย:": "(average:",
    "ครั้ง/เดือน)": "per month)",

    # ---------- Table helpers / misc messages ----------
    "ไม่สามารถสร้างตารางได้ เนื่องจากขาดคอลัมน์:": "Cannot create the table because columns are missing:",
    "ไม่พบคอลัมน์": "Column not found:",
    "ในข้อมูล": "in the data",
    "เกิดข้อผิดพลาดในการอ่านไฟล์ Excel:": "Error reading the Excel file:",
    "เกิดปัญหาในการโหลดไฟล์นิยาม:": "Problem loading definition files:",
    "ไม่พบไฟล์": "File not found:",
    ", ฟังก์ชัน Risk Register Assistant อาจให้คำแนะนำได้ไม่สมบูรณ์": "; the Risk Register Assistant may give incomplete recommendations",
    "ระดับความรุนแรง": "Severity level",
    "ระดับความเสี่ยง": "Risk level",
    "ชื่ออุบัติการณ์": "Incident name",
    "จำนวนครั้ง": "Count",
    "ปัญหาเรื้อรัง": "persistent problems",
    "ความเสี่ยงเรื้อรัง": "persistent risk",
    "สัญญาณเตือนล่วงหน้า": "early warning",
    "จุดร้อน": "hot spots",
    "มีแนวโน้ม": "trending",
    "การลงมือทำ": "action",
    "ไม่ระบุ": "Unspecified",
    "รายการ)": "items)",
    "รายการ": "items",
    "ครั้ง": "times",
    "จำนวน": "Count",
    "สถานะ": "Status",
    "เดือน": "Month",
    "หมวด": "Category",
    "กลุ่ม": "Group",
    "รหัส": "Code",
    "หน้า": "Page",
    "หรือ": "or",
    "ถึง": "to",
    "และ": "and",
}

# Sorted longest first so full sentences win over their parts
_KEYS = sorted(PHRASES, key=len, reverse=True)
_PATTERN = re.compile("|".join(re.escape(k) for k in _KEYS))
_THAI = re.compile("[฀-๿]")


def is_english() -> bool:
    try:
        return st.session_state.get("ui_lang_choice") == "English"
    except Exception:
        return False


def tr(text):
    """Translate Thai phrases in a string (only in English mode)."""
    if not isinstance(text, str) or not is_english() or not _THAI.search(text):
        return text
    return _PATTERN.sub(lambda m: PHRASES[m.group(0)], text)


def _tr_exact(value):
    """Translate a table cell only if the WHOLE cell is a known label (free text is left as is)."""
    if isinstance(value, str) and value in PHRASES:
        return PHRASES[value]
    return value


def _tr_obj(obj):
    """Translate all strings inside a nested dict/list (used for Plotly figures)."""
    if isinstance(obj, str):
        return tr(obj)
    if isinstance(obj, dict):
        return {k: _tr_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_tr_obj(v) for v in obj)
    try:
        import numpy as np
        if isinstance(obj, np.ndarray) and obj.dtype == object:
            return np.array([_tr_obj(v) for v in obj], dtype=object)
    except Exception:
        pass
    return obj


def tr_figure(fig):
    """Return a translated copy of a Plotly figure (titles, axis labels, legends, category labels, hover text)."""
    if not is_english():
        return fig
    try:
        import plotly.graph_objects as go
        return go.Figure(_tr_obj(fig.to_dict()))
    except Exception:
        return fig


def tr_dataframe(data, column_config=None):
    """Translate column headers, index labels and label-like cells of a DataFrame for display."""
    if not is_english():
        return data, column_config
    try:
        import pandas as pd
    except Exception:
        return data, column_config
    if not isinstance(data, pd.DataFrame):
        return data, column_config

    df = data.copy()
    # Cells: only exact known labels (e.g. PSG9 categories, months) - free text untouched
    for col in df.columns:
        if pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col]):
            df[col] = df[col].map(_tr_exact)
    # Index labels and index name
    try:
        if pd.api.types.is_object_dtype(df.index) or pd.api.types.is_string_dtype(df.index):
            df.index = df.index.map(lambda v: tr(v) if isinstance(v, str) else v)
        if isinstance(df.index.name, str):
            df.index.name = tr(df.index.name)
    except Exception:
        pass

    # Column headers: set labels through column_config (keeps the original column keys working)
    cfg = dict(column_config or {})
    for key, val in list(cfg.items()):
        if isinstance(val, str):
            cfg[key] = tr(val)
        elif isinstance(val, dict):
            new_val = dict(val)
            for k in ("label", "help"):
                if isinstance(new_val.get(k), str):
                    new_val[k] = tr(new_val[k])
            # Config without its own label (e.g. NumberColumn(format=...)): the header shows
            # the column name, so use the translated column name as the label
            if not new_val.get("label") and isinstance(key, str) and _THAI.search(key):
                new_val["label"] = tr(key)
            cfg[key] = new_val
        elif val is None and isinstance(key, str) and _THAI.search(key):
            cfg[key] = st.column_config.Column(tr(key))
    for col in df.columns:
        name = str(col)
        if col not in cfg and _THAI.search(name):
            cfg[col] = st.column_config.Column(tr(name))

    # Belt and braces: also rename the Thai column headers themselves, so the header is
    # English even if this Streamlit version ignores labels in column_config.
    rename = {}
    used = {str(c) for c in df.columns}
    for col in df.columns:
        if isinstance(col, str) and _THAI.search(col):
            new_name = tr(col)
            if new_name != col and new_name not in used:
                rename[col] = new_name
                used.add(new_name)
    if rename:
        df = df.rename(columns=rename)
        cfg = {rename.get(k, k): v for k, v in cfg.items()}
    return df, (cfg or column_config)


# ------------------------------------------------------------------------------
# Patch Streamlit display functions (applied once)
# ------------------------------------------------------------------------------
_TEXT_FIRST_ARG = [
    "markdown", "header", "subheader", "title", "caption", "info", "warning", "error", "success",
    "expander", "button", "checkbox", "slider", "selectbox", "text_input", "text_area",
    "radio", "number_input", "toggle", "write", "status",
]


def _wrap_text_first(fn):
    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs):
        if is_english():
            if args and isinstance(args[0], str):
                args = (tr(args[0]),) + args[1:]
            for k in ("body", "label", "help", "placeholder"):
                if isinstance(kwargs.get(k), str):
                    kwargs[k] = tr(kwargs[k])
        return fn(self, *args, **kwargs)
    return wrapper


def _wrap_metric(fn):
    @functools.wraps(fn)
    def wrapper(self, label, value=None, *args, **kwargs):
        if is_english():
            label = tr(label)
            if isinstance(value, str):
                value = tr(value)
            if isinstance(kwargs.get("help"), str):
                kwargs["help"] = tr(kwargs["help"])
        return fn(self, label, value, *args, **kwargs)
    return wrapper


def _wrap_tabs(fn):
    @functools.wraps(fn)
    def wrapper(self, tabs, *args, **kwargs):
        if is_english():
            tabs = [tr(x) for x in tabs]
        return fn(self, tabs, *args, **kwargs)
    return wrapper


def _wrap_dataframe(fn):
    @functools.wraps(fn)
    def wrapper(self, data=None, *args, **kwargs):
        if is_english():
            data, cfg = tr_dataframe(data, kwargs.get("column_config"))
            if cfg is not None:
                kwargs["column_config"] = cfg
            if kwargs.get("column_order"):
                kwargs["column_order"] = [tr(c) if isinstance(c, str) else c for c in kwargs["column_order"]]
        return fn(self, data, *args, **kwargs)
    return wrapper


def _wrap_plotly(fn):
    @functools.wraps(fn)
    def wrapper(self, figure_or_data, *args, **kwargs):
        if is_english():
            figure_or_data = tr_figure(figure_or_data)
        return fn(self, figure_or_data, *args, **kwargs)
    return wrapper


def install():
    """Patch Streamlit display functions so Thai labels are shown in English when English is selected."""
    from streamlit.delta_generator import DeltaGenerator
    if getattr(DeltaGenerator, "_hoia_i18n_installed", False):
        return
    for name in _TEXT_FIRST_ARG:
        if hasattr(DeltaGenerator, name):
            setattr(DeltaGenerator, name, _wrap_text_first(getattr(DeltaGenerator, name)))
    setattr(DeltaGenerator, "metric", _wrap_metric(DeltaGenerator.metric))
    setattr(DeltaGenerator, "tabs", _wrap_tabs(DeltaGenerator.tabs))
    setattr(DeltaGenerator, "dataframe", _wrap_dataframe(DeltaGenerator.dataframe))
    setattr(DeltaGenerator, "plotly_chart", _wrap_plotly(DeltaGenerator.plotly_chart))
    DeltaGenerator._hoia_i18n_installed = True

    # Module-level functions (st.markdown, st.metric, ...) are bound to the main container
    main = getattr(st, "_main", None)
    if main is not None:
        for name in _TEXT_FIRST_ARG + ["metric", "tabs", "dataframe", "plotly_chart"]:
            if hasattr(main, name) and hasattr(st, name):
                setattr(st, name, getattr(main, name))

    # st.spinner
    _orig_spinner = st.spinner

    def spinner(text="In progress...", *args, **kwargs):
        return _orig_spinner(tr(text), *args, **kwargs)
    st.spinner = spinner

    # components.html (Executive Summary report)
    try:
        import streamlit.components.v1 as components
        _orig_html = components.html

        def html(body, *args, **kwargs):
            return _orig_html(tr(body), *args, **kwargs)
        components.html = html
    except Exception:
        pass


# ------------------------------------------------------------------------------
# English User Guide
# ------------------------------------------------------------------------------
def display_user_guide_en():
    st.markdown("<h2 style='color: #001f3f;'>HOIA-RR Tool User Guide</h2>", unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("""
    **HOIA-RR (Hospital Occurrence/Incident Analysis & Risk Register)** is a tool for analyzing and managing hospital risk incidents. It turns raw incident data into actionable insight, helping executives and risk owners see the overall picture, follow trends and make effective decisions.
    """)

    st.markdown("### **What can this application do? 💡**")
    st.markdown("""
    - **Automatic data processing**: upload an incident report file (`.csv`) and the system cleans the data, calculates the Risk Level and categorizes incidents automatically
    - **Anonymization of personal data**: protects sensitive information such as patient `HN` and names before display
    - **Interactive dashboard**: summarizes incidents from many angles, from the overall picture down to each category
    - **Advanced risk analysis**: identifies recurring "persistent risks" (Persistence Risk) and gives an "Early Warning" for incidents with a rising trend
    - **AI assistants**: two AI tools: the `RCA Helpdesk` for incident consultation (suggested NRLS codes, contributing factors, initial recommendations, and learning with 3P Safety & HA Standards), and the `Risk Register Assistant`, which helps risk owners review incidents in the selected period with recommendations for Risk Transfer & Prevention and Risk Monitoring
    """)

    st.markdown("### **Getting started: for administrators (Admin) 🛠️**")
    st.markdown("""
    The administrator's main task is to load data into the system so everyone can use it.

    **Steps:**
    1.  Go to **"Data Management (Admin)"**
    2.  Export the incident report from HRMS and save it as **CSV UTF-8**
    3.  **Check the required columns**: the file must contain the main columns:
        - Incident code and topic
        - Occurrence date
        - Severity (A-I)
        - Status (e.g., pending correction, resolved)
        - Incident details
    4.  Click **"Browse files"**, select your file and click **"Process and save the uploaded file"**
    5.  Wait until the message **"Data saved"** appears
    """)

    st.markdown("### **Using the dashboard 📈**")
    st.info("Each menu is designed to answer a different question:")
    st.markdown("""
    | Sidebar menu | What you get and how to use it |
    | :--- | :--- |
    | **Overview Dashboard** | **The organization's health at a glance**: a starting point for daily/weekly meetings showing key figures such as the number of incidents, Sentinel Events and unresolved severe cases |
    | **Incidents Analysis** | **Incident analysis**: the severity levels of incidents in each category (especially PSG9), the percentage resolved, and cases still pending follow-up |
    | **Risk Matrix (Interactive)** | **Risk distribution**: a Risk Matrix (I : F) where you can click the numbers in each cell to drill down to the incidents at that risk level |
    | **Risk Register Assistant** | **A tool for risk owners**: enter an incident code (e.g., `CPM201`) to see the summary, statistics and related measures in one place, to prepare the Risk Profile review and Risk Register |
    | **Monthly Heatmap** | **Patterns over time**: incident frequency by month, showing trends or problems that recur in certain seasons or periods |
    | **Sentinel Events & Top 10** | **Focus on what matters and what is frequent**: Sentinel Events that need the highest priority, and the 10 most frequent incidents |
    | **Sankey: Overview** | **Risk flow**: a diagram linking "category" to "severity" and "risk level", showing which incident types tend to lead to which risk level |
    | **Sankey: PSG9** | **PSG9 risk flow**: like the overview Sankey, but focused on incidents related to the 9 essential safety standards |
    | **Incident Summary by Safety Goals** | **Finding high-severity "hot spots"**: compares the proportion of severe incidents (% E-up) between topics to find unusually high proportions worth investigating, and for benchmarking with national NRLS data |
    | **Persistence Risk Index** | **Finding the organization's "persistent problems"**: ranks incidents that are frequent and have a high average severity, which should be reviewed and fixed at the system level |
    | **Early Warning** | **Early warning signals**: trend analysis to find incidents that are "likely" to become more frequent or more severe **(check this menu regularly!)** |
    | **Executive Summary** | **Printable summary report**: key information from all menus on one page, concise and suitable for presentation or printing |
    """)

    st.markdown("### **Tips for best use ✨**")
    st.success("""
    - **Data quality is key**: the accuracy of the uploaded data directly affects the accuracy of the analysis
    - **Use it regularly**: check the dashboard at least once a week, especially **Early Warning** and **Persistence Risk**
    - **Use the filters**: use the date filter (Filter by Date) to compare quarters or look at year-on-year trends
    - **Turn data into action**: the goal of this application is to turn data into "action" to improve the safety of patients and staff
    """)
