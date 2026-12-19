"""Builds the Supplementary Material .docx for the Q1 paper.

Contains the old web-app screenshots (former Figs. 7-10 of the IEEE paper, taken from the original
.docx without changing it), the new system screenshots, the supplementary figures S1-S3 and extra tables.
"""
from __future__ import annotations

import zipfile
from pathlib import Path

import docx
import pandas as pd
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt

ROOT = Path(__file__).resolve().parents[1]
RP = ROOT.parents[3]
SRC = RP / "Proof & Results" / "IEEE Format (for Guide)" / "Jimil_Jingar_RESEARCH_Paper_IEEE_Format.docx"
Q1 = RP / "Q1 Paper (upgrade-10)"
FIG, TAB = Q1 / "Figures", Q1 / "Tables"
OUT = Q1 / "Jimil_Jingar_Q1_Supplementary_Material.docx"
TMP = Q1 / "Figures" / "old_app_figures"
TMP.mkdir(exist_ok=True)

# --- the old app screenshots, in document order ---------------------------------------
src = docx.Document(SRC)
els = list(src.element.body.iterchildren())
old = []
for i in (98, 101, 104, 107):
    for blip in els[i].iter("{http://schemas.openxmlformats.org/drawingml/2006/main}blip"):
        rid = blip.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed")
        part = src.part.related_parts[rid]
        p = TMP / f"old_fig{len(old) + 7}{Path(part.partname).suffix}"
        p.write_bytes(part.blob)
        old.append(p)
        break
old_caps = [docx.text.paragraph.Paragraph(els[i], src).text.split(". ", 1)[1] for i in (99, 102, 105, 108)]

d = docx.Document()
st = d.styles["Normal"]; st.font.name = "Times New Roman"; st.font.size = Pt(10)
for s in d.sections:
    s.left_margin = s.right_margin = Cm(2); s.top_margin = s.bottom_margin = Cm(2)

d.add_heading("Supplementary Material", 0)
d.add_paragraph("FairCKD: A Fairness-Aware Framework for Auditing and Mitigating Bias in Machine Learning-Based "
                "Chronic Kidney Disease Diagnosis — Jimil Jingar, Ramizraja Shethwala, Robin Hojiwala").italic = True


def fig(path, label, cap, width=16):
    d.add_picture(str(path), width=Cm(width))
    d.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = d.add_paragraph(); r = p.add_run(label + ". "); r.bold = True; p.add_run(cap)


def table(label, cap, df):
    p = d.add_paragraph(); r = p.add_run(label + ". "); r.bold = True; p.add_run(cap)
    t = d.add_table(rows=1, cols=len(df.columns)); t.style = "Light List"
    for c, v in zip(t.rows[0].cells, df.columns):
        c.text = str(v)
    for row in df.itertuples(index=False):
        for c, v in zip(t.add_row().cells, row):
            c.text = f"{v:.3f}" if isinstance(v, float) else str(v)
    for row in t.rows:
        for c in row.cells:
            for pp in c.paragraphs:
                for rr in pp.runs:
                    rr.font.size = Pt(8)
    d.add_paragraph()


d.add_heading("S1. Supplementary figures", 1)
fig(FIG / "S1_calibration_external.png", "Figure S1",
    "Calibration by race/ethnicity on the external NHANES 2021–2023 cohort (unfair XGBoost and FairCKD).")
fig(FIG / "S2_mcnemar_bubble.png", "Figure S2",
    "McNemar discordant pairs per group (b: only the unfair model correct; c: only FairCKD correct); bubble size "
    "shows the number of discordant patients.")
fig(FIG / "S3_radar_external_race.png", "Figure S3",
    "Sensitivity per race/ethnicity group on NHANES 2021–2023 for four models.")

d.add_heading("S2. Earlier nine-page audit application (former Figs. 7–10)", 1)
for k, (p, c) in enumerate(zip(old, old_caps)):
    fig(p, f"Figure S{k + 4}", c)

d.add_heading("S3. Deployed system screenshots", 1)
shots = FIG / "screenshots"
for k, (f, c) in enumerate((("fair_vs_unfair_app.png", "Unfair-versus-fair comparison page of the Streamlit app."),
                            ("pwa.png", "Installable progressive web app calling the FairCKD API."),
                            ("api_docs.png", "Interactive documentation of the FastAPI service (OpenAPI)."))):
    if (shots / f).exists():
        fig(shots / f, f"Figure S{k + 8}", c, 15)

d.add_heading("S4. Supplementary tables", 1)
rd = lambda n: pd.read_csv(TAB / n, encoding="utf-8-sig")
table("Table S1", "Cohort characteristics of the training and external cohorts.", rd("T1_cohorts.csv"))
table("Table S2", "Group AUC with 95% bootstrap CI (race/ethnicity, NHANES 2017–2018).", rd("S_group_auc_race.csv"))
table("Table S3", "External validation: group AUC on NHANES 2021–2023 (race/ethnicity).", rd("T7b_external_group_auc_race.csv"))
table("Table S4", "Calibration by group on NHANES 2021–2023.", rd("T10_calibration_external.csv"))
table("Table S5", "Net benefit at selected threshold probabilities.", rd("T9_decision_curve.csv"))
table("Table S6", "Training and prediction time.", rd("T8_timing_race.csv"))
table("Table S7", "Label bias: race-free vs race-based CKD-EPI labels.", rd("S_label_bias.csv"))
table("Table S8", "McNemar tests on all patients and CKD patients only (race/ethnicity).", rd("S_mcnemar_race.csv"))
d.add_heading("S5. Reporting checklist", 1)
d.add_paragraph("A completed TRIPOD+AI checklist is provided as TRIPOD_AI_Checklist.md in the same folder.")
d.save(OUT)
print("saved", OUT)
