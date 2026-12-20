"""Builds the Q1 version of Jimil's IEEE paper from a COPY of the original .docx.

The original file is never modified. Two builds:
  python scripts/make_q1_paper.py           -> ..._Q1_changes_highlighted.docx (new/changed text in yellow, for the guide)
  python scripts/make_q1_paper.py --clean   -> ..._Q1.docx (final, no highlight)
"""
from __future__ import annotations

import copy
import shutil
import sys
from pathlib import Path

import docx
import joblib
import pandas as pd
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Emu
from docx.text.paragraph import Paragraph
from lxml import etree

ROOT = Path(__file__).resolve().parents[1]
RP = ROOT.parents[3]                                   # ...\Research Paper
SRC = RP / "Proof & Results" / "IEEE Format (for Guide)" / "Jimil_Jingar_RESEARCH_Paper_IEEE_Format.docx"
OUT_DIR = RP / "Q1 Paper (upgrade-10)"
CLEAN = "--clean" in sys.argv
OUT = OUT_DIR / ("Jimil_Jingar_RESEARCH_Paper_IEEE_Format_Q1.docx" if CLEAN
                 else "Jimil_Jingar_RESEARCH_Paper_IEEE_Format_Q1_changes_highlighted.docx")
FIG = OUT_DIR / "Figures"
TAB = OUT_DIR / "Tables"
RES = ROOT / "results" / "upgrade10"
M = "http://schemas.openxmlformats.org/officeDocument/2006/math"
HL = None if CLEAN else "yellow"

shutil.copyfile(SRC, OUT)
d = docx.Document(OUT)
body = d.element.body
E = list(body.iterchildren())                          # original element order (anchors)
P = lambda i: Paragraph(E[i], d._body)

SECT2 = copy.deepcopy(E[97].find(qn("w:pPr")).find(qn("w:sectPr")))   # 2-column, continuous
SECT1 = copy.deepcopy(E[99].find(qn("w:pPr")).find(qn("w:sectPr")))   # 1-column, continuous
T_BODY, T_HEAD, T_CAP, T_REF = E[43], E[54], E[99], E[187]


# ----------------------------------------------------------------------------- helpers
def _new_p(template, keep_sect=False):
    p = OxmlElement("w:p")
    ppr = template.find(qn("w:pPr"))
    if ppr is not None:
        ppr = copy.deepcopy(ppr)
        if not keep_sect:
            for s in ppr.findall(qn("w:sectPr")):
                ppr.remove(s)
        p.append(ppr)
    return p


def _rpr(template):
    r = template.find(qn("w:r"))
    rp = r.find(qn("w:rPr")) if r is not None else None
    return copy.deepcopy(rp) if rp is not None else OxmlElement("w:rPr")


def run(p, text, template=T_BODY, new=True, bold=None, italic=None, size=None):
    r = OxmlElement("w:r")
    rp = _rpr(template)
    for tag, val in (("w:b", bold), ("w:i", italic)):
        if val is not None:
            for x in rp.findall(qn(tag)):
                rp.remove(x)
            if val:
                rp.append(OxmlElement(tag))
    if size:
        for x in rp.findall(qn("w:sz")) + rp.findall(qn("w:szCs")):
            rp.remove(x)
        s = OxmlElement("w:sz"); s.set(qn("w:val"), str(size)); rp.append(s)
    if new and HL:
        h = OxmlElement("w:highlight"); h.set(qn("w:val"), HL); rp.append(h)
    r.append(rp)
    t = OxmlElement("w:t"); t.text = text; t.set(qn("xml:space"), "preserve"); r.append(t)
    p.append(r)
    return r


class Cursor:
    """Inserts elements one after another, starting after an anchor element."""

    def __init__(self, anchor):
        self.at = anchor

    def put(self, el):
        self.at.addnext(el)
        self.at = el
        return el

    def para(self, text="", template=T_BODY, new=True, **kw):
        p = self.put(_new_p(template))
        if isinstance(text, str):
            text = [text]
        for seg in text:
            if isinstance(seg, tuple):
                run(p, seg[0], template, new, **seg[1])
            elif seg:
                run(p, seg, template, new, **kw)
        return p

    def head(self, text):
        return self.para(text, T_HEAD)

    def sect(self, sp):
        """Ends the current section at the last inserted paragraph."""
        ppr = self.at.find(qn("w:pPr")) if self.at.tag == qn("w:p") else None
        if ppr is not None and ppr.find(qn("w:sectPr")) is not None:
            self.put(_new_p(T_BODY)); ppr = self.at.find(qn("w:pPr"))
            sp_ = ppr.find(qn("w:spacing"))
            if sp_ is not None:
                sp_.set(qn("w:after"), "0")
        if ppr is None:
            ppr = OxmlElement("w:pPr"); self.at.insert(0, ppr)
        ppr.append(copy.deepcopy(sp))

    def figure(self, png, caption, width=5580000):
        self.sect(SECT2)
        p = self.put(_new_p(T_CAP))
        ppr = p.find(qn("w:pPr"))
        jc = ppr.find(qn("w:jc"))
        if jc is None:
            jc = OxmlElement("w:jc"); ppr.append(jc)
        jc.set(qn("w:val"), "center")
        Paragraph(p, d._body).add_run().add_picture(str(png), width=Emu(width))
        c = self.para([(caption.split(". ", 1)[0] + ". ", {"bold": True}), caption.split(". ", 1)[1]], T_CAP)
        self.sect(SECT1)
        return c

    def table(self, caption, df, widths=None, bold_rows=()):
        self.sect(SECT2)
        self.para([(caption.split(". ", 1)[0] + ". ", {"bold": True}), caption.split(". ", 1)[1]], T_CAP)
        n_r, n_c = df.shape[0] + 1, df.shape[1]
        t = d.add_table(rows=n_r, cols=n_c)._tbl
        t.remove(t.tblPr)
        t.insert(0, copy.deepcopy(d.tables[1]._tbl.tblPr))
        total = 9893
        widths = widths or [total / n_c] * n_c
        widths = [int(w * total / sum(widths)) for w in widths]
        grid = t.find(qn("w:tblGrid"))
        for gc, w in zip(grid.findall(qn("w:gridCol")), widths):
            gc.set(qn("w:w"), str(w))
        rows = [list(df.columns)] + df.astype(str).values.tolist()
        for ri, (tr, vals) in enumerate(zip(t.findall(qn("w:tr")), rows)):
            if ri == 0:
                trpr = OxmlElement("w:trPr"); th = OxmlElement("w:tblHeader"); th.set(qn("w:val"), "true")
                trpr.append(th); tr.insert(0, trpr)
            for ci, (tc, v) in enumerate(zip(tr.findall(qn("w:tc")), vals)):
                tcpr = tc.find(qn("w:tcPr"))
                if tcpr is None:
                    tcpr = OxmlElement("w:tcPr"); tc.insert(0, tcpr)
                for x in list(tcpr):
                    tcpr.remove(x)
                tw = OxmlElement("w:tcW"); tw.set(qn("w:type"), "dxa"); tw.set(qn("w:w"), str(widths[ci])); tcpr.append(tw)
                edges = (["top", "bottom"] if ri == 0 else []) + (["bottom"] if ri == n_r - 1 else [])
                if edges:
                    b = OxmlElement("w:tcBorders")
                    for e in edges:
                        x = OxmlElement(f"w:{e}"); x.set(qn("w:val"), "single"); x.set(qn("w:sz"), "6"); x.set(qn("w:color"), "000000"); b.append(x)
                    tcpr.append(b)
                p = tc.find(qn("w:p"))
                ppr = OxmlElement("w:pPr"); sp = OxmlElement("w:spacing")
                for k, val in (("line", "240"), ("lineRule", "auto"), ("after", "20"), ("before", "20")):
                    sp.set(qn(f"w:{k}"), val)
                ppr.append(sp); jc = OxmlElement("w:jc"); jc.set(qn("w:val"), "left" if ci == 0 else "center"); ppr.append(jc)
                p.append(ppr)
                r = OxmlElement("w:r"); rp = OxmlElement("w:rPr")
                if ri == 0 or ri in bold_rows:
                    rp.append(OxmlElement("w:b"))
                s = OxmlElement("w:sz"); s.set(qn("w:val"), "16"); rp.append(s)
                if HL:
                    h = OxmlElement("w:highlight"); h.set(qn("w:val"), HL); rp.append(h)
                r.append(rp); tx = OxmlElement("w:t"); tx.text = v; tx.set(qn("xml:space"), "preserve"); r.append(tx); p.append(r)
        self.put(t)
        self.para("", T_BODY)
        self.sect(SECT1)

    def eq(self, omml, n):
        p = self.put(_new_p(T_BODY))
        ppr = p.find(qn("w:pPr"))
        tabs = OxmlElement("w:tabs")
        for val, pos in (("center", "2390"), ("right", "4780")):
            tb = OxmlElement("w:tab"); tb.set(qn("w:val"), val); tb.set(qn("w:pos"), pos); tabs.append(tb)
        ppr.insert(0, tabs)
        jc = ppr.find(qn("w:jc"))
        if jc is not None:
            jc.set(qn("w:val"), "left")
        r = OxmlElement("w:r"); r.append(OxmlElement("w:tab")); p.append(r)
        p.append(etree.fromstring(f'<m:oMath xmlns:m="{M}" xmlns:w="{qn("w:x")[1:].split("}")[0]}">{omml}</m:oMath>'))
        if n is not None:
            r = OxmlElement("w:r"); r.append(OxmlElement("w:tab")); p.append(r)
            run(p, f"({n})", T_BODY, True)
        return p


# ---- tiny OMML builder -------------------------------------------------------------
def t(s, plain=False):
    sty = '<m:rPr><m:sty m:val="p"/></m:rPr>' if plain else ""
    s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return f'<m:r>{sty}<m:t xml:space="preserve">{s}</m:t></m:r>'


def fr(a, b):
    return f"<m:f><m:num>{a}</m:num><m:den>{b}</m:den></m:f>"


def sb(a, b):
    return f"<m:sSub><m:e>{a}</m:e><m:sub>{b}</m:sub></m:sSub>"


def sp(a, b):
    return f"<m:sSup><m:e>{a}</m:e><m:sup>{b}</m:sup></m:sSup>"


def sbsp(a, b, c):
    return f"<m:sSubSup><m:e>{a}</m:e><m:sub>{b}</m:sub><m:sup>{c}</m:sup></m:sSubSup>"


def dl(x, beg="(", end=")"):
    return f'<m:d><m:dPr><m:begChr m:val="{beg}"/><m:endChr m:val="{end}"/></m:dPr><m:e>{x}</m:e></m:d>'


def nary(ch, lo, hi, x):
    return (f'<m:nary><m:naryPr><m:chr m:val="{ch}"/>' + ("" if hi else '<m:supHide m:val="1"/>') +
            f'</m:naryPr><m:sub>{lo}</m:sub><m:sup>{hi}</m:sup><m:e>{x}</m:e></m:nary>')


def fn(name, x):
    return f"<m:func><m:fName>{t(name, True)}</m:fName><m:e>{x}</m:e></m:func>"


def lim(name, below, x):
    return (f"<m:func><m:fName><m:limLow><m:e>{t(name, True)}</m:e><m:lim>{below}</m:lim></m:limLow>"
            f"</m:fName><m:e>{x}</m:e></m:func>")


def hat(x):
    return f'<m:acc><m:accPr><m:chr m:val="&#770;"/></m:accPr><m:e>{x}</m:e></m:acc>'


IND = t("𝟙")

EQ = {
    1: t("eGFR=142·") + sp(dl(fn("min", dl(fr(sb(t("S"), t("cr")), t("κ")) + t(",1")))), t("α")) + t("·")
       + sp(dl(fn("max", dl(fr(sb(t("S"), t("cr")), t("κ")) + t(",1")))), t("-1.200")) + t("·") + sp(t("0.9938"), t("Age")) + t("·") + sp(t("1.012"), t("[female]")),
    2: t("ACR=") + fr(t("urine albumin (mg)"), t("urine creatinine (g)")),
    3: t("y=") + IND + dl(t("eGFR<60 ∨ ACR≥30"), "[", "]"),
    4: sb(t("Alb"), t("2017-18")) + t("=-1.643+1.189·") + sb(t("Alb"), t("2021-23")),
    5: sb(t("TPR"), t("a")) + t("=P") + dl(hat(t("y")) + t("=1|y=1,A=a")),
    "5b": sb(t("FPR"), t("a")) + t("=P") + dl(hat(t("y")) + t("=1|y=0,A=a")),
    6: t("EOdds=") + lim("max", t("a,b"), fn("max", dl(dl(t("ΔTPR"), "|", "|") + t(",") + dl(t("ΔFPR"), "|", "|")))),
    7: t("BA=") + fr(t("TPR+TNR"), t("2")),
    8: t("w") + dl(t("a,y")) + t("=") + fr(t("P") + dl(t("A=a")) + t("·P") + dl(t("Y=y")), t("P") + dl(t("A=a, Y=y"))),
    9: sp(t("θ"), t("*")) + t("=") + lim("arg max", t("θ∈Θ"), sb(t("BA"), t("CV")) + dl(t("θ; w"))),
    10: sb(t("t"), t("a")) + t("=") + fn("max", dl(t("t : ") + sb(t("TPR"), t("a")) + dl(t("t")) + t("≥") + sp(t("TPR"), t("*")), "{", "}")) + t(",  ") + sp(t("TPR"), t("*")) + t("=TPR") + dl(sb(t("t"), t("0"))),
    11: hat(t("y")) + dl(t("x")) + t("=") + IND + dl(sb(t("f"), t("θ*")) + dl(t("x")) + t("≥") + sb(t("t"), t("A(x)")), "[", "]"),
    12: sp(t("χ"), t("2")) + t("=") + fr(sp(dl(dl(t("b-c"), "|", "|") + t("-1")), t("2")), t("b+c")),
    13: t("NB") + dl(sb(t("p"), t("t"))) + t("=") + fr(t("TP"), t("n")) + t("-") + fr(t("FP"), t("n")) + t("·") + fr(sb(t("p"), t("t")), t("1-") + sb(t("p"), t("t"))),
    14: t("f") + dl(t("x")) + t("=") + sb(t("φ"), t("0")) + t("+") + nary("∑", t("j=1"), t("p"), sb(t("φ"), t("j")) + dl(t("x"))),
}


def replace_runs(i, segments, template=None):
    """Rewrites paragraph i as segments [(text, is_new)], keeping its first run's format."""
    p = E[i]
    tmpl = copy.deepcopy(p)
    for r in p.findall(qn("w:r")):
        p.remove(r)
    for text, new in segments:
        run(p, text, tmpl, new)


def append_text(i, text, template=None):
    run(E[i], text, E[i], True)


# ----------------------------------------------------------------------------- data
S = pd.read_csv(RES / "SUMMARY.csv") if (RES / "SUMMARY.csv").exists() else None
T5 = pd.read_csv(TAB / "T5_fairckd_vs_unfair.csv", encoding="utf-8-sig")
age = joblib.load(RES / "nhanes__age-group__routine-blood-tests" / "results.joblib")
race = joblib.load(RES / "nhanes__race-ethnicity__routine-blood-tests" / "results.joblib")


def holm(p):
    order = sorted(range(len(p)), key=lambda k: p[k]); m = len(p); out = [0] * m; run_max = 0
    for rank, k in enumerate(order):
        run_max = max(run_max, min(1.0, (m - rank) * p[k])); out[k] = run_max
    return out


rows = []
for name, r in (("Age group", age), ("Race/ethnicity", race)):
    mc = r["mcnemar"]; mc = mc[(mc["Patients_set"] == "CKD patients only") & (mc["Group"] != "All")]
    for _, x in mc.iterrows():
        rows.append([name, x["Group"].replace("Non-Hispanic ", "").replace("Elderly (>=60)", "Age ≥60").replace("Non-elderly (<60)", "Age <60").replace("Other/Multi-racial", "Other/Multi"),
                     int(x["Patients"]), int(x.iloc[2]), int(x.iloc[3]), x["p (exact)"]])
mcn = pd.DataFrame(rows, columns=["Attribute", "Group", "CKD patients", "b", "c", "p"])
mcn["p (Holm)"] = holm(mcn["p"].tolist())
fmt = lambda v: "<0.001" if v < 0.001 else f"{v:.3f}"
mcn["p"] = mcn["p"].map(fmt); mcn["p (Holm)"] = mcn["p (Holm)"].map(fmt)
mcn = mcn.rename(columns={"b": "b (only unfair right)", "c": "c (only FairCKD right)", "p": "Exact p"})

abl = age["ablation"].copy(); abl_r = race["ablation"]
name_col = abl.columns[0]
keep = ["FairCKD (full)", "w/o Optuna tuning", "w/o Reweighing", "w/o Group thresholds", "w/o All mitigation",
        "Stacking + RW + group thresholds", "Exp. Gradient", "Threshold Opt. (randomised)"]


def abl_row(df, v):
    hit = df[df[name_col].astype(str).str.contains(v.split(" (")[0].replace("Threshold Opt.", "Threshold"), regex=False)]
    return hit.iloc[0] if len(hit) else None


A = []
for v in keep:
    a, b = abl_row(abl, v), abl_row(abl_r, v)
    if a is None or b is None:
        continue
    g = lambda r, k: f"{float(r[k]):.3f}"
    ba = [c for c in abl.columns if "bal" in c.lower() or c.lower() == "ba"][0]
    eo = [c for c in abl.columns if "eodds" in c.lower() or "equalized" in c.lower()][0]
    A.append([v, g(a, ba), g(a, eo), g(b, ba), g(b, eo)])
ABL = pd.DataFrame(A, columns=["Variant", "Age: BA", "Age: EOdds", "Race: BA", "Race: EOdds"])

T7 = pd.read_csv(TAB / "T7_external_race.csv", encoding="utf-8-sig")
T7 = T7[["Model", "Balanced acc.", "AUC", "EOdds diff"] + [c for c in T7.columns if c.startswith("TPR [")]]
T7.columns = ["Model", "BA", "AUC", "EOdds"] + [c[5:-1].replace("Non-Hispanic ", "").replace("Other/Multi-racial", "Other") for c in T7.columns[4:]]
T7["Model"] = ["Unfair XGBoost", "XGBoost + Reweighing", "XGBoost + Exp. Gradient", "FairCKD"]
for c in T7.columns[1:]:
    T7[c] = T7[c].map(lambda v: f"{v:.3f}")
T5o = T5.copy()
T5o.columns = ["Attribute", "Unfair BA", "Unfair EOdds", "FairCKD BA", "FairCKD EOdds", "ΔEOdds (%)", "McNemar p<0.05",
               "2021-23 unfair BA", "2021-23 unfair EOdds", "2021-23 FairCKD BA", "2021-23 FairCKD EOdds"]
T5o = T5o.drop(columns=["McNemar p<0.05"])
for c in T5o.columns[1:]:
    T5o[c] = T5o[c].map(lambda v: f"{float(v):+.1f}" if "Δ" in c else f"{float(v):.3f}")

# ============================================================================ EDITS
# --- Abstract ------------------------------------------------------------------------
ab = P(5).text
pre, post = ab.split(" Conclusion:")
head_run = E[5].findall(qn("w:r"))
last = head_run[-1]
for r in head_run[2:]:
    E[5].remove(r)
run(E[5], pre[len("Abstract—"):], last, False)
run(E[5], " We then built the FairCKD model (Optuna-tuned XGBoost with reweighing and deterministic group-specific "
          "thresholds) and validated it on a new external cohort, NHANES 2021–2023 (5,552 adults). For age it reduced the "
          "Equalized Odds gap from 0.521 to 0.104 (−80%; external cohort 0.442 → 0.124) and equalised CKD detection "
          "(60.7% vs 59.7%), at a cost of 9 points of balanced accuracy; for race/ethnicity it reduced the gap by 48% "
          "(0.279 → 0.145) for 1.4 points. Ablation, McNemar tests with Holm correction and decision curves show where "
          "the gains come from and what they cost. The model is served by a REST API with a prediction database, a "
          "clinician web app and an installable progressive web app.", last, True)
run(E[5], " Conclusion:" + post, last, False)
ppr = E[5]  # keep

append_text(6, ", group-specific thresholds, external validation, decision curve analysis")

# --- Contributions: the original five, merged and extended into five -------------------
CONTRIB = [
    "(1) The nine-stage FairCKD framework and a systematic fairness audit of seven classifiers on two public datasets "
    "across four sensitive attributes (age, sex, race/ethnicity and income) and two intersections, showing that similar "
    "overall accuracy hides large differences in CKD detection between patient groups.",
    "(2) A head-to-head comparison of eight pre-, in- and post-processing mitigation methods with paired bootstrap tests, "
    "and FairCKD-Select, a nested-cross-validated rule that picks the fairest pipeline within a declared accuracy tolerance.",
    "(3) The FairCKD model: Optuna-tuned XGBoost trained with reweighing and deterministic group-specific thresholds learned "
    "only on out-of-fold training scores (Algorithm 1), with an ablation of every component and comparisons with a "
    "stacking ensemble, Exponentiated Gradient and the randomised Threshold Optimizer.",
    "(4) A broad validation: external validation on two further cohorts (NHANES 2015–2016 and 2021–2023, the latter with "
    "CDC bridging of the urine albumin assay), McNemar tests with Holm correction, decision curve analysis, calibration "
    "by group, survey weighting, label bias from eGFR equations and representation bias.",
    "(5) An open, deployed decision-support system: a FastAPI service with a prediction database, a web app that shows the "
    "unfair and the fair model side by side with SHAP explanations, an installable progressive web app and a project "
    "website, reported following TRIPOD+AI [57].",
]
for i, text in zip(range(11, 16), CONTRIB):
    replace_runs(i, [(text, True)])

# --- Related work -------------------------------------------------------------------
Cursor(E[26]).para("Three further gaps concern evaluation rather than mitigation. Hyper-parameter search is rarely combined "
                   "with fairness interventions, although efficient tools such as Optuna [55] make it cheap to tune a model "
                   "after reweighing; stacked ensembles [60] are often reported as the most accurate CKD models but are seldom checked "
                   "for group error rates; and clinical net benefit, measured by decision curve analysis [56], is almost "
                   "never reported next to fairness metrics. Reporting guidance for clinical AI now asks for both [57].")

# --- Data: label equations + external cohort ---------------------------------------------
c = Cursor(E[35])
c.para("For clarity, the label is written out in Eqs. (1)–(3), where S_cr is serum creatinine, κ = 0.7 (female) or 0.9 "
       "(male) and α = −0.241 (female) or −0.302 (male) [10]:")
for n in (1, 2, 3):
    c.eq(EQ[n], n)
c.para("A second, newer external cohort was added: NHANES 2021–2023 [45] (August 2021–August 2023 cycle), 5,552 adults "
       "with the same 17 features and the same label (17.9% CKD; Table 1, row 9). Between cycles NHANES changed the urine "
       "albumin assay; following the CDC documentation, new-assay values were converted to the earlier scale with the "
       "published bridging equation (4) before ACR was computed, which changed the label of 55 adults. All models were "
       "trained only on 2017–2018 and applied unchanged to 2021–2023.")
c.eq(EQ[4], 4)

# Table 1 row 9
tb1 = d.tables[0]._tbl
last_tr = tb1.findall(qn("w:tr"))[-1]
new_tr = copy.deepcopy(last_tr)
for tc, v in zip(new_tr.findall(qn("w:tc")), ["9", "NHANES 2021–23 (external)", "Routine blood tests (17)",
                                             "All six NHANES attributes", "2–10", "5,552", "17.9 (overall)"]):
    rs = [r for r in tc.findall(f".//{qn('w:r')}") if r.find(qn("w:t")) is not None]
    for r in rs[1:]:
        r.getparent().remove(r)
    if rs:
        rs[0].find(qn("w:t")).text = v
        rp = rs[0].find(qn("w:rPr"))
        if rp is None:
            rp = OxmlElement("w:rPr"); rs[0].insert(0, rp)
        if HL:
            h = OxmlElement("w:highlight"); h.set(qn("w:val"), HL); rp.append(h)
last_tr.addnext(new_tr)
# move bottom border from old last row to the new one
for tc in last_tr.findall(qn("w:tc")):
    b = tc.find(f"{qn('w:tcPr')}/{qn('w:tcBorders')}")
    if b is not None:
        for x in b.findall(qn("w:bottom")):
            b.remove(x)

# --- Fairness metrics equations -----------------------------------------------------
c = Cursor(E[45])
c.para("Formally, for group a the error rates and the primary metric are given by Eqs. (5) and (6), and overall utility by "
       "balanced accuracy, Eq. (7):")
c.eq(EQ[5], None)
c.eq(EQ["5b"], 5)
c.eq(EQ[6], 6)
c.para("where ΔTPR = TPR_a − TPR_b and ΔFPR = FPR_a − FPR_b.")
c.eq(EQ[7], 7)

# --- SHAP equation -------------------------------------------------------------------
c = Cursor(E[51])
c.para("SHAP decomposes each prediction additively into a base value and one contribution per feature, Eq. (14); the web "
       "app reports φ_j in percentage points of CKD probability.")
c.eq(EQ[14], 14)

# --- New methods subsection: FairCKD model + statistics (after FairCKD-Select, E[49]) ----
c = Cursor(E[49])
c.head("H. The FairCKD model")
c.para("FairCKD-Select chooses among existing methods; the FairCKD model is a single deployable pipeline designed from the "
       "audit findings. It has three components (Algorithm 1). (i) Reweighing [28] gives each (group, label) cell the "
       "weight in Eq. (8), so that the protected attribute and the label are independent in the weighted training data. "
       "(ii) XGBoost [47] hyper-parameters are tuned with Optuna's TPE sampler [55] on the weighted data, maximising the "
       "inner-cross-validated balanced accuracy, Eq. (9) (inner 3-fold CV; 30 trials for the deployed model and 10 trials "
       "inside every outer training fold during evaluation). The search objective itself contains no fairness term: the "
       "fairness gain comes from reweighing and from the thresholds.")
c.eq(EQ[8], 8)
c.eq(EQ[9], 9)
c.para("(iii) Group-specific thresholds are learned from 5-fold out-of-fold training scores, so no test data are used. Let "
       "t0 be the global threshold (training prevalence) and TPR* the overall sensitivity at t0. For each group the highest "
       "threshold that reaches at least TPR* is kept, Eq. (10), and a new patient is classified with Eq. (11). Unlike the "
       "randomised Threshold Optimizer of Hardt et al. [26], the rule is deterministic: the same patient always receives "
       "the same decision, which is required for a clinical tool. The protected attribute is used only to choose the "
       "threshold, never as a model input.")
c.eq(EQ[10], 10)
c.eq(EQ[11], 11)
# Algorithm 1 as a single-cell table
algo = ["Algorithm 1. Training the FairCKD model",
        "Input: training data (X, y, A); trials T = 30",
        "1:  compute w(a, y) for every sample by Eq. (8)",
        "2:  for k = 1 … T:  θ_k ← TPE proposal;  score_k ← BA (inner 3-fold CV, weights w)",
        "3:  θ* ← argmax_k score_k                                         ▷ Eq. (9)",
        "4:  s ← out-of-fold scores of XGBoost(θ*, w) by 5-fold CV",
        "5:  t0 ← prevalence of y;  TPR* ← TPR(s, t0)",
        "6:  for each group a:  t_a ← max{ t : TPR_a(s, t) ≥ TPR* }          ▷ Eq. (10)",
        "7:  refit XGBoost(θ*, w) on all training data → f",
        "Output: f and thresholds {t_a};  predict ŷ = 1[ f(x) ≥ t_A(x) ]     ▷ Eq. (11)"]
tbl = d.add_table(rows=1, cols=1)._tbl
tbl.remove(tbl.tblPr)
tp = OxmlElement("w:tblPr")
tw = OxmlElement("w:tblW"); tw.set(qn("w:type"), "pct"); tw.set(qn("w:w"), "5000"); tp.append(tw)
bd = OxmlElement("w:tblBorders")
for e in ("top", "bottom"):
    x = OxmlElement(f"w:{e}"); x.set(qn("w:val"), "single"); x.set(qn("w:sz"), "8"); x.set(qn("w:color"), "000000"); bd.append(x)
tp.append(bd); tbl.insert(0, tp)
tc = tbl.find(f".//{qn('w:tc')}")
tc.remove(tc.find(qn("w:p")))
for k, line in enumerate(algo):
    p = OxmlElement("w:p"); ppr = OxmlElement("w:pPr"); s_ = OxmlElement("w:spacing")
    s_.set(qn("w:after"), "0"); s_.set(qn("w:line"), "240"); s_.set(qn("w:lineRule"), "auto"); ppr.append(s_); p.append(ppr)
    run(p, line, T_BODY, True, bold=(k == 0), size=15)
    if k == 0:
        bb = OxmlElement("w:pBdr"); x = OxmlElement("w:bottom"); x.set(qn("w:val"), "single"); x.set(qn("w:sz"), "4"); x.set(qn("w:color"), "000000"); bb.append(x); ppr.append(bb)
    tc.append(p)
c.put(tbl)
c.para("")
c.head("I. Statistical comparison and clinical utility")
c.para("FairCKD and the unfair XGBoost were compared on the same out-of-fold predictions with McNemar's test [58] on "
       "discordant pairs (b: only the unfair model correct; c: only FairCKD correct), Eq. (12); exact binomial p-values "
       "are reported, and because one test is run per group, p-values were adjusted with the Holm step-down method [59] "
       "(family = all groups of the age and race/ethnicity settings). Group AUCs have 95% CIs from 1,000 stratified "
       "bootstrap resamples [50]. Clinical utility was measured with decision curve analysis [56], Eq. (13), over "
       "threshold probabilities 0.05–0.50, with 95% bands from 200 bootstrap resamples. A stacking ensemble [60] "
       "(LR, RF, SVM, XGBoost; LR meta-learner) was trained under the same protocol, with and without the FairCKD "
       "components.")
c.eq(EQ[12], 12)
c.eq(EQ[13], 13)

for i, new in ((50, "J. Explainability"), (52, "K. Robustness checks"), (54, "L. Software")):
    rs = E[i].findall(qn("w:r")); keep_r = [r for r in rs if r.find(qn("w:t")) is not None and r.find(qn("w:t")).text]
    for r in keep_r[1:]:
        E[i].remove(r)
    keep_r[0].find(qn("w:t")).text = new
    if HL:
        h = OxmlElement("w:highlight"); h.set(qn("w:val"), HL); keep_r[0].find(qn("w:rPr")).append(h)

# --- Software paragraph ------------------------------------------------------------------
append_text(55, " For deployment, the trained models are saved as versioned bundles and served by a FastAPI REST service "
                "(/predict, /explain, /compare, /fairness, /predictions, /health) that logs every prediction to an SQLite or "
                "PostgreSQL database; a Streamlit page compares the unfair and FairCKD models for the same patient, and an "
                "installable progressive web app works offline (Section IV-L). 103 automated tests cover the data loaders, "
                "the model, the statistics and the API.")

# --- Results: remove old app section (moved to supplementary) and add new subsections ----
for i in range(96, 109):
    body.remove(E[i])
c = Cursor(E[95])
c.head("G. The FairCKD model")
c.para("Fig. 7(a) summarises the FairCKD model and Fig. 7(b) shows how its group thresholds work on the training scores: "
       "younger adults with CKD receive lower scores, so their threshold (0.16) is set below that of older adults (0.20). "
       "Table 5 compares FairCKD with the unfair XGBoost on all six NHANES settings and on the external cohort. FairCKD "
       "reduced the Equalized Odds gap in five of six settings: by 80% for age (0.521 → 0.104), 74% for age × sex, 64% "
       "for age × race/ethnicity, 48% for race/ethnicity and 26% for sex. It did not help for income, where the baseline "
       "gap was already small (0.076 → 0.079). The cost in balanced accuracy was small for sex and race/ethnicity "
       "(≤ 1.4 points) but large for the age-based settings (8–9 points).")
c.figure(FIG / "Q1_Fig06_fairckd_pipeline.png",
         "Figure 7. The FairCKD model. (a) Training pipeline with the equations used at each stage (Eqs. 8–11). (b) "
         "Out-of-fold FairCKD scores of CKD patients by age group with the learned group thresholds; the dotted line is "
         "the single global threshold.")
c.table("Table 5. Unfair XGBoost versus FairCKD on NHANES 2017–2018 (nested cross-validation) and on the external "
        "NHANES 2021–2023 cohort. BA: balanced accuracy; EOdds: Equalized Odds gap (lower is fairer).",
        T5o, [1.6] + [1] * 9)
c.para("The confusion matrices in Fig. 8 show what this means for patients. The unfair model detected 85.0% of CKD cases "
       "in adults aged 60 or over but only 32.9% in younger adults; FairCKD detected 60.7% and 59.7%. FairCKD found 84 "
       "more CKD cases among younger adults, at the price of 246 more missed cases among older adults, who were "
       "previously over-served, and more false positives among younger adults (34% vs 9%). Fig. 9 shows that "
       "discrimination was largely preserved within groups (AUC 0.742 for older and 0.665 for younger adults), so the "
       "gain comes from where the threshold is placed rather than from a weaker ranking.")
c.figure(FIG / "Q1_Fig07_confusion_matrices.png",
         "Figure 8. Row-normalised confusion matrices of the unfair XGBoost (top) and FairCKD (bottom) for adults aged 60 "
         "or over and younger adults (NHANES 2017–2018, out-of-fold). The CKD row (outlined) gives sensitivity.")
c.figure(FIG / "Q1_Fig08_roc_by_group.png",
         "Figure 9. ROC curves by (a) age group and (b) race/ethnicity. Solid: FairCKD; dashed: unfair XGBoost. AUC with "
         "95% bootstrap CI.")
c.para("Table 6 tests the changes per group. Among CKD patients, FairCKD corrected significantly more errors than it "
       "introduced for younger adults, Asian and Hispanic adults, and significantly fewer for older and White adults, "
       "whose sensitivity was lowered towards the overall level; for Black and Other/Multi-racial adults there was no "
       "significant change. All significant age results and the Asian and White results remained significant after Holm "
       "correction.")
c.table("Table 6. McNemar tests between FairCKD and the unfair XGBoost among CKD patients (NHANES 2017–2018). b: patients "
        "correctly flagged only by the unfair model; c: only by FairCKD. Exact p-values, Holm-adjusted over all 7 groups.",
        mcn, [1.2, 1.2, 0.9, 1, 1, 0.8, 0.8])
c.head("H. Ablation")
c.para("Fig. 10 and Table 7 remove one component at a time. For age, the group thresholds are the main source of the "
       "fairness gain (without them the gap rises from 0.104 to 0.296), reweighing adds a further reduction (0.147 "
       "without it) and Optuna tuning of the reweighted model reduces the gap from 0.181 to 0.104 at no cost in "
       "balanced accuracy. The stacking ensemble was as accurate as XGBoost but just as unfair (0.513); with the FairCKD "
       "components it reached 0.135. Exponentiated Gradient reached 0.220. Only the randomised Threshold Optimizer "
       "produced a smaller gap (0.010), but it gives different decisions for the same patient. For race/ethnicity, "
       "reweighing did not help (0.130 without it vs 0.145 with it), and most of the gain again came from the thresholds.")
c.figure(FIG / "Q1_Fig09_ablation_forest.png",
         "Figure 10. Ablation of the FairCKD model for age group (circles) and race/ethnicity (squares): (a) balanced "
         "accuracy and (b) Equalized Odds gap. Horizontal lines show the distance from the full model (dotted lines).")
c.table("Table 7. Ablation of the FairCKD model (NHANES 2017–2018, nested cross-validation).", ABL, [2.4, 1, 1, 1, 1])
c.head("I. External validation on NHANES 2021–2023")
c.para("On the newer external cohort the unfair model's age gap persisted (0.442) and FairCKD kept most of its benefit "
       "(0.124, −72%), as did the intersectional settings (age × sex 0.498 → 0.222; age × race 0.538 → 0.268; Fig. 11). "
       "Two results were less favourable and are reported plainly. First, for age, plain reweighing alone gave a smaller "
       "external gap (0.059) at higher balanced accuracy (0.688) than FairCKD (0.124, 0.656), so the thresholds learned on "
       "2017–2018 did not transfer perfectly. Second, for income the FairCKD gap rose from 0.059 to 0.154. For "
       "race/ethnicity the external gain was small (0.131 → 0.117), but Fig. 12 and Table 8 show that FairCKD reversed "
       "the pattern of who is missed: detection rose for Hispanic (0.56 → 0.66), Asian (0.55 → 0.64) and Black adults "
       "(0.59 → 0.62) and fell for White adults (0.68 → 0.58).")
c.figure(FIG / "Q1_Fig10_dumbbell_internal_external.png",
         "Figure 11. Equalized Odds gap of the unfair XGBoost (grey) and FairCKD (orange) for every sensitive attribute, "
         "(a) internally and (b) on the external NHANES 2021–2023 cohort. ΔBA: change in balanced accuracy.")
c.figure(FIG / "Q1_Fig11_tpr_heatmap_external.png",
         "Figure 12. CKD detection rate (sensitivity) per group on the external NHANES 2021–2023 cohort for four models: "
         "(a) race/ethnicity, (b) age group. 'range' is the largest minus the smallest group value.")
c.table("Table 8. External validation on NHANES 2021–2023 (race/ethnicity setting): overall performance and sensitivity per "
        "group.", T7, [2.2, 0.8, 0.8, 0.8, 0.9, 0.9, 0.9, 0.9, 0.9])
c.head("J. Calibration and clinical utility")
c.para("Decision curves (Fig. 13) show that, for race/ethnicity, FairCKD had the same net benefit as the unfair model across "
       "all thresholds (e.g. 0.081 vs 0.078 at p_t = 0.2), so the fairness gain came at no loss of clinical utility. For "
       "age, FairCKD's net benefit was lower above p_t ≈ 0.15, which is the clinical price of moving sensitivity from "
       "older to younger adults; both models were above 'treat all' and 'treat none' over the useful range. On the "
       "external cohort the model under-estimated risk for Black adults (mean predicted 0.183 vs observed 0.259; "
       "Supplementary Fig. S1), a calibration gap that thresholds cannot fix.")
c.figure(FIG / "Q1_Fig12_decision_curves.png",
         "Figure 13. Decision curves on the external NHANES 2021–2023 cohort for (a) age group and (b) race/ethnicity, "
         "with 95% bootstrap bands (200 resamples).")
c.head("K. Computational cost")
c.para("Training FairCKD on all 5,063 adults took about 31 s (30 Optuna trials), against 0.4 s for plain XGBoost and 9 s "
       "for Exponentiated Gradient. Prediction took 4.5 ms per patient (45 ms with a SHAP explanation), the same as plain "
       "XGBoost, so the fairness components add no cost at inference.")
c.head("L. Deployed decision-support system")
c.para("The models are served as one system (Fig. 14). Notebooks reproduce every result, model bundles are loaded by a "
       "FastAPI service, every prediction is stored in a database, a project website presents the study (Fig. 14(b)), "
       "and two clients use the API: the Streamlit app, whose "
       "comparison page shows the unfair and the FairCKD model side by side for the same patient with SHAP "
       "explanations, and an installable progressive web app. The earlier nine-page audit application is shown in the "
       "Supplementary material (Figs. S4–S7).")
c.figure(FIG / "Q1_Fig14_deployment.png",
         "Figure 14. Deployed FairCKD system. (a) Architecture. (b) Project website. (c) Unfair-versus-fair comparison page "
         "of the web app for one patient, with SHAP explanations. (d) Installable progressive web app calling the same API.")

# --- Figures 2-6: same results (5 repeats), redrawn in the Q1 style -------------------
A_ = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
WP = "{http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing}"


def replace_pic(i, png):
    from PIL import Image as _I
    blip = E[i].find(f".//{A_}blip")
    d.part.related_parts[blip.get(qn("r:embed"))]._blob = Path(png).read_bytes()
    w, h = _I.open(png).size
    for ext in [E[i].find(f".//{WP}extent"), E[i].find(f".//{A_}ext")]:
        ext.set("cy", str(int(int(ext.get("cx")) * h / w)))


for i, cap_i, png, cap in [
        (66, 67, "Q1_Core02_sensitivity_by_age", "Figure 2. Sensitivity (CKD detection rate) by age group for the seven "
         "classifiers on NHANES 2017–2018 (routine blood tests; mean ± SD over five repeats of stratified 5-fold "
         "cross-validation). The ratio on the right is the detection rate for adults aged 60 or over divided by that for "
         "younger adults."),
        (74, 75, "Q1_Core03_mitigation", "Figure 3. Eight mitigation methods on NHANES with age group as the sensitive "
         "attribute: (a) Equalized Odds gap and (b) balanced accuracy (mean ± SD over repeats). Filled circles: logistic "
         "regression; open squares: XGBoost; colour: stage of the pipeline. Vertical lines: baselines. Adversarial "
         "Debiasing was applied to logistic regression only."),
        (78, 79, "Q1_Core04_tradeoff_pareto", "Figure 4. Fairness–accuracy trade-off on NHANES (age group). Each point is a "
         "classifier × mitigation pipeline; the dashed line is the Pareto front and the shaded band the accuracy tolerance "
         "δ = 0.03. FairCKD-Select (star) lies on the front; accuracy-driven selection (diamond) has the largest gap."),
        (85, 86, "Q1_Core05_select_all_experiments", "Figure 5. Equalized Odds gap of accuracy-driven selection (grey) and "
         "FairCKD-Select (red) in all eight experiments (nested cross-validation, mean ± SD). ΔBA: change in balanced "
         "accuracy in percentage points."),
        (89, 90, "Q1_Core06_shap_by_age", "Figure 6. Feature reliance by age group (mean |SHAP value|, XGBoost, NHANES "
         "2017–2018, ten most important features). Ratios mark features whose weight differs most between groups: blood "
         "urea nitrogen matters more for adults aged 60 or over, BMI for younger adults.")]:
    replace_pic(i, FIG / f"{png}.png")
    head, rest = cap.split(". ", 1)
    replace_runs(cap_i, [(head + ". ", False), (rest, True)])
    r0 = E[cap_i].find(qn("w:r")).find(qn("w:rPr"))
    if r0 is not None and r0.find(qn("w:b")) is None:
        r0.append(OxmlElement("w:b"))

# --- Discussion additions ---------------------------------------------------------------
Cursor(E[111]).para(
    "The FairCKD model turns these findings into one deployable pipeline. Its main gain for age (−80% internally, −72% "
    "externally) comes from deterministic group thresholds, with reweighing and hyper-parameter tuning each adding a "
    "measurable part (Table 7). The size of the trade-off depends on the setting: for race/ethnicity and sex the gap fell "
    "at almost no cost in accuracy or net benefit, whereas for age it cost 9 points of balanced accuracy because "
    "sensitivity was moved from older to younger adults. Whether that is acceptable is a clinical choice; the framework "
    "makes it explicit rather than hidden.")
Cursor(E[113]).para(
    "The external results also show limits that should be reported. Thresholds learned on one survey cycle did not fully "
    "transfer: for age, plain reweighing was fairer on 2021–2023 than FairCKD, and the income gap grew. For Black adults "
    "the problem was calibration rather than ranking, which no threshold can fix. Fairness should therefore be "
    "re-checked, and thresholds re-learned, whenever a model is moved to a new population or period.")
append_text(119, " For the FairCKD model, the group thresholds require the protected attribute at prediction time "
                 "(Section V-D), and the 2021–2023 cohort, although newer, is from the same survey programme, so it tests "
                 "temporal rather than geographic transfer.")
c = Cursor(E[115])
c.para("Table 9 places this study next to the related work summarised in Section II. The CKD and diabetic kidney disease "
       "studies explained their predictions but did not compare error rates between patient groups, while the fairness "
       "studies from other clinical areas compared at most a few mitigation methods in one setting.")
CMP = pd.DataFrame([
    ["Shu et al. [3]", "Mortality on haemodialysis", "SHAP", "No", "No", "No"],
    ["Chen et al. [4]", "Decline in renal function", "–", "No", "–", "No (accuracy only)"],
    ["Qureshi et al. [6]; Al-Momany et al. [7]", "CKD diagnosis", "SHAP, LIME", "No", "No", "No"],
    ["Wen et al. [22]; Lin et al. [23]", "Diabetic kidney disease", "SHAP, LIME", "No", "No", "No"],
    ["Mackin et al. [37]", "Safety-net hospital model", "–", "Yes", "2", "–"],
    ["Sánchez-Marqués et al. [38]", "Glioma grading", "–", "Yes", "2", "–"],
    ["Nejadshamsi et al. [40]; Neufang et al. [41]", "COVID-19 severity; ADHD", "–", "Yes", "Several", "–"],
    ["This study (FairCKD)", "CKD diagnosis", "SHAP, LIME", "Yes (4 attributes, 2 intersections)",
     "8 + FairCKD-Select + FairCKD model", "Yes (2 cohorts)"]],
    columns=["Study", "Task", "Explanations", "Group error-rate audit", "Mitigation methods compared",
             "Fairness validated externally"])
c.table("Table 9. Comparison with related studies, as summarised in Section II. '–': not reported in the cited study or not "
        "applicable.", CMP, [2.3, 1.7, 1.1, 1.4, 1.6, 1.4], bold_rows=(8,))
Cursor(E[117]).para(
    "Using the protected attribute at prediction time needs a clear justification. The FairCKD model does not use the "
    "attribute as a model input, but its group thresholds do need it, which is a form of disparate treatment intended to "
    "remove a disparate impact. For age this is uncontroversial: age is recorded for every patient, is already part of "
    "the eGFR equation and of age-specific clinical guidance, and the thresholds only move sensitivity towards the overall "
    "level. Race/ethnicity is different. It is self-reported, its use in kidney medicine has been deliberately reduced by "
    "the race-free CKD-EPI 2021 equation [10], and using it to set a threshold could be unlawful or unacceptable in some "
    "health systems. We therefore recommend group thresholds by age, and for race/ethnicity we recommend the attribute "
    "for auditing and monitoring only, with an attribute-free method (e.g. reweighing, which needs the attribute only "
    "during training) where a threshold by race is not acceptable. In every case the patient should be told which "
    "attributes are used, and the choice should be approved by the clinical and ethics teams that deploy the model.")
append_text(121, " The FairCKD model, with group thresholds learned on out-of-fold data, reduced the age gap by 80% "
                 "internally and 72% on a newer external cohort, and is available as an API, a web app and an "
                 "installable app.")
append_text(129, " NHANES 2021–2023 is available from the same site (August 2021–August 2023 cycle).")

# --- References [55]-[60] -----------------------------------------------------------------
refs = [
    "[55]\tAkiba T, Sano S, Yanase T, Ohta T, Koyama M. Optuna: A next-generation hyperparameter optimization framework. "
    "Proc. ACM SIGKDD 2019, pp. 2623-2631. 2019. https://doi.org/10.1145/3292500.3330701",
    "[56]\tVickers AJ, Elkin EB. Decision curve analysis: A novel method for evaluating prediction models. Medical Decision "
    "Making, 26(6):565-574. 2006. https://doi.org/10.1177/0272989X06295361",
    "[57]\tCollins GS, Moons KGM, Dhiman P, et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction "
    "models that use regression or machine learning methods. BMJ, 385:e078378. 2024. https://doi.org/10.1136/bmj-2023-078378",
    "[58]\tMcNemar Q. Note on the sampling error of the difference between correlated proportions or percentages. "
    "Psychometrika, 12(2):153-157. 1947. https://doi.org/10.1007/BF02295996",
    "[59]\tHolm S. A simple sequentially rejective multiple test procedure. Scandinavian Journal of Statistics, 6(2):65-70. 1979.",
    "[60]\tWolpert DH. Stacked generalization. Neural Networks, 5(2):241-259. 1992. https://doi.org/10.1016/S0893-6080(05)80023-1",
]
c = Cursor(E[187])
for r in refs:
    c.para(r, T_REF)

d.save(OUT)
print("saved", OUT)
