"""Step 6 - Assemble the full article as a Word document: output/AI_GDP_at_Risk_paper.docx"""
import os, pickle, numpy as np, pandas as pd
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT, FIG = os.path.join(ROOT, "output"), os.path.join(ROOT, "figures")
CAP = pickle.load(open(os.path.join(OUT, "captions.pkl"), "rb"))
R = pickle.load(open(os.path.join(OUT, "results.pkl"), "rb"))
from paper_text import TEXT  # narrative (code/paper_text.py)

doc = Document()
st = doc.styles["Normal"]; st.font.name = "Times New Roman"; st.font.size = Pt(11.5)
st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
st.paragraph_format.space_after = Pt(6); st.paragraph_format.line_spacing = 1.2
for s_ in ("Heading 1", "Heading 2", "Heading 3"):
    h = doc.styles[s_]; h.font.name = "Times New Roman"; h.font.color.rgb = RGBColor(0x12, 0x3e, 0x73)
    h.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
doc.styles["Heading 1"].font.size = Pt(14); doc.styles["Heading 2"].font.size = Pt(12.5); doc.styles["Heading 3"].font.size = Pt(11.5)
for s_ in ("Heading 1", "Heading 2", "Heading 3", "List Bullet", "Title"):
    rf = doc.styles[s_].element.get_or_add_rPr().get_or_add_rFonts()
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        if rf.get(qn(a)) is not None: del rf.attrib[qn(a)]
    rf.set(qn("w:ascii"), "Times New Roman"); rf.set(qn("w:hAnsi"), "Times New Roman")
doc.styles["List Bullet"].font.size = Pt(11.5)
for sec in doc.sections:
    sec.left_margin = sec.right_margin = Cm(2.4); sec.top_margin = sec.bottom_margin = Cm(2.3)

# page numbers
def add_page_number(section):
    p = section.footer.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run()
    for t, v in (("begin", None), (None, "PAGE"), ("end", None)):
        if t:
            e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), t)
        else:
            e = OxmlElement("w:instrText"); e.set(qn("xml:space"), "preserve"); e.text = v
        r._r.append(e)
add_page_number(doc.sections[0])

FIGNO = {"n": 0}; TABNO = {"n": 0}
FIGREF, TABREF = {}, {}


def para(text, bold=False, italic=False, align=None, size=None, after=None):
    p = doc.add_paragraph()
    # simple **bold** markup
    parts = text.split("**")
    for i, part in enumerate(parts):
        r = p.add_run(part); r.bold = bold or (i % 2 == 1); r.italic = italic
        if size: r.font.size = Pt(size)
    if align == "c": p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    elif align != "l": p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    if after is not None: p.paragraph_format.space_after = Pt(after)
    return p


def figure(name, width=15.5):
    FIGNO["n"] += 1; FIGREF[name] = FIGNO["n"]
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(os.path.join(FIG, name + ".png"), width=Cm(width))
    p.paragraph_format.keep_with_next = True
    c = doc.add_paragraph(); c.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    r = c.add_run(f"Figure {FIGNO['n']}. "); r.bold = True; r.font.size = Pt(9.5)
    r = c.add_run(CAP[name]); r.font.size = Pt(9.5); r.italic = True
    c.paragraph_format.space_after = Pt(12)


def shade(cell, hexcol):
    tcPr = cell._tc.get_or_add_tcPr(); sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), hexcol); tcPr.append(sh)


def table(df, title, note=None, fs=8.5, first_w=None):
    TABNO["n"] += 1
    t = doc.add_paragraph(); r = t.add_run(f"Table {TABNO['n']}. "); r.bold = True; r.font.size = Pt(10)
    r = t.add_run(title); r.font.size = Pt(10); t.paragraph_format.keep_with_next = True
    tb = doc.add_table(rows=1, cols=len(df.columns)); tb.style = "Table Grid"; tb.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, c in enumerate(df.columns):
        cell = tb.rows[0].cells[j]; cell.text = ""; rr = cell.paragraphs[0].add_run(str(c)); rr.bold = True; rr.font.size = Pt(fs)
        shade(cell, "DCE8F7")
    for _, row in df.iterrows():
        cells = tb.add_row().cells
        for j, v in enumerate(row):
            txt = f"{v:.2f}" if isinstance(v, (float, np.floating)) else str(v)
            cells[j].text = ""; rr = cells[j].paragraphs[0].add_run(txt); rr.font.size = Pt(fs)
            if j > 0: cells[j].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    if first_w:
        for row in tb.rows: row.cells[0].width = Cm(first_w)
    if note:
        n = doc.add_paragraph(); rr = n.add_run("Notes: " + note); rr.font.size = Pt(8.5); rr.italic = True
    doc.add_paragraph()


def render(blocks):
    for b in blocks:
        kind = b[0]
        if kind == "h1": doc.add_heading(b[1], level=1)
        elif kind == "h2": doc.add_heading(b[1], level=2)
        elif kind == "h3": doc.add_heading(b[1], level=3)
        elif kind == "p": para(b[1])
        elif kind == "eq":
            p = para(b[1], italic=True, align="c")
        elif kind == "bullet":
            for item in b[1]:
                p = doc.add_paragraph(style="List Bullet"); parts = item.split("**")
                for i, part in enumerate(parts):
                    r = p.add_run(part); r.bold = (i % 2 == 1)
        elif kind == "fig": figure(b[1], *(b[2:] if len(b) > 2 else []))
        elif kind == "tab": table(*b[1:])
        elif kind == "pagebreak": doc.add_page_break()


# ------------------------------------------------------------------ title page
T = TEXT()
# ---- renumber figure references by order of appearance (files are numbered by topic)
import re
order = [b[1] for b in T["body"] + T["appendix"] if b[0] == "fig"]
FMAP = {int(n[3:5]): i + 1 for i, n in enumerate(order)}
def renum(txt):
    def one(m): return str(FMAP.get(int(m.group(0)), int(m.group(0))))
    def block(m): return m.group(1) + re.sub(r"\d+", one, m.group(2))
    return re.sub(r"(Figures? )((?:\d+(?:\s*(?:-|,|and)\s*)?)+)", block, txt)
def fix(blocks):
    out = []
    for b in blocks:
        if b[0] == "p": out.append(("p", renum(b[1])))
        elif b[0] == "bullet": out.append(("bullet", [renum(x) for x in b[1]]))
        else: out.append(b)
    return out
T["body"], T["appendix"] = fix(T["body"]), fix(T["appendix"])
T["abstract"] = renum(T["abstract"])
para(T["title"], bold=True, align="c", size=17, after=4)
para(T["subtitle"], italic=True, align="c", size=12.5, after=14)
para(T["author"], align="c", size=11)
para(T["date"], align="c", size=10, after=16)
p = para("Abstract", bold=True, align="l", size=12)
para(T["abstract"])
para("**Keywords:** " + T["keywords"])
para("**JEL classification:** " + T["jel"])
doc.add_page_break()
render(T["body"])
doc.add_heading("References", level=1)
for ref in T["refs"]:
    p = doc.add_paragraph(); p.paragraph_format.left_indent = Cm(0.8); p.paragraph_format.first_line_indent = Cm(-0.8)
    r = p.add_run(ref); r.font.size = Pt(10)
render(T["appendix"])
path = os.path.join(OUT, "AI_GDP_at_Risk_paper.docx")
doc.save(path)
print("saved", path, "figures:", FIGNO["n"], "tables:", TABNO["n"])
