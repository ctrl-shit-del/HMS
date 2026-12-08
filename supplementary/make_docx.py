"""supplementary.md -> landscape Word file with compact tables. usage: python make_docx.py <dir with supplementary.md> <ref.docx>"""
import sys, os, subprocess
from docx import Document
from docx.shared import Pt, Cm, Emu
from docx.enum.section import WD_ORIENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
D, REF = sys.argv[1], sys.argv[2]
PORTRAIT = len(sys.argv) > 3 and sys.argv[3] == "portrait"
md, out = os.path.join(D, "supplementary.md"), os.path.join(D, "supplementary.docx")
subprocess.run(["pandoc", md, "-o", out, f"--reference-doc={REF}"], check=True)
d = Document(out)
for s in d.sections:
    if PORTRAIT:
        s.orientation = WD_ORIENT.PORTRAIT; s.page_width, s.page_height = Cm(21.0), Cm(29.7)
    else:
        s.orientation = WD_ORIENT.LANDSCAPE; s.page_width, s.page_height = Cm(29.7), Cm(21.0)
    for m in ("left_margin", "right_margin", "top_margin", "bottom_margin"): setattr(s, m, Cm(1.2))
W = Cm(18.6) if PORTRAIT else Cm(27.3)
for para in d.paragraphs:
    para.paragraph_format.space_after = Pt(2); para.paragraph_format.space_before = Pt(2)
    for run in para.runs: run.font.size = Pt(8)
for t in d.tables:
    n = len(t.columns)
    L = [min(60, max(5, min(len(t.rows[0].cells[i].text), 12), max(len(r.cells[i].text) for r in t.rows[1:]) if len(t.rows) > 1 else 5)) for i in range(n)]
    L = [x + 2 for x in L]
    ws = [int(W * x / sum(L)) for x in L]
    tblPr = t._tbl.tblPr
    lay = OxmlElement("w:tblLayout"); lay.set(qn("w:type"), "fixed"); tblPr.append(lay)
    tw = tblPr.find(qn("w:tblW"))
    if tw is None: tw = OxmlElement("w:tblW"); tblPr.append(tw)
    tw.set(qn("w:type"), "dxa"); tw.set(qn("w:w"), str(int(W / 635)))
    for gc, w in zip(t._tbl.tblGrid.findall(qn("w:gridCol")), ws): gc.set(qn("w:w"), str(int(w / 635)))
    for r in t.rows:
        for c, w in zip(r.cells, ws):
            c.width = Emu(w)
            for p in c.paragraphs:
                p.paragraph_format.space_after = Pt(0); p.paragraph_format.space_before = Pt(0)
                for run in p.runs: run.font.size = Pt(6.5)
d.save(out)
print("written", out)
