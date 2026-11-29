"""
Generate docs/PROJECT_MANUAL.pdf - the complete project handover.

Run:
  wsl -e bash -lc "cd /mnt/f/All_AboutProject/air-quality-edge-ai && \
      venv_py312/bin/python docs/make_project_manual.py"
"""
import os

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    BaseDocTemplate, Frame, KeepTogether, PageBreak, PageTemplate, Paragraph,
    Preformatted, Spacer, Table, TableStyle,
)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "PROJECT_MANUAL.pdf")

INK = colors.HexColor("#1f2d3d")
ACCENT = colors.HexColor("#b00020")
BLUE = colors.HexColor("#1f6feb")
GREEN = colors.HexColor("#1a7f37")
GREY = colors.HexColor("#5a6673")
RULE = colors.HexColor("#c9d3de")
BOXBG = colors.HexColor("#eef4fc")

ss = getSampleStyleSheet()


def S(name, **kw):
    base = kw.pop("parent", ss["BodyText"])
    return ParagraphStyle(name, parent=base, **kw)


title = S("title", fontName="Helvetica-Bold", fontSize=25, leading=30,
          textColor=INK, spaceAfter=6, alignment=TA_CENTER)
subtitle = S("subtitle", fontName="Helvetica", fontSize=12, leading=16.5,
             textColor=GREY, alignment=TA_CENTER, spaceAfter=4)
h1 = S("h1", fontName="Helvetica-Bold", fontSize=16.5, leading=20,
       textColor=INK, spaceBefore=14, spaceAfter=7)
h2 = S("h2", fontName="Helvetica-Bold", fontSize=12.3, leading=15.5,
       textColor=BLUE, spaceBefore=11, spaceAfter=4)
body = S("body", fontName="Helvetica", fontSize=9.5, leading=13.4,
         textColor=colors.HexColor("#22282f"), alignment=TA_JUSTIFY,
         spaceAfter=6)
bullet = S("bullet", parent=body, leftIndent=12, bulletIndent=3, spaceAfter=3)
smalln = S("smalln", fontName="Helvetica", fontSize=8.3, leading=11.2,
           textColor=GREY, spaceAfter=5)
code = S("code", fontName="Courier", fontSize=7.9, leading=10.2,
         textColor=colors.HexColor("#101418"))
cell = S("cell", fontName="Helvetica", fontSize=8.1, leading=10.4)
cellb = S("cellb", parent=cell, fontName="Helvetica-Bold")

story = []


def P(t, st=body):
    story.append(Paragraph(t, st))


def B(t):
    story.append(Paragraph(t, bullet, bulletText="\u2022"))


def N(t):
    story.append(Paragraph(t, smalln))


def gap(h=6):
    story.append(Spacer(1, h))


def codeblock(text, caption=None):
    pre = Preformatted(text.strip("\n"), code)
    t = Table([[pre]], colWidths=[168 * mm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f6f8fa")),
        ("BOX", (0, 0), (-1, -1), 0.6, RULE),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    if caption:
        story.append(KeepTogether([Paragraph(caption, smalln), t]))
    else:
        story.append(t)
    gap(7)


def datatable(rows, widths, header=True):
    data = []
    for i, r in enumerate(rows):
        data.append([Paragraph(str(c), cellb if (header and i == 0) else cell)
                     for c in r])
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    st = [
        ("GRID", (0, 0), (-1, -1), 0.4, RULE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]
    if header:
        st.append(("BACKGROUND", (0, 0), (-1, 0), BOXBG))
    t.setStyle(TableStyle(st))
    story.append(t)
    gap(7)


def callout(heading, text, colour=ACCENT, bg=colors.HexColor("#fdf0f0")):
    inner = [
        Paragraph("<b>%s</b>" % heading,
                  S("ch", fontName="Helvetica-Bold", fontSize=9.3,
                    leading=12.4, textColor=colour)),
        Spacer(1, 3),
        Paragraph(text, S("cb", fontName="Helvetica", fontSize=8.9,
                          leading=12.5, textColor=INK,
                          alignment=TA_JUSTIFY)),
    ]
    t = Table([[inner]], colWidths=[168 * mm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), bg),
        ("BOX", (0, 0), (-1, -1), 0.5, colour),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
    ]))
    story.append(KeepTogether([t]))
    gap(8)


def build_pdf():
    # Chapters live in manual_content.py so this file stays a pure renderer.
    from manual_content import build_content
    build_content(globals())

    doc = BaseDocTemplate(
        OUT, pagesize=A4,
        leftMargin=21 * mm, rightMargin=21 * mm,
        topMargin=18 * mm, bottomMargin=17 * mm,
        title="Air Quality Edge AI - Project Manual",
        author="Air Quality Edge AI project",
    )
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height,
                  id="normal")

    def deco(canv, d):
        canv.saveState()
        canv.setStrokeColor(RULE)
        canv.setLineWidth(0.5)
        canv.line(d.leftMargin, A4[1] - 13 * mm,
                  A4[0] - d.rightMargin, A4[1] - 13 * mm)
        canv.setFont("Helvetica", 7.5)
        canv.setFillColor(GREY)
        canv.drawString(d.leftMargin, A4[1] - 11.5 * mm,
                        "Air Quality Edge AI  \u2014  Project Manual")
        canv.drawRightString(A4[0] - d.rightMargin, A4[1] - 11.5 * mm,
                             "2026-11-29")
        canv.line(d.leftMargin, 12 * mm, A4[0] - d.rightMargin, 12 * mm)
        canv.drawCentredString(A4[0] / 2.0, 8 * mm, "Page %d" % canv.getPageNumber())
        canv.restoreState()

    doc.addPageTemplates([PageTemplate(id="all", frames=[frame],
                                       onPage=deco)])
    doc.build(story)
    return OUT


if __name__ == "__main__":
    path = build_pdf()
    print("wrote", path, os.path.getsize(path), "bytes")
