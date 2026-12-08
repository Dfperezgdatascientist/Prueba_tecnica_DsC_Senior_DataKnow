"""Genera el informe (Word), la presentación (PowerPoint) y el diagrama."""
from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from pptx import Presentation
from pptx.dml.color import RGBColor as SlideColor
from pptx.util import Inches
from pptx.util import Pt as SlidePt

from src.reporting import content
from src.reporting.diagram import build_diagram
from src.utils.helpers import ROOT, load_results, path_for

NAVY = (0x17, 0x3A, 0x5E)


def _shade(cell, color: str) -> None:
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:fill"), color)
    cell._tc.get_or_add_tcPr().append(shd)


def build_docx(results: dict, figures: Path, out: Path) -> Path:
    doc = Document()
    section = doc.sections[0]
    section.page_width, section.page_height = Cm(21.59), Cm(27.94)
    section.left_margin = section.right_margin = Cm(2)
    doc.styles["Normal"].font.name = "Calibri"
    doc.styles["Normal"].font.size = Pt(10.5)
    for level in ("Title", "Heading 1", "Heading 2"):
        doc.styles[level].font.color.rgb = RGBColor(*NAVY)
    doc.add_heading("Gestión de costos operativos en un proyecto de construcción", 0)
    doc.add_paragraph("Prueba técnica 1 · Científico de datos senior")
    for kind, body in content.report(results):
        if kind in ("h1", "h2"):
            doc.add_heading(body, int(kind[1]))
        elif kind == "p":
            doc.add_paragraph(body)
        elif kind == "bullets":
            for item in body:
                doc.add_paragraph(item, style="List Bullet")
        elif kind == "image":
            doc.add_picture(str(figures / body), width=Cm(15 if body == "series.png" else 17))
        else:
            table = doc.add_table(rows=len(body), cols=len(body[0]), style="Table Grid")
            for i, row in enumerate(body):
                for j, value in enumerate(row):
                    cell = table.cell(i, j)
                    cell.text = value
                    run = cell.paragraphs[0].runs[0]
                    run.font.size = Pt(7.5 if len(row) > 5 else 9)
                    if i == 0:
                        run.bold = True
                        _shade(cell, "DCE8F5")
            header = OxmlElement("w:tblHeader")
            table.rows[0]._tr.get_or_add_trPr().append(header)
            doc.add_paragraph()
    path = out / "informe.docx"
    doc.save(path)
    return path


def _slide(prs, title: str):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    band = slide.shapes.add_shape(1, 0, 0, prs.slide_width, Inches(1.05))
    band.fill.solid()
    band.fill.fore_color.rgb = SlideColor(*NAVY)
    band.line.fill.background()
    frame = band.text_frame
    frame.word_wrap = True
    frame.text = title
    p = frame.paragraphs[0]
    p.alignment = 1
    p.font.size, p.font.bold, p.font.color.rgb = SlidePt(24), True, SlideColor(255, 255, 255)
    return slide


def _text(slide, lines: list[str], top: float, height: float, size: int = 18) -> None:
    frame = slide.shapes.add_textbox(Inches(0.6), Inches(top), Inches(12.1), Inches(height)).text_frame
    frame.word_wrap = True
    for i, line in enumerate(lines):
        p = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        p.text, p.font.size, p.space_after = "•  " + line, SlidePt(size), SlidePt(8)


def _table(slide, rows: list[list[str]], top: float, size: int = 13) -> None:
    shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(0.6), Inches(top), Inches(12.1),
                                   Inches(0.3 * len(rows)))
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            cell = shape.table.cell(i, j)
            cell.text = value
            cell.text_frame.paragraphs[0].font.size = SlidePt(size)


def _picture(slide, path: Path, top: float, max_h: float) -> None:
    pic = slide.shapes.add_picture(str(path), 0, Inches(top), height=Inches(max_h))
    if pic.width > Inches(12.3):
        ratio = Inches(12.3) / pic.width
        pic.width, pic.height = Inches(12.3), int(pic.height * ratio)
    pic.left = int((Inches(13.333) - pic.width) / 2)


def build_pptx(results: dict, figures: Path, out: Path) -> Path:
    t, m, v = content.tables(results), results["modelos"], results["pronostico"]["validacion_equipos"]
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    s = _slide(prs, "Costos de equipos: de la sospecha a un modelo reproducible")
    _text(s, [f"Equipo 1 ≈ {content.formula(m['Equipo1'])}", f"Equipo 2 ≈ {content.formula(m['Equipo2'])}",
              f"Con insumos conocidos, error medio cercano a {content.f(m['Equipo1']['metricas']['mape'])}%",
              f"Pronosticando insumos, el error a 3 meses es {content.f(v['Equipo1']['3']['ape'])}% y "
              f"{content.f(v['Equipo2']['3']['ape'])}%",
              "Datos hasta agosto de 2023: actualizar antes de decidir compras"], 1.8, 4.5, 24)
    s = _slide(prs, "Qué insumos importan")
    _table(s, t["subconjuntos"], 1.5)
    _text(s, ["Equipo 1 usa X e Y; Equipo 2 usa los tres"], 4.6, 1)
    s = _slide(prs, "El modelo ajusta con error acotado cerca de ±3%")
    _picture(s, figures / "ajuste.png", 1.25, 5.9)
    s = _slide(prs, "Pronosticar insumos: lo simple gana")
    _picture(s, figures / "backtest.png", 1.4, 3.9)
    _text(s, ["Mantener el último valor es tan bueno o mejor que ARIMA, ETS o VAR",
              "Por eso la línea central es plana: gestionar el rango, no el punto"], 5.8, 1.4)
    s = _slide(prs, "Proyección a 12 meses con incertidumbre")
    _picture(s, figures / "proyeccion.png", 1.2, 6.1)
    s = _slide(prs, "Cuánto confiar")
    _table(s, t["validacion"], 1.5)
    _text(s, ["1–3 meses para compras; 4–12 para planeación",
              "Algunos intervalos quedan estrechos: falta calibración"], 4.2, 2)
    s = _slide(prs, "Agente de IA frente a IA convencional")
    _table(s, [["", "IA convencional", "Agente"], ["Autonomía", "No decide pasos", "Elige herramientas"],
               ["Herramientas", "No", "Proyección, escenarios, proveedores, RAG, web"],
               ["Memoria", "No", "Diálogo y equipo consultado"], ["Acción", "Una salida", "Ciclo actuar-observar"]],
           1.5, 16)
    _text(s, ["Sin clave: modo local por reglas. Con clave: Claude decide y puede buscar en la web"], 4.2, 1.5)
    s = _slide(prs, "Arquitectura propuesta en AWS")
    _picture(s, figures / "arquitectura_aws.png", 1.3, 5.9)
    s = _slide(prs, "Siguientes pasos")
    _text(s, ["Actualizar series y reejecutar", "Validar con órdenes de compra la fórmula de precios",
              "Calibrar intervalos e incorporar escenarios externos",
              "Desplegar versión mínima: S3, tarea programada y API"], 1.8, 4.5, 24)
    path = out / "presentacion.pptx"
    prs.save(path)
    return path


def build_all() -> list[Path]:
    docs, figures = ROOT / "docs", path_for("outputs") / "figures"
    results = load_results()
    diagram = build_diagram(docs, figures)
    return [diagram, build_docx(results, figures, docs), build_pptx(results, figures, docs)]
