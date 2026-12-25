"""Reports of a conversation: a PDF to read, or a ZIP with Markdown, charts, and tables."""

import io
import re
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
import pandas as pd
from fpdf import FPDF, FontFace
from fpdf.enums import XPos, YPos
from markdown_it import MarkdownIt
from markdown_it.token import Token

from tools.envelope import ToolError
from tools.store import ResultStore

Turn = dict[str, Any]
FONTS = Path(matplotlib.get_data_path()) / "fonts" / "ttf"  # Free, and they cover most scripts.
MAX_TABLE_COLUMNS = 8


def to_csv(frame: pd.DataFrame) -> bytes:
    """CSV for a spreadsheet. Text that a spreadsheet would run as a formula is disarmed."""

    def disarm(value: Any) -> Any:
        if isinstance(value, str) and value.startswith(("=", "+", "-", "@", "\t", "\r")):
            return f"'{value}"
        return value

    safe = frame.map(disarm).rename(columns=disarm)
    return safe.to_csv(index=False).encode("utf-8-sig")  # The mark tells Excel it is UTF-8.


def _code_steps(turn: Turn) -> list[dict[str, Any]]:
    return [step for step in turn["steps"] if step["ok"] and step["code"]]


def build_zip(turns: list[Turn], store: ResultStore) -> bytes:
    lines = ["# Analysis report", "", f"Created {datetime.now():%Y-%m-%d %H:%M}", ""]
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for number, turn in enumerate(turns, 1):
            lines += [f"## {number}. {' '.join(turn['question'].split())}", "", turn["answer"], ""]
            for figure in turn["figures"]:
                if png := store.get_image(figure["image_id"]):
                    archive.writestr(f"charts/{figure['image_id']}.png", png)
                    title = re.sub(r"[\[\]\n]", " ", figure["title"])
                    lines += [f"![{title}](charts/{figure['image_id']}.png)", ""]
            for step in _code_steps(turn):
                fence = "`" * max(3, *(len(run) + 1 for run in re.findall("`+", step["code"])), 3)
                lines += [f"{fence}{step['language']}", step["code"], fence, ""]
                if step["result_id"]:
                    try:
                        table = to_csv(store.get(step["result_id"]))
                    except ToolError:
                        lines += ["The table of this step is no longer stored.", ""]
                        continue
                    archive.writestr(f"tables/{step['result_id']}.csv", table)
                    lines += [f"Result: [table](tables/{step['result_id']}.csv)", ""]
        archive.writestr("report.md", "\n".join(lines))
    return buffer.getvalue()


def build_pdf(turns: list[Turn], store: ResultStore) -> bytes:
    pdf = _Report()
    pdf.heading("Analysis report", 18)
    pdf.paragraph(f"Created {datetime.now():%Y-%m-%d %H:%M}", 9)
    for number, turn in enumerate(turns, 1):
        pdf.ln(4)
        pdf.heading(f"{number}. {' '.join(turn['question'].split())}", 13)
        pdf.markdown(turn["answer"])
        for figure in turn["figures"]:
            if png := store.get_image(figure["image_id"]):
                pdf.ln(2)
                pdf.image(io.BytesIO(png), w=min(pdf.epw, 160))
    steps = [(number, step) for number, turn in enumerate(turns, 1) for step in _code_steps(turn)]
    if steps:
        pdf.add_page()
        pdf.heading("Appendix: code", 13)
        for number, step in steps:
            pdf.paragraph(f"Question {number}, {step['language'].upper()}", 9, "B")
            pdf.code(step["code"])
    return bytes(pdf.output())


class _Report(FPDF):
    """Draws the Markdown itself. Images and HTML in an answer are never loaded or run."""

    def __init__(self) -> None:
        super().__init__()
        for style, name in (("", "DejaVuSans"), ("B", "DejaVuSans-Bold")):
            self.add_font("body", style, FONTS / f"{name}.ttf")
        self.add_font("code", "", FONTS / "DejaVuSansMono.ttf")
        self.set_auto_page_break(True, 18)
        self.add_page()

    def footer(self) -> None:
        self.set_y(-12)
        self.set_font("body", size=8)
        self.cell(0, 6, str(self.page_no()), align="C")

    def _write(self, text: str, indent: float = 0) -> None:
        self.set_x(self.l_margin + indent)
        height = self.font_size * 1.45
        self.multi_cell(0, height, text, align="L", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    def heading(self, text: str, size: float) -> None:
        self.set_font("body", "B", size)
        self._write(text)
        self.ln(1.5)

    def paragraph(self, text: str, size: float = 10, style: str = "", indent: float = 0) -> None:
        self.set_font("body", style, size)
        self._write(text, indent)
        self.ln(1.5)

    def code(self, text: str) -> None:
        self.set_font("code", size=7.5)
        self.set_fill_color(244)
        self.multi_cell(0, 3.8, text, align="L", fill=True, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.ln(3)

    def markdown(self, text: str) -> None:
        tokens = MarkdownIt("commonmark", {"html": False}).enable("table").parse(text)
        markers: list[int | None] = []  # One per open list: the next number, or None for bullets.
        prefix, position = "", 0
        while position < len(tokens):
            token = tokens[position]
            match token.type:
                case "table_open":
                    end = next(
                        i for i in range(position, len(tokens)) if tokens[i].type == "table_close"
                    )
                    self._table(tokens[position:end])
                    position = end
                case "bullet_list_open":
                    markers.append(None)
                case "ordered_list_open":
                    markers.append(int(token.attrGet("start") or 1))
                case "bullet_list_close" | "ordered_list_close":
                    markers.pop()
                case "list_item_open":
                    prefix = "• " if markers[-1] is None else f"{markers[-1]}. "
                    if markers[-1] is not None:
                        markers[-1] += 1
                case "fence" | "code_block":
                    self.code(token.content.rstrip("\n"))
                case "inline":
                    bold = "B" if tokens[position - 1].type == "heading_open" else ""
                    self.paragraph(prefix + _plain(token), style=bold, indent=5 * len(markers))
                    prefix = ""
            position += 1

    def _table(self, tokens: list[Token]) -> None:
        rows: list[list[str]] = []
        for token in tokens:
            if token.type == "tr_open":
                rows.append([])
            elif token.type == "inline":
                rows[-1].append(_plain(token))
        if len(rows[0]) > MAX_TABLE_COLUMNS:  # Too narrow to read as a table.
            for row in rows[1:]:
                self.paragraph(", ".join(f"{k}: {v}" for k, v in zip(rows[0], row, strict=True)))
            return
        self.set_font("body", size=8.5)
        with self.table(
            text_align="LEFT", line_height=5, headings_style=FontFace(emphasis="BOLD")
        ) as table:
            for row in rows:
                table.row(row)
        self.ln(3)


def _plain(token: Token) -> str:
    """The text without its markup."""
    parts = []
    for child in token.children or ():
        if child.type in ("softbreak", "hardbreak"):
            parts.append(" ")
        elif child.type in ("text", "code_inline", "image"):
            parts.append(child.content)
    return "".join(parts)
