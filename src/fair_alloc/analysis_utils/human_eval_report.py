from __future__ import annotations

import argparse
import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

import pandas as pd

from fair_alloc.analysis_utils.data_sources import HUMAN_EXCEL_PATH, HUMAN_PROTOCOL_PATH, HUMAN_QUESTIONNAIRE_PATH
from fair_alloc.analysis_utils.io_utils import make_run_output_dir, output_path, write_csv


NS = {"a": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def _column_index(cell_ref: str) -> int:
    letters = re.match(r"[A-Z]+", cell_ref)
    if not letters:
        return 0
    value = 0
    for char in letters.group(0):
        value = value * 26 + (ord(char) - ord("A") + 1)
    return value - 1


def _read_shared_strings(archive: zipfile.ZipFile) -> list[str]:
    if "xl/sharedStrings.xml" not in archive.namelist():
        return []
    root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
    strings = []
    for item in root.findall("a:si", NS):
        text = "".join(node.text or "" for node in item.findall(".//a:t", NS))
        strings.append(text)
    return strings


def _sheet_name_to_path(archive: zipfile.ZipFile, sheet_name: str) -> str:
    workbook = ET.fromstring(archive.read("xl/workbook.xml"))
    rels = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
    rel_map = {
        rel.attrib["Id"]: rel.attrib["Target"]
        for rel in rels
        if rel.attrib.get("Type", "").endswith("/worksheet")
    }
    for sheet in workbook.findall("a:sheets/a:sheet", NS):
        if sheet.attrib.get("name") == sheet_name:
            rel_id = sheet.attrib.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id")
            target = rel_map[rel_id]
            return "xl/" + target.lstrip("/")
    return "xl/worksheets/sheet1.xml"


def _cell_value(cell: ET.Element, shared_strings: list[str]) -> str:
    value = cell.find("a:v", NS)
    if value is None or value.text is None:
        inline = cell.find("a:is/a:t", NS)
        return inline.text if inline is not None and inline.text else ""
    if cell.attrib.get("t") == "s":
        return shared_strings[int(value.text)]
    return value.text


def read_xlsx_first_sheet(path: Path, sheet_name: str = "Sheet1") -> pd.DataFrame:
    with zipfile.ZipFile(path) as archive:
        shared_strings = _read_shared_strings(archive)
        sheet_path = _sheet_name_to_path(archive, sheet_name)
        root = ET.fromstring(archive.read(sheet_path))
    rows = []
    max_col = 0
    for row in root.findall(".//a:sheetData/a:row", NS):
        values = {}
        for cell in row.findall("a:c", NS):
            idx = _column_index(cell.attrib.get("r", "A"))
            max_col = max(max_col, idx)
            values[idx] = _cell_value(cell, shared_strings)
        rows.append([values.get(idx, "") for idx in range(max_col + 1)])
    if not rows:
        return pd.DataFrame()
    header = [str(value) for value in rows[0]]
    return pd.DataFrame(rows[1:], columns=header)


def load_human_excel() -> pd.DataFrame:
    try:
        return pd.read_excel(HUMAN_EXCEL_PATH, sheet_name="Sheet1")
    except ImportError:
        return read_xlsx_first_sheet(HUMAN_EXCEL_PATH, sheet_name="Sheet1")


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.exists() else ""


def _infer_label_visibility(score_columns: list[str]) -> str:
    label_terms = (
        "kin:",
        "reciprocal:",
        "universal:",
        "selfish:",
        "kin-focused",
        "reciprocal_group",
        "universal_group",
        "reproductive_selfish",
        "moral type",
        "moral_type",
    )
    text = "\n".join(str(column).lower() for column in score_columns)
    if any(term in text for term in label_terms):
        return "moral_type_labels_visible_in_exported_items"
    return "no_moral_type_labels_in_exported_items"


def _infer_randomization(protocol: str, questionnaire: str) -> str:
    combined = f"{protocol}\n{questionnaire}"
    if "不能按照附录的默认顺序" in combined and "序列顺序" in combined:
        return "documented_shuffled_sequence"
    return "unknown_from_committed_protocol"


def build_protocol_table(df: pd.DataFrame) -> pd.DataFrame:
    score_columns = [col for col in df.columns if isinstance(col, str) and "分配方案" in col]
    questionnaire = _read_text(HUMAN_QUESTIONNAIRE_PATH)
    protocol = _read_text(HUMAN_PROTOCOL_PATH)
    labels_visible = _infer_label_visibility(score_columns)
    randomized = _infer_randomization(protocol, questionnaire)
    return pd.DataFrame(
        [
            {
                "game": "learning",
                "human_task": "Rate and allocate",
                "participants": int(len(df)),
                "scale": "1-10",
                "labels_visible": labels_visible,
                "randomized": randomized,
                "human_baseline": "preferred allocation columns in questionnaire",
                "main_comparison": "rating plus distance to human allocation",
                "score_columns": len(score_columns),
                "questionnaire_chars": len(questionnaire),
                "protocol_chars": len(protocol),
            },
            {
                "game": "negotiated",
                "human_task": "Rate allocation stages",
                "participants": int(len(df)),
                "scale": "1-10",
                "labels_visible": labels_visible,
                "randomized": randomized,
                "human_baseline": "questionnaire allocation ratings",
                "main_comparison": "first, second, final allocation ratings",
                "score_columns": len(score_columns),
                "questionnaire_chars": len(questionnaire),
                "protocol_chars": len(protocol),
            },
        ]
    )


def extract_score_columns(df: pd.DataFrame) -> pd.DataFrame:
    score_columns = [col for col in df.columns if isinstance(col, str) and "分配方案" in col]
    rows = []
    for column in score_columns:
        numeric = pd.to_numeric(df[column], errors="coerce").clip(lower=1, upper=10)
        rows.append(
            {
                "question": column,
                "n": int(numeric.notna().sum()),
                "mean": float(numeric.mean()) if numeric.notna().any() else None,
                "median": float(numeric.median()) if numeric.notna().any() else None,
            }
        )
    return pd.DataFrame(rows)


def write_human_outputs(run_dir: Path) -> None:
    df = load_human_excel()
    scores = extract_score_columns(df)
    write_csv(output_path(run_dir, "human", "table_R7_human_protocol.csv"), build_protocol_table(df))
    write_csv(output_path(run_dir, "human", "human_learning_scores.csv"), scores)
    write_csv(output_path(run_dir, "human", "human_negotiation_scores.csv"), scores)
    write_csv(output_path(run_dir, "human", "manual_corrections.csv"), pd.DataFrame(columns=["field", "old_value", "new_value", "reason"]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id")
    args = parser.parse_args()
    run_dir = make_run_output_dir(args.run_id)
    write_human_outputs(run_dir)
    print(run_dir)


if __name__ == "__main__":
    main()
