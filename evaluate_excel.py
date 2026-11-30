"""
evaluate_excel.py - اختبار نظام Corrective RAG باستخدام ملف Excel وإصدار تقرير Excel منسّق بالنتائج.
"""
import argparse
import re
from pathlib import Path
from typing import Optional

import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
import pandas as pd

import config
from rag_engine import NO_ANSWER_AR, NO_ANSWER_EN, RAGEngine


def compute_keyword_coverage(answer: str, keywords_str: str) -> Optional[float]:
    if not keywords_str or str(keywords_str).strip().lower() in ("", "nan", "none"):
        return None
    kws = [k.strip().lower() for k in re.split(r"[,;|]", str(keywords_str)) if k.strip()]
    if not kws:
        return None
    ans_low = (answer or "").lower()
    matched = sum(1 for k in kws if k in ans_low)
    return round(matched / len(kws), 4)


def run_excel_evaluation(
    engine: RAGEngine,
    input_xlsx: str | Path,
    output_xlsx: str | Path,
    top_k: int = config.DEFAULT_TOP_K,
    course_override: Optional[str] = None,
    max_rows: Optional[int] = None,
) -> pd.DataFrame:
    df = pd.read_excel(input_xlsx)
    cols_map = {str(c).strip().lower(): c for c in df.columns}
    q_col = cols_map.get("question") or cols_map.get("q")
    if not q_col:
        raise ValueError("Excel file must contain a 'question' column.")

    kw_col = cols_map.get("keywords")
    course_col = cols_map.get("course")

    if max_rows is not None and max_rows > 0:
        df = df.head(max_rows)

    rows_out = []
    for idx, row in df.iterrows():
        q = str(row.get(q_col, "")).strip()
        if not q or q.lower() == "nan":
            continue

        row_course = course_override
        if not row_course and course_col:
            val = str(row.get(course_col, "")).strip()
            if val and val.lower() != "nan" and val in engine.courses:
                row_course = val

        res = engine.answer(q, course=row_course, top_k=top_k)
        ans = res["answer"]
        hits = res["chunks"]

        top_score = hits[0]["score"] if hits else 0.0
        has_book = any(h["metadata"].get("source_tier") == "primary_book" for h in hits)
        cited_count = sum(1 for h in hits if h.get("cited"))
        sources_str = " | ".join(
            f"[{h['rank']}] {h['metadata'].get('file_name')} "
            f"({'p.' + str(h['metadata']['page_number']) if h['metadata'].get('page_number') else 'row ' + str(h['metadata'].get('row_number', '-'))}, "
            f"score={h['score']})"
            for h in hits
        )

        kw_cov = compute_keyword_coverage(ans, row.get(kw_col, "") if kw_col else "")
        if ans.strip() in (NO_ANSWER_EN, NO_ANSWER_AR):
            status = "No Answer"
        elif kw_cov is not None and kw_cov >= 0.5 and cited_count > 0:
            status = "Pass"
        elif kw_cov is None and cited_count > 0 and top_score >= config.MIN_SCORE:
            status = "Pass"
        else:
            status = "Review"

        rec = dict(row)
        rec["rag_answer"] = ans
        rec["top_score"] = top_score
        rec["primary_book_used"] = "Yes" if has_book else "No"
        rec["cited_chunks"] = cited_count
        rec["keyword_coverage"] = kw_cov if kw_cov is not None else ""
        rec["status"] = status
        rec["retrieved_sources"] = sources_str
        rows_out.append(rec)

    out_df = pd.DataFrame(rows_out)
    export_styled_report(out_df, output_xlsx)
    return out_df


def export_styled_report(df: pd.DataFrame, output_xlsx: str | Path) -> None:
    wb = openpyxl.Workbook()
    ws_sum = wb.active
    ws_sum.title = "Summary"
    ws_det = wb.create_sheet("Test Results")

    header_fill = PatternFill("solid", fgColor="1F4E78")
    sub_fill = PatternFill("solid", fgColor="D9E1F2")
    zebra_fill = PatternFill("solid", fgColor="F7F9FC")
    pass_fill = PatternFill("solid", fgColor="E2EFDA")
    review_fill = PatternFill("solid", fgColor="FFF2CC")
    fail_fill = PatternFill("solid", fgColor="FCE4D6")

    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    bold_font = Font(name="Calibri", size=11, bold=True, color="1F4E78")
    body_font = Font(name="Calibri", size=10)
    thin_side = Side(style="thin", color="D0D7DE")
    border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)

    headers = list(df.columns)
    for col_idx, col_name in enumerate(headers, start=1):
        cell = ws_det.cell(row=1, column=col_idx, value=col_name)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = border

    status_col_idx = headers.index("status") + 1 if "status" in headers else None
    cov_col_idx = headers.index("keyword_coverage") + 1 if "keyword_coverage" in headers else None
    score_col_idx = headers.index("top_score") + 1 if "top_score" in headers else None
    book_col_idx = headers.index("primary_book_used") + 1 if "primary_book_used" in headers else None

    for r_idx, row in enumerate(df.itertuples(index=False), start=2):
        for c_idx, val in enumerate(row, start=1):
            cell = ws_det.cell(row=r_idx, column=c_idx, value="" if pd.isna(val) else val)
            cell.font = body_font
            cell.border = border
            cell.alignment = Alignment(vertical="top", wrap_text=True)
            if r_idx % 2 == 1:
                cell.fill = zebra_fill
            if c_idx == cov_col_idx and isinstance(val, (int, float)):
                cell.number_format = "0.0%"
            if c_idx == score_col_idx and isinstance(val, (int, float)):
                cell.number_format = "0.000"
            if c_idx == status_col_idx:
                if val == "Pass":
                    cell.fill = pass_fill
                elif val == "Review":
                    cell.fill = review_fill
                elif val == "No Answer":
                    cell.fill = fail_fill

    ws_det.freeze_panes = "A2"
    ws_det.auto_filter.ref = f"A1:{get_column_letter(len(headers))}{max(len(df) + 1, 2)}"
    for c_idx, col_name in enumerate(headers, start=1):
        col_letter = get_column_letter(c_idx)
        low = str(col_name).lower()
        if any(k in low for k in ("answer", "question", "sources")):
            ws_det.column_dimensions[col_letter].width = 45
        elif any(k in low for k in ("chapter", "topic", "keywords")):
            ws_det.column_dimensions[col_letter].width = 24
        else:
            ws_det.column_dimensions[col_letter].width = 16

    n_rows = len(df)
    last_row = max(n_rows + 1, 2)
    ws_sum["A1"] = "Pharmacy Corrective RAG Evaluation Report"
    ws_sum["A1"].font = Font(name="Calibri", size=15, bold=True, color="1F4E78")

    ws_sum["A3"] = "Metric"
    ws_sum["B3"] = "Value"
    for c in ("A3", "B3"):
        ws_sum[c].font = header_font
        ws_sum[c].fill = header_fill
        ws_sum[c].alignment = Alignment(horizontal="center")

    status_col_ltr = get_column_letter(status_col_idx) if status_col_idx else "A"
    score_col_ltr = get_column_letter(score_col_idx) if score_col_idx else "A"
    cov_col_ltr = get_column_letter(cov_col_idx) if cov_col_idx else "A"
    book_col_ltr = get_column_letter(book_col_idx) if book_col_idx else "A"

    sheet_ref = "'Test Results'"
    metrics = [
        ("Total Questions Tested", f"=COUNTA({sheet_ref}!A2:A{last_row})", "0"),
        ("Passed", f'=COUNTIF({sheet_ref}!{status_col_ltr}2:{status_col_ltr}{last_row},"Pass")', "0"),
        ("Needs Review", f'=COUNTIF({sheet_ref}!{status_col_ltr}2:{status_col_ltr}{last_row},"Review")', "0"),
        ("No Answer", f'=COUNTIF({sheet_ref}!{status_col_ltr}2:{status_col_ltr}{last_row},"No Answer")', "0"),
        ("Pass Rate", "=IF(B4>0, B5/B4, 0)", "0.0%"),
        ("Average Top Cosine Score", f"=IFERROR(AVERAGE({sheet_ref}!{score_col_ltr}2:{score_col_ltr}{last_row}), 0)", "0.000"),
        ("Average Keyword Coverage", f"=IFERROR(AVERAGE({sheet_ref}!{cov_col_ltr}2:{cov_col_ltr}{last_row}), 0)", "0.0%"),
        ("Primary Book Retrieved Count", f'=COUNTIF({sheet_ref}!{book_col_ltr}2:{book_col_ltr}{last_row},"Yes")', "0"),
    ]

    for offset, (label, formula, num_fmt) in enumerate(metrics, start=4):
        c1 = ws_sum.cell(row=offset, column=1, value=label)
        c2 = ws_sum.cell(row=offset, column=2, value=formula)
        c1.font = bold_font
        c2.font = body_font
        c2.number_format = num_fmt
        c1.border = border
        c2.border = border
        if offset % 2 == 0:
            c1.fill = sub_fill

    ws_sum.column_dimensions["A"].width = 32
    ws_sum.column_dimensions["B"].width = 20

    wb.save(str(output_xlsx))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Evaluate Pharmacy Corrective RAG using an Excel test suite")
    ap.add_argument("--input", required=True, help="Path to input test Excel (.xlsx)")
    ap.add_argument("--output", default="test_results.xlsx", help="Path to output report Excel (.xlsx)")
    ap.add_argument("--top-k", type=int, default=config.DEFAULT_TOP_K)
    ap.add_argument("--course", default=None)
    ap.add_argument("--max-rows", type=int, default=None)
    args = ap.parse_args()

    eng = RAGEngine()
    df_res = run_excel_evaluation(
        eng,
        input_xlsx=args.input,
        output_xlsx=args.output,
        top_k=args.top_k,
        course_override=args.course,
        max_rows=args.max_rows,
    )
    print(f"Done! Evaluated {len(df_res)} questions -> {args.output}")
