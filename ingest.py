"""
ingest.py - قراءة ملفات الصيدلية والمقررات وبناء فهرس FAISS:
  - ملفات الصيدلية CSV (تحتوي على drug_name / active_ingredients / stock_quantity)
  - المرجع الأساسي (primary_book): ملفات PDF
  - المرجع السريع (quick_ref): ملفات CSV / DOCX / TXT الأخرى

الاستخدام:
    python ingest.py
    python ingest.py --chunk-size 800 --chunk-overlap 120
"""
import argparse
import csv
import json
import re
from pathlib import Path

import config

PRIMARY_EXTS = {".pdf": "PDF_BOOK"}
QUICK_EXTS = {".csv": "CSV", ".docx": "DOCX", ".txt": "TXT"}
SUPPORTED = {**PRIMARY_EXTS, **QUICK_EXTS}


def split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    if overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not text:
        return []

    units: list[str] = []
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        if len(para) <= chunk_size:
            units.append(para)
            continue
        for sent in re.split(r"(?<=[.!?])\s+", para):
            sent = sent.strip()
            while len(sent) > chunk_size:
                units.append(sent[:chunk_size])
                sent = sent[chunk_size:]
            if sent:
                units.append(sent)

    chunks: list[str] = []
    cur = ""
    for unit in units:
        if cur and len(cur) + len(unit) + 1 > chunk_size:
            chunks.append(cur)
            tail = cur[-overlap:] if overlap > 0 else ""
            if tail and " " in tail:
                tail = tail.split(" ", 1)[1]
            cur = f"{tail} {unit}".strip()
        else:
            cur = f"{cur}\n{unit}" if cur else unit
    if cur:
        chunks.append(cur)
    return chunks


def _meta(
    course: str,
    path: Path,
    ftype: str,
    tier: str,
    number: int,
    row: int | None = None,
    page: int | None = None,
    chapter: str | None = None,
) -> dict:
    return {
        "course": course,
        "file_name": path.name,
        "file_type": ftype,
        "source_tier": tier,
        "chunk_number": number,
        "row_number": row,
        "page_number": page,
        "chapter": chapter,
    }


def load_pdf_book(path: Path, course: str, size: int, overlap: int) -> list[dict]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    out: list[dict] = []
    for page_no, page in enumerate(reader.pages, start=1):
        page_text = (page.extract_text() or "").strip()
        if not page_text:
            continue
        page_chunks = split_text(page_text, size, overlap)
        for idx, c in enumerate(page_chunks, start=1):
            out.append({
                "text": c,
                "metadata": _meta(course, path, "PDF_BOOK", "primary_book", idx, page=page_no),
            })
    return out


def load_pharmacy_csv(path: Path, course: str) -> list[dict]:
    """تحميل ملف أدوية الصيدلية بحيث يمثل كل دواء سجلّاً واضحاً بالمواد المركبة والكمية والسعر."""
    out = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        cols = {(c or "").strip().lower(): c for c in (reader.fieldnames or [])}
        name_col = next((cols[k] for k in ("drug_name", "name", "medicine_name") if k in cols), None)
        comp_col = next((cols[k] for k in ("active_ingredients", "composition", "salt_composition") if k in cols), None)
        price_col = next((cols[k] for k in ("price", "price(₹)", "price_egp") if k in cols), None)
        stock_col = next((cols[k] for k in ("stock_quantity", "stock", "quantity") if k in cols), None)
        disc_col = cols.get("is_discontinued")
        status_col = cols.get("availability_status")
        mfr_col = next((cols[k] for k in ("manufacturer_name", "manufacturer", "company") if k in cols), None)

        if not name_col:
            return []

        for row_no, row in enumerate(reader, start=1):
            drug_name = (row.get(name_col) or "").strip()
            if not drug_name:
                continue
            comp = (row.get(comp_col) or "").strip() if comp_col else "Not specified"
            price = (row.get(price_col) or "").strip() if price_col else "Not specified"
            stock = (row.get(stock_col) or "").strip() if stock_col else "0"
            disc = (row.get(disc_col) or "").strip() if disc_col else "False"
            status = (row.get(status_col) or "").strip() if status_col else ""
            mfr = (row.get(mfr_col) or "").strip() if mfr_col else "Not specified"

            text = (
                f"Drug Name: {drug_name}\n"
                f"Active Ingredients / Composition: {comp}\n"
                f"Stock Quantity: {stock}\n"
                f"Is Discontinued: {disc}\n"
                f"Availability Status: {status}\n"
                f"Price: {price}\n"
                f"Manufacturer: {mfr}"
            )
            out.append({
                "text": text,
                "metadata": _meta(course, path, "CSV", "quick_ref", row_no, row=row_no, chapter=comp),
            })
    return out


def load_csv(path: Path, course: str) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        cols = {(c or "").strip().lower(): c for c in (reader.fieldnames or [])}

    # إذا كان الملف يخص بيانات الصيدلية، نستخدم المحمّل المتخصص للأدوية
    if any(k in cols for k in ("drug_name", "active_ingredients", "stock_quantity", "short_composition1")):
        return load_pharmacy_csv(path, course)

    out = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        cols = {(c or "").strip().lower(): c for c in (reader.fieldnames or [])}
        q_col = next((cols[k] for k in ("question", "questions", "q") if k in cols), None)
        a_col = next((cols[k] for k in ("answer", "answers", "a") if k in cols), None)
        chap_col = cols.get("chapter")
        topic_col = cols.get("topic")
        pages_col = cols.get("source_pages")

        if not (q_col and a_col):
            names = reader.fieldnames or []
            if len(names) < 2:
                print(f"  [skip] {path.name}: needs question/answer or drug columns")
                return []
            q_col, a_col = names[0], names[1]

        n = 0
        for row_no, row in enumerate(reader, start=1):
            q = (row.get(q_col) or "").strip()
            a = (row.get(a_col) or "").strip()
            if not q and not a:
                continue
            n += 1
            chap = (row.get(chap_col) or "").strip() if chap_col else None
            topic = (row.get(topic_col) or "").strip() if topic_col else None
            src_pages = (row.get(pages_col) or "").strip() if pages_col else None

            header_bits = []
            if chap:
                header_bits.append(f"Chapter: {chap}")
            if topic:
                header_bits.append(f"Topic: {topic}")
            if src_pages:
                header_bits.append(f"Pages: {src_pages}")

            prefix = (" | ".join(header_bits) + "\n") if header_bits else ""
            out.append({
                "text": f"{prefix}Question: {q}\nAnswer: {a}",
                "metadata": _meta(course, path, "CSV", "quick_ref", n, row=row_no, chapter=chap),
            })
    return out


def load_docx(path: Path, course: str, size: int, overlap: int) -> list[dict]:
    from docx import Document

    doc = Document(str(path))
    parts = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    chunks = split_text("\n\n".join(parts), size, overlap)
    return [
        {"text": c, "metadata": _meta(course, path, "DOCX", "quick_ref", i)}
        for i, c in enumerate(chunks, start=1)
    ]


def load_txt(path: Path, course: str, size: int, overlap: int) -> list[dict]:
    text = path.read_text(encoding="utf-8", errors="replace")
    chunks = split_text(text, size, overlap)
    return [
        {"text": c, "metadata": _meta(course, path, "TXT", "quick_ref", i)}
        for i, c in enumerate(chunks, start=1)
    ]


def collect_chunks(data_dir: Path, size: int, overlap: int) -> list[dict]:
    chunks: list[dict] = []
    if not data_dir.exists():
        raise SystemExit(f"Data directory does not exist: {data_dir}")

    courses = sorted(p for p in data_dir.iterdir() if p.is_dir())
    if not courses:
        raise SystemExit(f"No folders found in {data_dir}. Expected data/<category_name>/files")

    for course_dir in courses:
        course = course_dir.name
        print(f"\n== Category / Course: {course}")
        for path in sorted(course_dir.rglob("*")):
            ext = path.suffix.lower()
            if not path.is_file() or ext not in SUPPORTED or path.name.startswith("~$") or path.name.startswith("README"):
                continue
            if ext == ".pdf":
                items = load_pdf_book(path, course, size, overlap)
            elif ext == ".csv":
                items = load_csv(path, course)
            elif ext == ".docx":
                items = load_docx(path, course, size, overlap)
            else:
                items = load_txt(path, course, size, overlap)
            tier_label = "PRIMARY_BOOK" if ext in PRIMARY_EXTS else "QUICK_REF"
            print(f"  [{tier_label:12s}] {path.name:40s} -> {len(items)} chunks")
            chunks.extend(items)

    for i, c in enumerate(chunks):
        c["id"] = i
    return chunks


def build_index(chunk_size: int, chunk_overlap: int) -> None:
    import faiss
    import numpy as np
    from sentence_transformers import SentenceTransformer

    chunks = collect_chunks(config.DATA_DIR, chunk_size, chunk_overlap)
    if not chunks:
        raise SystemExit("No chunks produced. Put your CSV/PDF files inside data/<folder_name>/")
    print(f"\nTotal chunks: {len(chunks)}")

    print(f"Loading embedding model: {config.EMBED_MODEL}")
    model = SentenceTransformer(config.EMBED_MODEL)
    emb = model.encode(
        [c["text"] for c in chunks],
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)

    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb)

    config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(config.INDEX_PATH))
    payload = {
        "embed_model": config.EMBED_MODEL,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "chunks": chunks,
    }
    config.CHUNKS_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved index    -> {config.INDEX_PATH}")
    print(f"Saved metadata -> {config.CHUNKS_PATH}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Build FAISS index for the Pharmacy Corrective RAG system")
    ap.add_argument("--chunk-size", type=int, default=config.CHUNK_SIZE)
    ap.add_argument("--chunk-overlap", type=int, default=config.CHUNK_OVERLAP)
    args = ap.parse_args()
    build_index(args.chunk_size, args.chunk_overlap)
