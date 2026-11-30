"""
gradio_app.py - واجهة شات تفاعلية لنظام Corrective RAG (الصيدلية / متعدد اللغات):
  - محادثة مباشرة مع دعم اختيار اللغة (تلقائي، العربية، English)
  - عرض المصادر والمقاطع المسترجعة وحالة الاستشهاد بها
  - تبويب إضافي لاختبار النظام عبر ملف Excel وتصدير النتائج

التشغيل محليًا مع Gemini API:
  set LLM_PROVIDER=gemini
  set GEMINI_API_KEY=your_key
  python gradio_app.py
"""
import os
import re
import tempfile
from pathlib import Path
from typing import Optional

import gradio as gr

import config
from evaluate_excel import run_excel_evaluation
from rag_engine import LLMError, RAGEngine

engine = RAGEngine()
course_choices = ["All Categories"] + engine.courses
source_mode_map = {
    "الكل (كتب + جداول أدوية)": None,
    "الكتب فقط (PDF)": "primary_book",
    "بيانات الأدوية والمراجع السريعة (CSV/DOCX/TXT)": "quick_ref",
}

lang_choice_map = {
    "تلقائي (Auto)": None,
    "العربية": "ar",
    "English": "en",
}
lang_label_map = {
    None: "تلقائي (Auto)",
    "ar": "العربية",
    "en": "English",
}


def resolve_effective_lang(question: str, selected_lang_label: str) -> str:
    mapped = lang_choice_map.get(selected_lang_label)
    if mapped in ("ar", "en"):
        return mapped
    if config.DEFAULT_LANG in ("ar", "en"):
        return config.DEFAULT_LANG
    return "ar" if re.search(r"[\u0600-\u06FF]", question or "") else "en"


def get_active_model_label() -> str:
    if config.LLM_PROVIDER == "gemini":
        return f"Gemini (`{config.GEMINI_MODEL}`)"
    if config.LLM_PROVIDER == "huggingface":
        return f"Hugging Face (`{config.HF_MODEL}`)"
    return f"Ollama (`{config.OLLAMA_MODEL}`)"


def format_sources_markdown(
    selected_course: str,
    chunks: list[dict],
    lang_mode_label: str = "تلقائي (Auto)",
    effective_lang: Optional[str] = None,
) -> str:
    course_label = "جميع الأقسام" if selected_course == "All Categories" else selected_course
    eff_label = lang_label_map.get(effective_lang, "تلقائي (Auto)") if effective_lang else lang_mode_label

    if not chunks:
        return (
            f"**القسم:** `{course_label}` | **اللغة:** `{lang_mode_label}` (`{eff_label}`) "
            f"— لا توجد مقاطع مسترجعة."
        )

    lines = [
        f"**القسم:** `{course_label}` | **اللغة:** `{lang_mode_label}` (`{eff_label}`) | "
        f"**عدد المقاطع:** `{len(chunks)}`"
    ]
    for ch in chunks:
        meta = ch.get("metadata", {})
        tier = meta.get("source_tier", "quick_ref")
        tier_ar = "📘 مرجع كتاب" if tier == "primary_book" else f"💊 سجل دواء / مرجع ({meta.get('file_type', '')})"
        cited_badge = "✅ مستشهد به" if ch.get("cited") else "▫️ غير مستشهد به"

        loc_parts = []
        if meta.get("page_number"):
            loc_parts.append(f"ص {meta['page_number']}")
        if meta.get("row_number"):
            loc_parts.append(f"صف {meta['row_number']}")
        if meta.get("chunk_number"):
            loc_parts.append(f"مقطع {meta['chunk_number']}")
        loc_str = " • ".join(loc_parts) if loc_parts else "-"

        lines.append(
            f"- **[{ch['rank']}]** {tier_ar} — {cited_badge} | `{meta.get('course', '-')}` | "
            f"`{meta.get('file_name', '-')}` ({loc_str}) — `score: {ch.get('score', 0)}`\n"
            f"  > {ch.get('text', '')}"
        )
    return "\n\n".join(lines)


def chat_rag(
    message: str,
    history: list,
    selected_course: str,
    source_mode: str,
    lang_choice: str,
    top_k: int,
):
    history = list(history or [])
    q = (message or "").strip()
    eff_lang = resolve_effective_lang(q, lang_choice)

    if len(q) < 2:
        prompt_msg = (
            "من فضلك اكتب اسم الدواء أو سؤالك بوضوح."
            if eff_lang == "ar"
            else "Please enter a clear drug name or question."
        )
        history.append({"role": "user", "content": message or ""})
        history.append({"role": "assistant", "content": prompt_msg})
        return history, "", format_sources_markdown(selected_course, [], lang_choice, eff_lang)

    course_filter = None if selected_course == "All Categories" else selected_course
    src_filter = source_mode_map.get(source_mode)
    lang_param = lang_choice_map.get(lang_choice)

    try:
        result = engine.answer(
            question=q,
            course=course_filter,
            top_k=int(top_k),
            source_filter=src_filter,
            lang=lang_param,
        )
        reply = result.get("answer", "")
        chunks = result.get("chunks", [])
    except LLMError as e:
        reply = f"⚠️ تعذر الاتصال بالنموذج ({config.LLM_PROVIDER}):\n{e}"
        chunks = []
    except Exception as e:
        reply = f"⚠️ حدث خطأ غير متوقع:\n{e}"
        chunks = []

    course_tag = "All Categories" if selected_course == "All Categories" else selected_course
    lang_tag = lang_label_map.get(eff_lang, lang_choice)
    assistant_msg = f"**القسم:** `{course_tag}` | **اللغة:** `{lang_tag}`\n\n{reply}"

    history.append({"role": "user", "content": q})
    history.append({"role": "assistant", "content": assistant_msg})
    return history, "", format_sources_markdown(selected_course, chunks, lang_choice, eff_lang)


def clear_chat(selected_course: str, lang_choice: str):
    return [], "", format_sources_markdown(selected_course, [], lang_choice, None)


def run_batch_excel_ui(
    excel_file,
    selected_course: str,
    lang_choice: str,
    top_k: int,
    max_rows: int,
):
    if excel_file is None:
        return "⚠️ من فضلك ارفع ملف Excel (.xlsx) يحتوي على عمود `question` أولًا.", None, None

    course_filter = None if selected_course == "All Categories" else selected_course
    lang_param = lang_choice_map.get(lang_choice)

    orig_answer = engine.answer
    if lang_param in ("ar", "en"):
        def _wrapped_answer(question, course=None, top_k=config.DEFAULT_TOP_K, source_filter=None, lang=None):
            return orig_answer(
                question=question,
                course=course,
                top_k=top_k,
                source_filter=source_filter,
                lang=lang_param,
            )
        engine.answer = _wrapped_answer  # type: ignore[method-assign]

    out_path = Path(tempfile.gettempdir()) / "pharmacy_crag_test_results.xlsx"
    try:
        df_res = run_excel_evaluation(
            engine=engine,
            input_xlsx=excel_file.name,
            output_xlsx=out_path,
            top_k=int(top_k),
            course_override=course_filter,
            max_rows=int(max_rows) if max_rows and max_rows > 0 else None,
        )
    except Exception as e:
        return f"⚠️ فشل الاختبار:\n{e}", None, None
    finally:
        engine.answer = orig_answer  # type: ignore[method-assign]

    total = len(df_res)
    passed = int((df_res["status"] == "Pass").sum()) if total else 0
    avg_score = round(float(df_res["top_score"].mean()), 4) if total else 0.0
    summary = (
        f"**اكتمل الاختبار:** `{total}` سؤال | **اللغة:** `{lang_choice}` | "
        f"**ناجح (Pass):** `{passed}` ({round(100 * passed / total, 1) if total else 0}%) | "
        f"**متوسط Score:** `{avg_score}`"
    )
    preview_cols = [
        c
        for c in ["question_id", "question", "status", "top_score", "primary_book_used", "rag_answer"]
        if c in df_res.columns
    ]
    return summary, df_res[preview_cols], str(out_path)


custom_css = """
.gradio-container {
    max-width: 1050px !important;
    margin: auto !important;
}
#chat-box {
    border-radius: 14px !important;
}
"""

active_model_info = get_active_model_label()

with gr.Blocks(title="Pharmacy Corrective RAG Assistant") as demo:
    gr.Markdown(
        f"### 💊 مساعد الصيدلية الذكي (Corrective RAG)\n"
        f"الوضع الحالي: **{active_model_info}**"
    )

    with gr.Tab("المحادثة"):
        with gr.Row():
            course_dd = gr.Dropdown(
                choices=course_choices,
                value="All Categories",
                label="القسم",
                scale=2,
            )
            source_dd = gr.Dropdown(
                choices=list(source_mode_map.keys()),
                value="الكل (كتب + جداول أدوية)",
                label="المصادر",
                scale=2,
            )
            lang_dd = gr.Dropdown(
                choices=list(lang_choice_map.keys()),
                value="تلقائي (Auto)",
                label="اللغة",
                scale=2,
            )
            top_k_slider = gr.Slider(
                minimum=1,
                maximum=10,
                value=config.DEFAULT_TOP_K,
                step=1,
                label="Top-K",
                scale=1,
            )

        chatbot = gr.Chatbot(
            elem_id="chat-box",
            height=440,
            label="المحادثة",
        )

        with gr.Row():
            msg_input = gr.Textbox(
                placeholder="اكتب اسم الدواء أو سؤالك (عربي أو إنجليزي) واضغط Enter...",
                show_label=False,
                scale=6,
            )
            send_btn = gr.Button("إرسال", variant="primary", scale=1)
            clear_btn = gr.Button("مسح", variant="secondary", scale=1)

        with gr.Accordion("المصادر والمقاطع المسترجعة", open=False):
            sources_md = gr.Markdown(format_sources_markdown("All Categories", [], "تلقائي (Auto)"))

        send_btn.click(
            fn=chat_rag,
            inputs=[msg_input, chatbot, course_dd, source_dd, lang_dd, top_k_slider],
            outputs=[chatbot, msg_input, sources_md],
        )
        msg_input.submit(
            fn=chat_rag,
            inputs=[msg_input, chatbot, course_dd, source_dd, lang_dd, top_k_slider],
            outputs=[chatbot, msg_input, sources_md],
        )
        clear_btn.click(
            fn=clear_chat,
            inputs=[course_dd, lang_dd],
            outputs=[chatbot, msg_input, sources_md],
        )

    with gr.Tab("اختبار Excel"):
        with gr.Row():
            excel_in = gr.File(label="ملف أسئلة الاختبار (.xlsx)", file_types=[".xlsx"])
            with gr.Column():
                eval_course_dd = gr.Dropdown(choices=course_choices, value="All Categories", label="القسم")
                eval_lang_dd = gr.Dropdown(
                    choices=list(lang_choice_map.keys()),
                    value="تلقائي (Auto)",
                    label="اللغة",
                )
                eval_top_k = gr.Slider(1, 10, value=config.DEFAULT_TOP_K, step=1, label="Top-K")
                eval_max_rows = gr.Number(value=10, precision=0, label="عدد الأسئلة (0 = الكل)")
                run_eval_btn = gr.Button("تشغيل الاختبار", variant="primary")

        eval_summary = gr.Markdown()
        eval_table = gr.Dataframe(label="النتائج")
        eval_file_out = gr.File(label="تحميل التقرير (.xlsx)")

        run_eval_btn.click(
            fn=run_batch_excel_ui,
            inputs=[excel_in, eval_course_dd, eval_lang_dd, eval_top_k, eval_max_rows],
            outputs=[eval_summary, eval_table, eval_file_out],
        )


if __name__ == "__main__":
    share_flag = os.getenv("RAG_GRADIO_SHARE", "false").strip().lower() == "true"
    demo.launch(server_name="127.0.0.1", server_port=7860, share=share_flag, css=custom_css)
