import os
import re
import time
import streamlit as st

import config
from rag_engine import LLMError, RAGEngine

st.set_page_config(
    page_title="Pharmacy Corrective RAG Assistant",
    page_icon="💊",
    layout="wide",
)

SOURCE_MODE_MAP = {
    "الكل (كتب + جداول أدوية)": None,
    "الكتب فقط (PDF)": "primary_book",
    "بيانات الأدوية والمراجع السريعة (CSV/DOCX/TXT)": "quick_ref",
}

LANG_MODE_MAP = {
    "تلقائي (Auto)": None,
    "العربية": "ar",
    "English": "en",
}

QUICK_PHARMACY_PROMPTS = [
    ("💊 بديل متوفر", "لو الدواء ده غير متوفر أو رصيده 0 هات البديل المتوفر بنفس المادة الفعالة:"),
    ("💰 السعر والرصيد", "ما هو سعر الدواء والكمية المتوفرة في المخزون وحالة التوفر:"),
    ("🔤 تصحيح الاسم", "ابحث عن الدواء التالي مع تصحيح أي خطأ إملائي وعرض المادة الفعالة:"),
    ("🌐 English Check", "Check availability, price, stock quantity, and active-ingredient alternatives for:"),
]


def get_secret_or_env(key: str, default: str = "") -> str:
    try:
        if key in st.secrets:
            val = str(st.secrets[key]).strip()
            if val:
                return val
    except Exception:
        pass
    return os.getenv(key, default).strip()


def sync_runtime_config() -> None:
    provider = get_secret_or_env("LLM_PROVIDER", config.LLM_PROVIDER)
    if provider:
        config.LLM_PROVIDER = provider.lower()

    gemini_key = get_secret_or_env("GEMINI_API_KEY", config.GEMINI_API_KEY)
    if gemini_key:
        config.GEMINI_API_KEY = gemini_key

    gemini_model = get_secret_or_env("GEMINI_MODEL", config.GEMINI_MODEL)
    if gemini_model:
        config.GEMINI_MODEL = gemini_model

    hf_token = get_secret_or_env("HF_TOKEN", config.HF_TOKEN)
    if hf_token:
        config.HF_TOKEN = hf_token

    hf_model = get_secret_or_env("HF_MODEL", config.HF_MODEL)
    if hf_model:
        config.HF_MODEL = hf_model


@st.cache_resource(show_spinner="جاري تحميل فهرس الصيدلية ومحرك Corrective RAG...")
def load_engine() -> RAGEngine:
    sync_runtime_config()
    return RAGEngine()


def get_active_model_label() -> str:
    provider = (config.LLM_PROVIDER or "").strip().lower()
    if provider == "gemini":
        return f"Gemini • {config.GEMINI_MODEL}"
    if provider == "huggingface":
        return f"Hugging Face • {config.HF_MODEL}"
    return f"Ollama • {config.OLLAMA_MODEL}"


def detect_direction(text: str) -> str:
    if not text:
        return "rtl"
    ar_count = len(re.findall(r"[\u0600-\u06FF]", text))
    en_count = len(re.findall(r"[A-Za-z]", text))
    return "ltr" if en_count > ar_count else "rtl"


def render_message(content: str) -> None:
    direction = detect_direction(content)
    align = "left" if direction == "ltr" else "right"
    st.markdown(
        f"<div dir='{direction}' style='text-align:{align}; line-height:1.75;'>",
        unsafe_allow_html=True,
    )
    st.markdown(content)
    st.markdown("</div>", unsafe_allow_html=True)


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            max-width: 1140px;
            padding-top: 1.3rem;
            padding-bottom: 2.5rem;
        }
        .pharmacy-hero {
            background: linear-gradient(135deg, #0f294a 0%, #1d4ed8 58%, #2563eb 100%);
            color: #ffffff;
            padding: 22px 26px;
            border-radius: 16px;
            margin-bottom: 16px;
            box-shadow: 0 10px 24px rgba(29, 78, 216, 0.16);
        }
        .pharmacy-hero h2, .pharmacy-hero p, .pharmacy-hero span {
            color: #ffffff;
        }
        .badges-row {
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            margin-top: 12px;
        }
        .badge-pill {
            background: rgba(255, 255, 255, 0.16);
            border: 1px solid rgba(255, 255, 255, 0.28);
            border-radius: 999px;
            padding: 4px 12px;
            font-size: 13px;
            font-weight: 600;
        }
        .metric-card {
            background: #f8fafc;
            border: 1px solid #dbeafe;
            border-radius: 12px;
            padding: 12px 14px;
            text-align: center;
        }
        .metric-title {
            font-size: 12px;
            color: #475569;
            margin-bottom: 4px;
        }
        .metric-num {
            font-size: 18px;
            font-weight: 700;
            color: #0f294a;
        }
        div[data-testid="stChatMessage"] {
            border-radius: 14px;
            border: 1px solid #dbeafe;
            padding: 8px 14px;
            margin-bottom: 10px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def apply_quick_prompt(prefix: str) -> None:
    current = (st.session_state.get("draft_input") or "").strip()
    if not current:
        st.session_state["draft_input"] = f"{prefix} "
    elif not current.startswith(prefix):
        st.session_state["draft_input"] = f"{prefix} {current}"


def render_evidence_panel(selected_category: str, chunks: list[dict], elapsed: float) -> None:
    cat_label = "جميع الأقسام" if selected_category == "All Categories" else selected_category
    cited_count = sum(1 for c in chunks if c.get("cited"))
    top_score = chunks[0].get("score", 0.0) if chunks else 0.0

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            f"<div class='metric-card'><div class='metric-title'>السجلات المستشهد بها</div><div class='metric-num'>{cited_count} / {len(chunks)}</div></div>",
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"<div class='metric-card'><div class='metric-title'>أعلى درجة تطابق</div><div class='metric-num'>{top_score:.3f}</div></div>",
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"<div class='metric-card'><div class='metric-title'>زمن الاستجابة</div><div class='metric-num'>{elapsed:.2f}s</div></div>",
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)
    if not chunks:
        st.info(f"القسم الحالي: **{cat_label}** — اكتب اسم دواء أو استفساراً لعرض سجلات الأدوية والبدائل المسترجعة.")
        return

    for ch in chunks:
        meta = ch.get("metadata", {})
        tier = meta.get("source_tier", "quick_ref")
        tier_label = "📘 كتاب مرجعي (PDF)" if tier == "primary_book" else f"💊 سجل دواء / مرجع ({meta.get('file_type', '')})"
        cite_label = "✅ مستشهد به" if ch.get("cited") else "▫️ مرشح داعم"

        loc_parts = []
        if meta.get("page_number"):
            loc_parts.append(f"صفحة {meta['page_number']}")
        if meta.get("row_number"):
            loc_parts.append(f"صف {meta['row_number']}")
        if meta.get("chunk_number"):
            loc_parts.append(f"مقطع {meta['chunk_number']}")
        loc_str = " • ".join(loc_parts) if loc_parts else "-"

        title = f"[{ch['rank']}] {tier_label} — {cite_label} | {meta.get('file_name', '-')} ({loc_str}) | Score: {ch.get('score', 0)}"
        with st.expander(title, expanded=bool(ch.get("cited"))):
            st.caption(f"القسم: `{meta.get('course', '-')}` | Effective Score: `{ch.get('effective_score', 0)}`")
            st.text(ch.get("text", ""))


def main() -> None:
    inject_styles()
    sync_runtime_config()

    try:
        engine = load_engine()
    except Exception as e:
        st.error(f"تعذر تحميل فهرس الصيدلية: {e}")
        st.info("تأكد من وجود ملفات `faiss.index` و `chunks.json` داخل مجلد `index/` أو نفّذ `python prepare_pharmacy_data.py` ثم `python ingest.py`.")
        return

    for key, default_val in [
        ("messages", []),
        ("last_chunks", []),
        ("last_elapsed", 0.0),
        ("last_category", "All Categories"),
        ("draft_input", ""),
    ]:
        if key not in st.session_state:
            st.session_state[key] = default_val

    category_choices = ["All Categories"] + engine.courses
    model_label = get_active_model_label()
    total_chunks = engine.index.ntotal
    total_categories = len(engine.courses)

    st.markdown(
        f"""
        <div class="pharmacy-hero">
            <h2 style="margin:0 0 6px 0; font-size:24px; font-weight:800;">
                💊 Pharmacy Corrective RAG Assistant
            </h2>
            <p style="margin:0; font-size:14px; opacity:0.95;">
                فحص توفر الأدوية والرصيد وتصحيح الأخطاء الإملائية وترشيح البدائل المتوفرة بنفس المواد الفعالة بالعربية والإنجليزية
            </p>
            <div class="badges-row">
                <span class="badge-pill">🗂️ الأقسام: {total_categories}</span>
                <span class="badge-pill">💊 السجلات المفهرسة: {total_chunks}</span>
                <span class="badge-pill">⚡ النموذج: {model_label}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_cat, col_src, col_lang, col_k = st.columns([2, 2, 1.6, 1])
    with col_cat:
        selected_category = st.selectbox("القسم", options=category_choices, index=0)
    with col_src:
        selected_source_label = st.selectbox("نوع المصادر", options=list(SOURCE_MODE_MAP.keys()), index=0)
    with col_lang:
        selected_lang_label = st.selectbox("لغة الإجابة", options=list(LANG_MODE_MAP.keys()), index=0)
    with col_k:
        top_k = st.slider("Top-K", min_value=1, max_value=10, value=config.DEFAULT_TOP_K, step=1)

    qp_cols = st.columns(len(QUICK_PHARMACY_PROMPTS))
    for idx, (btn_label, prefix_text) in enumerate(QUICK_PHARMACY_PROMPTS):
        with qp_cols[idx]:
            st.button(
                btn_label,
                key=f"pharm_qp_{idx}",
                use_container_width=True,
                on_click=apply_quick_prompt,
                args=(prefix_text,),
            )

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            render_message(msg["content"])

    with st.form("pharmacy_chat_form", clear_on_submit=True):
        in_col, send_col, clr_col = st.columns([6, 1, 1])
        with in_col:
            user_q = st.text_input(
                "سؤالك",
                key="draft_input",
                placeholder="اكتب اسم الدواء أو سؤالك عن التوفر والبدائل (عربي أو إنجليزي)...",
                label_visibility="collapsed",
            )
        with send_col:
            submitted = st.form_submit_button("إرسال", type="primary", use_container_width=True)
        with clr_col:
            cleared = st.form_submit_button("مسح", use_container_width=True)

    if cleared:
        st.session_state.messages = []
        st.session_state.last_chunks = []
        st.session_state.last_elapsed = 0.0
        st.session_state.last_category = selected_category
        st.session_state.draft_input = ""
        st.rerun()

    if submitted:
        q = (user_q or "").strip()
        if len(q) < 2:
            st.warning("من فضلك اكتب اسم الدواء أو سؤالك بوضوح.")
        else:
            category_filter = None if selected_category == "All Categories" else selected_category
            src_filter = SOURCE_MODE_MAP.get(selected_source_label)
            lang_param = LANG_MODE_MAP.get(selected_lang_label)

            t0 = time.perf_counter()
            try:
                res = engine.answer(
                    question=q,
                    course=category_filter,
                    top_k=int(top_k),
                    source_filter=src_filter,
                    lang=lang_param,
                )
                elapsed = time.perf_counter() - t0
                answer_text = res.get("answer", "")
                chunks = res.get("chunks", [])
            except LLMError as e:
                elapsed = time.perf_counter() - t0
                answer_text = f"⚠️ تعذر الاتصال بالنموذج ({config.LLM_PROVIDER}):\n{e}"
                chunks = []
            except Exception as e:
                elapsed = time.perf_counter() - t0
                answer_text = f"⚠️ حدث خطأ غير متوقع:\n{e}"
                chunks = []

            st.session_state.messages.append({"role": "user", "content": q})
            st.session_state.messages.append({"role": "assistant", "content": answer_text})
            st.session_state.last_chunks = chunks
            st.session_state.last_elapsed = elapsed
            st.session_state.last_category = selected_category
            st.rerun()

    st.markdown("### 🧾 سجلات الأدوية والمصادر المسترجعة")
    render_evidence_panel(
        st.session_state.last_category,
        st.session_state.last_chunks,
        st.session_state.last_elapsed,
    )


if __name__ == "__main__":
    main()
