"""
rag_engine.py - محرك Corrective RAG للصيدليات (متعدد اللغات عربي / إنجليزي):
  1. تصحيح الأخطاء الإملائية في اسم الدواء وتحويل السؤال العربي إلى مصطلحات بحث إنجليزية (Cross-Lingual Query Correction)
  2. البحث الهجين (FAISS Semantic Search + Keyword/Composition Fallback)
  3. بوابة تقييم (Grader) لفحص التوفر في السوق (Is Discontinued) والكمية في الصيدلية (Stock Quantity)
  4. استخراج البدائل المتوفرة التي تحمل نفس المواد المركبة (Active Ingredients) تلقائياً عند نفاد الدواء الأساسي
  5. توليد الإجابة مقيّدة بالمصادر (Citations) مع دعم Gemini API / Hugging Face / Ollama
"""
import json
import re
import time
from typing import Optional

import faiss
import numpy as np
import requests
from sentence_transformers import SentenceTransformer

import config

NO_ANSWER_EN = "I couldn't find the requested medicine or a matching active-ingredient alternative in the provided pharmacy data."
NO_ANSWER_AR = "لم أتمكن من العثور على الدواء المطلوب أو بديل بنفس المواد المركبة في بيانات الصيدلية المتاحة."
NO_ANSWER = NO_ANSWER_EN


class LLMError(RuntimeError):
    pass


class RAGEngine:
    def __init__(self) -> None:
        if not config.INDEX_PATH.exists() or not config.CHUNKS_PATH.exists():
            raise FileNotFoundError("Index not found. Run `python ingest.py` first.")
        self.index = faiss.read_index(str(config.INDEX_PATH))
        payload = json.loads(config.CHUNKS_PATH.read_text(encoding="utf-8"))
        self.chunks: list[dict] = payload["chunks"]
        self.embedder = SentenceTransformer(payload["embed_model"])
        self.courses = sorted({c["metadata"]["course"] for c in self.chunks})

        self._hf_client = None
        if config.LLM_PROVIDER == "huggingface":
            self._init_hf_client()

    def _init_hf_client(self) -> None:
        try:
            from huggingface_hub import InferenceClient
        except ImportError as e:
            raise LLMError("Install huggingface_hub: `pip install huggingface-hub`") from e
        self._hf_client = InferenceClient(
            model=config.HF_MODEL,
            token=config.HF_TOKEN or None,
            timeout=config.HF_TIMEOUT,
        )

    @staticmethod
    def _detect_lang(text: str, preferred_lang: Optional[str] = None) -> str:
        if preferred_lang in ("ar", "en"):
            return preferred_lang
        if config.DEFAULT_LANG in ("ar", "en"):
            return config.DEFAULT_LANG
        return "ar" if re.search(r"[\u0600-\u06FF]", text or "") else "en"

    def _search_raw(
        self,
        query: str,
        course: Optional[str] = None,
        top_k: int = config.DEFAULT_TOP_K,
        source_filter: Optional[str] = None,
    ) -> list[dict]:
        q = self.embedder.encode(
            [query], normalize_embeddings=True, convert_to_numpy=True
        ).astype(np.float32)
        total = self.index.ntotal
        if total == 0:
            return []

        scores, ids = self.index.search(q, total)
        q_tokens = [t.lower() for t in re.findall(r"[A-Za-z0-9]+", query) if len(t) > 2]

        candidates: list[dict] = []
        for raw_score, idx in zip(scores[0], ids[0]):
            if idx < 0:
                continue
            chunk = self.chunks[idx]
            meta = chunk["metadata"]
            tier = meta.get("source_tier", "quick_ref")

            if course and meta["course"] != course:
                continue
            if source_filter and tier != source_filter:
                continue

            sim_score = float(raw_score)
            text_low = chunk["text"].lower()
            lexical_bonus = 0.03 * sum(1 for tok in q_tokens if tok in text_low)
            boost = config.PRIMARY_BOOK_BOOST if (tier == "primary_book" and not source_filter) else 0.0
            effective_score = sim_score + boost + min(lexical_bonus, 0.15)

            candidates.append({
                "chunk_id": chunk["id"],
                "score": round(sim_score, 4),
                "effective_score": round(effective_score, 4),
                "text": chunk["text"],
                "metadata": meta,
            })

        candidates.sort(key=lambda x: x["effective_score"], reverse=True)
        return candidates[:top_k]

    def _search_by_composition_keywords(
        self,
        ingredients: list[str],
        course: Optional[str] = None,
        source_filter: Optional[str] = None,
        limit: int = 15,
    ) -> list[dict]:
        """بحث مباشر في النصوص عن الأدوية المشتركة في نفس المواد المركبة حتى في الكتالوجات الكبيرة."""
        clean_ings = [i.strip().lower() for i in ingredients if i and len(i.strip()) > 2]
        if not clean_ings:
            return []

        matched: list[dict] = []
        for chunk in self.chunks:
            meta = chunk["metadata"]
            tier = meta.get("source_tier", "quick_ref")
            if course and meta["course"] != course:
                continue
            if source_filter and tier != source_filter:
                continue

            text_low = chunk["text"].lower()
            hits_count = sum(1 for ing in clean_ings if ing in text_low)
            if hits_count > 0:
                matched.append({
                    "chunk_id": chunk["id"],
                    "score": round(0.50 + 0.1 * hits_count, 4),
                    "effective_score": round(0.50 + 0.1 * hits_count, 4),
                    "text": chunk["text"],
                    "metadata": meta,
                })

        matched.sort(key=lambda x: x["effective_score"], reverse=True)
        return matched[:limit]

    def _call_llm_raw(self, system_prompt: str, user_prompt: str, json_mode: bool = False) -> str:
        provider = (config.LLM_PROVIDER or "").strip().lower()
        if provider == "gemini":
            api_key = getattr(config, "GEMINI_API_KEY", "").strip()
            if not api_key:
                raise LLMError(
                    "GEMINI_API_KEY is not set. Create a free API key at https://aistudio.google.com/api-keys "
                    "and set environment variable GEMINI_API_KEY."
                )
            model = getattr(config, "GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
            base_url = getattr(config, "GEMINI_API_BASE", "https://generativelanguage.googleapis.com/v1beta").rstrip("/")
            url = f"{base_url}/models/{model}:generateContent?key={api_key}"
            gen_cfg = {
                "temperature": 0.1,
                "maxOutputTokens": getattr(config, "HF_MAX_TOKENS", 700),
            }
            if json_mode:
                gen_cfg["responseMimeType"] = "application/json"
            payload = {
                "system_instruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                "generationConfig": gen_cfg,
            }
            for attempt in range(3):
                try:
                    r = requests.post(url, json=payload, timeout=getattr(config, "HF_TIMEOUT", 60))
                    if r.status_code == 429 and attempt < 2:
                        time.sleep(2 * (attempt + 1))
                        continue
                    r.raise_for_status()
                    body = r.json()
                    cands = body.get("candidates", [])
                    if not cands:
                        return ""
                    parts = cands[0].get("content", {}).get("parts", [])
                    return "".join(p.get("text", "") for p in parts if "text" in p).strip()
                except requests.ConnectionError as e:
                    if attempt < 2:
                        time.sleep(2)
                        continue
                    raise LLMError(f"Cannot reach Gemini API: {e}") from e
                except requests.HTTPError as e:
                    err_text = e.response.text if e.response is not None else str(e)
                    raise LLMError(f"Gemini API error ({model}): {err_text}") from e
            return ""

        if provider == "huggingface":
            if not config.HF_TOKEN:
                raise LLMError("HF_TOKEN is not set.")
            if self._hf_client is None:
                self._init_hf_client()
            resp = self._hf_client.chat_completion(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                max_tokens=config.HF_MAX_TOKENS,
                temperature=0.1,
            )
            return resp.choices[0].message.content.strip()

        if provider == "ollama":
            r = requests.post(
                f"{config.OLLAMA_URL}/api/chat",
                json={
                    "model": config.OLLAMA_MODEL,
                    "stream": False,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "options": {"temperature": 0.1, "num_ctx": config.OLLAMA_NUM_CTX},
                },
                timeout=config.OLLAMA_TIMEOUT,
            )
            r.raise_for_status()
            return r.json()["message"]["content"].strip()

        raise LLMError(f"Unsupported LLM_PROVIDER: '{config.LLM_PROVIDER}'")

    def _correct_query(self, question: str, sample_drugs: list[str]) -> dict:
        sys_p = (
            "You are a Corrective RAG query analyzer for a bilingual (Arabic/English) pharmacy system. "
            "The medicine catalog is in English, while queries may be in Arabic or English. Output valid JSON only."
        )
        usr_p = f"""
Pharmacist query: "{question}"
Sample drug names in English catalog: {json.dumps(sample_drugs[:80], ensure_ascii=False)}

Tasks:
1. Understand the query even if written in Arabic (e.g. Arabic transliteration of drug names or ingredients).
2. Fix any spelling typos in the drug name and map it to the closest matching English drug name(s).
3. Extract or infer the target English active ingredients / composition (without dosages if needed for broader matching, e.g. ["Amoxicillin", "Clavulanic Acid"]).
4. Provide clean English search terms (`english_search_terms`) for searching both the drug name and active-ingredient alternatives.

Return JSON only:
{{
  "corrected_query": "...",
  "spelling_fixed": true,
  "active_ingredients": ["..."],
  "english_search_terms": ["...", "..."],
  "search_queries": ["...", "..."]
}}
"""
        raw = self._call_llm_raw(sys_p, usr_p, json_mode=True)
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except Exception:
                pass
        return {
            "corrected_query": question,
            "spelling_fixed": False,
            "active_ingredients": [],
            "english_search_terms": [question],
            "search_queries": [question],
        }

    def _grade_and_select_chunks(self, question: str, plan: dict, pool: list[dict], top_k: int) -> dict:
        compact = [{"id": c["chunk_id"], "text": c["text"]} for c in pool[:30]]
        sys_p = "You are a strict Corrective RAG grader for pharmacy inventory and active-ingredient alternatives. Output JSON only."
        usr_p = f"""
Query: "{question}"
Correction plan: {json.dumps(plan, ensure_ascii=False)}
Candidate chunks: {json.dumps(compact, ensure_ascii=False)}

Rules:
- Check if the primary requested drug exists and is available (Stock Quantity > 0 and Is Discontinued is False).
- If the primary drug is missing, discontinued (Is Discontinued == True), or Stock Quantity == 0 (or less than requested), include the primary drug chunk (if found) so we can report its 0 stock/discontinued status, AND select chunks of OTHER drugs that share the EXACT SAME Active Ingredients / Composition and have Stock Quantity > 0 and Is Discontinued == False.
- Select up to {top_k} most relevant chunk IDs.

Return JSON only:
{{
  "has_valid_match": true,
  "primary_available": false,
  "selected_chunk_ids": [1, 2],
  "crag_note": "brief explanation of spelling fix, stock/market availability status, or active-ingredient alternatives"
}}
"""
        raw = self._call_llm_raw(sys_p, usr_p, json_mode=True)
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except Exception:
                pass
        return {
            "has_valid_match": len(pool) > 0,
            "primary_available": False,
            "selected_chunk_ids": [c["chunk_id"] for c in pool[:top_k]],
            "crag_note": "",
        }

    def answer(
        self,
        question: str,
        course: Optional[str] = None,
        top_k: int = config.DEFAULT_TOP_K,
        source_filter: Optional[str] = None,
        lang: Optional[str] = None,
    ) -> dict:
        out_lang = self._detect_lang(question, lang)
        no_ans = NO_ANSWER_AR if out_lang == "ar" else NO_ANSWER_EN

        sample_drugs = []
        for c in self.chunks:
            m = re.search(r"Drug Name:\s*(.+)", c["text"])
            if m:
                sample_drugs.append(m.group(1).strip())

        plan = self._correct_query(question, sample_drugs)
        search_terms = [question]
        if plan.get("corrected_query"):
            search_terms.append(plan["corrected_query"])
        search_terms.extend(plan.get("english_search_terms") or [])
        search_terms.extend(plan.get("search_queries") or [])
        search_terms.extend(plan.get("active_ingredients") or [])

        merged_map: dict[int, dict] = {}
        for term in search_terms:
            if not term or not str(term).strip():
                continue
            for hit in self._search_raw(str(term).strip(), course=course, top_k=max(top_k, 8), source_filter=source_filter):
                cid = hit["chunk_id"]
                if cid not in merged_map or hit["effective_score"] > merged_map[cid]["effective_score"]:
                    merged_map[cid] = hit

        # استخراج المواد المركبة من أفضل السجلات المسترجعة لتوسيع البحث عن البدائل تلقائياً
        discovered_ingredients = list(plan.get("active_ingredients") or [])
        for h in list(merged_map.values())[:4]:
            m_comp = re.search(r"Active Ingredients / Composition:\s*(.+)", h["text"])
            if m_comp:
                comp_str = m_comp.group(1).strip()
                if comp_str and comp_str.lower() != "not specified":
                    for part in re.split(r"[+,/]", comp_str):
                        clean_part = re.sub(r"\(.*?\)", "", part).strip()
                        if clean_part and clean_part not in discovered_ingredients:
                            discovered_ingredients.append(clean_part)

        for hit in self._search_by_composition_keywords(
            discovered_ingredients, course=course, source_filter=source_filter, limit=15
        ):
            cid = hit["chunk_id"]
            if cid not in merged_map:
                merged_map[cid] = hit

        pool = sorted(merged_map.values(), key=lambda x: x["effective_score"], reverse=True)
        max_raw_score = max((h["score"] for h in pool), default=0.0)
        if not pool or max_raw_score < config.MIN_SCORE:
            for h in pool[:top_k]:
                h["cited"] = False
            return {"answer": no_ans, "chunks": pool[:top_k]}

        grading = self._grade_and_select_chunks(question, plan, pool, top_k)
        if not grading.get("has_valid_match"):
            for h in pool[:top_k]:
                h["cited"] = False
            return {"answer": no_ans, "chunks": pool[:top_k]}

        by_id = {h["chunk_id"]: h for h in pool}
        selected_hits: list[dict] = []
        for cid in grading.get("selected_chunk_ids") or []:
            if cid in by_id and cid not in {x["chunk_id"] for x in selected_hits}:
                selected_hits.append(by_id[cid])
        if not selected_hits:
            selected_hits = pool[:top_k]

        for rank_idx, h in enumerate(selected_hits, start=1):
            h["rank"] = rank_idx

        context_blocks = []
        for h in selected_hits:
            m = h["metadata"]
            loc = f"row {m['row_number']}" if m.get("row_number") else f"chunk {m['chunk_number']}"
            context_blocks.append(f"[{h['rank']}] ({m['file_name']} | {loc})\n{h['text']}")
        context_str = "\n\n".join(context_blocks)

        lang_instruction = (
            "Write the entire explanation in clear Arabic, while keeping exact English Drug Names and Active Ingredients / Composition from the context."
            if out_lang == "ar"
            else "Write the entire answer in clear English."
        )
        system_prompt = f"""You are a Corrective RAG pharmacy assistant.
Answer ONLY using the provided context chunks. Never invent prices, stock quantities, drug names, or active ingredients.

Rules:
1. {lang_instruction}
2. If a spelling typo or Arabic-to-English drug name mapping occurred, state the matched English drug name clearly.
3. If the primary drug has Stock Quantity == 0 or Is Discontinued == True or is missing, clearly state its status (out of stock / discontinued in market), and list ONLY available alternatives (Stock Quantity > 0 and Is Discontinued == False) from the context that share the EXACT SAME Active Ingredients / Composition.
4. Always show Price, Stock Quantity, and Active Ingredients from the context, and cite chunk numbers like [1] or [1][2] after each fact.
5. Add a brief note to verify with a licensed pharmacist before dispensing."""

        user_prompt = (
            f"CRAG Note: {grading.get('crag_note', '')}\n"
            f"Context:\n{context_str}\n\n"
            f"Question: {question}\n\nAnswer:"
        )
        answer_text = self._call_llm_raw(system_prompt, user_prompt, json_mode=False) or no_ans
        cited = {int(n) for n in re.findall(r"\[(\d+)\]", answer_text)}
        for h in selected_hits:
            h["cited"] = h["rank"] in cited

        return {"answer": answer_text, "chunks": selected_hits}
