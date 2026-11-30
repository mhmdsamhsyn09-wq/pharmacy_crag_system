# Pharmacy Corrective RAG System (Bilingual Arabic/English + Gemini API)

نظام **Corrective RAG** للصيدليات مبني على نفس هيكل مشروعك السابق، ويدعم:
- **تجهيز البيانات وإضافة الكميات (`prepare_pharmacy_data.py`):**
  - أي دواء غير متوفر في السوق (`is_discontinued=True`) يُضبط رصيده تلقائياً على `0`.
  - نسبة عشوائية (`Random`) من الأدوية المتاحة في السوق تُضبط على `0` (نفد من الصيدلية لاختبار البدائل).
  - باقي الأدوية تأخذ أعداد كميات متفاوتة (`stock_quantity`).
- **التصحيح والبحث باللغة العربية والإنجليزية (`rag_engine.py`):**
  - تصحيح الأخطاء الإملائية في أسماء الأدوية وتحويل السؤال العربي إلى مصطلحات بحث إنجليزية.
  - استخراج البدائل المتوفرة (`stock_quantity > 0`) التي تشترك في نفس المواد المركبة (`active_ingredients`) تلقائياً عند نفاد الدواء الأساسي.
- **الواجهات والاختبار:**
  - واجهة تفاعلية بـ **Gradio** (`gradio_app.py`) مع اختيار اللغة (`تلقائي / العربية / English`).
  - واجهة خلفية **FastAPI** (`app.py`).
  - اختبار آلي بـ **Excel** (`evaluate_excel.py`).

---

## 1. تثبيت المكتبات
```bash
pip install -r requirements.txt
```

## 2. ضبط مفتاح Gemini API (Google AI Studio)
في Windows PowerShell:
```powershell
$env:LLM_PROVIDER="gemini"
$env:GEMINI_API_KEY="AIzaSy_your_api_key_here"
$env:GEMINI_MODEL="gemini-2.5-flash"
```
في Linux / macOS / Google Colab:
```bash
export LLM_PROVIDER="gemini"
export GEMINI_API_KEY="AIzaSy_your_api_key_here"
export GEMINI_MODEL="gemini-2.5-flash"
```

## 3. تجهيز بيانات الصيدلية وإضافة عمود الكميات (`stock_quantity`)
- **إذا لديك ملف CSV للأدوية** (مثل `A_Z_medicines_dataset_of_India.csv`):
```bash
python prepare_pharmacy_data.py --input A_Z_medicines_dataset_of_India.csv --output data/pharmacy/pharmacy_drugs.csv --max-rows 2000 --zero-ratio 0.25
```
- **أو لتوليد عينة تجريبية جاهزة مع ملف أسئلة اختبار Excel فوراً:**
```bash
python prepare_pharmacy_data.py
```

## 4. بناء فهرس FAISS
```bash
python ingest.py
```

## 5. تشغيل واجهة Gradio
```bash
python gradio_app.py
```
