"""
prepare_pharmacy_data.py - تجهيز بيانات الأدوية وإضافة عمود الكمية في المخزون (stock_quantity):
  1. أي دواء غير متوفر في السوق (is_discontinued == True أو ما يعادلها) -> stock_quantity = 0
  2. نسبة عشوائية (Random) من الأدوية المتاحة في السوق تُضبط على stock_quantity = 0 (نفد من الصيدلية لاختبار البدائل)
  3. باقي الأدوية تأخذ أرقام كميات متفاوتة (مثلاً من 1 إلى 30 علبة)
  4. يولّد أيضاً ملف أسئلة اختبار متعدد اللغات (عربي / إنجليزي) بصيغة Excel.

الاستخدام:
    python prepare_pharmacy_data.py --input raw_medicines.csv --output data/pharmacy/pharmacy_drugs.csv --max-rows 2000
    (أو بدون --input لتوليد عينة تجريبية جاهزة فوراً)
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def _is_discontinued_flag(val) -> bool:
    if pd.isna(val):
        return False
    s = str(val).strip().lower()
    return s in ("true", "1", "yes", "y", "discontinued", "unavailable", "out_of_stock")


def process_pharmacy_dataset(
    input_csv: str | Path | None,
    output_csv: str | Path,
    max_rows: int | None = None,
    zero_ratio: float = 0.25,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed=seed)

    if input_csv and Path(input_csv).exists():
        df = pd.read_csv(input_csv)
        if max_rows and max_rows > 0:
            df = df.head(max_rows).copy()

        cols_low = {c.strip().lower(): c for c in df.columns}
        name_col = next((cols_low[k] for k in ("drug_name", "name", "medicine_name") if k in cols_low), None)
        if not name_col:
            raise ValueError(f"لم يتم العثور على عمود اسم الدواء في الملف. الأعمدة الموجودة: {list(df.columns)}")

        # دمج أعمدة المواد المركبة (مثل short_composition1 و short_composition2 في بيانات الهند)
        c1 = cols_low.get("short_composition1")
        c2 = cols_low.get("short_composition2")
        comp_col = next((cols_low[k] for k in ("active_ingredients", "composition", "salt_composition") if k in cols_low), None)

        if c1 or c2:
            part1 = df[c1].fillna("").astype(str).str.strip() if c1 else ""
            part2 = df[c2].fillna("").astype(str).str.strip() if c2 else ""
            active_ing = (part1 + " + " + part2).str.strip(" +")
        elif comp_col:
            active_ing = df[comp_col].fillna("").astype(str).str.strip()
        else:
            active_ing = pd.Series(["Not specified"] * len(df), index=df.index)

        price_col = next((cols_low[k] for k in ("price", "price(₹)", "price_egp") if k in cols_low), None)
        disc_col = cols_low.get("is_discontinued")
        mfr_col = next((cols_low[k] for k in ("manufacturer_name", "manufacturer", "company") if k in cols_low), None)

        clean_df = pd.DataFrame({
            "drug_name": df[name_col].fillna("").astype(str).str.strip(),
            "active_ingredients": active_ing.replace("", "Not specified"),
            "price": df[price_col].fillna("Not specified").astype(str).str.strip() if price_col else "Not specified",
            "is_discontinued": df[disc_col].apply(_is_discontinued_flag) if disc_col else False,
            "manufacturer_name": df[mfr_col].fillna("Not specified").astype(str).str.strip() if mfr_col else "Not specified",
        })
        clean_df = clean_df[clean_df["drug_name"] != ""].reset_index(drop=True)
    else:
        # بيانات تجريبية شاملة في حال عدم تمرير ملف خارجي بعد
        clean_df = pd.DataFrame([
            {"drug_name": "Augmentin 1g Tablet", "active_ingredients": "Amoxicillin (875mg) + Clavulanic Acid (125mg)", "price": "145 EGP", "is_discontinued": False, "manufacturer_name": "GSK"},
            {"drug_name": "Curam 1g Tablet", "active_ingredients": "Amoxicillin (875mg) + Clavulanic Acid (125mg)", "price": "135 EGP", "is_discontinued": False, "manufacturer_name": "Sandoz"},
            {"drug_name": "Hibiotic 1g Tablet", "active_ingredients": "Amoxicillin (875mg) + Clavulanic Acid (125mg)", "price": "140 EGP", "is_discontinued": False, "manufacturer_name": "Amoun"},
            {"drug_name": "Megamox 1g Tablet", "active_ingredients": "Amoxicillin (875mg) + Clavulanic Acid (125mg)", "price": "138 EGP", "is_discontinued": True, "manufacturer_name": "Jazeera"},
            {"drug_name": "Panadol Advance 500mg", "active_ingredients": "Paracetamol (500mg)", "price": "45 EGP", "is_discontinued": False, "manufacturer_name": "Haleon"},
            {"drug_name": "Paramol 500mg", "active_ingredients": "Paracetamol (500mg)", "price": "32 EGP", "is_discontinued": False, "manufacturer_name": "Misr Pharma"},
            {"drug_name": "Abimol 500mg", "active_ingredients": "Paracetamol (500mg)", "price": "35 EGP", "is_discontinued": False, "manufacturer_name": "Eva Pharma"},
            {"drug_name": "Nexium 40mg Tablet", "active_ingredients": "Esomeprazole (40mg)", "price": "210 EGP", "is_discontinued": False, "manufacturer_name": "AstraZeneca"},
            {"drug_name": "Ezo 40mg Capsule", "active_ingredients": "Esomeprazole (40mg)", "price": "165 EGP", "is_discontinued": False, "manufacturer_name": "Alkan Pharma"},
            {"drug_name": "Controloc 40mg Tablet", "active_ingredients": "Pantoprazole (40mg)", "price": "185 EGP", "is_discontinued": False, "manufacturer_name": "Takeda"},
            {"drug_name": "Zurcal 40mg Tablet", "active_ingredients": "Pantoprazole (40mg)", "price": "130 EGP", "is_discontinued": False, "manufacturer_name": "Aug Pharma"},
            {"drug_name": "Lipitor 20mg Tablet", "active_ingredients": "Atorvastatin (20mg)", "price": "190 EGP", "is_discontinued": False, "manufacturer_name": "Pfizer"},
            {"drug_name": "Ator 20mg Tablet", "active_ingredients": "Atorvastatin (20mg)", "price": "120 EGP", "is_discontinued": False, "manufacturer_name": "EIPICO"},
            {"drug_name": "DiscontinuedMedX 10mg", "active_ingredients": "TestCompound (10mg)", "price": "80 EGP", "is_discontinued": True, "manufacturer_name": "OldPharma"},
        ])

    # منطق حساب عمود الكمية (stock_quantity):
    # - إذا كان الدواء غير متوفر في السوق (is_discontinued=True) -> الكمية = 0 إجبارياً
    # - نسبة عشوائية (zero_ratio) من الأدوية المتاحة في السوق -> الكمية = 0 (رصيد منتهي بالصيدلية)
    # - باقي الأدوية -> كميات عشوائية موجبة (1 إلى 25)
    quantities = np.zeros(len(clean_df), dtype=int)
    market_available_mask = ~clean_df["is_discontinued"].astype(bool)
    n_avail = int(market_available_mask.sum())

    if n_avail > 0:
        is_zero_random = rng.random(n_avail) < zero_ratio
        random_counts = rng.integers(1, 26, size=n_avail)
        random_counts[is_zero_random] = 0
        quantities[market_available_mask.to_numpy()] = random_counts

    # في حالة العينة المدمجة فقط، نضمن وجود حالتين واضحتين (0 وكمية متاحة) لاختبار البدائل فوراً
    if not (input_csv and Path(input_csv).exists()) and len(clean_df) >= 14:
        quantities[0] = 0   # Augmentin 1g -> 0 لاختبار البديل Curam / Hibiotic
        quantities[1] = 12  # Curam 1g -> متوفر 12
        quantities[2] = 4   # Hibiotic 1g -> متوفر 4
        quantities[3] = 0   # Megamox 1g -> غير متوفر في السوق أصلاً (is_discontinued=True)
        quantities[4] = 20  # Panadol -> متوفر 20
        quantities[5] = 0   # Paramol -> 0
        quantities[6] = 9   # Abimol -> متوفر 9
        quantities[7] = 0   # Nexium -> 0 لاختبار البديل Ezo
        quantities[8] = 7   # Ezo -> متوفر 7

    clean_df["stock_quantity"] = quantities
    clean_df["availability_status"] = np.where(
        clean_df["is_discontinued"],
        "غير متوفر في السوق (Discontinued)",
        np.where(clean_df["stock_quantity"] > 0, "متوفر (In Stock)", "نفد الرصيد (Out of Stock)"),
    )

    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(out_path, index=False, encoding="utf-8-sig")

    print(f"تم حفظ ملف الصيدلية: {out_path}")
    print(f"إجمالي الأدوية: {len(clean_df)}")
    print(f"غير متوفر في السوق (is_discontinued=True -> stock=0): {int(clean_df['is_discontinued'].sum())}")
    print(f"إجمالي الأدوية التي رصيدها 0 (تشمل غير المتوفر بالسوق + الراندوم): {int((clean_df['stock_quantity'] == 0).sum())}")
    print(f"أدوية متوفرة بكميات > 0: {int((clean_df['stock_quantity'] > 0).sum())}")
    return clean_df


def create_multilingual_test_excel(output_xlsx: str | Path = "test_questions.xlsx") -> None:
    rows = [
        {"question_id": 1, "question": "عايز Augmntn 1g ولو مش متوفر هات البديل بنفس المادة الفعالة", "keywords": "Curam, Hibiotic, Amoxicillin, Clavulanic", "course": "pharmacy"},
        {"question_id": 2, "question": "عايز دواء أوجمنتين 1 جرام", "keywords": "Augmentin, Curam, Hibiotic", "course": "pharmacy"},
        {"question_id": 3, "question": "I need Panadool 500mg price and stock quantity", "keywords": "Panadol, 45, 20", "course": "pharmacy"},
        {"question_id": 4, "question": "Nexim 40mg is out of stock, give me an available alternative with same active ingredients", "keywords": "Ezo 40mg, Esomeprazole, 165, 7", "course": "pharmacy"},
        {"question_id": 5, "question": "هل Megamox 1g متوفر في السوق؟ ولو لأ إيه البديل المتاح؟", "keywords": "Curam, Hibiotic, Amoxicillin", "course": "pharmacy"},
        {"question_id": 6, "question": "هل دواء UnknownMedicine999 موجود؟", "keywords": "", "course": "pharmacy"},
    ]
    pd.DataFrame(rows).to_excel(output_xlsx, index=False)
    print(f"تم إنشاء ملف أسئلة الاختبار متعدد اللغات: {output_xlsx}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Prepare pharmacy dataset with stock quantities and zero-stock alternatives")
    ap.add_argument("--input", default=None, help="مسار ملف CSV الأصلي للأدوية (اختياري)")
    ap.add_argument("--output", default="data/pharmacy/pharmacy_drugs.csv", help="مسار ملف CSV الناتج داخل data/pharmacy/")
    ap.add_argument("--max-rows", type=int, default=None, help="عدد الصفوف المراد أخذها من الملف الكبير (اختياري)")
    ap.add_argument("--zero-ratio", type=float, default=0.25, help="نسبة الأدوية العشوائية التي رصيدها 0 (افتراضي 0.25)")
    ap.add_argument("--seed", type=int, default=42, help="بذرة العشوائية (Random Seed)")
    args = ap.parse_args()

    process_pharmacy_dataset(
        input_csv=args.input,
        output_csv=args.output,
        max_rows=args.max_rows,
        zero_ratio=args.zero_ratio,
        seed=args.seed,
    )
    create_multilingual_test_excel("test_questions.xlsx")
