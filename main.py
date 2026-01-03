import pandas as pd
import os

# Kendi yazdığımız modüller
from sentence_splitter import metni_cumlelere_ayir
from bert_classifier import bert_ile_siniflandir
from llama_summarizer import llama_ozetleme_calistir  # ✅ TEK GİRİŞ NOKTASI

def main():
    # --- AYARLAR ---
    input_pdf = "/Users/pelinsusaglam/Desktop/tasarim_proje/sozlesme.pdf"
    output_csv = "islenmis_veriler.csv"
    bert_json = "bert_risk_sonuclari.json"
    llama_json = "llama_ozet_sonuc.json"
    # ---------------

    print("-" * 40)
    print(f"🚀 Süreç Başlıyor: {input_pdf}")

    # 1️⃣ PDF → Cümle (SpaCy)
    print("1️⃣ PDF okunuyor ve cümlelere ayrılıyor...")
    cumle_listesi = metni_cumlelere_ayir(input_pdf)

    if not cumle_listesi:
        print("❌ Metin bulunamadı.")
        return

    print(f"✅ {len(cumle_listesi)} cümle bulundu.")

    # 2️⃣ CSV (MEVCUT AKIŞ – DEĞİŞMEDİ)
    print("2️⃣ CSV kaydediliyor...")
    df = pd.DataFrame(cumle_listesi, columns=["Cumle"])
    df.to_csv(output_csv, index=False, encoding="utf-8-sig")
    print(f"💾 CSV: {os.path.abspath(output_csv)}")

    # 3️⃣ BERT → JSON
    print("3️⃣ BERT ile risk analizi yapılıyor...")
    bert_ile_siniflandir(
        cumle_listesi,
        output_json=bert_json
    )
    print(f"📄 BERT JSON: {os.path.abspath(bert_json)}")

    # 4️⃣ LLaMA → Özet JSON
    print("4️⃣ LLaMA ile özetleme yapılıyor...")
    llama_ozetleme_calistir(
        bert_json_yolu=bert_json,
        output_json=llama_json
    )
    print(f"🧠 LLaMA Özet JSON: {os.path.abspath(llama_json)}")

    print("-" * 40)
    print("🎉 TÜM SÜREÇ TAMAMLANDI")

if __name__ == "__main__":
    main()