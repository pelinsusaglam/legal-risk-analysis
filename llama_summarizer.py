import json
import ollama
from pathlib import Path


def llama_ozetleme_calistir(bert_json_yolu, output_json):
    """
    BERT çıktısını okur,
    riskli (0) ve orta riskli (1) cümleleri gruplar,
    riskli cümleleri gerekirse önceki risksiz cümle ile birleştirir,
    LLaMA ile özetler ve JSON çıktısı üretir.
    """

    # 1️⃣ PROMPT DOSYASINI OKU
    prompt_path = Path("prompt.txt")
    prompt_sablon = prompt_path.read_text(encoding="utf-8")

    # 2️⃣ BERT JSON OKU
    with open(bert_json_yolu, "r", encoding="utf-8") as f:
        bert_veri = json.load(f)

    riskli_cumleler = []
    orta_riskli_cumleler = []

    # 🔹 YENİ: riskli cümleleri bağlamıyla toplama
    for i, item in enumerate(bert_veri):
        label_id = item["label_id"]
        cumle = item["cumle"]

        if label_id == 0:  # riskli
            # önceki cümle var mı ve riskli değil mi?
            if i > 0 and bert_veri[i - 1]["label_id"] != 0:
                onceki_cumle = bert_veri[i - 1]["cumle"]
                birlesik = f"{onceki_cumle} {cumle}"
                riskli_cumleler.append(birlesik)
            else:
                riskli_cumleler.append(cumle)

        elif label_id == 1:  # orta riskli
            orta_riskli_cumleler.append(cumle)

    def llama_ozet(cumleler, baslik):
        if not cumleler:
            return ""

        cumleler_text = "\n".join(f"- {c}" for c in cumleler)

        prompt = prompt_sablon.format(
            BASLIK=baslik,
            CUMLELER=cumleler_text
        )

        response = ollama.chat(
            model="llama3",
            messages=[
                {"role": "user", "content": prompt}
            ],
            options={
                "temperature": 0.2
            }
        )

        return response["message"]["content"].strip()

    # 3️⃣ LLaMA ÖZETLERİ
    riskli_ozet = llama_ozet(riskli_cumleler, "yüksek risk")
    orta_riskli_ozet = llama_ozet(orta_riskli_cumleler, "orta risk")

    # 4️⃣ ÇIKTI JSON
    sonuc = {
        "riskli_ozet": riskli_ozet,
        "orta_riskli_ozet": orta_riskli_ozet
    }

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(sonuc, f, ensure_ascii=False, indent=2)