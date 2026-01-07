import json
import ollama
from pathlib import Path


def llama_ozetleme_calistir(bert_json_yolu, output_json):

    # 1️⃣ PROMPT
    prompt_sablon = Path("prompt.txt").read_text(encoding="utf-8")

    # 2️⃣ BERT JSON
    with open(bert_json_yolu, "r", encoding="utf-8") as f:
        bert_veri = json.load(f)

    riskli_cumleler = []
    orta_riskli_cumleler = []

    # 🔹 KRİTİK: riskli tarafta kullanılan cümle INDEX’leri
    riskli_indexler = set()
    son_eklenen_onceki_index = None

    for i, item in enumerate(bert_veri):
        label_id = item["label_id"]
        cumle = item["cumle"].strip()

        if label_id == 0:  # RİSKLİ
            riskli_indexler.add(i)

            if i > 0 and bert_veri[i - 1]["label_id"] != 0:
                onceki_index = i - 1
                onceki_cumle = bert_veri[onceki_index]["cumle"].strip()

                riskli_indexler.add(onceki_index)

                if onceki_index != son_eklenen_onceki_index:
                    riskli_cumleler.append(f"{onceki_cumle} {cumle}")
                    son_eklenen_onceki_index = onceki_index
                else:
                    riskli_cumleler.append(cumle)
            else:
                riskli_cumleler.append(cumle)

        elif label_id == 1:  # ORTA RİSK
            # 🔹 Eğer bu cümle riskli tarafta kullanıldıysa ALAKASI YOK
            if i not in riskli_indexler:
                orta_riskli_cumleler.append(cumle)

    def llama_ozet(cumleler, baslik):
        if not cumleler:
            return ""

        metin = " ".join(cumleler)

        prompt = prompt_sablon.format(
            BASLIK=baslik,
            CUMLELER=metin
        )

        response = ollama.chat(
            model="llama3:latest",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Yanıt yalnızca Türkçe olacak, tek paragraf halinde yazılacak, "
                        "metinde olmayan bilgi eklenmeyecek ve hukuki sonuçlar aynen korunacaktır."
                    )
                },
                {"role": "user", "content": prompt}
            ],
            options={"temperature": 0.05}
        )

        return response["message"]["content"].strip()

    sonuc = {
        "riskli_ozet": llama_ozet(riskli_cumleler, "yüksek risk"),
        "orta_riskli_ozet": llama_ozet(orta_riskli_cumleler, "orta risk")
    }

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(sonuc, f, ensure_ascii=False, indent=2)