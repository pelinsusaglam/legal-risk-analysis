import json
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch.nn.functional import softmax

# 🔹 PUBLIC MODEL
MODEL_NAME = "dbmdz/bert-base-turkish-uncased"

LABEL_MAP = {
    0: "riskli",
    1: "orta_riskli",
    2: "risksiz"
}

print("⏳ BERT modeli yükleniyor...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=3
)
model.eval()

print("✅ BERT modeli hazır.")

def bert_ile_siniflandir(cumle_listesi, output_json="bert_risk_sonuclari.json"):
    sonuclar = []

    for idx, cumle in enumerate(cumle_listesi, start=1):
        inputs = tokenizer(
            cumle,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=256
        )

        with torch.no_grad():
            outputs = model(**inputs)

        probs = softmax(outputs.logits, dim=1)[0]
        tahmin = torch.argmax(probs).item()

        sonuclar.append({
            "id": idx,
            "cumle": cumle,
            "label_id": tahmin,
            "label": LABEL_MAP[tahmin],
            "guven_skoru": round(probs[tahmin].item(), 4)
        })

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(sonuclar, f, ensure_ascii=False, indent=2)

    print(f"💾 JSON kaydedildi: {output_json}")
    return sonuclar