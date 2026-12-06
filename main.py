import argparse
import logging
import os
from pathlib import Path
from typing import Optional

import pandas as pd

from bert_classifier import DEFAULT_MODEL_PATH, bert_ile_siniflandir
from llama_summarizer import DEFAULT_OLLAMA_MODEL, llama_ozetleme_calistir
from sentence_splitter import metni_cumlelere_ayir

DEFAULT_PDF = Path(__file__).resolve().parent / "sozlesme.pdf"


def parse_args(argv: Optional[list] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Turkish Legal Contract Risk Analysis Pipeline (SpaCy + BERT + LLaMA)"
    )
    parser.add_argument(
        "--pdf",
        default=str(DEFAULT_PDF),
        help="Path to the input PDF contract (default: sozlesme.pdf)",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="Directory to write generated CSV and JSON files (default: outputs)",
    )
    parser.add_argument(
        "--bert-model",
        default=DEFAULT_MODEL_PATH,
        help="Local path or HuggingFace ID for the fine-tuned BERT risk classifier",
    )
    parser.add_argument(
        "--ollama-model",
        default=DEFAULT_OLLAMA_MODEL,
        help="Ollama model name for summarization (default: llama3:latest)",
    )
    parser.add_argument(
        "--skip-llm",
        action="store_true",
        help="Skip LLaMA summarization and run only PDF extraction + BERT classification",
    )
    return parser.parse_args(argv)


def run_pipeline(
    input_pdf: str,
    output_dir: str = "outputs",
    bert_model: str = DEFAULT_MODEL_PATH,
    ollama_model: str = DEFAULT_OLLAMA_MODEL,
    skip_llm: bool = False,
) -> int:
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    output_csv = out_path / "islenmis_veriler.csv"
    bert_json = out_path / "bert_risk_sonuclari.json"
    llama_json = out_path / "llama_ozet_sonuc.json"

    print("-" * 40)
    print(f"Süreç Başlıyor: {input_pdf}")

    if not os.path.exists(input_pdf):
        print(f"HATA: Girdi PDF dosyası bulunamadı: {input_pdf}")
        return 1

    # 1. PDF -> Sentences
    print("1. PDF okunuyor ve cümlelere ayrılıyor...")
    cumle_listesi = metni_cumlelere_ayir(input_pdf)
    if not cumle_listesi:
        print("HATA: PDF içinde işlenebilir metin bulunamadı.")
        return 1
    print(f"   {len(cumle_listesi)} cümle bulundu.")

    # 2. Save intermediate CSV
    print("2. CSV kaydediliyor...")
    df = pd.DataFrame(cumle_listesi, columns=["Cumle"])
    df.to_csv(output_csv, index=False, encoding="utf-8-sig")
    print(f"   CSV: {output_csv.resolve()}")

    # 3. BERT Risk Classification -> JSON
    print("3. BERT ile risk analizi yapılıyor...")
    bert_ile_siniflandir(
        cumle_listesi,
        output_json=str(bert_json),
        model_path=bert_model,
    )
    print(f"   BERT JSON: {bert_json.resolve()}")

    # 4. LLaMA Plain-Language Summarization -> JSON
    if not skip_llm:
        print("4. LLaMA ile özetleme yapılıyor...")
        llama_ozetleme_calistir(
            bert_json_yolu=str(bert_json),
            output_json=str(llama_json),
            model_name=ollama_model,
        )
        print(f"   LLaMA Özet JSON: {llama_json.resolve()}")
    else:
        print("4. LLaMA özetleme (--skip-llm) atlandı.")

    print("-" * 40)
    print("TÜM SÜREÇ TAMAMLANDI")
    return 0


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()
    exit_code = run_pipeline(
        input_pdf=args.pdf,
        output_dir=args.output_dir,
        bert_model=args.bert_model,
        ollama_model=args.ollama_model,
        skip_llm=args.skip_llm,
    )
    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
