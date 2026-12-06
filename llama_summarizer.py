import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)

DEFAULT_PROMPT_PATH = Path(__file__).resolve().parent / "prompt.txt"
DEFAULT_OLLAMA_MODEL = "llama3:latest"


def cumleleri_grupla(bert_veri: List[Dict[str, Any]]) -> Tuple[List[str], List[str]]:
    """
    Group classified sentences into high-risk and medium-risk lists.

    High-risk sentences (label_id == 0) include their immediately preceding sentence
    as context when that preceding sentence is not itself high-risk. Any sentence
    consumed as high-risk context is excluded from the medium-risk list.
    """
    riskli_cumleler: List[str] = []
    orta_riskli_cumleler: List[str] = []

    riskli_indexler: Set[int] = set()
    son_eklenen_onceki_index: Optional[int] = None

    # Pass 1: Collect high-risk sentences and their preceding context sentences
    for i, item in enumerate(bert_veri):
        if item["label_id"] != 0:
            continue

        cumle = item["cumle"].strip()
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

    # Pass 2: Collect medium-risk sentences not already used as high-risk context
    for i, item in enumerate(bert_veri):
        if item["label_id"] == 1 and i not in riskli_indexler:
            orta_riskli_cumleler.append(item["cumle"].strip())

    return riskli_cumleler, orta_riskli_cumleler


def _llama_ozet(
    cumleler: List[str],
    baslik: str,
    prompt_sablon: str,
    model_name: str = DEFAULT_OLLAMA_MODEL,
) -> str:
    """Summarize a list of legal sentences in plain Turkish via Ollama."""
    if not cumleler:
        return ""

    import ollama

    metin = " ".join(cumleler)
    prompt = prompt_sablon.format(BASLIK=baslik, CUMLELER=metin)

    try:
        response = ollama.chat(
            model=model_name,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Yanıt yalnızca Türkçe olacak, tek paragraf halinde yazılacak, "
                        "metinde olmayan bilgi eklenmeyecek ve hukuki sonuçlar aynen korunacaktır."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            options={"temperature": 0.05},
        )
    except Exception as exc:
        raise RuntimeError(
            f"Ollama summarization failed for model '{model_name}'. "
            "Ensure Ollama is running (`ollama serve`) and the model is pulled "
            f"(`ollama pull {model_name}`)."
        ) from exc

    return response["message"]["content"].strip()


def llama_ozetleme_calistir(
    bert_json_yolu: str,
    output_json: str,
    model_name: str = DEFAULT_OLLAMA_MODEL,
    prompt_path: Optional[str] = None,
) -> Dict[str, str]:
    """Load BERT risk results, group sentences, summarize via LLaMA, and save output JSON."""
    resolved_prompt_path = Path(prompt_path) if prompt_path else DEFAULT_PROMPT_PATH
    prompt_sablon = resolved_prompt_path.read_text(encoding="utf-8")

    with open(bert_json_yolu, "r", encoding="utf-8") as f:
        bert_veri = json.load(f)

    riskli_cumleler, orta_riskli_cumleler = cumleleri_grupla(bert_veri)

    sonuc: Dict[str, str] = {
        "riskli_ozet": _llama_ozet(riskli_cumleler, "yüksek risk", prompt_sablon, model_name),
        "orta_riskli_ozet": _llama_ozet(
            orta_riskli_cumleler, "orta risk", prompt_sablon, model_name
        ),
    }

    output_path = Path(output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(sonuc, f, ensure_ascii=False, indent=2)

    logger.info("LLaMA summary saved to %s", output_path)
    return sonuc
