import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from torch.nn.functional import softmax
from transformers import AutoModelForSequenceClassification, AutoTokenizer

logger = logging.getLogger(__name__)

DEFAULT_MODEL_PATH = os.environ.get("BERT_MODEL_PATH", "bert_models/final-model")

LABEL_MAP: Dict[int, str] = {
    0: "riskli",
    1: "orta_riskli",
    2: "risksiz",
}

_model_cache: Dict[str, Tuple[Any, Any, torch.device]] = {}


def _get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _load_bert_model(model_path: str = DEFAULT_MODEL_PATH) -> Tuple[Any, Any, torch.device]:
    """Load tokenizer and sequence classification model lazily with caching."""
    if model_path in _model_cache:
        return _model_cache[model_path]

    # If model_path looks like a local path and doesn't exist, give a clear error
    if not os.path.exists(model_path) and "/" not in model_path:
        raise FileNotFoundError(f"BERT model path not found: '{model_path}'")

    logger.info("Loading BERT model from '%s'...", model_path)
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_path,
            num_labels=len(LABEL_MAP),
        )
    except Exception as exc:
        raise RuntimeError(
            f"Could not load BERT model from '{model_path}'. "
            "Ensure the fine-tuned model directory exists or pass a valid HuggingFace model ID "
            "via --bert-model / BERT_MODEL_PATH."
        ) from exc

    device = _get_device()
    model.to(device)
    model.eval()
    logger.info("BERT model ready on device: %s", device)

    _model_cache[model_path] = (tokenizer, model, device)
    return tokenizer, model, device


def bert_ile_siniflandir(
    cumle_listesi: List[str],
    output_json: str = "bert_risk_sonuclari.json",
    model_path: str = DEFAULT_MODEL_PATH,
    batch_size: int = 16,
) -> List[Dict[str, Any]]:
    """Classify each sentence into risk categories using BERT and save results as JSON."""
    if not cumle_listesi:
        sonuclar: List[Dict[str, Any]] = []
    else:
        tokenizer, model, device = _load_bert_model(model_path)
        sonuclar = []

        for start_idx in range(0, len(cumle_listesi), batch_size):
            batch = cumle_listesi[start_idx : start_idx + batch_size]
            inputs = tokenizer(
                batch,
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=256,
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = model(**inputs)

            probs_batch = softmax(outputs.logits, dim=1)
            preds_batch = torch.argmax(probs_batch, dim=1)

            for offset, (cumle, probs, pred_tensor) in enumerate(
                zip(batch, probs_batch, preds_batch)
            ):
                tahmin = pred_tensor.item()
                sonuclar.append(
                    {
                        "id": start_idx + offset + 1,
                        "cumle": cumle,
                        "label_id": tahmin,
                        "label": LABEL_MAP[tahmin],
                        "guven_skoru": round(probs[tahmin].item(), 4),
                    }
                )

    output_path = Path(output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(sonuclar, f, ensure_ascii=False, indent=2)

    logger.info("BERT results saved to %s", output_path)
    return sonuclar
