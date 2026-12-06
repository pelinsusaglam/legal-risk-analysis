import logging
import os
import re
from typing import List

logger = logging.getLogger(__name__)

DEFAULT_SPACY_MODEL = "tr_core_news_lg"
_nlp_cache = {}


def _load_spacy_model(model_adi: str = DEFAULT_SPACY_MODEL):
    """Load the SpaCy Turkish model lazily, falling back to a blank sentencizer if unavailable."""
    if model_adi in _nlp_cache:
        return _nlp_cache[model_adi]

    import spacy

    try:
        nlp = spacy.load(model_adi)
        logger.info("SpaCy model loaded: %s", model_adi)
    except OSError:
        logger.warning(
            "SpaCy model '%s' not found. Falling back to spacy.blank('tr') with sentencizer.",
            model_adi,
        )
        nlp = spacy.blank("tr")
        nlp.add_pipe("sentencizer")

    nlp.max_length = 3_000_000
    _nlp_cache[model_adi] = nlp
    return nlp


def cop_cumleleri_temizle(cumle_listesi: List[str]) -> List[str]:
    """Filter out noise (page numbers, punctuation-only lines, short fragments) from sentences."""
    temiz_liste: List[str] = []

    for cumle in cumle_listesi:
        c = cumle.strip()

        # Skip empty or very short fragments (e.g. ".", "A", "1.")
        if len(c) < 4:
            continue

        # Skip pure numbers (e.g. page numbers)
        if c.isdigit():
            continue

        # Skip lines without any alphabetic characters
        if not re.search(r"[a-zA-ZğüşıöçĞÜŞİÖÇâîûÂÎÛ]", c):
            continue

        # Skip dotted/dashed separator artifacts (e.g. "......")
        if c.count(".") > len(c) / 2:
            continue

        temiz_liste.append(c)

    return temiz_liste


def metni_cumlelere_ayir(
    pdf_yolu: str,
    model_adi: str = DEFAULT_SPACY_MODEL,
) -> List[str]:
    """Read a PDF file, clean extracted text, and return a list of filtered Turkish sentences."""
    if not os.path.exists(pdf_yolu):
        logger.error("PDF file not found: %s", pdf_yolu)
        return []

    import fitz  # PyMuPDF

    try:
        with fitz.open(pdf_yolu) as doc:
            full_text = " ".join(page.get_text("text") for page in doc)
    except Exception as exc:
        logger.error("Failed to read PDF '%s': %s", pdf_yolu, exc)
        return []

    clean_text = " ".join(full_text.split())
    if not clean_text:
        return []

    nlp = _load_spacy_model(model_adi)
    doc_spacy = nlp(clean_text)
    ham_cumleler = [sent.text.strip() for sent in doc_spacy.sents]

    return cop_cumleleri_temizle(ham_cumleler)
