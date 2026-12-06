# Turkish Legal Contract Risk Analysis Pipeline

An end-to-end NLP pipeline that extracts clauses from Turkish legal contract PDFs, classifies sentence-level legal risk using a fine-tuned **BERT** model, and generates plain-Turkish summaries of high-risk and medium-risk clauses using **LLaMA 3** via **Ollama**.

## Overview

Legal contracts often contain dense terminology (*muacceliyet*, *temerrüt*, *ihtarsız fesih*, etc.) that makes it difficult for non-lawyers to spot unfavorable obligations. This project automates contract review in four stages:

1. **PDF Extraction & Sentence Segmentation (`sentence_splitter.py`)** — Extracts text using PyMuPDF (`fitz`), normalizes whitespace, splits sentences with SpaCy (`tr_core_news_lg` with an automatic `spacy.blank("tr")` sentencizer fallback), and filters out page numbers, headers, and punctuation artifacts.
2. **Risk Classification (`bert_classifier.py`)** — Classifies each sentence into one of three categories (`riskli`, `orta_riskli`, `risksiz`) with confidence scores using a fine-tuned 3-class BERT sequence classifier (supports CUDA, Apple MPS, and CPU with batched inference).
3. **Context-Aware Grouping & Plain-Language Summarization (`llama_summarizer.py`)** — Groups high-risk sentences alongside their immediately preceding context sentence (preventing duplicate inclusion in medium-risk) and prompts a local LLaMA 3 model via Ollama (`prompt.txt`) to produce concise, legally faithful Turkish summaries.
4. **CLI Orchestration (`main.py`)** — Ties the full pipeline together with configurable CLI flags and exports intermediate CSV and JSON artifacts.

## Architecture

```mermaid
flowchart LR
    A[Contract PDF] --> B[sentence_splitter.py<br/>PyMuPDF + SpaCy]
    B --> C[islenmis_veriler.csv]
    B --> D[bert_classifier.py<br/>3-Class BERT]
    D --> E[bert_risk_sonuclari.json]
    E --> F[llama_summarizer.py<br/>Ollama + LLaMA 3]
    F --> G[llama_ozet_sonuc.json]
```

## Tech Stack

- **PDF Parsing:** PyMuPDF (`fitz`)
- **Sentence Segmentation:** SpaCy (`tr_core_news_lg` / `sentencizer`)
- **Risk Classification:** PyTorch, HuggingFace `transformers`
- **LLM Summarization:** Ollama (`llama3:latest`)
- **Data & Testing:** Pandas, Pytest

## Project Structure

```text
legal-risk-analysis/
├── main.py                  # CLI entry point and pipeline orchestrator
├── sentence_splitter.py     # PDF text extraction, SpaCy splitting, noise filtering
├── bert_classifier.py       # Batched BERT 3-class risk classification
├── llama_summarizer.py      # Context-aware grouping and Ollama LLaMA summarization
├── prompt.txt               # Structured Turkish legal simplification prompt
├── sozlesme.pdf             # Sample Turkish contract PDF
├── requirements.txt         # Python dependencies
├── tests/
│   └── test_pipeline.py     # Unit tests (mocked model inference)
└── LICENSE                  # MIT License
```

## Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/pelinsusaglam/legal-risk-analysis.git
   cd legal-risk-analysis
   ```

2. **Create a virtual environment and install dependencies**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

3. **(Optional) Install the Turkish SpaCy model**
   If `tr_core_news_lg` is not installed, the pipeline automatically falls back to SpaCy's blank Turkish `sentencizer`.

4. **Set up Ollama & LLaMA 3**
   ```bash
   ollama serve
   ollama pull llama3:latest
   ```

5. **Provide your fine-tuned BERT model**
   Place your 3-class sequence classification model under `bert_models/final-model` or pass a custom local path / HuggingFace model ID via `--bert-model` (or `BERT_MODEL_PATH`).

## Usage

Run the full pipeline on the included sample contract (`sozlesme.pdf`):

```bash
python3 main.py
```

Run with custom options:

```bash
python3 main.py \
  --pdf path/to/contract.pdf \
  --output-dir outputs \
  --bert-model bert_models/final-model \
  --ollama-model llama3:latest
```

Run PDF extraction and BERT classification only (skipping Ollama):

```bash
python3 main.py --pdf sozlesme.pdf --skip-llm
```

### Output Artifacts

All outputs are saved to `--output-dir` (default: `outputs/`):

- `islenmis_veriler.csv` — Extracted and cleaned sentences.
- `bert_risk_sonuclari.json` — Sentence-level predictions (`label_id`, `label`, `guven_skoru`).
- `llama_ozet_sonuc.json` — Plain-Turkish summaries for `riskli_ozet` and `orta_riskli_ozet`.

Example `bert_risk_sonuclari.json` entry:

```json
[
  {
    "id": 1,
    "cumle": "Kiracı, kira bedelini süresi içinde ödemediği takdirde temerrüde düşer.",
    "label_id": 0,
    "label": "riskli",
    "guven_skoru": 0.9412
  }
]
```

## Running Tests

Unit tests use mocked BERT and Ollama calls so they run without GPU or local model weights:

```bash
python3 -m pytest -v
```

## License

This project is licensed under the [MIT License](LICENSE).
