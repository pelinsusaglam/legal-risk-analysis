import json
from unittest.mock import MagicMock, patch

import torch

from bert_classifier import LABEL_MAP, bert_ile_siniflandir
from llama_summarizer import cumleleri_grupla, llama_ozetleme_calistir
from main import parse_args, run_pipeline
from sentence_splitter import cop_cumleleri_temizle, metni_cumlelere_ayir


def test_cop_cumleleri_temizle_filters_noise():
    raw = [
        "   ",
        "1.",
        "12",
        "...",
        "..........",
        "---",
        "Kiracı kira bedelini zamanında öder.",
        "Sözleşme süresi 1 yıldır.",
        "İkâmetgâh adresi geçerlidir.",
    ]
    cleaned = cop_cumleleri_temizle(raw)
    assert cleaned == [
        "Kiracı kira bedelini zamanında öder.",
        "Sözleşme süresi 1 yıldır.",
        "İkâmetgâh adresi geçerlidir.",
    ]


def test_metni_cumlelere_ayir_missing_file():
    assert metni_cumlelere_ayir("olmayan_dosya.pdf") == []


def test_cumleleri_grupla_excludes_context_from_medium_risk():
    bert_data = [
        {"id": 1, "cumle": "Kiracı kira bedelini her ayın 5'inde öder.", "label_id": 1},
        {"id": 2, "cumle": "Ödenmemesi halinde tüm dönem muaccel olur.", "label_id": 0},
        {"id": 3, "cumle": "Ayrıca sözleşme ihtarsız feshedilir.", "label_id": 0},
        {"id": 4, "cumle": "Depozito iki kira bedeli tutarındadır.", "label_id": 1},
        {"id": 5, "cumle": "Taraflar adreslerini bildirmiştir.", "label_id": 2},
    ]

    riskli, orta_riskli = cumleleri_grupla(bert_data)

    # Sentence 1 (label_id=1) was pulled into high-risk context for Sentence 2
    assert len(riskli) == 2
    assert riskli[0] == (
        "Kiracı kira bedelini her ayın 5'inde öder. "
        "Ödenmemesi halinde tüm dönem muaccel olur."
    )
    assert riskli[1] == "Ayrıca sözleşme ihtarsız feshedilir."

    # Therefore Sentence 1 must NOT appear in medium-risk
    assert orta_riskli == ["Depozito iki kira bedeli tutarındadır."]


def test_bert_ile_siniflandir_mocked(tmp_path):
    mock_tokenizer = MagicMock()
    mock_tokenizer.return_value = {
        "input_ids": torch.tensor([[101, 102], [101, 102]]),
        "attention_mask": torch.tensor([[1, 1], [1, 1]]),
    }

    mock_model = MagicMock()
    mock_logits = torch.tensor([[5.0, 0.1, 0.1], [0.1, 0.1, 5.0]])
    mock_model.return_value = MagicMock(logits=mock_logits)

    output_json = tmp_path / "bert.json"
    sentences = ["Yüksek riskli madde.", "Risksiz madde."]

    with patch(
        "bert_classifier._load_bert_model",
        return_value=(mock_tokenizer, mock_model, torch.device("cpu")),
    ):
        results = bert_ile_siniflandir(sentences, output_json=str(output_json), batch_size=2)

    assert len(results) == 2
    assert results[0]["label_id"] == 0
    assert results[0]["label"] == LABEL_MAP[0]
    assert results[1]["label_id"] == 2
    assert results[1]["label"] == LABEL_MAP[2]

    saved = json.loads(output_json.read_text(encoding="utf-8"))
    assert len(saved) == 2


def test_bert_ile_siniflandir_empty(tmp_path):
    output_json = tmp_path / "empty_bert.json"
    results = bert_ile_siniflandir([], output_json=str(output_json))
    assert results == []
    assert json.loads(output_json.read_text(encoding="utf-8")) == []


def test_llama_ozetleme_calistir_mocked(tmp_path):
    bert_json = tmp_path / "bert.json"
    bert_json.write_text(
        json.dumps(
            [
                {"id": 1, "cumle": "Temerrüt halinde sözleşme feshedilir.", "label_id": 0},
                {"id": 2, "cumle": "Depozito iade edilir.", "label_id": 1},
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    output_json = tmp_path / "llama.json"

    with patch("llama_summarizer._llama_ozet", side_effect=["Yüksek özet.", "Orta özet."]):
        res = llama_ozetleme_calistir(str(bert_json), str(output_json))

    assert res == {"riskli_ozet": "Yüksek özet.", "orta_riskli_ozet": "Orta özet."}
    assert json.loads(output_json.read_text(encoding="utf-8")) == res


def test_main_cli_and_missing_pdf():
    args = parse_args(["--pdf", "custom.pdf", "--skip-llm"])
    assert args.pdf == "custom.pdf"
    assert args.skip_llm is True

    exit_code = run_pipeline(input_pdf="nonexistent.pdf")
    assert exit_code == 1


def test_main_run_pipeline_skip_llm(tmp_path):
    dummy_pdf = tmp_path / "sample.pdf"
    dummy_pdf.write_bytes(b"%PDF-1.4 dummy")
    out_dir = tmp_path / "out"

    with patch("main.metni_cumlelere_ayir", return_value=["Örnek cümle bir."]), patch(
        "main.bert_ile_siniflandir",
        return_value=[{"id": 1, "cumle": "Örnek cümle bir.", "label_id": 2}],
    ) as mock_bert:
        code = run_pipeline(
            input_pdf=str(dummy_pdf),
            output_dir=str(out_dir),
            skip_llm=True,
        )

    assert code == 0
    assert (out_dir / "islenmis_veriler.csv").exists()
    mock_bert.assert_called_once()
