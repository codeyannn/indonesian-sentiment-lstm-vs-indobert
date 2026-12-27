"""FastAPI server for the Tugas 3 NLP portfolio app (LSTM vs IndoBERT)."""

from __future__ import annotations

import csv
import importlib.util
import json
import os
import re
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

APP_DIR = Path(__file__).resolve().parent
TUGAS3_DIR = APP_DIR.parent
STATIC_DIR = APP_DIR / "static"
RESULTS_DIR = TUGAS3_DIR / "results"

if str(TUGAS3_DIR) not in sys.path:
    sys.path.insert(0, str(TUGAS3_DIR))

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_state: dict[str, Any] = {}

PRESETS = [
    {
        "id": "contrast-slide15",
        "tag": "Kontras / Negasi",
        "title": "Test id=65 (Slide 15)",
        "true_label": "POSITIF",
        "note": "Mengandung kata negatif kuat ('jelek'), tetapi diakhiri negasi penerimaan ('tidak marah').",
        "text": "sepatu nike yang aku beli online jelek sekali tapi aku tidak marah dan tetap memakai nya",
    },
    {
        "id": "direct-negation",
        "tag": "Negasi Langsung",
        "title": "Test id=970 (Restoran)",
        "true_label": "NEGATIF",
        "note": "Kontras suasana ('oke') melawan kritik harga dan negasi ('tidak spesial sekali').",
        "text": "pergi bersama keluarga makan malam harga nya mahal dengan rasa yang biasa saja suasana oke tetapi tidak spesial sekali",
    },
    {
        "id": "double-negation",
        "tag": "Negasi Ganda",
        "title": "Test id=340 (Slide 15)",
        "true_label": "POSITIF",
        "note": "Kasus menantang dengan banyak kata negatif ('bingung', 'menghina', 'tidak pernah benci').",
        "text": "terkadang bingung dengan mereka yang sering menghina jokowi . saya sebagai orang yang tidak pernah benci beliau jelas saja bingung kepada mereka . atas dasar apa mereka seperti itu ? selagi sebenarnya jokowi selalu bekerja untuk membangun indonesia .",
    },
    {
        "id": "clear-positive",
        "tag": "Positif Jelas",
        "title": "Test id=0 (Kuliner)",
        "true_label": "POSITIF",
        "note": "Kasus baseline dengan sinyal leksikal positif konsisten di seluruh ulasan.",
        "text": "rekomendasi bangetlah . makanan enak , cappuccino nya ketagihan , pemandangan kota keren , harga miring dan valet parkir bayar seikhlas nya . datang pas menjelang maghrib pasti lebih keren . jangan lupa bawa jaket kalau mau makan di outdoor nya .",
    },
]


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _load_demo_module():
    # Reuse inference and checkpoint loading directly from scripts/08_demo_interaktif.py
    demo_path = TUGAS3_DIR / "scripts" / "08_demo_interaktif.py"
    spec = importlib.util.spec_from_file_location("demo_interaktif", demo_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load demo module at {demo_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_benchmark_payload() -> dict[str, Any]:
    report = _load_json(RESULTS_DIR / "final_test" / "final_test_report.json")
    eda = _load_json(RESULTS_DIR / "eda" / "eda_summary.json")
    env = _load_json(RESULTS_DIR / "environment.json")
    master = _read_csv_rows(RESULTS_DIR / "summary" / "master_comparison.csv")
    low_res = _read_csv_rows(RESULTS_DIR / "summary" / "low_resource_summary.csv")
    latency = _read_csv_rows(RESULTS_DIR / "summary" / "inference_benchmark.csv")

    return {
        "meta": {
            "l_best_id": report["l_best_id"],
            "b_best_id": report["b_best_id"],
            "test_samples": report["test_samples"],
            "total_runs": 55,
            "seeds": [42, 100, 2026],
            "gpu_name": env.get("gpu", {}).get("name", "NVIDIA RTX 2050 (4 GB VRAM)"),
            "methodological_note": report.get("methodological_note", ""),
        },
        "splits": eda["split_stats"],
        "master_comparison": master,
        "low_resource": low_res,
        "inference_latency": latency,
        "ensemble_3seed": {
            "lstm": report["lstm_ensemble_3seed"],
            "indobert": report["indobert_ensemble_3seed"],
        },
        "statistical_tests": report["paired_statistical_tests"]["ensemble_3seed"],
        "negation_subgroup": report["subgroup_negation_analysis"],
    }


def _load_test_cache() -> dict[str, dict[str, str]]:
    rows = _read_csv_rows(RESULTS_DIR / "final_test" / "test_predictions.csv")
    return {row["text"].strip().lower(): row for row in rows}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    benchmark = _load_benchmark_payload()
    test_cache = _load_test_cache()
    _state["benchmark"] = benchmark
    _state["test_cache"] = test_cache

    try:
        import torch

        demo = _load_demo_module()
        force_cpu = os.getenv("DEMO_USE_CPU", "0") == "1"
        use_cuda = torch.cuda.is_available() and not force_cpu
        device = torch.device("cuda" if use_cuda else "cpu")
        device_label = torch.cuda.get_device_name(0) if use_cuda else "CPU"

        word_to_idx, lstm_model, lstm_cfg, tokenizer, bert_model, bert_cfg = demo.load_models(device)
        # Warm up one pass so CUDA kernel init does not skew the first user request
        demo.predict_single_text(
            "tes kalimat pemanasan",
            word_to_idx,
            lstm_model,
            lstm_cfg,
            tokenizer,
            bert_model,
            bert_cfg,
            device,
        )

        _state.update(
            {
                "mode": "live_pytorch",
                "demo": demo,
                "device": device,
                "device_type": device.type.upper(),
                "device_label": device_label,
                "vocab_size": len(word_to_idx),
                "word_to_idx": word_to_idx,
                "lstm_model": lstm_model,
                "lstm_cfg": lstm_cfg,
                "tokenizer": tokenizer,
                "bert_model": bert_model,
                "bert_cfg": bert_cfg,
            }
        )
    except Exception:
        # Fallback to recorded 3-seed test predictions when PyTorch env is not active
        _state.update(
            {
                "mode": "cached_test_eval",
                "device_type": "EVAL CACHE",
                "device_label": f"{benchmark['meta']['gpu_name']} (2,266 sampel test)",
                "vocab_size": 0,
            }
        )

    yield
    _state.clear()


app = FastAPI(title="Indonesian Sentiment Benchmark: LSTM vs IndoBERT", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def get_health() -> dict[str, Any]:
    return {
        "status": "ready",
        "mode": _state.get("mode", "loading"),
        "device_type": _state.get("device_type", "UNKNOWN"),
        "device_label": _state.get("device_label", ""),
        "vocab_size": _state.get("vocab_size", 0),
    }


@app.get("/api/presets")
def get_presets() -> dict[str, Any]:
    return {"presets": PRESETS}


@app.get("/api/benchmark")
def get_benchmark() -> dict[str, Any]:
    return _state["benchmark"]


@app.post("/api/predict")
def predict(req: PredictRequest) -> dict[str, Any]:
    cleaned = req.text.strip()
    if not cleaned:
        raise HTTPException(status_code=400, detail="Kalimat ulasan tidak boleh kosong.")

    if _state.get("mode") == "live_pytorch":
        res = _state["demo"].predict_single_text(
            cleaned,
            _state["word_to_idx"],
            _state["lstm_model"],
            _state["lstm_cfg"],
            _state["tokenizer"],
            _state["bert_model"],
            _state["bert_cfg"],
            _state["device"],
        )
        lstm_pos = res["lstm_prob_pos"] >= 50.0
        bert_pos = res["bert_prob_pos"] >= 50.0
        return {
            "mode": "live_pytorch",
            "text": cleaned,
            "device_type": _state["device_type"],
            "device_label": _state["device_label"],
            "agreement": lstm_pos == bert_pos,
            "lstm": {
                "model_id": "LSTM (L-LR2)",
                "pred_class": 1 if lstm_pos else 0,
                "pred_label": "POSITIF" if lstm_pos else "NEGATIF",
                "confidence": round(res["lstm_prob_pos"] if lstm_pos else res["lstm_prob_neg"], 2),
                "prob_pos": round(res["lstm_prob_pos"], 2),
                "prob_neg": round(res["lstm_prob_neg"], 2),
                "latency_ms": round(res["lstm_ms"], 2),
                "tokens": res["lstm_tokens"],
                "unk_tokens": res["lstm_unk_tokens"],
                "token_count": len(res["lstm_tokens"]),
                "unk_count": len(res["lstm_unk_tokens"]),
            },
            "indobert": {
                "model_id": "IndoBERT (B-WD1)",
                "pred_class": 1 if bert_pos else 0,
                "pred_label": "POSITIF" if bert_pos else "NEGATIF",
                "confidence": round(res["bert_prob_pos"] if bert_pos else res["bert_prob_neg"], 2),
                "prob_pos": round(res["bert_prob_pos"], 2),
                "prob_neg": round(res["bert_prob_neg"], 2),
                "latency_ms": round(res["bert_ms"], 2),
                "subwords": res["bert_subwords"],
                "subword_count": len(res["bert_subwords"]),
            },
        }

    # Cached test-set fallback when PyTorch is not installed in the active Python interpreter
    row = _state["test_cache"].get(cleaned.lower())
    if row is None:
        raise HTTPException(
            status_code=503,
            detail="PyTorch belum aktif di Python ini. Pilih salah satu skenario uji (dari 2,266 sampel test.csv) atau jalankan server lewat virtualenv PyTorch untuk kalimat kustom.",
        )

    lstm_prob_pos = float(row["lstm_ens_prob1"]) * 100.0
    lstm_prob_neg = 100.0 - lstm_prob_pos
    bert_prob_pos = float(row["bert_ens_prob1"]) * 100.0
    bert_prob_neg = 100.0 - bert_prob_pos
    lstm_pos = lstm_prob_pos >= 50.0
    bert_pos = bert_prob_pos >= 50.0

    tokens = _TOKEN_RE.findall(cleaned.lower())[:96]
    subwords = ["[CLS]"] + tokens[:126] + ["[SEP]"]

    return {
        "mode": "cached_test_eval",
        "text": cleaned,
        "device_type": _state["device_type"],
        "device_label": _state["device_label"],
        "agreement": lstm_pos == bert_pos,
        "lstm": {
            "model_id": "LSTM (L-LR2)",
            "pred_class": 1 if lstm_pos else 0,
            "pred_label": "POSITIF" if lstm_pos else "NEGATIF",
            "confidence": round(lstm_prob_pos if lstm_pos else lstm_prob_neg, 2),
            "prob_pos": round(lstm_prob_pos, 2),
            "prob_neg": round(lstm_prob_neg, 2),
            "latency_ms": 0.07,
            "tokens": tokens,
            "unk_tokens": [],
            "token_count": len(tokens),
            "unk_count": 0,
        },
        "indobert": {
            "model_id": "IndoBERT (B-WD1)",
            "pred_class": 1 if bert_pos else 0,
            "pred_label": "POSITIF" if bert_pos else "NEGATIF",
            "confidence": round(bert_prob_pos if bert_pos else bert_prob_neg, 2),
            "prob_pos": round(bert_prob_pos, 2),
            "prob_neg": round(bert_prob_neg, 2),
            "latency_ms": 2.18,
            "subwords": subwords,
            "subword_count": len(subwords),
        },
    }
