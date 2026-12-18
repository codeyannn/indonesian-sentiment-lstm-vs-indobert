"""Interactive CLI demo comparing L-best (LSTM) vs B-best (IndoBERT) on custom Indonesian sentences."""

# Import standard libraries for CLI arguments, timing, and path resolution
import argparse
import sys
import time
from pathlib import Path

# Add Tugas3 root directory to sys.path so internal src modules can be imported
TUGAS3_DIR = Path(__file__).resolve().parents[1]
if str(TUGAS3_DIR) not in sys.path:
    sys.path.insert(0, str(TUGAS3_DIR))

# Import PyTorch and Hugging Face Transformers for model loading and inference
import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Import project-specific dataset, preprocessing, and model utilities
from src.data import load_sentiment_splits
from src.models_lstm import LSTMClassifier
from src.preprocess_lstm import PAD_IDX, UNK_IDX, build_vocab, tokenize_lstm
from src.utils import RESULTS_DIR, load_json

# Define default best run folders from Stage P2 (LSTM) and Stage P4 (IndoBERT)
LSTM_BEST_RUN = "L-LR2__seed42"
BERT_BEST_RUN = "B-WD1__seed42"

# Preset showcase examples directly matching Slide 15 of the presentation
PRESET_EXAMPLES = [
    (
        "Kasus Kontras / Negasi (Slide 15 - id=65, Label Asli: Positif)",
        "sepatu nike yang aku beli online jelek sekali tapi aku tidak marah dan tetap memakai nya",
    ),
    (
        "Kasus Negasi Langsung (Label Asli: Negatif)",
        "tempatnya sih lumayan bagus tapi makanannya asin banget dan pelayanannya tidak ramah",
    ),
    (
        "Kasus Negasi Ganda Kompleks (Slide 15 - id=340, Label Asli: Positif)",
        "saya sebagai orang yang tidak pernah benci beliau jelas saja bingung kepada mereka yang suka menghina",
    ),
    (
        "Kasus Ulasan Positif Jelas",
        "baksonya enak banget kuahnya gurih harganya juga murah dan porsinya bikin kenyang",
    ),
]


def load_models(device: torch.device):
    """Load vocabulary, LSTM L-best checkpoint, and IndoBERT B-best checkpoint into memory."""
    print(f"[1/3] Membangun kosakata LSTM dari train.csv (min_freq=2)...")
    splits = load_sentiment_splits()
    word_to_idx, vocab_stats = build_vocab(splits["train"], min_freq=2)
    print(f"      -> Ukuran kosakata LSTM: {vocab_stats['vocab_size_min_freq']:,} token unik.")

    # Load LSTM L-best configuration and trained weights
    lstm_dir = RESULTS_DIR / "runs" / LSTM_BEST_RUN
    lstm_cfg = load_json(lstm_dir / "config.json")
    print(f"[2/3] Memuat checkpoint LSTM terbaik ({LSTM_BEST_RUN}) ke {device.type.upper()}...")
    lstm_ckpt = torch.load(lstm_dir / "best_model.pt", map_location=device, weights_only=False)
    lstm_model = LSTMClassifier(
        vocab_size=lstm_cfg["vocab_size"],
        embed_dim=lstm_cfg["embed_dim"],
        hidden_dim=lstm_cfg["hidden_dim"],
        num_classes=2,
        dropout=lstm_cfg["dropout"],
        padding_idx=PAD_IDX,
        bidirectional=False,
    ).to(device)
    lstm_model.load_state_dict(lstm_ckpt["model_state_dict"])
    lstm_model.eval()

    # Load IndoBERT tokenizer and B-best fine-tuned weights from local cache
    bert_dir = RESULTS_DIR / "runs" / BERT_BEST_RUN
    bert_cfg = load_json(bert_dir / "config.json")
    model_name = bert_cfg["model_name"]
    print(f"[3/3] Memuat checkpoint IndoBERT terbaik ({BERT_BEST_RUN}) ke {device.type.upper()}...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        bert_model = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=2, local_files_only=True
        )
    except OSError:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        bert_model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

    bert_ckpt = torch.load(bert_dir / "best_model.pt", map_location=device, weights_only=False)
    bert_model = bert_model.to(device)
    bert_model.load_state_dict(bert_ckpt["model_state_dict"])
    bert_model.eval()

    return word_to_idx, lstm_model, lstm_cfg, tokenizer, bert_model, bert_cfg


@torch.no_grad()
def predict_single_text(
    text: str,
    word_to_idx: dict[str, int],
    lstm_model: LSTMClassifier,
    lstm_cfg: dict,
    tokenizer,
    bert_model,
    bert_cfg: dict,
    device: torch.device,
) -> dict:
    """Run side-by-side sentiment prediction on a single input string and measure latency."""
    # --- 1. LSTM Tokenization & Inference ---
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0_lstm = time.perf_counter()

    # Tokenize with regex and map unknown words to UNK_IDX (1)
    lstm_tokens = tokenize_lstm(text)
    max_len_lstm = lstm_cfg["max_len"]
    clipped_tokens = lstm_tokens[:max_len_lstm]
    unk_tokens = [tok for tok in clipped_tokens if tok not in word_to_idx]
    token_ids = [word_to_idx.get(tok, UNK_IDX) for tok in clipped_tokens]
    if not token_ids:
        token_ids = [UNK_IDX]
    actual_len = len(token_ids)

    # Convert to batch-size-1 tensor and run forward pass
    input_tensor = torch.tensor([token_ids], dtype=torch.long, device=device)
    len_tensor = torch.tensor([actual_len], dtype=torch.long)
    lstm_logits = lstm_model(input_tensor, len_tensor)
    lstm_probs = F.softmax(lstm_logits, dim=-1)[0].cpu().tolist()

    if device.type == "cuda":
        torch.cuda.synchronize()
    lstm_ms = (time.perf_counter() - t0_lstm) * 1000.0

    # --- 2. IndoBERT WordPiece Tokenization & Inference ---
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0_bert = time.perf_counter()

    # Encode subwords with [CLS] and [SEP] up to max_len=128
    encoded = tokenizer(
        text,
        truncation=True,
        max_length=bert_cfg["max_len"],
        return_tensors="pt",
    )
    subwords = tokenizer.convert_ids_to_tokens(encoded["input_ids"][0].tolist())
    encoded_gpu = {k: v.to(device) for k, v in encoded.items()}

    # Use bfloat16 autocast on CUDA to match Stage P3-P5 inference protocol
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            bert_logits = bert_model(**encoded_gpu).logits
    else:
        bert_logits = bert_model(**encoded_gpu).logits
    bert_probs = F.softmax(bert_logits.float(), dim=-1)[0].cpu().tolist()

    if device.type == "cuda":
        torch.cuda.synchronize()
    bert_ms = (time.perf_counter() - t0_bert) * 1000.0

    return {
        "text": text,
        "lstm_tokens": clipped_tokens,
        "lstm_unk_tokens": unk_tokens,
        "lstm_pred": "POSITIF (1)" if lstm_probs[1] >= 0.5 else "NEGATIF (0)",
        "lstm_prob_neg": lstm_probs[0] * 100.0,
        "lstm_prob_pos": lstm_probs[1] * 100.0,
        "lstm_ms": lstm_ms,
        "bert_subwords": subwords,
        "bert_pred": "POSITIF (1)" if bert_probs[1] >= 0.5 else "NEGATIF (0)",
        "bert_prob_neg": bert_probs[0] * 100.0,
        "bert_prob_pos": bert_probs[1] * 100.0,
        "bert_ms": bert_ms,
    }


def print_prediction_card(res: dict, header: str | None = None) -> None:
    """Format and display tokenization details, class probabilities, and latency nicely."""
    print("\n" + "=" * 86)
    if header:
        print(f"SKENARIO : {header}")
    print(f"KALIMAT  : \"{res['text']}\"")
    print("-" * 86)

    # Show how LSTM vs IndoBERT tokenized the sentence
    unk_str = f" (Kata <unk>: {res['lstm_unk_tokens']})" if res["lstm_unk_tokens"] else " (0 kata <unk>)"
    print(f"[Tokenisasi LSTM]     ({len(res['lstm_tokens'])} kata){unk_str}:")
    print(f"  {res['lstm_tokens']}")
    print(f"[Tokenisasi IndoBERT] ({len(res['bert_subwords'])} subword WordPiece):")
    print(f"  {res['bert_subwords']}")
    print("-" * 86)

    # Display side-by-side prediction table
    print(f"{'Model':<22} | {'Prediksi':<13} | {'Prob. Negatif':>14} | {'Prob. Positif':>14} | {'Waktu':>10}")
    print("-" * 86)
    print(
        f"{'LSTM (L-LR2)':<22} | {res['lstm_pred']:<13} | "
        f"{res['lstm_prob_neg']:>13.2f}% | {res['lstm_prob_pos']:>13.2f}% | {res['lstm_ms']:>7.2f} ms"
    )
    print(
        f"{'IndoBERT (B-WD1)':<22} | {res['bert_pred']:<13} | "
        f"{res['bert_prob_neg']:>13.2f}% | {res['bert_prob_pos']:>13.2f}% | {res['bert_ms']:>7.2f} ms"
    )
    print("=" * 86)


def main() -> None:
    """Parse CLI arguments, run preset showcase examples, and start interactive loop."""
    parser = argparse.ArgumentParser(description="Demo interaktif prediksi sentimen LSTM vs IndoBERT.")
    parser.add_argument("--cpu", action="store_true", help="Paksa jalankan inferensi di CPU.")
    parser.add_argument("--demo-only", action="store_true", help="Jalankan 4 contoh preset lalu berhenti.")
    parser.add_argument("--text", type=str, default=None, help="Uji satu kalimat langsung dari argumen CLI.")
    args = parser.parse_args()

    # Select computation device (CUDA GPU by default if available)
    use_cuda = torch.cuda.is_available() and not args.cpu
    device = torch.device("cuda" if use_cuda else "cpu")

    print("=" * 86)
    print("   DEMO INTERAKTIF TUGAS 3 NLP: LSTM (L-LR2) vs INDOBERT (B-WD1)")
    print(f"   Device Aktif: {device.type.upper()} " + (f"({torch.cuda.get_device_name(0)})" if use_cuda else "(CPU)"))
    print("=" * 86)

    word_to_idx, lstm_model, lstm_cfg, tokenizer, bert_model, bert_cfg = load_models(device)

    # Warmup 1 pass so initial CUDA kernel compilation does not skew demo timing
    _ = predict_single_text("tes kalimat pemanasan", word_to_idx, lstm_model, lstm_cfg, tokenizer, bert_model, bert_cfg, device)

    # If --text was supplied, evaluate only that sentence and exit
    if args.text:
        res = predict_single_text(args.text, word_to_idx, lstm_model, lstm_cfg, tokenizer, bert_model, bert_cfg, device)
        print_prediction_card(res, header="Input Argumen CLI (--text)")
        return

    # Run the 4 preset examples from Slide 15
    print("\n>>> Menampilkan 4 contoh uji otomatis dari materi presentasi...")
    for title, sample_text in PRESET_EXAMPLES:
        res = predict_single_text(sample_text, word_to_idx, lstm_model, lstm_cfg, tokenizer, bert_model, bert_cfg, device)
        print_prediction_card(res, header=title)

    if args.demo_only:
        return

    # Interactive prompt loop for live classroom/lecturer testing
    print("\nMode Interaktif Aktif! Ketik kalimat ulasan Bahasa Indonesia untuk diuji.")
    print("Ketik 'q' atau 'exit' lalu tekan Enter untuk keluar.\n")
    while True:
        try:
            user_input = input("Masukkan kalimat ulasan > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nKeluar dari demo interaktif. Terima kasih!")
            break

        if not user_input:
            continue
        if user_input.lower() in {"q", "quit", "exit"}:
            print("Keluar dari demo interaktif. Terima kasih!")
            break

        res = predict_single_text(
            user_input, word_to_idx, lstm_model, lstm_cfg, tokenizer, bert_model, bert_cfg, device
        )
        print_prediction_card(res, header="Input Live Interaktif")


if __name__ == "__main__":
    main()
