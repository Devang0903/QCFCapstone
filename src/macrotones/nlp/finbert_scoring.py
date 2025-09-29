# src/macrotones/nlp/finbert_scoring.py
import glob
from pathlib import Path
import numpy as np
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import nltk

RAW = Path("data/raw/fomc")
OUT = Path("data/interim"); OUT.mkdir(parents=True, exist_ok=True)
MODEL = "yiyanghkust/finbert-tone"

try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt")

def _score_text(tokenizer, model, text: str) -> np.ndarray:
    """Score text using FinBERT in chunks."""
    # Split text into sentences for chunking
    import nltk
    try:
        sentences = nltk.sent_tokenize(text)
    except:
        # Fallback to simple splitting
        sentences = text.split('. ')
    
    scores = []
    chunk_size = 3  # Process 3 sentences at a time
    for i in range(0, len(sentences), chunk_size):
        chunk = '. '.join(sentences[i:i+chunk_size])
        if len(chunk.strip()) < 10:  # Skip very short chunks
            continue
            
        try:
            # Tokenize and truncate if necessary
            enc = tokenizer(
                chunk,
                truncation=True,
                max_length=512,
                padding=True,
                return_tensors="pt"
            )
            
            with torch.no_grad():
                outputs = model(**enc)
                logits = outputs.logits
                probs = torch.softmax(logits, dim=-1)
                scores.append(probs.cpu().numpy()[0])
        except Exception as e:
            print(f"Warning: Failed to score chunk: {e}")
            continue
    
    if not scores:
        return np.array([np.nan, np.nan, np.nan])
    
    # Average across all chunks
    return np.vstack(scores).mean(axis=0)

def main():
    files = sorted(glob.glob(str(RAW / "*.txt")))
    if not files:
        print(f"No .txt files in {RAW}. Run: PYTHONPATH=src uv run python -m macrotones.data.fetch_fomc")
        return

    tok = AutoTokenizer.from_pretrained(MODEL)
    mdl = AutoModelForSequenceClassification.from_pretrained(MODEL)

    rows = []
    for f in files:
        stem = Path(f).stem  # expects YYYY-MM[-DD]_...
        dt = pd.to_datetime(stem[:10], errors="coerce")
        if pd.isna(dt):
            dt = pd.to_datetime(stem[:7] + "-01", errors="coerce")
        if pd.isna(dt):
            continue
        txt = Path(f).read_text(encoding="utf-8", errors="ignore")
        pos, neu, neg = _score_text(tok, mdl, txt)
        rows.append({"date": dt, "pos": pos, "neu": neu, "neg": neg})

    df = pd.DataFrame(rows).dropna().sort_values("date")
    if df.empty:
        print("No scored docs."); return

    # Convert to month-end timestamps
    periods = df["date"].dt.to_period("M")
    df["date"] = periods.dt.to_timestamp(how="end")
    g = df.groupby("date")[["pos", "neu", "neg"]]
    agg = g.mean()
    agg["pos_minus_neg"] = agg["pos"] - agg["neg"]
    agg["tone_std"] = g.std(ddof=0).mean(axis=1).fillna(0)

    # richer features
    agg["tone_ewm_3m"] = agg["pos_minus_neg"].ewm(span=3, min_periods=1).mean()
    agg["tone_ewm_6m"] = agg["pos_minus_neg"].ewm(span=6, min_periods=1).mean()
    agg["pos_z"] = (agg["pos"] - agg["pos"].rolling(24, min_periods=12).mean()) / agg["pos"].rolling(24, min_periods=12).std()
    agg["neg_z"] = (agg["neg"] - agg["neg"].rolling(24, min_periods=12).mean()) / agg["neg"].rolling(24, min_periods=12).std()

    out = OUT / "nlp_regime_scores.parquet"
    agg.to_parquet(out)
    print(f"Saved NLP monthly tone: {agg.shape} -> {out}")
    print("Dates:", agg.index.min(), "→", agg.index.max())

if __name__ == "__main__":
    main()
