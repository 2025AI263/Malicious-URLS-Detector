"""
data.py
-------
CSV load + clean + binary label banana.

Support: Kaggle 'Malicious URLs Dataset' (columns: url, type)
         Kaggle 'Phishing Site URLs'     (columns: URL, Label = good/bad)
"""
import pandas as pd

BENIGN_VALUES = {"benign", "good", "legitimate", "0", "safe"}


def load_data(path: str, sample=None, seed: int = 42) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]

    if "url" not in df.columns:
        raise ValueError(f"'url' column nahi mila. Columns: {list(df.columns)}")
    label_col = next((c for c in ("type", "label", "class", "result") if c in df.columns), None)
    if label_col is None:
        raise ValueError(f"Label column nahi mila. Columns: {list(df.columns)}")

    df = df[["url", label_col]].rename(columns={label_col: "type"})
    df = df.dropna().drop_duplicates(subset="url")          # duplicates -> leakage
    df["type"] = df["type"].astype(str).str.strip().str.lower()
    # Project convention: 0 = benign, 1 = malicious (phishing/malware/defacement).
    # Unknown non-benign labels are treated as malicious; inspect this list before training.
    print("Labels found in dataset:", sorted(df["type"].unique().tolist()))
    df["label"] = (~df["type"].isin(BENIGN_VALUES)).astype(int)
    print("Label mapping: benign values -> 0; all other values -> 1 (malicious)")

    if sample and sample < len(df):
        df = df.sample(sample, random_state=seed)
    return df.reset_index(drop=True)
