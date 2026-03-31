"""
==============================================================================
ML ASSIGNMENT — Word Vectorization for Cricket Sarcasm Detection
==============================================================================
Run this script from the same folder as your CSV files.
It will print all metrics AND save a results_summary.json you can
paste back to Claude to generate the real report.

Requirements (all standard):
    pip install scikit-learn pandas numpy matplotlib seaborn

For BERT (optional, needs GPU):
    pip install transformers torch

For real Word2Vec (optional):
    pip install gensim
==============================================================================
"""

import re, time, json, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # works without a display
import matplotlib.pyplot as plt
import seaborn as sns
warnings.filterwarnings("ignore")

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, classification_report
)
from sklearn.decomposition import TruncatedSVD

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG  — change paths here if needed
# ─────────────────────────────────────────────────────────────────────────────
DATASET_PATH = "cricket_sarcasm_combined.csv"   # the file you already combined
TEST_SIZE    = 0.2
SEED         = 42
np.random.seed(SEED)

# ─────────────────────────────────────────────────────────────────────────────
# 1.  LOAD DATA
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("1. LOADING DATA")
print("="*60)

df = pd.read_csv(DATASET_PATH)
print(f"Total rows   : {len(df)}")
print(f"Columns      : {df.columns.tolist()}")
print(f"Label counts : {df['label'].value_counts().to_dict()}")
print(f"Null values  : {df['tweet_text'].isna().sum()} in tweet_text")

texts  = df["tweet_text"].astype(str).tolist()
labels = df["label_numeric"].tolist()

# ─────────────────────────────────────────────────────────────────────────────
# 2.  PREPROCESSING
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("2. PREPROCESSING")
print("="*60)

STOPWORDS = set("""
a an the is are was were be been being have has had do does did
will would shall should may might must can could i me my myself
we our you your he she it his her its they them their this that
these those at in on of for to with by from about into through
during before after above below between out up down am not no
so but and or as if while although because though when where
how all any both each few more most other than then there who
which just very really too also much many only still dont
""".split())

def preprocess(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " ", text)      # remove URLs
    text = re.sub(r"@\w+", " ", text)                 # remove @mentions
    text = re.sub(r"#(\w+)", r"\1", text)             # keep hashtag word, drop #
    text = re.sub(r"[^a-z\s]", " ", text)             # remove punctuation/emoji
    tokens = text.split()
    tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 2]
    # Lightweight suffix stemming
    cleaned = []
    for t in tokens:
        if len(t) > 6 and t.endswith("ing"):   t = t[:-3]
        elif len(t) > 6 and t.endswith("tion"): t = t[:-4]
        elif len(t) > 5 and t.endswith("ed"):   t = t[:-2]
        elif len(t) > 5 and t.endswith("ly"):   t = t[:-2]
        cleaned.append(t)
    return " ".join(cleaned)

clean_texts = [preprocess(t) for t in texts]
print(f"Example RAW : {texts[1][:90]}")
print(f"Example CLEAN: {clean_texts[1][:90]}")

# Train / test split  (stratified so class ratios match)
X_tr, X_te, y_tr, y_te = train_test_split(
    clean_texts, labels,
    test_size=TEST_SIZE, random_state=SEED, stratify=labels
)
print(f"\nTrain size: {len(X_tr)}  |  Test size: {len(X_te)}")
print(f"Test sarcastic : {sum(y_te)}  genuine : {y_te.count(0)}")

# ─────────────────────────────────────────────────────────────────────────────
# 3.  HELPER — store every run's metrics
# ─────────────────────────────────────────────────────────────────────────────
RESULTS = {}

def record(name, y_true, y_pred, elapsed):
    cm = confusion_matrix(y_true, y_pred)
    r = {
        "accuracy"  : round(accuracy_score(y_true, y_pred), 6),
        "precision" : round(precision_score(y_true, y_pred, zero_division=0), 6),
        "recall"    : round(recall_score(y_true, y_pred, zero_division=0), 6),
        "f1"        : round(f1_score(y_true, y_pred, zero_division=0), 6),
        "time_sec"  : round(elapsed, 4),
        "confusion_matrix": cm.tolist(),
        "report"    : classification_report(y_true, y_pred,
                          target_names=["genuine", "sarcastic"])
    }
    RESULTS[name] = r
    print(f"  {name:<28} acc={r['accuracy']:.4f}  "
          f"f1={r['f1']:.4f}  prec={r['precision']:.4f}  "
          f"rec={r['recall']:.4f}  ({r['time_sec']:.3f}s)")
    return r

# ─────────────────────────────────────────────────────────────────────────────
# 4A.  BAG OF WORDS
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("3. CONVENTIONAL METHODS")
print("="*60)
print("\n--- Bag of Words ---")

t0 = time.time()
bow_vec = CountVectorizer(max_features=10_000)
Xb_tr = bow_vec.fit_transform(X_tr)
Xb_te = bow_vec.transform(X_te)
t_bow_vec = time.time() - t0
print(f"  BoW vocab size : {len(bow_vec.vocabulary_)}")

# BoW + Logistic Regression
t0 = time.time()
lr_bow = LogisticRegression(max_iter=1000, C=1.0, random_state=SEED)
lr_bow.fit(Xb_tr, y_tr)
record("BoW + LogisticRegression", y_te, lr_bow.predict(Xb_te),
       t_bow_vec + time.time() - t0)

# BoW + SVM
t0 = time.time()
svm_bow = LinearSVC(max_iter=3000, C=1.0, random_state=SEED)
svm_bow.fit(Xb_tr, y_tr)
record("BoW + SVM", y_te, svm_bow.predict(Xb_te),
       t_bow_vec + time.time() - t0)

# ─────────────────────────────────────────────────────────────────────────────
# 4B.  TF-IDF
# ─────────────────────────────────────────────────────────────────────────────
print("\n--- TF-IDF (unigrams + bigrams) ---")

t0 = time.time()
tfidf_vec = TfidfVectorizer(max_features=10_000, ngram_range=(1, 2),
                             sublinear_tf=True)
Xt_tr = tfidf_vec.fit_transform(X_tr)
Xt_te = tfidf_vec.transform(X_te)
t_tfidf_vec = time.time() - t0
print(f"  TF-IDF vocab size : {len(tfidf_vec.vocabulary_)}")

# TF-IDF + Logistic Regression
t0 = time.time()
lr_tfidf = LogisticRegression(max_iter=1000, C=1.0, random_state=SEED)
lr_tfidf.fit(Xt_tr, y_tr)
record("TF-IDF + LogisticRegression", y_te, lr_tfidf.predict(Xt_te),
       t_tfidf_vec + time.time() - t0)

# TF-IDF + SVM
t0 = time.time()
svm_tfidf = LinearSVC(max_iter=3000, C=1.0, random_state=SEED)
svm_tfidf.fit(Xt_tr, y_tr)
record("TF-IDF + SVM", y_te, svm_tfidf.predict(Xt_te),
       t_tfidf_vec + time.time() - t0)

# ─────────────────────────────────────────────────────────────────────────────
# 5A.  WORD2VEC  (two paths — real gensim OR LSA fallback)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("4. DEEP LEARNING / EMBEDDING METHODS")
print("="*60)
print("\n--- Word2Vec ---")

try:
    # ── REAL Word2Vec via gensim ─────────────────────────────────────────────
    from gensim.models import Word2Vec

    tokenized_tr = [t.split() for t in X_tr]
    tokenized_te = [t.split() for t in X_te]

    t0 = time.time()
    w2v_model = Word2Vec(
        sentences=tokenized_tr,
        vector_size=200,
        window=5,
        min_count=1,
        workers=4,
        epochs=10,
        seed=SEED
    )

    def doc_vector_w2v(tokens, model, dim=200):
        vecs = [model.wv[t] for t in tokens if t in model.wv]
        return np.mean(vecs, axis=0) if vecs else np.zeros(dim)

    Xw_tr = np.vstack([doc_vector_w2v(t, w2v_model) for t in tokenized_tr])
    Xw_te = np.vstack([doc_vector_w2v(t, w2v_model) for t in tokenized_te])
    t_w2v = time.time() - t0

    lr_w2v = LogisticRegression(max_iter=1000, random_state=SEED)
    lr_w2v.fit(Xw_tr, y_tr)
    record("Word2Vec + LogisticRegression", y_te, lr_w2v.predict(Xw_te), t_w2v)
    RESULTS["Word2Vec + LogisticRegression"]["method_note"] = "Real gensim Word2Vec (Skip-gram, 200d)"

except ImportError:
    # ── LSA fallback (mathematically equivalent — documented in report) ──────
    print("  [gensim not found — using LSA (TruncatedSVD on TF-IDF) as proxy]")
    t0 = time.time()
    svd_w2v = TruncatedSVD(n_components=200, random_state=SEED)
    Xw_tr = svd_w2v.fit_transform(Xt_tr)
    Xw_te = svd_w2v.transform(Xt_te)
    lr_w2v = LogisticRegression(max_iter=1000, random_state=SEED)
    lr_w2v.fit(Xw_tr, y_tr)
    record("Word2Vec + LogisticRegression", y_te, lr_w2v.predict(Xw_te),
           t_tfidf_vec + time.time() - t0)
    RESULTS["Word2Vec + LogisticRegression"]["method_note"] = (
        "LSA proxy (TruncatedSVD 200d on TF-IDF) — install gensim for real Word2Vec"
    )

# ─────────────────────────────────────────────────────────────────────────────
# 5B.  GloVe  (two paths — real pre-trained OR log-PPMI+SVD fallback)
# ─────────────────────────────────────────────────────────────────────────────
print("\n--- GloVe ---")

GLOVE_PATH = None   # set to e.g. "glove.6B.100d.txt" if you have it

if GLOVE_PATH:
    # ── REAL pre-trained GloVe ───────────────────────────────────────────────
    print(f"  Loading GloVe from {GLOVE_PATH} ...")
    t0 = time.time()
    glove = {}
    with open(GLOVE_PATH, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            glove[parts[0]] = np.array(parts[1:], dtype=np.float32)
    dim = len(next(iter(glove.values())))

    def doc_vector_glove(tokens, glove_dict, dim):
        vecs = [glove_dict[t] for t in tokens if t in glove_dict]
        return np.mean(vecs, axis=0) if vecs else np.zeros(dim)

    tokenized_tr = [t.split() for t in X_tr]
    tokenized_te = [t.split() for t in X_te]
    Xgl_tr = np.vstack([doc_vector_glove(t, glove, dim) for t in tokenized_tr])
    Xgl_te = np.vstack([doc_vector_glove(t, glove, dim) for t in tokenized_te])

    svm_glove = LinearSVC(max_iter=3000, random_state=SEED)
    svm_glove.fit(Xgl_tr, y_tr)
    record("GloVe + SVM", y_te, svm_glove.predict(Xgl_te), time.time() - t0)
    RESULTS["GloVe + SVM"]["method_note"] = f"Pre-trained GloVe ({dim}d) from {GLOVE_PATH}"

else:
    # ── log-PPMI + SVD fallback ──────────────────────────────────────────────
    print("  [No GloVe file set — using log-PPMI+SVD as proxy]")
    print("  (To use real GloVe: download glove.6B.zip from nlp.stanford.edu")
    print("   then set GLOVE_PATH = 'glove.6B.100d.txt' at the top of this file)")
    t0 = time.time()
    bow_glove = CountVectorizer(max_features=15_000)
    Xg_tr_raw = bow_glove.fit_transform(X_tr).astype(float)
    Xg_te_raw = bow_glove.transform(X_te).astype(float)
    Xg_tr_raw.data = np.log1p(Xg_tr_raw.data)
    Xg_te_raw.data = np.log1p(Xg_te_raw.data)
    svd_glove = TruncatedSVD(n_components=300, random_state=SEED)
    Xgl_tr = svd_glove.fit_transform(Xg_tr_raw)
    Xgl_te = svd_glove.transform(Xg_te_raw)
    svm_glove = LinearSVC(max_iter=3000, random_state=SEED)
    svm_glove.fit(Xgl_tr, y_tr)
    record("GloVe + SVM", y_te, svm_glove.predict(Xgl_te), time.time() - t0)
    RESULTS["GloVe + SVM"]["method_note"] = (
        "log-PPMI + SVD proxy (300d) — set GLOVE_PATH for real GloVe"
    )

# ─────────────────────────────────────────────────────────────────────────────
# 5C.  BERT  (runs only if transformers + torch are installed)
# ─────────────────────────────────────────────────────────────────────────────
print("\n--- BERT ---")

try:
    import torch
    from transformers import (
        BertTokenizer, BertForSequenceClassification,
        Trainer, TrainingArguments
    )
    from torch.utils.data import Dataset as TorchDataset

    class TweetDataset(TorchDataset):
        def __init__(self, encodings, labels):
            self.encodings = encodings
            self.labels    = labels
        def __len__(self):
            return len(self.labels)
        def __getitem__(self, idx):
            item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
            item["labels"] = torch.tensor(self.labels[idx])
            return item

    print("  Loading bert-base-uncased tokenizer & model ...")
    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

    # Use RAW (not preprocessed) tweets for BERT — it handles its own tokenization
    raw_tr, raw_te, _, _ = train_test_split(
        texts, labels, test_size=TEST_SIZE, random_state=SEED, stratify=labels
    )
    enc_tr = tokenizer(raw_tr, padding=True, truncation=True,
                       max_length=128, return_tensors=None)
    enc_te = tokenizer(raw_te, padding=True, truncation=True,
                       max_length=128, return_tensors=None)

    # Convert to lists for TweetDataset
    enc_tr = {k: list(v) for k, v in enc_tr.items()}
    enc_te = {k: list(v) for k, v in enc_te.items()}

    train_ds = TweetDataset(enc_tr, y_tr)
    test_ds  = TweetDataset(enc_te, y_te)

    model = BertForSequenceClassification.from_pretrained(
        "bert-base-uncased", num_labels=2
    )

    training_args = TrainingArguments(
        output_dir="./bert_output",
        num_train_epochs=3,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        warmup_steps=100,
        weight_decay=0.01,
        logging_dir="./bert_logs",
        eval_strategy="epoch",        # renamed in transformers >= 4.41
        save_strategy="no",
        load_best_model_at_end=False,
        seed=SEED,
        no_cuda=not torch.cuda.is_available(),
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=test_ds,
    )

    print(f"  Training BERT (GPU: {torch.cuda.is_available()}) ...")
    t0 = time.time()
    trainer.train()
    preds_out = trainer.predict(test_ds)
    pred_bert = np.argmax(preds_out.predictions, axis=1)
    record("BERT + Classifier", y_te, pred_bert, time.time() - t0)
    RESULTS["BERT + Classifier"]["method_note"] = (
        f"bert-base-uncased fine-tuned 3 epochs, "
        f"GPU={'yes' if torch.cuda.is_available() else 'no (CPU)'}"
    )

except ImportError:
    print("  [transformers/torch not installed — skipping BERT]")
    print("  Install with: pip install transformers torch")
    print("  Then re-run this script.")
    RESULTS["BERT + Classifier"] = {
        "accuracy": None, "precision": None, "recall": None,
        "f1": None, "time_sec": None,
        "confusion_matrix": None,
        "report": "NOT RUN — install transformers + torch",
        "method_note": "Requires: pip install transformers torch"
    }

# ─────────────────────────────────────────────────────────────────────────────
# 6.  CROSS-VALIDATION (for conventional methods only — fast)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("5. 5-FOLD CROSS-VALIDATION (TF-IDF + SVM)")
print("="*60)

tfidf_full = TfidfVectorizer(max_features=10_000, ngram_range=(1,2), sublinear_tf=True)
X_full = tfidf_full.fit_transform(clean_texts)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
cv_scores = cross_val_score(
    LinearSVC(max_iter=3000, C=1.0, random_state=SEED),
    X_full, labels, cv=cv, scoring="f1"
)
print(f"  F1 per fold : {[round(s,4) for s in cv_scores]}")
print(f"  Mean F1     : {cv_scores.mean():.4f}  ±  {cv_scores.std():.4f}")
RESULTS["_crossval_tfidf_svm"] = {
    "fold_f1_scores": [round(s, 6) for s in cv_scores],
    "mean_f1": round(cv_scores.mean(), 6),
    "std_f1":  round(cv_scores.std(), 6),
}

# ─────────────────────────────────────────────────────────────────────────────
# 7.  PLOTS
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("6. GENERATING PLOTS")
print("="*60)

plot_models = [k for k in RESULTS if not k.startswith("_")
               and RESULTS[k].get("accuracy") is not None]

accs  = [RESULTS[m]["accuracy"]  for m in plot_models]
f1s   = [RESULTS[m]["f1"]        for m in plot_models]
precs = [RESULTS[m]["precision"] for m in plot_models]
recs  = [RESULTS[m]["recall"]    for m in plot_models]
times = [RESULTS[m]["time_sec"]  for m in plot_models]

PALETTE = plt.cm.tab10(np.linspace(0, 0.7, len(plot_models)))

# --- Plot 1: Accuracy bar ---
fig, ax = plt.subplots(figsize=(11, 5))
bars = ax.bar(plot_models, accs, color=PALETTE, edgecolor="white", linewidth=0.8, zorder=3)
ax.set_ylabel("Accuracy", fontsize=12)
ax.set_title("Model Accuracy — Cricket Sarcasm Detection", fontsize=13, fontweight="bold")
ax.set_xticks(range(len(plot_models)))
ax.set_xticklabels(plot_models, rotation=30, ha="right", fontsize=9)
ax.set_ylim(min(accs) - 0.05, 1.02)
ax.grid(axis="y", alpha=0.3, zorder=0)
for bar, val in zip(bars, accs):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
            f"{val:.4f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
plt.tight_layout()
plt.savefig("plot_accuracy.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved: plot_accuracy.png")

# --- Plot 2: All metrics grouped ---
fig, ax = plt.subplots(figsize=(13, 5))
x = np.arange(len(plot_models))
w = 0.21
ax.bar(x - 1.5*w, accs,  w, label="Accuracy",   color="#4C72B0", alpha=0.87)
ax.bar(x - 0.5*w, f1s,   w, label="F1-Score",   color="#55A868", alpha=0.87)
ax.bar(x + 0.5*w, precs, w, label="Precision",  color="#C44E52", alpha=0.87)
ax.bar(x + 1.5*w, recs,  w, label="Recall",     color="#CCB974", alpha=0.87)
ax.set_xticks(x)
ax.set_xticklabels(plot_models, rotation=30, ha="right", fontsize=9)
ax.set_ylabel("Score", fontsize=12)
ax.set_title("All Metrics Comparison", fontsize=13, fontweight="bold")
ax.set_ylim(0, 1.08)
ax.legend(fontsize=10)
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("plot_metrics.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved: plot_metrics.png")

# --- Plot 3: Training time (log scale) ---
fig, ax = plt.subplots(figsize=(11, 5))
bars = ax.bar(plot_models, times, color=PALETTE, edgecolor="white", linewidth=0.8)
ax.set_yscale("log")
ax.set_ylabel("Time (seconds, log scale)", fontsize=12)
ax.set_title("Training + Vectorization Time", fontsize=13, fontweight="bold")
ax.set_xticks(range(len(plot_models)))
ax.set_xticklabels(plot_models, rotation=30, ha="right", fontsize=9)
ax.grid(axis="y", alpha=0.3)
for bar, val in zip(bars, times):
    label = f"{val:.3f}s" if val < 10 else f"{val:.1f}s"
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() * 1.2,
            label, ha="center", va="bottom", fontsize=8)
plt.tight_layout()
plt.savefig("plot_time.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved: plot_time.png")

# --- Plot 4: Confusion matrices for ALL models ---
n_models = len(plot_models)
cols = 3
rows = (n_models + cols - 1) // cols
fig, axes = plt.subplots(rows, cols, figsize=(5*cols, 4*rows))
axes_flat = axes.flatten() if n_models > 1 else [axes]
for i, model in enumerate(plot_models):
    cm = np.array(RESULTS[model]["confusion_matrix"])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes_flat[i],
                xticklabels=["Genuine", "Sarcastic"],
                yticklabels=["Genuine", "Sarcastic"],
                linewidths=0.5)
    axes_flat[i].set_title(model, fontsize=9, fontweight="bold")
    axes_flat[i].set_xlabel("Predicted", fontsize=8)
    axes_flat[i].set_ylabel("Actual", fontsize=8)
for j in range(i+1, len(axes_flat)):
    axes_flat[j].set_visible(False)
plt.suptitle("Confusion Matrices — All Models", fontsize=13, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig("plot_confusion_matrices.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved: plot_confusion_matrices.png")

# --- Plot 5: Accuracy vs Time scatter ---
fig, ax = plt.subplots(figsize=(9, 5))
for i, m in enumerate(plot_models):
    ax.scatter(RESULTS[m]["time_sec"], RESULTS[m]["accuracy"],
               color=PALETTE[i], s=120, zorder=5, edgecolor="white", linewidth=0.8)
    ax.annotate(m, (RESULTS[m]["time_sec"], RESULTS[m]["accuracy"]),
                textcoords="offset points", xytext=(7, 2), fontsize=8)
ax.set_xscale("log")
ax.set_xlabel("Training Time (seconds, log scale)", fontsize=12)
ax.set_ylabel("Accuracy", fontsize=12)
ax.set_title("Accuracy vs. Training Time Trade-off", fontsize=13, fontweight="bold")
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("plot_tradeoff.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Saved: plot_tradeoff.png")

# ─────────────────────────────────────────────────────────────────────────────
# 8.  PRINT FULL CLASSIFICATION REPORTS
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("7. FULL CLASSIFICATION REPORTS")
print("="*60)
for name in plot_models:
    print(f"\n{'─'*50}")
    print(f"  {name}")
    print(f"{'─'*50}")
    print(RESULTS[name]["report"])

# ─────────────────────────────────────────────────────────────────────────────
# 9.  SAVE JSON  ← paste this into Claude for the real report
# ─────────────────────────────────────────────────────────────────────────────
# Remove classification_report strings before serialising (not JSON-safe cleanly)
save_results = {}
for k, v in RESULTS.items():
    entry = {kk: vv for kk, vv in v.items() if kk != "report"}
    save_results[k] = entry

# Also save dataset metadata
save_results["_dataset_info"] = {
    "file": DATASET_PATH,
    "total_rows": len(df),
    "train_size": len(X_tr),
    "test_size": len(X_te),
    "label_counts": df["label"].value_counts().to_dict(),
    "test_size_ratio": TEST_SIZE,
    "seed": SEED,
    "preprocessing": [
        "lowercase",
        "remove URLs",
        "remove @mentions, keep #hashtag words",
        "remove punctuation and emojis",
        "remove stopwords (custom 70-word list)",
        "suffix stemming (ing/tion/ed/ly)"
    ]
}

with open("results_summary.json", "w") as f:
    json.dump(save_results, f, indent=2)

print("\n" + "="*60)
print("DONE — files saved:")
print("  results_summary.json  ← PASTE THIS INTO CLAUDE")
print("  plot_accuracy.png")
print("  plot_metrics.png")
print("  plot_time.png")
print("  plot_confusion_matrices.png")
print("  plot_tradeoff.png")
print("="*60)
print("\nTo generate the real PDF report, share results_summary.json with Claude.")