"""
Phase 1 Post-Processing & Calibration Suite for Name That LLM.
Zero-GPU-retraining upgrades:
  1A. Temperature-damped Sinkhorn uniform-marginal calibration (optimizes Balanced Accuracy)
  1B. Prompt-Cluster Soft-Hungarian / Sinkhorn joint assignment (works with or without prompt_id)
  1C. Upgraded Structural & Formatting Sibling Residual (markdown, LaTeX, bullets, transitions)

All parameters are evaluated strictly via Leave-One-Fold-Out (LOFO) on StratifiedGroupKFold(prompt_id).
"""

from pathlib import Path
import json
import re
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp, softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.validate import get_cv_splitter, verify_zero_leakage, evaluate_predictions

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
REPORTS_DIR = PROJECT_ROOT / "reports"

# ==============================================================================
# 1A. Sinkhorn Uniform-Marginal Calibration
# ==============================================================================

def sinkhorn_calibrate(
    probs: np.ndarray,
    temperature: float = 1.0,
    damping: float = 0.5,
    n_iters: int = 20,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Apply temperature-damped Sinkhorn-Knopp scaling to push column marginals
    toward uniform (N / K), directly targeting Balanced Accuracy.
    """
    P = np.clip(np.asarray(probs, dtype=np.float64), eps, None)
    if temperature != 1.0:
        log_p = np.log(P) / max(temperature, 1e-3)
        P = softmax(log_p, axis=1)
    else:
        P = P / P.sum(axis=1, keepdims=True)

    N, K = P.shape
    target_col_sum = N / K
    P_sk = P.copy()

    for _ in range(n_iters):
        col_sums = np.maximum(P_sk.sum(axis=0, keepdims=True), eps)
        P_sk = P_sk * (target_col_sum / col_sums)
        row_sums = np.maximum(P_sk.sum(axis=1, keepdims=True), eps)
        P_sk = P_sk / row_sums

    blended = (1.0 - damping) * P + damping * P_sk
    blended /= np.maximum(blended.sum(axis=1, keepdims=True), eps)
    return blended


# ==============================================================================
# 1B. Prompt-Cluster Soft-Hungarian Joint Assignment
# ==============================================================================

def discover_prompt_clusters(
    texts: list[str],
    sim_threshold: float = 0.28,
    max_cluster_size: int = 18,
) -> np.ndarray:
    """
    Discover latent prompt clusters from response texts alone (no prompt_id needed,
    test-safe) using TF-IDF cosine similarity + connected-component capping.
    """
    n = len(texts)
    if n <= 1:
        return np.zeros(n, dtype=np.int32)

    vec = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=12000,
        min_df=2,
        stop_words="english",
        sublinear_tf=True,
    )
    X = vec.fit_transform([str(t)[:1200] for t in texts])
    # Compute sparse cosine similarity in chunks to stay memory-safe
    clusters = -np.ones(n, dtype=np.int32)
    cid = 0
    chunk = 512
    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        sim_block = (X[start:end] @ X.T).toarray()
        for local_i in range(end - start):
            i = start + local_i
            if clusters[i] != -1:
                continue
            neighbors = np.where(sim_block[local_i] >= sim_threshold)[0]
            unassigned = [j for j in neighbors if clusters[j] == -1]
            # Sort by similarity descending and cap at max_cluster_size
            unassigned.sort(key=lambda j: sim_block[local_i, j], reverse=True)
            chosen = unassigned[:max_cluster_size]
            for j in chosen:
                clusters[j] = cid
            cid += 1
    return clusters


def prompt_cluster_hungarian(
    probs: np.ndarray,
    cluster_ids: np.ndarray,
    alpha: float = 0.25,
    margin_gate: float = 0.25,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Within each prompt cluster of size >= 2 and <= K, solve linear sum assignment
    (Hungarian) on -log(P) to discourage duplicate model assignments on the same prompt,
    then softly blend one-hot assignment boost onto uncertain rows (margin < margin_gate).
    """
    P = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0)
    P = P / P.sum(axis=1, keepdims=True)
    N, K = P.shape
    out = P.copy()

    if alpha <= 0.0:
        return out

    # Compute top-2 margin per row
    sorted_p = np.sort(P, axis=1)
    margins = sorted_p[:, -1] - sorted_p[:, -2]

    unique_clusters, counts = np.unique(cluster_ids, return_counts=True)
    for cid, cnt in zip(unique_clusters, counts):
        if cnt < 2 or cnt > K:
            continue
        idx = np.where(cluster_ids == cid)[0]
        cost = -np.log(P[idx])
        row_ind, col_ind = linear_sum_assignment(cost)
        for r, c in zip(row_ind, col_ind):
            row_i = idx[r]
            if margins[row_i] < margin_gate:
                boost = np.zeros(K, dtype=np.float64)
                boost[c] = 1.0
                gate = (margin_gate - margins[row_i]) / max(margin_gate, eps)
                w = alpha * gate
                out[row_i] = (1.0 - w) * out[row_i] + w * boost

    out /= np.maximum(out.sum(axis=1, keepdims=True), eps)
    return out


# ==============================================================================
# 1C. Upgraded Structural & Formatting Sibling Residual
# ==============================================================================

MARKERS = (
    ",", ".", ";", ":", "!", "?", "—", "–", "’", "“", "”",
    "'", '"', "(", ")", "[", "]", "*", "**", " - ", "  ",
)
FUNCTIONS = (
    "the", "and", "but", "which", "however", "therefore", "moreover", "because", "perhaps",
    "might", "would", "could", "should", "also", "although", "overall", "finally", "we", "you", "i",
)
TRANSITIONS = (
    "here's", "here is", "certainly", "sure", "of course", "in summary",
    "to summarize", "key takeaways", "in conclusion", "note that", "importantly",
)
WORDS_RE = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?")
MD_H2_RE = re.compile(r"(?m)^##\s+")
MD_H3_RE = re.compile(r"(?m)^###\s+")
BULLET_DASH_RE = re.compile(r"(?m)^\s*-\s+")
BULLET_STAR_RE = re.compile(r"(?m)^\s*\*\s+")
BULLET_NUM_RE = re.compile(r"(?m)^\s*\d+\.\s+")
CODE_FENCE_RE = re.compile(r"```")
LATEX_DOLLAR_RE = re.compile(r"\$\$")
LATEX_BRACKET_RE = re.compile(r"\\\[|\\\]|\\\(|\\\)")


def extract_upgraded_sibling_features(texts: list[str]) -> np.ndarray:
    """Extract lexical + structural/markdown/LaTeX/transition features for sibling disambiguation."""
    rows = []
    for value in texts:
        if not isinstance(value, str):
            value = str(value)
        counts = np.array([value.count(m) for m in MARKERS], dtype=np.float64)
        tokens = WORDS_RE.findall(value)
        n = max(1, len(tokens))
        chars = max(1, len(value))
        lengths = np.array([len(t) for t in tokens] or [0], dtype=float)
        lower = [t.lower() for t in tokens]
        lower_text = value.lower()

        shape = [
            np.log1p(len(tokens)),
            np.log1p(len(value)),
            chars / n,
            len(set(lower)) / n,
            lengths.mean(),
            lengths.std(),
            sum(c.isupper() for c in value) / chars,
            sum(c.isdigit() for c in value) / chars,
            sum(ord(c) > 127 for c in value) / chars,
            sum(c.isspace() for c in value) / chars,
        ]
        structural = [
            len(MD_H2_RE.findall(value)) / max(1, value.count("\n") + 1),
            len(MD_H3_RE.findall(value)) / max(1, value.count("\n") + 1),
            len(BULLET_DASH_RE.findall(value)) / max(1, value.count("\n") + 1),
            len(BULLET_STAR_RE.findall(value)) / max(1, value.count("\n") + 1),
            len(BULLET_NUM_RE.findall(value)) / max(1, value.count("\n") + 1),
            len(CODE_FENCE_RE.findall(value)) / n,
            len(LATEX_DOLLAR_RE.findall(value)) / n,
            len(LATEX_BRACKET_RE.findall(value)) / n,
            value.count("\n\n") / max(1, value.count("\n") + 1),
        ]
        trans = [lower_text.count(p) / n for p in TRANSITIONS]
        funcs = [lower.count(w) / n for w in FUNCTIONS]
        rows.append(np.r_[shape, structural, counts / n, funcs, trans])
    return np.asarray(rows, dtype=np.float64)


class UpgradedSiblingResidual:
    """Mass-preserving within-family log-ratio refinement using upgraded structural features."""

    def __init__(self, labels: list[str], strength: float = 0.12):
        self.labels = list(labels)
        self.strength = strength
        self.families = [
            np.array([i for i, label in enumerate(self.labels) if label.startswith(f + "-")])
            for f in ("claude", "gpt", "gemini", "glm")
        ]
        self.models = []

    def fit(self, texts: list[str], target: np.ndarray):
        x = extract_upgraded_sibling_features(texts)
        target = np.asarray(target)
        self.models = []
        for columns in self.families:
            if len(columns) < 2:
                continue
            selected = np.isin(target, np.asarray(self.labels)[columns])
            if selected.sum() < 10:
                continue
            model = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=0.04, max_iter=500, class_weight="balanced", random_state=166),
            )
            model.fit(x[selected], target[selected])
            self.models.append((columns, model))
        return self

    def predict_probs(self, base_probs: np.ndarray, texts: list[str]) -> np.ndarray:
        x = extract_upgraded_sibling_features(texts)
        evidence = np.ones((len(x), len(self.labels)), dtype=np.float64)
        for columns, model in self.models:
            p = model.predict_proba(x)
            for j, label in enumerate(model.classes_):
                evidence[:, self.labels.index(label)] = p[:, j]

        z = np.log(np.clip(np.asarray(base_probs, dtype=np.float64), 1e-15, 1.0))
        result = z.copy()
        for columns in self.families:
            if len(columns) < 2:
                continue
            p = softmax(z[:, columns], axis=1)
            q = np.maximum(evidence[:, columns], 1e-15)
            q /= q.sum(axis=1, keepdims=True)
            top = np.partition(p, -2, axis=1)[:, -2:]
            gate = np.clip((0.65 - (top[:, 1] - top[:, 0])) / 0.65, 0.0, 1.0) * self.strength
            mixed = (1.0 - gate[:, None]) * p + gate[:, None] * q
            result[:, columns] = logsumexp(z[:, columns], axis=1, keepdims=True) + np.log(mixed)
        return softmax(result, axis=1)


# ==============================================================================
# LOFO OOF Evaluation Harness
# ==============================================================================

def evaluate_oof_phase1(oof_csv: Path, name: str) -> dict:
    """Evaluate Phase 1 upgrades strictly with Leave-One-Fold-Out (LOFO) on StratifiedGroupKFold."""
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    oof_df = pd.read_csv(oof_csv)
    assert len(oof_df) == len(train_df), f"Row mismatch: {len(oof_df)} vs {len(train_df)}"

    classes = sorted(train_df["model"].unique().tolist())
    prob_cols = [f"prob_{c}" for c in classes]
    base_probs = oof_df[prob_cols].to_numpy(dtype=np.float64)
    y_true = train_df["model"].to_numpy()
    texts = train_df["text"].fillna("").astype(str).tolist()

    cv = get_cv_splitter(n_splits=5, shuffle=True, random_state=42)
    splits = list(cv.split(train_df, train_df["model"], groups=train_df["prompt_id"]))
    verify_zero_leakage(train_df, "prompt_id", splits)

    # Baseline OOF
    base_preds = np.asarray(classes)[base_probs.argmax(axis=1)]
    base_eval = evaluate_predictions(y_true, base_preds, classes)

    # Step 1C: Fold-safe UpgradedSiblingResidual
    oof_sib_probs = np.zeros_like(base_probs)
    for tr_idx, va_idx in splits:
        res_model = UpgradedSiblingResidual(classes, strength=0.12).fit(
            [texts[i] for i in tr_idx],
            y_true[tr_idx],
        )
        oof_sib_probs[va_idx] = res_model.predict_probs(
            base_probs[va_idx],
            [texts[i] for i in va_idx],
        )
    sib_preds = np.asarray(classes)[oof_sib_probs.argmax(axis=1)]
    sib_eval = evaluate_predictions(y_true, sib_preds, classes)

    # Step 1A: LOFO-tuned Sinkhorn Calibration
    damping_grid = [0.0, 0.2, 0.35, 0.5, 0.65, 0.8]
    temp_grid = [0.85, 1.0, 1.15]
    oof_sk_probs = np.zeros_like(base_probs)
    selected_sk_params = []
    for fold_i, (tr_idx, va_idx) in enumerate(splits):
        best_cfg = (0.5, 1.0)
        best_score = -1.0
        for d in damping_grid:
            for t in temp_grid:
                cand = sinkhorn_calibrate(oof_sib_probs[tr_idx], temperature=t, damping=d)
                sc = evaluate_predictions(y_true[tr_idx], np.asarray(classes)[cand.argmax(1)], classes)["balanced_accuracy"]
                if sc > best_score:
                    best_score = sc
                    best_cfg = (d, t)
        selected_sk_params.append({"fold": fold_i + 1, "damping": best_cfg[0], "temperature": best_cfg[1]})
        oof_sk_probs[va_idx] = sinkhorn_calibrate(
            oof_sib_probs[va_idx], temperature=best_cfg[1], damping=best_cfg[0]
        )
    sk_preds = np.asarray(classes)[oof_sk_probs.argmax(axis=1)]
    sk_eval = evaluate_predictions(y_true, sk_preds, classes)

    # Step 1B: LOFO-tuned Prompt-Cluster Hungarian (discovered from text alone, zero prompt_id leakage)
    alpha_grid = [0.0, 0.15, 0.25, 0.35]
    gate_grid = [0.15, 0.25, 0.35]
    oof_final_probs = np.zeros_like(base_probs)
    selected_hung_params = []

    # Discover clusters per fold split independently (no cross-fold leakage)
    for fold_i, (tr_idx, va_idx) in enumerate(splits):
        tr_clusters = discover_prompt_clusters([texts[i] for i in tr_idx])
        va_clusters = discover_prompt_clusters([texts[i] for i in va_idx])
        best_cfg = (0.0, 0.25)
        best_score = -1.0
        for a in alpha_grid:
            for g in gate_grid:
                cand = prompt_cluster_hungarian(oof_sk_probs[tr_idx], tr_clusters, alpha=a, margin_gate=g)
                sc = evaluate_predictions(y_true[tr_idx], np.asarray(classes)[cand.argmax(1)], classes)["balanced_accuracy"]
                if sc > best_score:
                    best_score = sc
                    best_cfg = (a, g)
        selected_hung_params.append({"fold": fold_i + 1, "alpha": best_cfg[0], "margin_gate": best_cfg[1]})
        oof_final_probs[va_idx] = prompt_cluster_hungarian(
            oof_sk_probs[va_idx], va_clusters, alpha=best_cfg[0], margin_gate=best_cfg[1]
        )

    final_preds = np.asarray(classes)[oof_final_probs.argmax(axis=1)]
    final_eval = evaluate_predictions(y_true, final_preds, classes)

    return {
        "source": name,
        "baseline": {"balanced_accuracy": base_eval["balanced_accuracy"], "macro_f1": base_eval["macro_f1"]},
        "after_1c_sibling_residual": {"balanced_accuracy": sib_eval["balanced_accuracy"], "macro_f1": sib_eval["macro_f1"]},
        "after_1a_sinkhorn_lofo": {
            "balanced_accuracy": sk_eval["balanced_accuracy"],
            "macro_f1": sk_eval["macro_f1"],
            "selected_params": selected_sk_params,
        },
        "after_1b_cluster_hungarian_lofo": {
            "balanced_accuracy": final_eval["balanced_accuracy"],
            "macro_f1": final_eval["macro_f1"],
            "selected_params": selected_hung_params,
        },
        "net_delta_bal_acc": round(final_eval["balanced_accuracy"] - base_eval["balanced_accuracy"], 5),
    }


def main():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    candidates = [
        ("Stage6_OpenPool_OOF", OUTPUTS_DIR / "stage6_open_pool_oof_predictions.csv"),
        ("Stage6_Forensic_OOF", OUTPUTS_DIR / "stage6_oof_predictions.csv"),
        ("Stage5_E17_A2_OOF", OUTPUTS_DIR / "stage5_e17_a2_oof_predictions.csv"),
    ]
    results = []
    for name, path in candidates:
        if path.is_file():
            cols = pd.read_csv(path, nrows=1).columns
            if not any(c.startswith("prob_") for c in cols):
                continue
            print(f"\n--- Evaluating Phase 1 on {name} ---")
            res = evaluate_oof_phase1(path, name)
            results.append(res)
            print(
                f"Base: {res['baseline']['balanced_accuracy']:.5f} -> "
                f"+1C Sibling: {res['after_1c_sibling_residual']['balanced_accuracy']:.5f} -> "
                f"+1A Sinkhorn: {res['after_1a_sinkhorn_lofo']['balanced_accuracy']:.5f} -> "
                f"+1B ClusterHungarian: {res['after_1b_cluster_hungarian_lofo']['balanced_accuracy']:.5f} "
                f"(Net: {res['net_delta_bal_acc']:+.5f})"
            )

    out_path = REPORTS_DIR / "phase1_oof_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved Phase 1 OOF benchmark to {out_path}")


if __name__ == "__main__":
    main()
