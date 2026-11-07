"""
Exploratory Data Analysis (EDA) module for Name That LLM competition.
Generates comprehensive text statistics, class-level stylistic features,
prompt-level distributions, leakage analysis, and figures.
"""

from pathlib import Path
import string
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"


def compute_text_metrics(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["char_count"] = df["text"].astype(str).str.len()
    df["word_count"] = df["text"].astype(str).apply(lambda t: len(t.split()))
    df["avg_word_length"] = df["char_count"] / (df["word_count"] + 1e-5)
    df["sentence_count"] = df["text"].astype(str).apply(lambda t: max(1, t.count(".") + t.count("!") + t.count("?")))
    
    # Punctuation analysis
    for p in [":", ";", "-", "—", '"', "'", "(", ")", ",", "!", "?"]:
        df[f"punct_{p}"] = df["text"].astype(str).apply(lambda t: t.count(p))
    df["total_punct"] = df["text"].astype(str).apply(lambda t: sum(1 for c in t if c in string.punctuation))
    df["punct_ratio"] = df["total_punct"] / (df["char_count"] + 1e-5)
    df["uppercase_count"] = df["text"].astype(str).apply(lambda t: sum(1 for c in t if c.isupper()))
    df["digit_count"] = df["text"].astype(str).apply(lambda t: sum(1 for c in t if c.isdigit()))

    return df


def generate_eda():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    train_path = DATA_DIR / "train.csv"
    test_path = DATA_DIR / "test.csv"
    
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    
    train_df = compute_text_metrics(train_df)
    test_df = compute_text_metrics(test_df)
    
    # 1. Length distributions & Class statistics
    class_stats = train_df.groupby("model").agg(
        sample_count=("id", "count"),
        mean_char_count=("char_count", "mean"),
        std_char_count=("char_count", "std"),
        median_char_count=("char_count", "median"),
        min_char_count=("char_count", "min"),
        max_char_count=("char_count", "max"),
        mean_word_count=("word_count", "mean"),
        std_word_count=("word_count", "std"),
        median_word_count=("word_count", "median"),
        mean_avg_word_length=("avg_word_length", "mean"),
        mean_punct_ratio=("punct_ratio", "mean"),
        mean_sentence_count=("sentence_count", "mean"),
    ).reset_index()

    # 2. Prompt-wise distribution
    prompt_grouped = train_df.groupby("prompt_id")["model"].nunique()
    prompts_with_all_18 = (prompt_grouped == 18).sum()
    prompts_with_17 = (prompt_grouped == 17).sum()
    
    # Identify which class is missing in the 17-model prompt
    all_models = set(train_df["model"].unique())
    missing_info = []
    for pid, group in train_df.groupby("prompt_id"):
        present_models = set(group["model"].unique())
        missing = all_models - present_models
        if missing:
            missing_info.append((pid, list(missing)))

    # 3. Leakage Checks
    # Check if any test text overlaps with train text
    overlap_texts = set(train_df["text"]).intersection(set(test_df["text"]))
    train_duplicates = train_df.duplicated(subset=["text"]).sum()

    # 4. Generate Visualizations
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    
    # Figure 1: Word Count per Model Boxplot
    fig, ax = plt.subplots(figsize=(14, 7))
    order = class_stats.sort_values(by="median_word_count", ascending=False)["model"]
    sns.boxplot(data=train_df, x="model", y="word_count", order=order, ax=ax, palette="viridis")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", fontsize=9)
    ax.set_title("Word Count Distribution by LLM Class (Sorted by Median)", fontsize=13, weight="bold")
    ax.set_xlabel("LLM Model Target", fontsize=11)
    ax.set_ylabel("Word Count", fontsize=11)
    plt.tight_layout()
    fig1_path = REPORTS_DIR / "eda_word_length_distribution.png"
    plt.savefig(fig1_path, dpi=200)
    plt.close()

    # Figure 2: Character Count & Punctuation Density
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    sns.kdeplot(data=train_df, x="char_count", hue="model", common_norm=False, ax=axes[0], legend=False, alpha=0.3)
    axes[0].set_title("Character Count Density across 18 LLM Models", fontsize=12, weight="bold")
    axes[0].set_xlabel("Character Count")

    sns.barplot(data=class_stats.sort_values("mean_punct_ratio", ascending=False), 
                x="mean_punct_ratio", y="model", ax=axes[1], palette="mako")
    axes[1].set_title("Mean Punctuation Density per Character by Model", fontsize=12, weight="bold")
    axes[1].set_xlabel("Punctuation / Character Count")
    plt.tight_layout()
    fig2_path = REPORTS_DIR / "eda_character_and_punctuation.png"
    plt.savefig(fig2_path, dpi=200)
    plt.close()

    # 5. Write reports/eda_report.md
    report_md_path = REPORTS_DIR / "eda_report.md"
    with open(report_md_path, "w", encoding="utf-8") as f:
        f.write("# Name That LLM - Exploratory Data Analysis Report\n\n")
        f.write("## 1. Executive Summary\n")
        f.write(f"- **Total Training Samples**: {len(train_df)}\n")
        f.write(f"- **Total Test Samples**: {len(test_df)}\n")
        f.write(f"- **Total Target Classes**: {train_df['model'].nunique()}\n")
        f.write(f"- **Unique Prompts (`prompt_id`)**: {train_df['prompt_id'].nunique()}\n")
        f.write(f"- **Prompts with all 18 models present**: {prompts_with_all_18}\n")
        f.write(f"- **Prompts with 17 models present**: {prompts_with_17} (Missing model: {missing_info})\n")
        f.write(f"- **Exact Duplicate Texts in Train**: {train_duplicates}\n")
        f.write(f"- **Exact Train-Test Text Overlap**: {len(overlap_texts)}\n\n")

        f.write("## 2. Text Length and Complexity Statistics\n\n")
        f.write("Overall training text metrics:\n\n")
        overall_stats = train_df[["char_count", "word_count", "avg_word_length", "sentence_count", "punct_ratio"]].describe().T
        f.write(overall_stats.to_markdown() + "\n\n")

        f.write("## 3. Class-Level Stylometric Profiles\n\n")
        f.write("Per-class aggregated text characteristics:\n\n")
        f.write(class_stats.sort_values(by="mean_word_count", ascending=False).to_markdown(index=False) + "\n\n")

        f.write("## 4. Key Stylistic Distinctions Between Models\n")
        shortest_model = class_stats.loc[class_stats['mean_word_count'].idxmin()]
        longest_model = class_stats.loc[class_stats['mean_word_count'].idxmax()]
        highest_punct = class_stats.loc[class_stats['mean_punct_ratio'].idxmax()]
        lowest_punct = class_stats.loc[class_stats['mean_punct_ratio'].idxmin()]
        f.write(f"- **Longest Output Model**: `{longest_model['model']}` (Mean {longest_model['mean_word_count']:.1f} words, {longest_model['mean_char_count']:.1f} chars)\n")
        f.write(f"- **Shortest Output Model**: `{shortest_model['model']}` (Mean {shortest_model['mean_word_count']:.1f} words, {shortest_model['mean_char_count']:.1f} chars)\n")
        f.write(f"- **Highest Punctuation Density**: `{highest_punct['model']}` ({highest_punct['mean_punct_ratio']*100:.2f}%)\n")
        f.write(f"- **Lowest Punctuation Density**: `{lowest_punct['model']}` ({lowest_punct['mean_punct_ratio']*100:.2f}%)\n\n")

        f.write("## 5. Data Leakage Assessment & Validation Strategy\n")
        f.write("1. **Prompt Confounding**: All 18 models respond to identical underlying prompts. Random row-level K-Fold splitting would result in the exact same prompt appearing in both train and validation sets, allowing the model to memorize prompt topics rather than LLM authorship stylometry.\n")
        f.write("2. **Required Validation Scheme**: 5-Fold `StratifiedGroupKFold` grouped on `prompt_id`. This strictly isolates unseen prompts in the validation fold, exactly reflecting test evaluation.\n")
        f.write("3. **Preprocessing Leakage**: Vectorizer tokenizers and vocabulary must be fit strictly on training fold splits and never on the validation folds or test set.\n\n")

        f.write("## 6. Generated Visualizations\n")
        f.write(f"- `reports/eda_word_length_distribution.png`\n")
        f.write(f"- `reports/eda_character_and_punctuation.png`\n")

    print("EDA completed successfully.")
    print(f"Report: {report_md_path}")
    print(f"Figures: {fig1_path}, {fig2_path}")


if __name__ == "__main__":
    generate_eda()

