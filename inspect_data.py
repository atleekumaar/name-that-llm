"""
Name That LLM - Dataset Inspection Script
Analyzes train.csv, test.csv, and sample_submission.parquet
"""

import sys
from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"
REPORT_DIR = Path(__file__).resolve().parent / "reports"

FILES = [
    DATA_DIR / "train.csv",
    DATA_DIR / "test.csv",
    DATA_DIR / "sample_submission.parquet",
]


def inspect_file(filepath: Path) -> dict:
    if not filepath.exists():
        print(f"Error: {filepath} does not exist.")
        return {}

    is_parquet = filepath.suffix == ".parquet"
    df = pd.read_parquet(filepath) if is_parquet else pd.read_csv(filepath)

    info = {
        "filename": filepath.name,
        "path": str(filepath),
        "shape": df.shape,
        "rows": len(df),
        "cols": len(df.columns),
        "columns": df.columns.tolist(),
        "dtypes": df.dtypes.to_dict(),
        "missing": df.isnull().sum().to_dict(),
        "missing_pct": (df.isnull().sum() / len(df) * 100).to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_ids": int(df["id"].duplicated().sum()) if "id" in df.columns else None,
    }

    print("=" * 80)
    print(f"FILE: {filepath.name}")
    print("=" * 80)
    print(f"Dimensions: {info['rows']} rows x {info['cols']} columns")
    print(f"Full duplicate rows: {info['duplicate_rows']}")
    if info["duplicate_ids"] is not None:
        print(f"Duplicate 'id' values: {info['duplicate_ids']}")

    print("\n--- Columns & Data Types & Missing Values ---")
    summary_df = pd.DataFrame({
        "Dtype": df.dtypes.astype(str),
        "Non-Null Count": df.notnull().sum(),
        "Missing Count": df.isnull().sum(),
        "Missing %": (df.isnull().sum() / len(df) * 100).round(2),
        "Unique Values": df.nunique(),
    })
    print(summary_df.to_string())

    if "model" in df.columns and filepath.name == "train.csv":
        print("\n--- Target Class ('model') Distribution ---")
        class_counts = df["model"].value_counts()
        class_pct = (df["model"].value_counts(normalize=True) * 100).round(2)
        dist_df = pd.DataFrame({"Count": class_counts, "Percentage (%)": class_pct})
        print(dist_df.to_string())
        info["class_distribution"] = dist_df

    if "prompt_id" in df.columns:
        unique_prompts = df["prompt_id"].nunique()
        print(f"\n--- Prompt ID Analysis ---")
        print(f"Unique prompt_ids: {unique_prompts}")
        prompt_counts = df["prompt_id"].value_counts()
        print(f"Prompts per prompt_id summary:")
        print(f"  Min responses per prompt: {prompt_counts.min()}")
        print(f"  Max responses per prompt: {prompt_counts.max()}")
        print(f"  Mean responses per prompt: {prompt_counts.mean():.2f}")
        info["unique_prompt_ids"] = unique_prompts

    print("\n--- Sample Records (First 2 rows, text truncated to 120 chars) ---")
    sample_df = df.head(2).copy()
    if "text" in sample_df.columns:
        sample_df["text"] = sample_df["text"].astype(str).str.slice(0, 120) + "..."
    print(sample_df.to_string())
    print("\n")

    return info


def generate_markdown_report(results: list[dict], output_path: Path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("# Name That LLM - Dataset Inspection Report\n\n")
        f.write("Generated automatically by `inspect_data.py`.\n\n")

        for r in results:
            if not r:
                continue
            f.write(f"## File: `{r['filename']}`\n\n")
            f.write(f"- **Path**: `{r['path']}`\n")
            f.write(f"- **Dimensions**: {r['rows']} rows x {r['cols']} columns\n")
            f.write(f"- **Duplicate Rows**: {r['duplicate_rows']}\n")
            if r.get("duplicate_ids") is not None:
                f.write(f"- **Duplicate IDs**: {r['duplicate_ids']}\n")
            if "unique_prompt_ids" in r:
                f.write(f"- **Unique `prompt_id` Count**: {r['unique_prompt_ids']}\n")

            f.write("\n### Column Summary\n\n")
            f.write("| Column | Dtype | Missing Count | Missing % |\n")
            f.write("| --- | --- | --- | --- |\n")
            for col in r["columns"]:
                f.write(f"| `{col}` | `{r['dtypes'][col]}` | {r['missing'][col]} | {r['missing_pct'][col]:.2f}% |\n")

            if "class_distribution" in r:
                f.write("\n### Target Distribution (`model`)\n\n")
                f.write("| Model Class | Count | Percentage (%) |\n")
                f.write("| --- | --- | --- |\n")
                for cls, row in r["class_distribution"].iterrows():
                    f.write(f"| `{cls}` | {row['Count']} | {row['Percentage (%)']}% |\n")

            f.write("\n---\n\n")

    print(f"Markdown report generated at: {output_path}")


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    for filepath in FILES:
        res = inspect_file(filepath)
        results.append(res)

    report_file = REPORT_DIR / "dataset_inspection_report.md"
    generate_markdown_report(results, report_file)


if __name__ == "__main__":
    main()

