
from pathlib import Path
import json

import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

# ==================================================
# 1. FILE PATHS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "fake_reviews(1).csv"
OUTPUT_DIR = BASE_DIR / "models"
OUTPUT_DIR.mkdir(exist_ok=True)

# ==================================================
# 2. LOAD DATASET
# ==================================================

if not DATA_FILE.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_FILE}\n"
        "Place fake_reviews(1).csv in the same folder "
        "as train_model.py."
    )

df = pd.read_csv(DATA_FILE, encoding="utf-8-sig")

# Clean column names
df.columns = (
    df.columns.astype(str)
    .str.replace("\ufeff", "", regex=False)
    .str.strip()
    .str.lower()
)

# FIX: Your dataset uses text_, not text
if "text_" in df.columns and "text" not in df.columns:
    df.rename(columns={"text_": "text"}, inplace=True)

print("Detected columns:", df.columns.tolist())
print("Original dataset shape:", df.shape)

# Check required columns
required_columns = ["text", "label"]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(
            f"Missing '{column}' column. "
            f"Available columns: {df.columns.tolist()}"
        )

# ==================================================
# 3. CLEAN DATA
# ==================================================

df = df.dropna(subset=["text", "label"]).copy()

df["text"] = df["text"].astype(str).str.strip()
df["label"] = df["label"].astype(str).str.strip().str.upper()

# Remove empty reviews
df = df[df["text"] != ""].copy()

# Remove unexpected label values
print("\nOriginal label counts:")
print(df["label"].value_counts())

# This mapping assumes CG = computer-generated
# and OR = original review. Verify with your dataset source.
LABEL_MAP = {
    "CG": "Fake",
    "OR": "Genuine",
}

unknown_labels = sorted(set(df["label"]) - set(LABEL_MAP))

if unknown_labels:
    raise ValueError(
        f"Unexpected labels: {unknown_labels}. "
        "Check the dataset's label definitions."
    )

df["label"] = df["label"].map(LABEL_MAP)

if df["label"].nunique() != 2:
    raise ValueError("The dataset must contain both classes.")

print("\nCleaned dataset shape:", df.shape)
print("\nFinal label counts:")
print(df["label"].value_counts())

# ==================================================
# 4. SPLIT DATASET
# ==================================================

X = df["text"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

print("\nTraining reviews:", len(X_train))
print("Testing reviews:", len(X_test))

# ==================================================
# 5. DEFINE THREE ALGORITHMS
# ==================================================

algorithms = {
    "Multinomial Naive Bayes": MultinomialNB(),

    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42,
    ),

    "Linear SVM": LinearSVC(
        class_weight="balanced",
        random_state=42,
    ),
}

results = []
trained_models = {}

# ==================================================
# 6. TRAIN AND EVALUATE EACH ALGORITHM
# ==================================================

for name, classifier in algorithms.items():

    print("\n" + "=" * 55)
    print("Training:", name)
    print("=" * 55)

    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                strip_accents="unicode",
                ngram_range=(1, 2),
                max_features=30000,
                sublinear_tf=True,
            ),
        ),
        ("classifier", classifier),
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test,
        predictions,
        pos_label="Fake",
        zero_division=0,
    )

    recall = recall_score(
        y_test,
        predictions,
        pos_label="Fake",
        zero_division=0,
    )

    f1 = f1_score(
        y_test,
        predictions,
        pos_label="Fake",
        zero_division=0,
    )

    results.append({
        "Algorithm": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
    })

    trained_models[name] = model

    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")

    print("\nClassification report:")
    print(classification_report(
        y_test,
        predictions,
        labels=["Fake", "Genuine"],
        zero_division=0,
    ))

   # Save confusion matrix
    cm = confusion_matrix(
        y_test,
        predictions,
        labels=["Fake", "Genuine"],
    )

    plt.figure(figsize=(6, 4))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Fake", "Genuine"],
        yticklabels=["Fake", "Genuine"],
    )

    plt.title(f"Confusion Matrix - {name}")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.tight_layout()

    filename = (
        name.lower().replace(" ", "_")
        .replace("-", "_")
    )

    plt.savefig(
        OUTPUT_DIR / f"{filename}_confusion_matrix.png",
        dpi=150,
    )

    plt.close()
 

    

# ==================================================
# 7. COMPARE THE THREE ALGORITHMS
# ==================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1 Score",
    ascending=False,
).reset_index(drop=True)

print("\n" + "=" * 65)
print("THREE-ALGORITHM COMPARISON")
print("=" * 65)

print(
    results_df.to_string(
        index=False,
        formatters={
            "Accuracy": "{:.4f}".format,
            "Precision": "{:.4f}".format,
            "Recall": "{:.4f}".format,
            "F1 Score": "{:.4f}".format,
        },
    )
)

results_df.to_csv(
    OUTPUT_DIR / "model_comparison.csv",
    index=False,
)

# Save comparison chart
chart_data = results_df.set_index("Algorithm")[
    ["Accuracy", "Precision", "Recall", "F1 Score"]
]

chart_data.plot(
    kind="bar",
    figsize=(11, 6),
)

plt.title("Comparison of Fake Review Detection Algorithms")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.xticks(rotation=15, ha="right")
plt.legend(loc="lower right")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "algorithm_comparison.png",
    dpi=150,
)

plt.close()

# ==================================================
# 8. SAVE THE BEST MODEL
# ==================================================

best_name = results_df.iloc[0]["Algorithm"]
best_model = trained_models[best_name]

joblib.dump(
    best_model,
    OUTPUT_DIR / "best_model.joblib",
)

model_info = {
    "best_model": best_name,
    "text_column": "text",
    "original_text_column": "text_",
    "label_column": "label",
    "label_mapping": LABEL_MAP,
    "selection_metric": "F1 Score",
}

with open(
    OUTPUT_DIR / "model_info.json",
    "w",
    encoding="utf-8",
) as file:
    json.dump(model_info, file, indent=4)

# ==================================================
# 9. COMPLETION
# ==================================================

print("\n" + "=" * 55)
print("TRAINING COMPLETED SUCCESSFULLY!")
print("=" * 55)

print("Best model based on F1 Score:", best_name)
print("Saved model:", OUTPUT_DIR / "best_model.joblib")
print("Comparison table:", OUTPUT_DIR / "model_comparison.csv")
print("Comparison graph:", OUTPUT_DIR / "algorithm_comparison.png")
print("Confusion matrices:", OUTPUT_DIR)

print("\nNext step: Run your Streamlit app.")
