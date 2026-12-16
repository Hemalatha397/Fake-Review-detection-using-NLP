
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# ---------------- PAGE CONFIGURATION ----------------
st.set_page_config(
    page_title="Fake Review Detection",
    page_icon="🔍",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

MODEL_PATH = MODEL_DIR / "best_model.joblib"
INFO_PATH = MODEL_DIR / "model_info.json"
COMPARISON_PATH = MODEL_DIR / "model_comparison.csv"

# ---------------- CUSTOM STYLE ----------------
st.markdown("""
<style>
    .main-title {
        font-size: 36px;
        font-weight: 700;
        color: #2563eb;
        text-align: center;
    }
    .sub-title {
        text-align: center;
        color: #64748b;
        font-size: 17px;
    }
    .section-title {
        color: #1d4ed8;
        font-size: 24px;
        font-weight: 600;
    }
    .result-card {
        padding: 18px;
        border-radius: 12px;
        background-color: #f1f5f9;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD TRAINED MODEL ----------------
@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)

model = load_model()

# ---------------- SIDEBAR ----------------
st.sidebar.title("🔍 Fake Review Detection")
page = st.sidebar.radio(
    "Navigate",
    [
        "Home",
        "Algorithm Comparison",
        "Confusion Matrices",
        "Test a Review",
        "About Project"
    ]
)

st.sidebar.markdown("---")
st.sidebar.caption("NLP + Machine Learning")
st.sidebar.caption("Academic Mini Project")

# ---------------- HOME PAGE ----------------
if page == "Home":
    st.markdown(
        '<div class="main-title">Fake Review Detection</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="sub-title">'
        'Comparative Analysis of Machine Learning Algorithms Using NLP'
        '</div>',
        unsafe_allow_html=True
    )

    st.write("")
    st.info(
        "This system analyses product review text and predicts "
        "whether it resembles a fake or genuine review based on "
        "patterns learned from the training dataset."
    )

    st.markdown("### Project Overview")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("ML Algorithms", "3")
        st.caption("Naive Bayes, Logistic Regression, Linear SVM")

    with col2:
        st.metric("Text Processing", "TF-IDF")
        st.caption("Converts review text into numerical features")

    with col3:
        st.metric("Evaluation", "F1-score")
        st.caption("Used alongside other performance metrics")

    st.markdown("---")
    st.markdown("### How It Works")

    st.markdown("""
    1. **Input:** A labelled product-review dataset.
    2. **Preprocessing:** Prepare review text and labels.
    3. **Feature extraction:** Apply TF-IDF.
    4. **Model training:** Train three machine learning algorithms.
    5. **Evaluation:** Compare accuracy, precision, recall and F1-score.
    6. **Prediction:** Use the saved best model to classify new text.
    """)

    if model is None:
        st.warning(
            "Trained model not found. Run train_model.py first "
            "to create models/best_model.joblib."
        )
    else:
        st.success("Trained model loaded successfully.")

# ---------------- ALGORITHM COMPARISON ----------------
elif page == "Algorithm Comparison":
    st.title("📊 Algorithm Performance Comparison")

    if not COMPARISON_PATH.exists():
        st.warning(
            "Comparison file not found. Run train_model.py first "
            "to generate models/model_comparison.csv."
        )
    else:
        df = pd.read_csv(COMPARISON_PATH)

        st.markdown("### Performance Metrics")
        st.dataframe(df, use_container_width=True, hide_index=True)

        # Find metric columns without assuming exact capitalization.
        normalized = {
            str(column).strip().lower().replace("-", "_").replace(" ", "_"):
            column
            for column in df.columns
        }

        metric_aliases = {
            "accuracy": ["accuracy", "accuracy_score"],
            "precision": ["precision", "precision_score"],
            "recall": ["recall", "recall_score"],
            "f1_score": ["f1_score", "f1", "f1_score_weighted"]
        }

        selected_metrics = {}
        for metric, aliases in metric_aliases.items():
            for alias in aliases:
                if alias in normalized:
                    selected_metrics[metric] = normalized[alias]
                    break

        if selected_metrics:
            st.markdown("### Visual Comparison")

            chart_df = df.copy()
            chart_df = chart_df.set_index(df.columns[0])

            usable = [
                column for column in selected_metrics.values()
                if column in chart_df.columns
            ]

            if usable:
                st.bar_chart(chart_df[usable])

        st.caption(
            "Compare all algorithms using the same test set. "
            "The best model should be selected using your actual "
            "evaluation results."
        )

# ---------------- CONFUSION MATRICES ----------------
elif page == "Confusion Matrices":
    st.title("📉 Confusion Matrices")
    st.write(
        "Confusion matrices show correct and incorrect predictions "
        "for the fake and genuine review classes."
    )

    matrix_files = {
        "Multinomial Naive Bayes":
            MODEL_DIR / "multinomial_naive_bayes_confusion_matrix.png",
        "Logistic Regression":
            MODEL_DIR / "logistic_regression_confusion_matrix.png",
        "Linear SVM":
            MODEL_DIR / "linear_svm_confusion_matrix.png"
    }

    found = False

    for name, image_path in matrix_files.items():
        if image_path.exists():
            found = True
            st.subheader(name)
            st.image(
                str(image_path),
                caption=f"Confusion Matrix - {name}",
                use_container_width=True
            )
        else:
            st.warning(
                f"{name}: {image_path.name} not found. "
                "Generate the matrix in train_model.py first."
            )

    if not found:
        st.info(
            f"Expected image files inside: {MODEL_DIR}"
        )

# ---------------- REVIEW PREDICTION ----------------
elif page == "Test a Review":
    st.title("📝 Test a Product Review")

    st.write(
        "Enter a product review below and use your saved model "
        "to obtain a prediction."
    )

    if model is None:
        st.error(
            "Trained model not found. Run train_model.py first "
            "and check the models folder."
        )
    else:
        review_text = st.text_area(
            "Enter product review",
            placeholder=(
                "Example: The product quality is excellent "
                "and it works exactly as described."
            ),
            height=150
        )

        if st.button("Analyze Review", type="primary"):
            if not review_text.strip():
                st.warning("Please enter a review before analyzing.")
            else:
                try:
                    # Works with a saved sklearn pipeline that
                    # includes TF-IDF and the trained classifier.
                    prediction = model.predict([review_text])[0]
                    label = str(prediction).strip().upper()

                    st.markdown("### Prediction Result")

                    if label == "CG":
                        st.error("Prediction: Fake Review (CG)")
                    elif label == "OR":
                        st.success("Prediction: Genuine Review (OR)")
                    elif label in ("1", "1.0"):
                        st.error("Prediction: Fake Review")
                    elif label in ("0", "0.0"):
                        st.success("Prediction: Genuine Review")
                    else:
                        st.info(f"Predicted label: {prediction}")

                    st.caption(
                        "This is a model prediction, not proof that "
                        "a review is fake or genuine."
                    )

                except Exception as error:
                    st.error(f"Prediction failed: {error}")
                    st.caption(
                        "Check that the saved model expects raw review "
                        "text and that its preprocessing matches training."
                    )

# ---------------- ABOUT PROJECT ----------------
elif page == "About Project":
    st.title("ℹ️ About the Project")

    st.markdown("""
    **Project Title:** Comparative Analysis of Machine Learning
    Algorithms for Fake Review Detection Using NLP

    **Objective:** To compare three machine learning algorithms
    for classifying product reviews.

    **Algorithms Used:**
    - Multinomial Naive Bayes
    - Logistic Regression
    - Linear Support Vector Machine (Linear SVM)

    **NLP Technique:** TF-IDF feature extraction.

    **Evaluation Metrics:** Accuracy, precision, recall, F1-score
    and confusion matrix.

    **Technology Stack:** Python, Pandas, Scikit-learn,
    Joblib and Streamlit.

    **Intended Application:** Support e-commerce platforms and
    consumers in identifying potentially misleading reviews.
    """)
