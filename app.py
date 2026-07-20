"""
app.py
Streamlit web app for the Resume Screening Classifier.

Run:
    streamlit run app.py
"""

import os
import joblib
import streamlit as st

from src.resume_parser import extract_resume_text
from src.match_utils import compute_match_score, get_matched_keywords, clean_text

st.set_page_config(page_title="Resume Screening Classifier", page_icon="📄", layout="centered")

MODEL_PATH = os.path.join("models", "resume_classifier.pkl")
VECTORIZER_PATH = os.path.join("models", "tfidf_vectorizer.pkl")


@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(VECTORIZER_PATH):
        return None, None
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    return model, vectorizer


def main():
    st.title("📄 Resume Screening Classifier")
    st.write(
        "Upload a resume, predict its job category, and compare it against a "
        "job description to get a match score."
    )

    model, vectorizer = load_model()
    if model is None:
        st.error(
            "Model not found. Please run the following commands first:\n\n"
            "1. `python src/generate_dataset.py`\n"
            "2. `python src/train_model.py`"
        )
        return

    uploaded_file = st.file_uploader(
        "Upload Resume (PDF, DOCX, or TXT)", type=["pdf", "docx", "txt"]
    )

    jd_text = st.text_area(
        "Paste Job Description (optional, for match scoring)", height=180
    )

    if uploaded_file is not None:
        try:
            resume_text = extract_resume_text(uploaded_file)
        except ValueError as e:
            st.error(str(e))
            return

        if not resume_text.strip():
            st.warning("Could not extract any text from this file.")
            return

        st.subheader("Extracted Resume Text (preview)")
        st.text_area("Preview", resume_text[:1000], height=150, disabled=True)

        # Predict category
        cleaned = clean_text(resume_text)
        vec = vectorizer.transform([cleaned])
        prediction = model.predict(vec)[0]
        probabilities = model.predict_proba(vec)[0]
        confidence = max(probabilities) * 100

        st.subheader("Predicted Category")
        st.success(f"**{prediction}** (confidence: {confidence:.1f}%)")

        # Show top 3 category probabilities
        top_indices = probabilities.argsort()[-3:][::-1]
        st.write("Top matching categories:")
        for idx in top_indices:
            st.write(f"- {model.classes_[idx]}: {probabilities[idx]*100:.1f}%")

        # Match score against JD if provided
        if jd_text.strip():
            st.subheader("Match Score Against Job Description")
            score = compute_match_score(resume_text, jd_text)
            st.metric(label="Match Score", value=f"{score}%")

            if score >= 70:
                st.success("Strong match with the job description.")
            elif score >= 40:
                st.warning("Moderate match. Consider tailoring the resume further.")
            else:
                st.error("Low match. Resume may need significant tailoring.")

            matched_keywords = get_matched_keywords(resume_text, jd_text)
            if matched_keywords:
                st.write("**Matched Keywords:**")
                st.write(", ".join(matched_keywords))
            else:
                st.write("No strong keyword overlap found.")


if __name__ == "__main__":
    main()
