"""
match_utils.py
Utility functions for computing a match score between a resume and a job description,
and for extracting overlapping keywords.
"""

import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def compute_match_score(resume_text, jd_text):
    """
    Returns a similarity score (0-100) between resume and job description
    using TF-IDF + cosine similarity.
    """
    docs = [clean_text(resume_text), clean_text(jd_text)]
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(docs)
    score = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
    return round(score * 100, 2)


def get_matched_keywords(resume_text, jd_text, top_n=15):
    """
    Returns a list of important keywords from the job description
    that also appear in the resume text.
    """
    resume_clean = clean_text(resume_text)
    jd_clean = clean_text(jd_text)

    vectorizer = TfidfVectorizer(stop_words="english", max_features=50)
    vectorizer.fit([jd_clean])
    jd_keywords = vectorizer.get_feature_names_out()

    resume_words = set(resume_clean.split())
    matched = [kw for kw in jd_keywords if kw in resume_words]

    return matched[:top_n]
