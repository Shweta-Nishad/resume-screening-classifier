# Resume Screening Classifier

An NLP-based tool that classifies resumes into job categories and scores how well a resume matches a given job description. Built with Python, scikit-learn, and Streamlit.

## Demo

### Resume Upload & Category Prediction
![Upload and Prediction](screenshots/app-demo-1.png)

### Match Score & Keywords
![Match Score](screenshots/app-demo-2.png)

## Features

- **Resume Category Prediction** — Classifies an uploaded resume into one of six job categories (Data Science, Web Development, Salesforce Developer, HR, Digital Marketing, DevOps) using a TF-IDF + Logistic Regression model.
- **Job Description Match Score** — Computes a similarity score (0-100%) between a resume and a pasted job description using TF-IDF and cosine similarity.
- **Keyword Overlap** — Highlights which important keywords from the job description are also present in the resume.
- **Multi-format Support** — Accepts resumes in PDF, DOCX, or TXT format.
- **Interactive Web App** — Built with Streamlit for a simple, no-setup-required UI.

## Tech Stack

- Python 3.9+
- scikit-learn (TF-IDF Vectorizer, Logistic Regression, Cosine Similarity)
- Pandas
- Streamlit (web interface)
- PyPDF2 / python-docx (file parsing)

## Project Structure

```
resume-screening-classifier/
├── app.py                     # Streamlit web app
├── requirements.txt
├── data/
│   └── resumes.csv            # Generated synthetic training dataset
├── models/
│   ├── resume_classifier.pkl  # Trained Logistic Regression model
│   └── tfidf_vectorizer.pkl   # Fitted TF-IDF vectorizer
└── src/
    ├── generate_dataset.py    # Creates the synthetic training dataset
    ├── train_model.py         # Trains and saves the classifier
    ├── resume_parser.py       # Extracts text from PDF/DOCX/TXT files
    └── match_utils.py         # Resume-to-JD match scoring logic
```

## Setup Instructions

1. Clone the repository
   ```bash
   git clone https://github.com/<your-username>/resume-screening-classifier.git
   cd resume-screening-classifier
   ```

2. Install dependencies
   ```bash
   pip install -r requirements.txt
   ```

3. Generate the training dataset
   ```bash
   python src/generate_dataset.py
   ```

4. Train the model
   ```bash
   python src/train_model.py
   ```

5. Run the app
   ```bash
   streamlit run app.py
   ```

6. Open the local URL shown in the terminal (usually `http://localhost:8501`)

## How It Works

1. **Dataset**: A synthetic dataset of resumes is generated across six job categories, each with realistic skill sets, tools, and summaries.
2. **Training**: Resume text is cleaned and vectorized using TF-IDF (unigrams + bigrams), then passed to a Logistic Regression classifier.
3. **Prediction**: An uploaded resume is parsed to plain text, cleaned, vectorized, and classified into one of the six categories with a confidence score.
4. **Matching**: If a job description is provided, cosine similarity between the resume's and JD's TF-IDF vectors produces a match score, and shared important keywords are surfaced.

## Note on the Dataset

The training data used here is **synthetically generated** (see `src/generate_dataset.py`) rather than scraped from real resumes, to keep the project self-contained and avoid privacy/licensing concerns. Because the synthetic categories have fairly distinct vocabularies, the model achieves very high accuracy on this data. For a production-grade version, this would need to be retrained on a real-world, more heterogeneous resume dataset (such as the public Kaggle Resume Dataset) to properly test generalization.

## Future Improvements

- Retrain on a real-world resume dataset for more robust generalization
- Add support for extracting structured fields (name, email, phone, skills list) using regex or spaCy NER
- Use sentence embeddings (e.g. Sentence-BERT) instead of TF-IDF for more semantic matching
- Add a ranking system to screen multiple resumes against one job description at once
- Deploy the app publicly via Streamlit Community Cloud

## Author

Shweta Nishad
B.Tech CSE (Data Science), JD College of Engineering and Management, Nagpur
