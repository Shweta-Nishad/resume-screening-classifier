"""
resume_parser.py
Utility functions to extract raw text from uploaded resume files (PDF, DOCX, TXT).
"""

import io
import PyPDF2
import docx


def extract_text_from_pdf(file_obj):
    reader = PyPDF2.PdfReader(file_obj)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    return text


def extract_text_from_docx(file_obj):
    document = docx.Document(file_obj)
    text = "\n".join([para.text for para in document.paragraphs])
    return text


def extract_text_from_txt(file_obj):
    return file_obj.read().decode("utf-8", errors="ignore")


def extract_resume_text(uploaded_file):
    """
    uploaded_file: a file-like object with a .name attribute (e.g. Streamlit UploadedFile)
    Returns extracted plain text.
    """
    filename = uploaded_file.name.lower()

    if filename.endswith(".pdf"):
        return extract_text_from_pdf(uploaded_file)
    elif filename.endswith(".docx"):
        return extract_text_from_docx(uploaded_file)
    elif filename.endswith(".txt"):
        return extract_text_from_txt(uploaded_file)
    else:
        raise ValueError("Unsupported file type. Please upload a PDF, DOCX, or TXT file.")
