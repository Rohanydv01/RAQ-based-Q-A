import os
import re
import pandas as pd
import docx
import PyPDF2

def clean_text(text):
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def extract_text(file_path):
    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".txt":
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            return clean_text(f.read())

    elif ext == ".pdf":
        text = ""
        with open(file_path, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            for page in reader.pages:
                t = page.extract_text() or ""
                if t:
                    text += t + "\n"
        return clean_text(text)

    elif ext == ".docx":
        doc = docx.Document(file_path)
        paragraphs = "\n".join(p.text.strip() for p in doc.paragraphs if p.text.strip())
        return clean_text(paragraphs)

    elif ext == ".csv":
        df = pd.read_csv(file_path)
        return clean_text(df.to_string(index=False))

    else:
        return ""
