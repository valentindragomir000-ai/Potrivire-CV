"""
Potrivire CV – anunțuri de stagiu: funcțiile refolosibile din notebook + recomandare din linia de comandă.

Folosire:
    python src/potrivire.py --cv cv.txt [--k 5] [--model models/model_final.joblib]

Încarcă modelul salvat în notebook (TF-IDF + scaler + regresie logistică), descarcă anunțurile publice,
le etichetează pe domenii, calculează cele 5 caracteristici pentru fiecare pereche CV–anunț și afișează top k.
"""
import argparse
import re

import joblib
import numpy as np
import pandas as pd

JOBS_URL = "https://huggingface.co/datasets/jacob-hugging-face/job-descriptions/resolve/main/training_data.csv"

FIELD_RULES = [
    ("INFORMATION-TECHNOLOGY", r"software|developer|systems? admin|\bit\b|technical support|help ?desk|data (analyst|scien|engineer)|programmer|devops|cyber|security analyst|database|machine learning|full.?stack|front.?end|back.?end|cloud"),
    ("DESIGNER", r"design|\bux\b|\bui\b|graphic|art director|creative director"),
    ("ACCOUNTANT", r"accountant|accounting|bookkeep|payroll|audit|\btax"),
    ("FINANCE", r"financ|equity research|investment|controller|treasur"),
    ("BANKING", r"bank|teller|loan|mortgage|credit"),
    ("HEALTHCARE", r"nurs|medical|health|clinic|patient|pharm|therap|physician|dental|caregiver|hospital"),
    ("SALES", r"sales|retail|cashier|store associate|account executive|merchandis"),
    ("BUSINESS-DEVELOPMENT", r"business development|partnership|growth"),
    ("HR", r"human resources|\bhr\b|recruit|talent|people operations|career coach"),
    ("ADVOCATE", r"attorney|lawyer|legal|paralegal|counsel"),
    ("TEACHER", r"teacher|tutor|instructor|educat|professor|school"),
    ("CHEF", r"chef|\bcook|kitchen|culinary|restaurant"),
    ("CONSTRUCTION", r"construction|site super|foreman|carpent|electrician|plumb"),
    ("ENGINEERING", r"engineer|mechanical|electrical|civil"),
    ("PUBLIC-RELATIONS", r"public relations|\bpr\b|communications|marketing|social media|brand"),
    ("DIGITAL-MEDIA", r"content|video|media|\bseo\b|digital"),
    ("FITNESS", r"fitness|personal trainer|gym|yoga"),
    ("AVIATION", r"aviation|pilot|aircraft|flight|airline|airport"),
    ("AGRICULTURE", r"agricultur|farm|crop|agronom"),
    ("AUTOMOBILE", r"automotive|mechanic|vehicle|auto "),
    ("APPAREL", r"apparel|fashion|clothing|textile"),
    ("ARTS", r"artist|musician|theater|theatre|museum|\barts?\b"),
    ("BPO", r"call center|customer service|customer support|customer care"),
    ("CONSULTANT", r"consult"),
]


def clean_text(s):
    """Scoate spațiile în plus (pasul de curățare din notebook)."""
    return re.sub(r"\s+", " ", str(s)).strip()


def field_from_title(title):
    """Domeniul unui anunț, dedus din titlu cu reguli pe cuvinte cheie (prima regulă care se potrivește)."""
    t = str(title).lower()
    for field, pattern in FIELD_RULES:
        if re.search(pattern, t):
            return field
    return None


def load_jobs():
    """Descarcă anunțurile, le curăță și le păstrează doar pe cele cu domeniu (555)."""
    jobs = pd.read_csv(JOBS_URL, usecols=["company_name", "position_title", "job_description"])
    jobs["text"] = (jobs["position_title"].astype(str) + ". " + jobs["job_description"].astype(str)).map(clean_text)
    jobs = jobs.drop_duplicates("text")
    jobs = jobs[jobs["job_description"].astype(str).str.len() >= 200].reset_index(drop=True)
    jobs["field"] = jobs["position_title"].map(field_from_title)
    return jobs.dropna(subset=["field"]).reset_index(drop=True)


def embed_long(model, texts, chunk_words=100, max_chunks=6):
    """Vector de sens pentru texte lungi: media vectorilor bucăților de ~100 de cuvinte."""
    chunks, owner = [], []
    for i, t in enumerate(texts):
        w = t.split()
        parts = [" ".join(w[k:k + chunk_words]) for k in range(0, len(w), chunk_words)][:max_chunks] or [""]
        chunks += parts
        owner += [i] * len(parts)
    V = model.encode(chunks, normalize_embeddings=True, batch_size=64)
    owner = np.array(owner)
    M = np.stack([V[owner == i].mean(axis=0) for i in range(len(texts))])
    return M / np.linalg.norm(M, axis=1, keepdims=True)


def pair_features(cv_txt, jobs, tfidf, cv_emb, job_emb):
    """Cele 5 caracteristici ale perechii CV–anunț, pentru toate anunțurile."""
    cv_vec = tfidf.transform([cv_txt])
    job_vecs = tfidf.transform(jobs["text"].values)
    head = tfidf.transform([cv_txt[:200]])
    titles = tfidf.transform(jobs["position_title"].values)
    cv_words = set(cv_vec.indices)
    overlap = []
    for i in range(job_vecs.shape[0]):
        row = job_vecs.getrow(i)
        top = set(row.indices[np.argsort(row.data)[::-1][:30]])
        overlap.append(len(top & cv_words) / max(len(top), 1))
    return pd.DataFrame({
        "tfidf_cos": (job_vecs @ cv_vec.T).toarray().ravel(),
        "title_cos": (titles @ head.T).toarray().ravel(),
        "word_overlap": overlap,
        "len_ratio": np.abs(np.log(len(cv_txt) / jobs["text"].str.len().values)),
        "emb_cos": job_emb @ cv_emb,
    })


def recommend(cv_txt, bundle, jobs, emb_model, job_emb, k=5):
    cv_txt = clean_text(cv_txt)
    cv_emb = embed_long(emb_model, [cv_txt])[0]
    X = pair_features(cv_txt, jobs, bundle["tfidf"], cv_emb, job_emb)[bundle["features"]]
    out = jobs.assign(scor=bundle["model"].predict_proba(X)[:, 1])
    return out.nlargest(k, "scor")[["position_title", "company_name", "field", "scor"]].round(2)


def main():
    ap = argparse.ArgumentParser(description="Recomandă anunțuri de stagiu pentru un CV.")
    ap.add_argument("--cv", required=True, help="fișier text cu CV-ul")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--model", default="models/model_final.joblib")
    a = ap.parse_args()
    from sentence_transformers import SentenceTransformer
    bundle = joblib.load(a.model)
    emb_model = SentenceTransformer(bundle["embedding_model"])
    jobs = load_jobs()
    job_emb = embed_long(emb_model, jobs["text"].tolist())
    with open(a.cv, encoding="utf-8") as f:
        print(recommend(f.read(), bundle, jobs, emb_model, job_emb, a.k).to_string(index=False))


if __name__ == "__main__":
    main()
