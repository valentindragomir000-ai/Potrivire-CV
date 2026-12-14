# Potrivire CV – stagii de practică cu Machine Learning

Proiect final · Curs Machine Learning (IT School) · Proba practică, decembrie 2026

Un sistem care citește CV-ul unui student și îi recomandă cele mai potrivite 5 anunțuri de stagiu sau job. Modelul final (regresie logistică pe 5 caracteristici, inclusiv similaritate semantică) are **F1 0,57**, **ROC-AUC 0,79** și **precision@5 0,49**: din primele 5 recomandări, în medie 2,5 sunt din domeniul corect, de 10 ori mai bine decât la întâmplare (0,05).

## Cuprins
1. [Problema și contextul de business](#1-problema-și-contextul-de-business)
2. [Dataset-ul](#2-dataset-ul)
3. [Explorarea datelor (EDA)](#3-explorarea-datelor-eda)
4. [Preprocesarea](#4-preprocesarea)
5. [Modelele și de ce le-am ales](#5-modelele-și-de-ce-le-am-ales)
6. [Antrenare și monitorizare](#6-antrenare-și-monitorizare)
7. [Evaluare și comparație](#7-evaluare-și-comparație)
8. [Recomandare, RAG și demo](#8-recomandare-rag-și-demo)
9. [Echitate, limitări, pași următori](#9-echitate-limitări-pași-următori)
10. [Cum rulezi proiectul](#10-cum-rulezi-proiectul)
11. [Structura repository-ului](#11-structura-repository-ului)

## 1. Problema și contextul de business
**Problema:** clasificare binară (o pereche CV–anunț se potrivește sau nu) și clasament (top 5 anunțuri pentru un CV). Tip de proiect: **NLP**.

**Context:** construiesc o platformă de stagii și ucenicie pentru studenți. Studenții aplică „la grămadă”, iar recrutorii citesc un CV în câteva secunde. Modelul ordonează anunțurile pentru fiecare student și CV-urile pentru fiecare recrutor.

**Impact așteptat:** fiecare student vede întâi anunțurile din domeniul lui, recrutorii primesc candidați mai potriviți, iar platforma câștigă încredere. Modelul **recomandă**, nu respinge pe nimeni: decizia rămâne la om.

**Definiția potrivirii:** CV-ul și anunțul sunt din același domeniu profesional (ex. contabil ↔ anunț de contabil).

## 2. Dataset-ul
| Set | Sursă | Exemple | Coloane folosite |
|---|---|---|---|
| CV-uri | [Kaggle Resume Dataset](https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset), copie pe [Hugging Face](https://huggingface.co/datasets/Divyaamith/Kaggle-Resume) | 2.484 (2.481 după curățare) | `ID`, `Resume_str` (textul CV-ului), `Category` (domeniul, 24 de valori). Fișierul are 4 coloane; `Resume_html` nu e folosită. |
| Anunțuri | [job-descriptions pe Hugging Face](https://huggingface.co/datasets/jacob-hugging-face/job-descriptions) | 853 (555 cu domeniu) | `company_name`, `position_title`, `job_description` |

Doar date publice și anonimizate, fără date personale reale. Domeniul anunțurilor a fost dedus din titlu cu reguli pe cuvinte cheie (etichetă slabă). Din cele două seturi am construit **8.264 de perechi** CV–anunț etichetate (25% potriviri).

## 3. Explorarea datelor (EDA)
`head()`, `info()`, `describe()` (pe lungimea textelor), verificarea valorilor lipsă (niciuna) și 10 grafice: CV-uri pe domeniu, anunțuri pe domeniu, distribuția lungimii textelor, cele mai frecvente cuvinte, distribuția similarității, coeficienți și importanța caracteristicilor, curba de loss, matrice de confuzie și curbe ROC, precision@5 pe modele și pe domenii.

**Observații:**
- CV-urile sunt echilibrate pe domenii (~100–120), anunțurile nu: vânzări 117, IT 90, fitness 2. Cinci domenii de CV nu au niciun anunț.
- CV-urile sunt mai lungi decât anunțurile (mediana 757 vs 453 de cuvinte), de aceea comparăm texte cu similaritate cosinus.
- Cuvintele generice apar în ambele tipuri de texte; TF-IDF le dă pondere mică și scoate în față cuvintele specifice domeniului.

![CV-uri pe domeniu](results/figuri/fig_16.png)

## 4. Preprocesarea
| pas | ce am făcut | de ce |
|---|---|---|
| curățare | spații în plus, duplicate, texte sub 200 de caractere eliminate | duplicatele și textele goale strică evaluarea |
| lowercase, fără punctuație, fără stop words | `TfidfVectorizer(stop_words="english")` | „Python” și „python,” sunt același cuvânt; „the” nu spune nimic |
| tokenizare → numere | TF-IDF (20.000 de unigrame și bigrame) și embeddings (384 de numere, model multilingv) | modelele lucrează cu numere |
| padding | nu e nevoie: vectorii TF-IDF au lungime fixă; tokenizer-ul de embeddings face padding intern | — |
| caracteristici noi (feature engineering) | `tfidf_cos`, `title_cos`, `word_overlap`, `len_ratio`, `emb_cos` | modelul învață cum să combine indiciile |
| scalare | `StandardScaler` într-un `Pipeline` | regresia logistică vrea caracteristici pe aceeași scară |
| împărțire | 80/20 train/test cu `GroupShuffleSplit` pe CV (+ validare pentru curba de loss) | testăm pe studenți noi, fără data leakage |

## 5. Modelele și de ce le-am ales
1. **Dummy** (baseline): orice model trebuie să-l bată.
2. **TF-IDF + similaritate cosinus**: cea mai simplă metodă NLP de comparare a textelor.
3. **Regresie logistică** pe caracteristicile perechii: simplă, rapidă, explicabilă (coeficienții spun ce contează).
4. **Random Forest** și **XGBoost**, cu **GridSearchCV** și **GroupKFold (5 fold-uri)**: pot prinde relații neliniare.
5. **Embeddings** `paraphrase-multilingual-MiniLM-L12-v2` (pre-antrenat, Hugging Face): înțeleg sensul și funcționează și pentru CV-uri în română.
6. **Ensemble**: media regresiei logistice și a XGBoost.

**Model final:** regresia logistică + embeddings, cel mai bun F1 și precision@5, cu cel mai simplu model. Salvat cu `joblib` în `models/model_final.joblib`.

## 6. Antrenare și monitorizare
Antrenare în Google Colab. Pentru XGBoost urmărim log loss și ROC-AUC după fiecare arbore, pe train și pe validare: loss-ul pe validare atinge minimul în jurul a 270 de arbori, apoi crește (overfitting), în timp ce pe train continuă să scadă.

![Curba de loss](results/figuri/fig_48.png)

## 7. Evaluare și comparație
Pe 1.656 de perechi de test (414 studenți nevăzuți). Tabel complet: [results/metrics.csv](results/metrics.csv).

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Precision@5 |
|---|---|---|---|---|---|---|
| Dummy (stratified) | 0,64 | 0,27 | 0,27 | 0,27 | 0,52 | 0,05 (aleator) |
| TF-IDF cosinus | 0,67 | 0,39 | 0,58 | 0,46 | 0,70 | 0,41 |
| Embeddings cosinus | 0,63 | 0,36 | 0,62 | 0,46 | 0,68 | 0,40 |
| Regresie logistică | 0,76 | 0,52 | 0,59 | 0,55 | 0,78 | 0,48 |
| Random Forest | 0,77 | 0,53 | 0,56 | 0,54 | 0,78 | – |
| XGBoost + embeddings | 0,76 | 0,52 | 0,60 | 0,55 | 0,78 | 0,46 |
| Ensemble (RL + XGB) | 0,77 | 0,53 | 0,61 | 0,57 | 0,79 | – |
| **Regresie logistică + embeddings (final)** | **0,77** | **0,54** | **0,61** | **0,57** | **0,79** | **0,49** |

**Ce înseamnă metricile:** *accuracy* = procentul de perechi clasificate corect (atenție: cine spune mereu „nu” are deja 0,75); *precision* = din ce am zis „se potrivește”, cât era corect; *recall* = din potrivirile reale, câte am găsit; *F1* = media lor; *ROC-AUC* = cât de bine pune modelul potrivirile înaintea nepotrivirilor (0,5 = monedă); *precision@5* = câte din primele 5 recomandări sunt corecte.

**Analiza erorilor:** domeniile apropiate se confundă (bănci și business development cu vânzări, inginerie și consultanță cu IT); unele erori vin din etichetele slabe (ex. „Civil Rights Investigator” etichetat inginerie).

![Matrice de confuzie și ROC](results/figuri/fig_54.png)

## 8. Recomandare, RAG și demo
- **Căutare în stil RAG** (sesiunea 25): anunțurile sunt documentele, CV-ul este întrebarea. BM25 (cuvinte cheie), embeddings (sens) și **hibrid RRF**. Hibridul găsește cel puțin un anunț corect în top 5 pentru 69% din CV-uri.
- **Filtre** pe domeniu și cuvinte (ex. „remote”).
- **Generare:** LLM-ul (Gemini) primește CV-ul și anunțurile găsite și explică potrivirea, citându-le [1], [2], [3]. Necesită cheia `GEMINI_API_KEY` în Colab Secrets.
- **Interfață Gradio** în notebook (`RUN_GRADIO = True`).
- **Site demo** în `web/`: alegi sau lipești un CV, vezi top anunțurile și muți greutățile celor 5 indicii, cu precizia recalculată live. Rulează fără server: `cd web && python -m http.server`, apoi deschide http://localhost:8000.

## 9. Echitate, limitări, pași următori
- **Echitate:** precision@5 e 0,98 la contabilitate, dar sub 0,1 la juridic, BPO, consultanță și digital media. Studenții din domeniile cu puține anunțuri ar fi dezavantajați, deci calitatea trebuie monitorizată pe domenii.
- **Limitări:** potrivire = doar același domeniu; etichete slabe la anunțuri; date în engleză, mai ales din SUA; doar 555 de anunțuri.
- **Pași următori:** date reale de pe platformă (cu acord GDPR) și etichete reale (aplicări, interviuri), filtre pe oraș, fine-tuning pe perechi în română, aplicație web.

## 10. Cum rulezi proiectul
**În Google Colab (recomandat):** deschide `notebooks/Proiect_final_potrivire_CV_stagii.ipynb` → Runtime → Run all (~10 minute; datele se descarcă automat de pe Hugging Face). Rezultatele sunt reproductibile (`RANDOM_STATE = 42`).

**Local:**
```bash
pip install -r requirements.txt
jupyter notebook notebooks/Proiect_final_potrivire_CV_stagii.ipynb
# recomandări pentru un CV din linia de comandă, cu modelul salvat:
python src/potrivire.py --cv cv.txt --k 5
```

## 11. Structura repository-ului
```
├── README.md
├── requirements.txt
├── notebooks/Proiect_final_potrivire_CV_stagii.ipynb   # tot proiectul, rulat, cu grafice
├── src/potrivire.py                                     # funcțiile refolosibile + recomandare din linia de comandă
├── models/model_final.joblib                            # TF-IDF + scaler + regresie logistică
├── results/metrics.csv, results/figuri/                 # metrici și grafice
└── web/                                                 # site demo interactiv (index.html, core.js, data.json)
```
