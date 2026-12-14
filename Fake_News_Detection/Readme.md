# 📰 Fake News Detection with NLP

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange.svg)
![NLP](https://img.shields.io/badge/NLP-TF--IDF-green.svg)
![Status](https://img.shields.io/badge/status-active-brightgreen.svg)

A machine-learning pipeline that classifies news articles as **fake** or **real** using classical NLP techniques. The project compares four supervised classifiers on ~45,000 articles, and includes a critical analysis of why near-perfect accuracy should be treated with caution.

> 📓 **Notebook:** [`fakenewsdetection-nlp.ipynb`](./fakenewsdetection-nlp.ipynb) &nbsp;|&nbsp; 🔗 **Kaggle:** [Open in Kaggle](https://www.kaggle.com/code/dumbguy01/fakenewsdetection-nlp/edit)

---

## 📌 Table of Contents

1. [Overview](#-overview)
2. [Key Results](#-key-results)
3. [Dataset](#-dataset)
4. [Methodology](#-methodology)
5. [Critical Analysis & Limitations](#-critical-analysis--limitations)
6. [Getting Started](#-getting-started)
7. [Usage](#-usage)
8. [Project Structure](#-project-structure)
9. [Roadmap](#-roadmap)
10. [Tech Stack](#-tech-stack)
11. [Author](#-author)

---

## 🔍 Overview

Misinformation spreads quickly and manual fact-checking does not scale. This project builds an end-to-end text-classification pipeline that:

- Loads and labels two news corpora (fake and real)
- Cleans and normalizes raw article text
- Converts text into numerical features using **TF-IDF**
- Trains and compares **four classifiers**
- Provides an interactive function to test any custom news text against all four models

**Skills demonstrated:** data cleaning, text preprocessing with regex, feature engineering (TF-IDF), model comparison, evaluation (precision / recall / F1), and critical evaluation of model validity.

---

## 📊 Key Results

Evaluated on a held-out test set of **11,220 articles** (25% split).

| Model | Accuracy |
|---|---|
| Logistic Regression | 98.72% |
| Decision Tree | **99.51%** |
| Gradient Boosting | 99.49% |
| Random Forest | 98.88% |

Per-class performance (precision / recall / F1) was ≈ 0.99–1.00 for both classes across all models (see `classification_report` outputs in the notebook).

> ⚠️ **Important:** These scores are very high, and this README explains why they likely **overstate real-world performance**. See [Critical Analysis & Limitations](#-critical-analysis--limitations).

---

## 🗂 Dataset

- **Source:** [Fake and Real News Dataset (Kaggle)](https://www.kaggle.com/datasets/jainpooja/fake-news-detection)
- **Files:** `Fake.csv` (23,481 articles) and `True.csv` (21,417 articles)
- **Original columns:** `title`, `text`, `subject`, `date`
- **Columns used:** `text` (input) and `class` (target: `0` = Fake, `1` = Real)

**Data preparation steps**

1. Assigned labels: `class = 0` for fake, `class = 1` for real
2. Held out the last **10 fake + 10 real** articles as a separate manual-testing set (`manual_testing.csv`) to simulate unseen input
3. Merged the remaining articles (44,878) and shuffled them
4. Dropped `title`, `subject`, `date` (no missing values were found in `text` / `class`)

---

## ⚙️ Methodology

```mermaid
flowchart LR
    A[Fake.csv + True.csv] --> B[Label & merge]
    B --> C[Shuffle & split 75/25]
    C --> D[Text cleaning]
    D --> E[TF-IDF vectorization]
    E --> F[LR / DT / GBC / RF]
    F --> G[Evaluation & manual testing]
```

### 1. Text preprocessing (`wordopt`)
Each article is passed through a cleaning function that:
- Lowercases text
- Removes bracketed text, URLs, and HTML tags
- Strips punctuation and non-word characters
- Removes words containing digits

### 2. Feature extraction
`TfidfVectorizer` converts cleaned text into a sparse TF-IDF matrix. The vectorizer is **fit on the training set only** and then applied to the test set, which avoids vectorizer-level leakage.

### 3. Models
| Model | Library class |
|---|---|
| Logistic Regression | `sklearn.linear_model.LogisticRegression` |
| Decision Tree | `sklearn.tree.DecisionTreeClassifier` |
| Gradient Boosting | `sklearn.ensemble.GradientBoostingClassifier` |
| Random Forest | `sklearn.ensemble.RandomForestClassifier` |

### 4. Evaluation
Accuracy and a full `classification_report` (precision, recall, F1, support) per model.

---

## 🧠 Critical Analysis & Limitations

Accuracy near 99% on a text-classification task is a signal to investigate, not just celebrate. Observations from this project:

1. **Likely shortcut learning / source leakage.** In this dataset, real articles are largely Reuters wire stories, and many begin with a publisher tag such as `WASHINGTON (Reuters) -` (visible in the notebook outputs). Fake articles come from different outlets with a different writing style. Models can learn *"which publisher wrote this"* rather than *"is this claim true"*. The token `reuters` survives the current preprocessing.
2. **Narrow domain and time window.** The data is dominated by U.S. political news from around 2016–2017. Performance on other topics, languages, or later periods is unknown.
3. **Labels reflect the source, not fact-checking.** "Fake" / "real" here is a source-level label, not claim-level verification.
4. **Single random split.** The train/test split has no fixed `random_state` and no stratification, and there is no cross-validation, so results are not exactly reproducible and no variance estimate is given.
5. **Manual-test samples are in-distribution.** The held-out examples come from the same dataset, so they are not an independent test of generalization.

These points are addressed in the [Roadmap](#-roadmap).

---

## 🚀 Getting Started

### Prerequisites
- Python 3.10+
- Jupyter Notebook / JupyterLab (or run directly on Kaggle)

### Installation

```bash
git clone https://github.com/Shimantoshaha01/Natural_Language_Processing_Projects.git
cd Natural_Language_Processing_Projects/Fake_News_Detection

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install numpy pandas scikit-learn seaborn matplotlib jupyter
```

### Data
Download `Fake.csv` and `True.csv` from the [Kaggle dataset](https://www.kaggle.com/datasets/jainpooja/fake-news-detection) and place them in a `data/` folder. Update the file paths in the notebook's data-loading cell (it currently points to `/kaggle/input/...`).

### Run
```bash
jupyter notebook fakenewsdetection-nlp.ipynb
```

---

## 💡 Usage

After training, the notebook exposes `manual_testing(news)`, which cleans the input text, vectorizes it with the fitted TF-IDF, and prints the prediction from all four models:

```python
news = "WASHINGTON (Reuters) - The special counsel ..."
manual_testing(news)
```

```
LR Prediction:  Not A Fake News
DT Prediction:  Not A Fake News
GBC Prediction: Not A Fake News
RFC Prediction: Not A Fake News
```

---

## 📁 Project Structure

Current:
```
├── fakenewsdetection-nlp.ipynb   # Full pipeline: EDA → training → evaluation
├── manual_testing.csv            # 20 held-out articles (generated by the notebook)
└── README.md
```

Recommended as the project grows:
```
├── data/                 # raw datasets (git-ignored)
├── notebooks/            # exploration & experiments
├── src/                  # preprocessing.py, train.py, predict.py
├── models/               # saved model + vectorizer (.joblib)
├── app/                  # Streamlit / FastAPI demo
├── reports/figures/      # confusion matrices, plots
├── requirements.txt
└── README.md
```

---

## 🗺 Roadmap

**Phase 1 — Rigor & reproducibility**
- [ ] Set `random_state` and use a stratified split
- [ ] Add 5-fold cross-validation with mean ± std
- [ ] Add confusion matrices, ROC curves, and a model-comparison chart
- [ ] Add exploratory analysis: class balance, article-length distribution, word clouds
- [ ] Wrap preprocessing + vectorizer + model in an `sklearn.Pipeline`
- [ ] Add `requirements.txt` and move code into `src/` modules

**Phase 2 — Fix the shortcut problem**
- [ ] Remove publisher tags (e.g. `(Reuters)`) and re-evaluate
- [ ] Inspect top TF-IDF features / LR coefficients to see what the model relies on
- [ ] Apply explainability (LIME or SHAP) to individual predictions
- [ ] Test on an **independent dataset** (e.g. LIAR, FakeNewsNet) to measure real generalization

**Phase 3 — Stronger models**
- [ ] Tune hyperparameters (`GridSearchCV` / `Optuna`)
- [ ] Try linear SVM, Naive Bayes, and XGBoost / LightGBM baselines
- [ ] Fine-tune a transformer (DistilBERT / BERT) with Hugging Face and compare against TF-IDF

**Phase 4 — Deployment**
- [ ] Save the model and vectorizer with `joblib`
- [ ] Build a **Streamlit** app (paste text → prediction + confidence + explanation)
- [ ] Serve via **FastAPI** and containerize with **Docker**
- [ ] Deploy (Hugging Face Spaces / Render) and add a live demo link here

**Phase 5 — Extensions**
- [ ] Bengali-language fake news detection (low-resource NLP)
- [ ] Add title + text as combined features
- [ ] Model monitoring and drift checks

---

## 🛠 Tech Stack

| Area | Tools |
|---|---|
| Language | Python |
| Data | pandas, NumPy |
| NLP / ML | scikit-learn (TF-IDF, LR, DT, GBC, RF) |
| Visualization | matplotlib, seaborn |
| Environment | Jupyter, Kaggle |

---

## 👤 Author

**Shimanto Kumar Shaha**
CSE Undergraduate — interests in machine learning, computer vision, nlp and explainable AI

- GitHub: [Shimantoshaha01](https://github.com/Shimantoshaha01)
- LinkedIn: [Shimanto Kumar Shaha](https://www.linkedin.com/in/shimanto-kumar-502373290/)
- Email: [shimantoshaha99@gmail.com](mailto:shimantoshaha99@gmail.com)

---

## 📄 License

Released under the [MIT License](https://opensource.org/licenses/MIT). The dataset belongs to its original authors; please follow its license on Kaggle.

---

⭐ If you found this project useful, consider giving it a star.

