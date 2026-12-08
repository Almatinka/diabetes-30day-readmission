# Predicting 30-Day Hospital Readmission of Diabetic Patients

Data Mining final project (KBTU, Fall 2026) — **classification**.

**Team:** Artemian Zherebnyahu
**Members:** Zholdas Abylai Maratovich, Zherebnenko Artem Vladislavovich, Armiyanov Alibiy Aitbekovich
**Repository:** https://github.com/Almatinka/diabetes-30day-readmission

## Problem

When a diabetic patient returns to hospital within 30 days of discharge, it is harmful for the patient and costly for the
hospital (in the USA, 30-day readmissions are an official quality indicator with financial penalties). We build a model
that predicts, at discharge, whether a patient will be **readmitted within 30 days**, so that hospitals can prioritise
follow-up for high-risk patients, and we explain which factors drive the risk.

Research questions:
1. Which patient and encounter factors are most associated with 30-day readmission?
2. Is diabetes care during the stay (HbA1c test, medication changes) related to readmission?
3. Which algorithm predicts readmission best (baseline, Logistic Regression, KNN, Decision Tree, Random Forest, Gradient Boosting)?
4. How well can readmission be predicted from administrative data, and is the model useful for prioritising follow-up?

## Dataset

**Diabetes 130-US Hospitals for Years 1999–2008** — UCI Machine Learning Repository (CC BY 4.0)
https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008

- 101,766 hospital encounters × 50 columns (47 candidate features, 2 identifiers, 1 target)
- Target: `readmitted` → `<30` days = 1, otherwise 0 (11.2% of raw encounters; 9.0% after cleaning)
- The original archive is included as `data/diabetes.zip`; if it is missing, the notebook downloads it automatically.

## Main result

After cleaning (first encounter per patient, 69,970 patients) and a 60/20/20 stratified split, five tuned models and two
baselines were compared on the validation set by PR-AUC. **Logistic Regression** (class-weighted, 10 selected features)
was selected by a rule fixed in advance: the ensembles were only marginally better (Gradient Boosting +0.004 validation
PR-AUC, not significant), while Logistic Regression overfits least and is interpretable.

| Test set (13,994 patients) | ROC-AUC | PR-AUC | Recall | Precision | F1 |
|---|---|---|---|---|---|
| No-skill baseline | 0.500 | 0.090 | – | – | – |
| **Logistic Regression (final)** | **0.634** | **0.150** | **0.531** | **0.135** | **0.215** |

The 30% of patients with the highest predicted risk contain 47.7% of all 30-day readmissions. The strongest risk factors
are discharge to a care facility and prior inpatient visits.

## Repository structure

```
diabetes-30day-readmission/
├── README.md                     this file
├── Final_Project.ipynb           all code: data loading, preprocessing, EDA, feature engineering, models, evaluation
├── requirements.txt              Python packages (tested versions)
├── data/
│   └── diabetes.zip              original UCI archive (diabetic_data.csv + IDS_mapping.csv)
├── figures/                      all plots, saved by the notebook (fig01 … fig14)
├── report/
│   └── Final_Report.pdf          project report
├── presentation/
│   └── Final_Presentation.pptx   presentation slides
└── CONTRIBUTION.md               team contribution statement
```

## Setup

Requires Python 3.10+ (tested with Python 3.12 and with the Google Colab library versions).

```bash
git clone https://github.com/Almatinka/diabetes-30day-readmission.git
cd diabetes-30day-readmission
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Google Colab also works: upload `Final_Project.ipynb` and the `data/` folder (or let the notebook download the data), then
run all cells.

## Run order

1. Install the requirements (see *Setup*).
2. Start Jupyter: `jupyter notebook Final_Project.ipynb` (or open it in VS Code / JupyterLab).
3. Run all cells from top to bottom: **Kernel → Restart & Run All**. The notebook
   - reads `data/diabetes.zip` (downloads it from UCI if missing),
   - cleans the data and runs the EDA (Sections 2–4),
   - builds features, splits the data and selects features (Section 5),
   - tunes and compares the models (Sections 6–7) and evaluates the final model on the test set once,
   - interprets the results (Sections 8–9) and saves all figures to `figures/`.

Running time: about 5–6 minutes on an 8–10-core laptop (most of it is the grid search). All random steps use
`RANDOM_STATE = 42`, so the results are reproducible.

The report (`report/Final_Report.pdf`) and slides (`presentation/Final_Presentation.pptx`) summarise the notebook results.
