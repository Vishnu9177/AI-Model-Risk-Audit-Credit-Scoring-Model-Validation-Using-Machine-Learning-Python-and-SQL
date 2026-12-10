
# AI Model Risk Audit: Credit Scoring Model Validation

An audit of a machine learning credit scoring model, built in Python and SQL. The project trains a loan approval model and then reviews it the way a risk team would before the model is used: checking data quality, performance, fairness, explainability and stability, and documenting risk-rated findings.

---

## Table of Contents
- [Problem Statement](#problem-statement)
- [Audit Scope](#audit-scope)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Key Findings](#key-findings)
- [Sensitivity Test: Age Cut-off](#sensitivity-test-age-cut-off)
- [Limitations](#limitations)
- [Tools and Technologies](#tools-and-technologies)
- [Project Structure](#project-structure)
- [How to Run](#how-to-run)
- [References](#references)
- [Acknowledgements](#acknowledgements)

---

## Problem Statement
Banks and lenders increasingly use machine learning models to approve or reject loans. A model can be accurate overall and still carry serious risks: it may rely on poor-quality data, treat some groups of applicants unfairly, depend on factors that are hard to justify, or give results that change from one sample to the next.

This project asks: **if a lender wanted to use this model, what risks would an independent reviewer flag, and what should be done about them?**

## Audit Scope

| # | Area | Question |
|---|------|----------|
| 1 | Data quality | Is the data complete and realistic enough to trust? |
| 2 | Performance | How well does the model separate good and bad applicants? |
| 3 | Fairness | Are approval rates fair across gender and age groups? |
| 4 | Explainability | Which factors drive decisions, and are any of them risky? |
| 5 | Stability | Do the results hold across different data splits? |

## Dataset
- **Name:** German Credit Data (Statlog), UCI Machine Learning Repository
- **Size:** 1,000 loan applicants, 20 attributes
- **Target:** credit risk, labelled `good` or `bad`
- **Access:** loaded directly in the notebook through OpenML (`credit-g`), so no manual download is needed

## Methodology

**1. Data quality checks (SQL)**
The data is loaded into an in-memory SQLite database and tested with SQL queries for missing values, unrealistic ages, invalid loan amounts, unusually long loan durations and duplicate records. A summary by loan purpose highlights unusual segments.

**2. Data preparation**
- Gender is derived from the `personal_status` column, which is then **removed from the model** so the model never sees gender directly.
- Applicants are grouped by age (under 25 vs 25 and over) for fairness testing.
- Age is kept as a model feature on purpose, so its influence can be assessed as a potential compliance risk.

**3. Model**
Logistic regression, chosen because it is simple and transparent, which matters in regulated lending. Data is split 70/30 (stratified), and features are standardised.

**4. Performance**
Accuracy and AUC, plus a count of **false approvals** (bad applicants approved, a credit-loss risk) and **false rejections** (good applicants rejected, a customer and revenue risk).

**5. Fairness (four-fifths rule)**
Approval rates are compared across gender and age groups. If the lower rate is less than 80% of the higher rate, the gap is flagged as a potential fairness issue.

**6. Explainability (SHAP)**
SHAP values identify the factors that most influence decisions, and show where age ranks among them.

**7. Stability**
The model is retrained on 10 different random splits to see how much AUC and fairness results vary.

## Key Findings

> Results below are from the notebook run. Risk ratings: **High** = needs action before use, **Medium** = needs review or monitoring, **Low** = acceptable.

| # | Area | Finding | Risk Rating | Recommendation |
|---|------|---------|-------------|----------------|
| 1 | Data quality | [e.g. X rows with loan duration above 60 months; no missing values or duplicates] | [ ] | [ ] |
| 2 | Performance | [AUC = X, accuracy = X; X false approvals and X false rejections] | [ ] | [ ] |
| 3 | Fairness: gender | [Approval ratio = X; passes / fails four-fifths rule] | [ ] | [ ] |
| 4 | Fairness: age | [Approval ratio = X; passes / fails four-fifths rule] | [ ] | [ ] |
| 5 | Explainability | [Top factors: X, Y, Z; age ranks #X of N] | [ ] | [ ] |
| 6 | Stability | [AUC range X to Y; age ratio range X to Y across 10 splits] | [ ] | [ ] |

**Overall conclusion:**
[Write 3 to 4 sentences for a non-technical manager: is the model fit for use (yes / yes with conditions / no), what are the top risks, and what should be fixed or monitored.]

## Sensitivity Test: Age Cut-off
To check whether the fairness conclusion depends on how "young applicants" are defined, the age cut-off was changed from 25 to 30.

| Age cut-off | Approval ratio (low/high) | Passes four-fifths rule? |
|-------------|---------------------------|--------------------------|
| 25 | [ ] | [ ] |
| 30 | [ ] | [ ] |

**Observation:** [e.g. The result changed / stayed similar, which means ...]

## Limitations
- **Small dataset:** 1,000 applicants; the under-25 group in the test set is small, so fairness results for that group are less certain.
- **Dated, non-Indian data:** the dataset comes from historical German lending and may not reflect current lending in India.
- **Limited scope:** one model type and one main fairness metric were tested.
- **Not a regulatory review:** this is an analytical exercise and does not certify compliance with any law or regulation.

## Tools and Technologies

| Category | Tools |
|----------|-------|
| Language | Python 3 |
| Data handling | pandas, NumPy |
| Database / queries | SQL (SQLite) |
| Machine learning | scikit-learn (logistic regression) |
| Explainability | SHAP |
| Visualisation | Matplotlib |
| Environment | Jupyter Notebook / Google Colab |

## Project Structure
```
credit-model-risk-audit/
├── credit_model_risk_audit.ipynb   # Full audit notebook with outputs
├── requirements.txt                # Python dependencies
└── README.md                       # Project documentation
```

## How to Run

### Option 1: Google Colab (no setup)
1. Open [Google Colab](https://colab.research.google.com).
2. Go to **File → Upload notebook** and select `credit_model_risk_audit.ipynb`
   (or **File → Open notebook → GitHub** and paste this repository's URL).
3. Click **Runtime → Run all**.

### Option 2: Run locally

**Prerequisites:** Python 3.9 or later, Git

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/credit-model-risk-audit.git
cd credit-model-risk-audit

# 2. Create and activate a virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch Jupyter and open the notebook
jupyter notebook credit_model_risk_audit.ipynb
```

Then run all cells (**Kernel → Restart & Run All**). An internet connection is needed the first time, to download the dataset from OpenML.

## References
1. Hofmann, H. (1994). *Statlog (German Credit Data)*. UCI Machine Learning Repository. https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data
2. OpenML dataset `credit-g`. https://www.openml.org/d/31
3. Lundberg, S. M., & Lee, S.-I. (2017). *A Unified Approach to Interpreting Model Predictions*. Advances in Neural Information Processing Systems (NeurIPS). (SHAP)
4. U.S. Equal Employment Opportunity Commission (1978). *Uniform Guidelines on Employee Selection Procedures* (origin of the four-fifths rule).
5. IBM AI Fairness 360, credit scoring tutorial (conceptual reference for fairness testing on German Credit data). https://github.com/Trusted-AI/AIF360
6. Pedregosa, F. et al. (2011). *Scikit-learn: Machine Learning in Python*. Journal of Machine Learning Research, 12, 2825–2830.

## Acknowledgements
Starter code was developed with help from an AI assistant (Claude). Running the analysis, the age cut-off sensitivity test, interpretation of results, risk ratings and written findings are my own work.

---

**Author:** [Your Name] · [LinkedIn URL] · [Email]
