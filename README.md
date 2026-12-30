# FraudGuard AI — Credit Card Fraud Detection

[![CI](https://github.com/Sai7112/fraudguard-ai-credit-card-fraud-detection/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Sai7112/fraudguard-ai-credit-card-fraud-detection/actions/workflows/ci.yml)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://fraudguard-ai-skr.streamlit.app)
![Python](https://img.shields.io/badge/Python-3.11-blue)
![Tests](https://img.shields.io/badge/Tests-83%20Passed-brightgreen)
![Core Coverage](https://img.shields.io/badge/Core%20Coverage-100%25-brightgreen)


## About the Project

I started this project to understand how machine learning can be used to detect credit card fraud, particularly when fraudulent transactions make up a very small percentage of the available data.

Instead of focusing only on model accuracy, I wanted to understand how different models handle class imbalance, how classification thresholds affect predictions, and how false positives and false negatives influence fraud screening.

The project includes two ensemble models, an interactive Streamlit application, SHAP-based explanations, classification cost analysis and automated software testing.

**Live application:** [Try FraudGuard AI](https://fraudguard-ai-skr.streamlit.app)

The application includes synthetic demonstration data, so you can explore it without downloading the original dataset or training the models.

## Application Preview

![FraudGuard AI Dashboard](assets/screenshots/overview.png)

The dashboard provides access to both trained models, historical evaluation metrics, transaction screening and explainability tools.

## Table of Contents

- [Dataset](#dataset)
- [How It Works](#how-it-works)
- [Machine Learning Models](#machine-learning-models)
- [Results](#results)
- [Performance Visualizations](#performance-visualizations)
- [Threshold Selection and Cost Analysis](#threshold-selection-and-cost-analysis)
- [Model Explainability](#model-explainability)
- [Application Features](#application-features)
- [Application Screenshots](#application-screenshots)
- [Technology Stack](#technology-stack)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Model Training](#model-training)
- [Testing and Continuous Integration](#testing-and-continuous-integration)
- [Limitations](#limitations)
- [Future Improvements](#future-improvements)
- [License](#license)

## Dataset

I used the Credit Card Fraud Detection dataset provided by the Machine Learning Group at Université Libre de Bruxelles (ULB) in collaboration with Worldline.

The dataset contains anonymized European credit card transactions collected over two days in September 2013.

| Description | Value |
|---|---:|
| Total transactions | 284,807 |
| Legitimate transactions | 284,315 |
| Fraudulent transactions | 492 |
| Fraud percentage | 0.1727% |
| Duplicate records removed | 1,081 |
| Records after preprocessing | 283,726 |
| Input features | 30 |

The input features include `Time`, `Amount` and 28 anonymized PCA components (`V1`–`V28`). The target variable, `Class`, represents legitimate transactions as 0 and fraudulent transactions as 1.

One of the main challenges with this dataset is its class imbalance. A model could classify every transaction as legitimate and still achieve more than 99% accuracy while failing to detect any fraud.

For this reason, I focused on average precision, precision, recall, F1-score and ROC-AUC rather than accuracy alone.

[Original Dataset — Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

### Data Split

| Dataset | Percentage | Records |
|---|---:|---:|
| Training | 60% | 170,235 |
| Validation | 20% | 56,745 |
| Testing | 20% | 56,746 |

I used stratified sampling to preserve the minority-class distribution across the splits. Feature scaling and SMOTE were applied within the relevant training pipelines to reduce the risk of data leakage.

## How It Works

```mermaid
flowchart TD
    A[Credit Card Dataset] --> B[Data Preprocessing] --> C[Stratified Split]
    C --> D[Training - 60%]
    C --> E[Validation - 20%]
    C --> F[Test - 20%]
    D --> G[Model Training and Selection]
    G --> H[V2 Soft Voting]
    G --> I[V3 Calibrated Weighted Ensemble]
    H --> J[Threshold Selection]
    I --> J
    E --> J
    E --> G
    J --> K[Historical Test Evaluation]
    F --> K
    K --> L[Saved Models and Reports] --> M[Streamlit Dashboard]
    M --> N[Screening]
    M --> O[Model Comparison and Cost Analysis]
    M --> P[Explainability and Analytics]
    classDef data fill:#DBEAFE,stroke:#2563EB,color:#172554
    classDef process fill:#F1F5F9,stroke:#64748B,color:#0F172A
    classDef model fill:#EDE9FE,stroke:#7C3AED,color:#2E1065
    classDef output fill:#CCFBF1,stroke:#0D9488,color:#134E4A
    class A,C,D,E,F data
    class B,G,J,K,L process
    class H,I model
    class M,N,O,P output
```

The models are trained separately from the application. Once training and evaluation are complete, the trained models and evaluation reports are saved and loaded by the Streamlit dashboard.

## Machine Learning Models

### V2 — Baseline Ensemble

I initially experimented with six classification approaches to establish a baseline.

| Model | Validation Average Precision |
|---|---:|
| Soft Voting Ensemble | **0.8800** |
| Random Forest | 0.8782 |
| XGBoost | 0.8780 |
| LightGBM | 0.8593 |
| Logistic Regression with SMOTE | 0.7992 |
| Logistic Regression | 0.7876 |

The soft-voting ensemble achieved the highest validation average precision, so I selected it as the V2 model.

### V3 — Calibrated Weighted Ensemble

After evaluating V2, I wanted to reduce unnecessary fraud alerts without losing too much fraud detection performance.

For V3, I combined Random Forest, XGBoost and LightGBM using weighted voting.

The main changes were:

- Five-fold cross-validation and hyperparameter selection.
- Weighted probability voting.
- Sigmoid probability calibration.
- Validation-based threshold selection.

The goal was to improve the balance between precision and recall rather than simply increase overall accuracy.

### V3 Ensemble Architecture

```mermaid
flowchart TD
    A[Training Features] --> B[Random Forest]
    A --> C[XGBoost]
    A --> D[LightGBM]
    B --> E[Weighted Voting and Sigmoid Calibration]
    C --> E
    D --> E
    E --> F[Calibrated Fraud Score] --> G{Score at or above threshold?}
    G -->|Yes| H[Review]
    G -->|No| I[Not flagged]
    classDef data fill:#DBEAFE,stroke:#2563EB,color:#172554
    classDef process fill:#F1F5F9,stroke:#64748B,color:#0F172A
    classDef model fill:#EDE9FE,stroke:#7C3AED,color:#2E1065
    classDef output fill:#CCFBF1,stroke:#0D9488,color:#134E4A
    class A data
    class B,C,D,E model
    class F,G process
    class H,I output
```

## Results

Both models were evaluated on the same historical test dataset containing 56,746 transactions.

### Model Performance

| Metric | V2 Baseline | V3 Calibrated |
|---|---:|---:|
| Average Precision | **81.67%** | 81.15% |
| ROC-AUC | **97.03%** | 96.39% |
| Precision | 75.25% | **89.02%** |
| Recall | **80.00%** | 76.84% |
| F1-score | 77.55% | **82.49%** |
| Saved Threshold | 0.238002 | 0.084112 |
| Brier Score | Not reported | 0.000496 |

## Performance Visualizations

I developed an automated performance report generator to
visualize the saved evaluation results of both model versions.
The charts can be reproduced without retraining the models
or downloading the original transaction dataset.

### Model Performance Comparison

![Model Performance Comparison](assets/performance/model_comparison.png)

The V2 baseline achieves slightly higher Average Precision,
ROC-AUC and recall. The V3 calibrated ensemble achieves
higher precision and F1-score while producing fewer false
fraud alerts.

Rather than selecting a model based on a single metric,
I compared both versions across multiple evaluation criteria.

### Confusion Matrix Analysis

![Confusion Matrices](assets/performance/confusion_matrices.png)

The evaluation reports contain 56,746 test transactions,
including 95 fraudulent transactions.

Compared with V2, the V3 model:

- Reduced false positives from 25 to 9 (64% reduction).
- Improved precision by 13.78 percentage points.
- Improved F1-score by 4.93 percentage points.
- Detected 73 fraudulent transactions compared with 76
  detected by V2.

The percentages displayed in each confusion matrix are
normalized by the actual class.

These results highlight the trade-off between reducing
unnecessary fraud alerts and detecting more fraudulent
transactions.

### Probability Calibration

![Probability Calibration](assets/performance/calibration_comparison.png)

Probability calibration reduced the validation Brier score
from 0.000428 to 0.000339, representing a relative
improvement of approximately 20.90%.

The validation Average Precision remained unchanged
at 0.8974.

This indicates an improvement in the measured probability
prediction error without changing the observed ranking
performance on the validation data.

### Business Cost Analysis

![Business Cost Analysis](assets/performance/cost_comparison.png)

The cost analysis evaluates both models using:

Total Cost = (False Positives × FP Cost)
           + (False Negatives × FN Cost)

At the saved decision thresholds, the break-even
false-negative to false-positive cost ratio is approximately
5.33.

- Below this ratio, V3 has a lower illustrative cost.
- Above this ratio, V2 has a lower illustrative cost.
- At the break-even ratio, both models have equal cost.

These costs are hypothetical and do not represent actual
financial losses. Decision thresholds remain fixed throughout
the comparison.

<details>
<summary><b>Additional Model Performance Analysis</b></summary>

### Classification Error Comparison

![Classification Errors](assets/performance/error_comparison.png)

### Performance Changes Between Model Versions

![Performance Changes](assets/performance/improvement_summary.png)

### Validation Model Selection

![Validation Comparison](assets/performance/validation_comparison.png)

### Cross-Validation Performance

![Cross Validation](assets/performance/cross_validation.png)

Error bars represent one standard deviation of the
cross-validation Average Precision scores, not confidence
intervals.

</details>

<details>
<summary><b>Feature Importance and Dataset Analysis</b></summary>

### Global Feature Importance

![Global Feature Importance](assets/performance/feature_importance.png)

The chart displays the 15 features with the largest
absolute permutation importance values.

Permutation importance measures model sensitivity to
feature shuffling and should not be interpreted as a
causal relationship.

### Test Set Class Distribution

![Class Distribution](assets/performance/class_distribution.png)

Only approximately 0.167% of the test transactions are
fraudulent, demonstrating the severe class imbalance
in the dataset.

This is why Average Precision, precision, recall and
F1-score are emphasized instead of relying on accuracy
alone.

</details>

### Reproducing the Performance Charts

Run the following command from the project root:

    python generate_performance_report.py

The script reads the saved JSON and CSV evaluation reports,
validates their basic structure and generates ten
visualizations in `assets/performance/`.

No model retraining is required.

The results represent evaluation on the available benchmark
dataset and do not establish performance in a production
banking environment.

---

### Confusion Matrix Results

| Classification | V2 Baseline | V3 Calibrated |
|---|---:|---:|
| True Negatives | 56,626 | 56,642 |
| False Positives | 25 | 9 |
| False Negatives | 19 | 22 |
| True Positives | 76 | 73 |

### What I Observed

V3 reduced false positives from 25 to 9, which represents a 64% reduction in false alerts. Precision improved from 75.25% to 89.02%, and the F1-score increased from 77.55% to 82.49%.

However, V2 detected three additional fraudulent transactions and achieved better recall, average precision and ROC-AUC.

This was an important finding for me because it showed that improving one evaluation metric does not necessarily improve every aspect of a model.

Neither model is universally better. The choice depends on the relative importance of missed fraud and unnecessary alerts.

Both models were evaluated on the same previously examined test split, so these results should be treated as a descriptive comparison rather than independent external validation.

### Precision-Recall Curves

| V2 Baseline | V3 Calibrated |
|---|---|
| ![V2 PR Curve](reports/pr_curve.png) | ![V3 PR Curve](reports_v3/pr_curve.png) |

### ROC Curves

| V2 Baseline | V3 Calibrated |
|---|---|
| ![V2 ROC Curve](reports/roc_curve.png) | ![V3 ROC Curve](reports_v3/roc_curve.png) |

## Threshold Selection and Cost Analysis

A default classification threshold of 0.5 is not always suitable for highly imbalanced classification problems.

I selected separate thresholds for both models using validation data.

| Model | Threshold |
|---|---:|
| V2 Baseline | 0.238002 |
| V3 Calibrated | 0.084112 |

Transactions with scores greater than or equal to the selected threshold are marked as `Review`. The remaining transactions are marked as `Not flagged`.

The dashboard also allows users to change the threshold and explore how screening decisions are affected.

### Classification Cost

I included cost analysis because false positives and false negatives have different consequences in fraud detection.

```text
Total Cost = (FP × FP Cost) + (FN × FN Cost)
```

For example:

| FP Cost | FN Cost | V2 Cost | V3 Cost |
|---:|---:|---:|---:|
| 1 | 10 | 215 | 229 |
| 2 | 5 | 145 | 128 |

The break-even FN-to-FP cost ratio at the saved thresholds is approximately 5.33.

Below this ratio, V3 has a lower illustrative cost. Above it, V2 has a lower illustrative cost.

These examples show why model selection should consider the consequences of incorrect predictions, not just evaluation metrics.

The costs are illustrative, and changing them does not automatically re-optimize the classification thresholds.

## Model Explainability

I wanted the application to provide more than just a fraud score. It should also help users understand which features influenced a prediction.

The project includes two approaches:

**Global permutation importance**

Shows how shuffling individual features affects V3 model performance. The importance values were calculated using a validation subset.

**Local SHAP explanations**

Uses approximate permutation SHAP to explain individual predictions from either model through waterfall charts.

The application includes a synthetic SHAP reference dataset containing 100 transactions and supports custom reference CSV uploads.

The synthetic reference is intended for demonstration. SHAP explanations depend on the selected reference distribution and should not be interpreted as proof of fraud or causal relationships.

## Application Features

The Streamlit application is divided into seven sections.

| Section | Functionality |
|---|---|
| Overview | Historical model metrics and active model information |
| Screen Transactions | Synthetic demo, CSV upload and manual transaction screening |
| Model Comparison | Evaluation metrics, confusion matrices, PR and ROC curves |
| Cost Analysis | Comparison of false-positive and false-negative costs |
| Explainability | Permutation importance and local SHAP explanations |
| Data Analytics | Class distribution and feature statistics |
| About | Project information and limitations |

Users can switch between the two models, adjust the screening threshold, search and filter transactions, and download prediction results as a CSV file.

### Transaction Screening Workflow

```mermaid
flowchart TD
    A[Synthetic Demo] --> D[Input Validation]
    B[CSV Upload] --> D
    C[Manual Transaction] --> D
    D --> E{Valid Input?}
    E -->|No| F[Validation Error]
    E -->|Yes| G[Selected Model]
    G --> H[Fraud Score] --> I{Score at or above threshold?}
    I -->|Yes| J[Review]
    I -->|No| K[Not flagged]
    J --> L[Priority Classification]
    K --> L
    L --> M[Screening Results]
    M --> N[Search and Filter]
    M --> O[CSV Export]
    M --> P[Local SHAP Explanation]
    classDef data fill:#DBEAFE,stroke:#2563EB,color:#172554
    classDef process fill:#F1F5F9,stroke:#64748B,color:#0F172A
    classDef model fill:#EDE9FE,stroke:#7C3AED,color:#2E1065
    classDef output fill:#CCFBF1,stroke:#0D9488,color:#134E4A
    class A,B,C data
    class D,E,H,I,L process
    class G model
    class J,K,M,N,O,P output
    classDef error fill:#FEE2E2,stroke:#DC2626,color:#7F1D1D
    class F error
```

### Synthetic Demo

The application includes 100 independently generated synthetic transactions.

| Model | Review | Not flagged |
|---|---:|---:|
| V2 Baseline | 10 | 90 |
| V3 Calibrated | 5 | 95 |

These are demonstration screening results, not measures of model accuracy. The synthetic dataset does not contain validated fraud labels.

## Application Screenshots

### Transaction Screening

Screen individual transactions or upload a CSV file to identify potentially fraudulent transactions using either trained model.

![Transaction Screening](assets/screenshots/transaction_screening.png)

### Model Comparison

Compare both model versions using precision, recall, F1-score, ROC-AUC and confusion matrices.

![Model Comparison](assets/screenshots/model_comparison.png)

### Evaluation Curves

Precision-recall and ROC curves illustrate the performance of both models across different classification thresholds.

![Evaluation Curves](assets/screenshots/evaluation_curves.png)

### Cost Analysis

Explore how different false-positive and false-negative costs influence model selection.

![Cost Analysis](assets/screenshots/cost_analysis.png)

### Local Model Explainability

SHAP waterfall charts explain how individual features contribute to a transaction's predicted fraud probability.

![SHAP Explanation](assets/screenshots/shap_explanation.png)

<details>
<summary><b>View additional analytics and feature importance</b></summary>

### Global Feature Importance

Permutation feature importance helps identify which features contribute most to model performance.

![Feature Importance](assets/screenshots/feature_importance.png)

### Data Analytics

Explore dataset characteristics, class imbalance, duplicate records and data distribution.

![Data Analytics](assets/screenshots/data_analytics.png)

</details>

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python 3.11 |
| Machine Learning | Scikit-learn, XGBoost, LightGBM |
| Imbalanced Learning | SMOTE, Class Weighting |
| Data Processing | NumPy, Pandas |
| Visualization | Matplotlib |
| Explainability | SHAP, Permutation Importance |
| Application | Streamlit |
| Model Serialization | Joblib |
| Testing | Pytest, Pytest-cov |
| Continuous Integration | GitHub Actions |
| Deployment | Streamlit Community Cloud |
| Version Control | Git, GitHub |

## Project Structure

```text
fraudguard-ai-credit-card-fraud-detection/
│
├── .github/workflows/
│   └── ci.yml
├── assets/
│   ├── screenshots/
│   ├── performance/
│   └── testing/
├── docs/
│   └── TECHNICAL_DOCUMENTATION.md
├── data/
├── models/
│   └── fraud.joblib
├── models_v3/
│   └── fraud.joblib
├── reports/
├── reports_v3/
├── tests/
│   ├── test_fraud_core.py
│   ├── test_model_integration.py
│   ├── test_streamlit_app.py
│   └── test_threshold.py
├── app.py
├── app_v4.py
├── train.py
├── train_v3.py
├── fraud_core.py
├── logger_config.py
├── generate_demo.py
├── generate_shap_reference.py
├── generate_roc.py
├── generate_performance_report.py
├── sample.py
├── synthetic_demo.csv
├── model_checksums.sha256
├── requirements.txt
├── LICENSE
├── DATA_LICENSE.md
└── README.md
```

### Main Source Files

| File | Purpose |
|---|---|
| `app_v4.py` | Main Streamlit application |
| `app.py` | Original baseline application |
| `train.py` | V2 model training |
| `train_v3.py` | V3 model training and calibration |
| `fraud_core.py` | Input validation, screening and cost calculations |
| `logger_config.py` | Centralized logging |
| `generate_demo.py` | Synthetic demonstration data generation |
| `generate_shap_reference.py` | Synthetic SHAP reference generation |
| `generate_performance_report.py` | Reproduce performance charts from saved reports |

## Getting Started

The repository includes trained models and synthetic demonstration data. You do not need to download the original dataset or retrain the models to run the application.

### 1. Clone the Repository

```bash
git clone https://github.com/Sai7112/fraudguard-ai-credit-card-fraud-detection.git

cd fraudguard-ai-credit-card-fraud-detection
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

On Linux or macOS:

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

### 4. Run the Application

```bash
python -m streamlit run app_v4.py
```

Open the local address displayed in your terminal, usually `http://localhost:8501`.

## Model Training

Training is optional because both trained models are included in the repository.

To reproduce the experiments, download the original dataset and place it at:

```text
data/creditcard.csv
```

Train the baseline model:

```bash
python train.py --data data/creditcard.csv
```

Train the calibrated ensemble:

```bash
python train_v3.py --data data/creditcard.csv
```

Generate synthetic demonstration and SHAP reference data:

```bash
python generate_demo.py
python generate_shap_reference.py
```

Results and model checksums may differ depending on the execution environment.

## Testing and Continuous Integration

I added automated tests to verify the transaction screening pipeline, saved models, decision logic and Streamlit application beyond model evaluation.

### Automated Test Results

| Test Category | Passed |
|---|---:|
| Core functionality | 34 |
| Model integration | 24 |
| Streamlit application | 24 |
| Threshold optimization | 1 |
| **Total** | **83/83** |

The integration tests cover both V2 and V3, including model loading, feature compatibility, prediction consistency, score ranges, saved thresholds and end-to-end screening.

| Metric | Local Windows run | GitHub Actions Linux run (#15) |
|---|---:|---:|
| Python version | 3.11.9 | 3.11.18 |
| Tests passed | 83/83 | 83/83 |
| Failed tests | 0 | 0 |
| Core statement coverage | 100% | 100% |
| Core branch coverage | 100% | 100% |
| Test execution time | 44.56 seconds | 23.78 seconds |

These are recorded runs, not a controlled comparison of operating system performance.

![Automated Test Results](assets/testing/pytest_results.png)

### Code Coverage

| Coverage Metric | Result |
|---|---:|
| Executable statements | 57 |
| Missed statements | 0 |
| Branches | 34 |
| Partially covered branches | 0 |
| Statement coverage | 100% |
| Branch coverage | 100% |
| Minimum CI coverage requirement | 98% |

![Core Code Coverage](assets/testing/coverage_summary.png)

Coverage applies specifically to `fraud_core.py`, not the entire repository. Complete coverage does not guarantee that the application is free of defects.

<details>
<summary><b>View function-level coverage</b></summary>

![Function-Level Coverage](assets/testing/function_coverage.png)

The report covers input preparation, fraud decisions and cost calculations.

</details>

### Reproducing the Tests

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Run all tests:

```bash
python -m pytest tests/ -v
```

Run tests with statement and branch coverage:

```bash
python -m pytest tests/ -v --cov=fraud_core --cov-branch --cov-report=term-missing
```

Generate an HTML coverage report:

```bash
python -m pytest tests/ -v --cov=fraud_core --cov-branch --cov-report=term-missing --cov-report=html
```

Open `htmlcov/index.html` in a browser. The tests use saved models and demonstration data; retraining is not required.

### Explainability Testing

SHAP waterfall generation was also manually tested for both models. The automated explainability page test checks page availability rather than the complete SHAP computation.

### GitHub Actions

I configured CI to run on pushes to main, pull requests targeting main and manual triggers. It checks dependency compatibility, required files, model checksums, Python syntax, reproducible performance chart generation, automated tests and core coverage. The minimum combined statement and branch coverage requirement is 98%.

The workflow uses Python 3.11 and v6 of the checkout, setup-python and upload-artifact actions.

![Successful GitHub Actions Workflow](assets/testing/ci_success.png)

#### Recorded Workflow Summary

| Parameter | Result |
|---|---|
| Workflow | FraudGuard AI CI |
| Run | #17 |
| Commit | `49accd0` |
| Branch | `main` |
| Status | Success |
| Total duration | 1 minute 31 seconds |
| Testing job duration | 1 minute 22 seconds |
| Report artifacts | 1 |

[View GitHub Actions](https://github.com/Sai7112/fraudguard-ai-credit-card-fraud-detection/actions)

#### Continuous Integration Workflow

```mermaid
flowchart TD
    A[Push, Pull Request or Manual Trigger] --> B[Repository Checkout]
    B --> C[Python 3.11 Setup] --> D[Install Dependencies]
    D --> E[Dependency Validation] --> F[Required File Checks]
    F --> G[SHA-256 Model Verification] --> H[Python Syntax Check]
    H --> I[Generate Performance Reports] --> J[Automated Tests]
    J --> K[Core Coverage Analysis] --> L[Upload Test Reports]
    classDef data fill:#DBEAFE,stroke:#2563EB,color:#172554
    classDef process fill:#F1F5F9,stroke:#64748B,color:#0F172A
    classDef model fill:#EDE9FE,stroke:#7C3AED,color:#2E1065
    classDef output fill:#CCFBF1,stroke:#0D9488,color:#134E4A
    class A data
    class B,C,D,E,F,H,I,J,K process
    class G model
    class L output
```

#### Downloadable CI Reports

The `fraudguard-test-reports` artifact contains:

| Report | Purpose |
|---|---|
| `test-results.xml` | Machine-readable test results |
| `coverage.xml` | Machine-readable coverage report |
| `htmlcov/` | HTML coverage report |
| `assets/performance/` | Reproducible performance charts |

Reports can be downloaded from the corresponding workflow run during the configured 14-day retention period.

### Logging and Model Integrity

The application uses centralized logging to record model loading, screening operations, inference times and errors.

CI compares saved model files against the expected SHA-256 checksums in `model_checksums.sha256`. This helps detect unintended file changes but does not establish authenticity or predictive accuracy.

Only trusted Joblib artifacts should be loaded.

## Limitations

There are several limitations that I would like to address in future versions:

- The dataset is historical and contains anonymized PCA features.
- Neither model has been independently validated on an external banking dataset.
- Both models were evaluated on the same previously examined test split.
- Calibration may not generalize to changing transaction distributions.
- Synthetic demonstration data cannot establish real-world fraud detection performance.
- SHAP explanations are approximate and depend on the reference dataset.
- Classification costs are illustrative rather than actual banking losses.
- The application does not include live banking integration, production-grade security or complete model monitoring.

This is an educational and portfolio project, not a production banking fraud detection system.

## Future Improvements

- External dataset validation and temporal evaluation.
- Automated cost-sensitive threshold selection.
- Data and concept drift monitoring.
- FastAPI-based model serving.
- Docker deployment.
- MLflow experiment tracking.
- More representative SHAP reference data.

## What I Learned

Working on this project helped me understand that developing a machine learning application involves much more than training a classifier.

I learned how class imbalance affects evaluation, why threshold selection matters, how probability calibration changes model scores, and why precision and recall need to be considered together.

I also gained practical experience with automated testing, model serialization, logging, continuous integration and cloud deployment.

## Dataset Attribution

The original dataset was provided by the Machine Learning Group at Université Libre de Bruxelles in collaboration with Worldline.

The original training dataset and original dataset-derived demonstration files are not distributed with this repository.

See [DATA_LICENSE.md](DATA_LICENSE.md) for additional information.

**Reference:**

Dal Pozzolo, A., Caelen, O., Johnson, R. A., and Bontempi, G. (2015). Calibrating Probability with Undersampling for Unbalanced Classification. IEEE Symposium Series on Computational Intelligence.

## License

You are free to use, modify and share my original code and documentation, provided you include the copyright and license notice.

The original dataset, dataset-derived files, trained models and third-party materials are not covered by this software license.

For more information, see [LICENSE](LICENSE) and [DATA_LICENSE.md](DATA_LICENSE.md).

## Disclaimer

A transaction marked for review is not necessarily fraudulent, and a transaction that is not flagged is not necessarily legitimate.

Do not use this application as the sole basis for financial decisions or fraud investigations. Do not upload sensitive financial information, card numbers or personally identifiable information.

## Author

**S V Sai Krishna Reddy**

M.Tech — Artificial Intelligence and Machine Learning

[GitHub](https://github.com/Sai7112) | [Live Application](https://fraudguard-ai-skr.streamlit.app)

[Detailed Technical Documentation](docs/TECHNICAL_DOCUMENTATION.md)
