# Week 3 – Classification and Regression Mini-Lab

## Goal
Compare common machine-learning models for a classification task and a regression task using Python and scikit-learn.

## Folder contents
- `src/analysis.py` – complete training, validation, selection and test evaluation code.
- `outputs/` – generated CSV metrics, text reports, JSON summary and plots.
- `tests/test_analysis.py` – basic automated checks.
- `requirements.txt` – Python dependencies.

## Dataset and provenance
**Classification:** scikit-learn's built-in Wine recognition dataset (`sklearn.datasets.load_wine`). It contains measured chemical features and three wine classes. The dataset is loaded from the installed scikit-learn package; no separate download is required.

**Regression:** a fictional, deterministic dataset generated in the script. It uses one numerical feature and a continuous target with a quadratic relationship plus seeded random noise. It is synthetic and is not a real-world measurement.

## Models compared
### Classification
- Logistic Regression
- K-Nearest Neighbors (KNN, k=5)
- Support Vector Machine (SVM with RBF kernel)

The classification pipelines apply `StandardScaler` to training data only as part of each pipeline. Data is split into development and held-out test sets. Model choice uses validation accuracy; the selected model is refit on the full development set and evaluated once on the test set.

### Regression
- Dummy Regressor (mean baseline)
- Linear Regression
- Polynomial Regression (degree 2)

All regression models use the same train/validation/test split. Validation RMSE is used to select the model. The selected model is then refit on the development data and evaluated on the held-out test set.

## Run instructions
From the `week-03` folder:

```bash
python -m pip install -r requirements.txt
python src/analysis.py
python -m unittest discover -s tests -v
```

Outputs are saved in `outputs/`.

## How to interpret
- Classification predicts a class label. Accuracy is the fraction of correct predictions.
- Regression predicts a continuous numerical value. RMSE measures typical prediction error in target units; lower is better. R² describes variance explained relative to a mean baseline.
- Validation scores guide model selection. Held-out test scores estimate performance on unseen examples from the same dataset setup.

## Observations and limitations
- Scaling is important for distance- and margin-based classification models such as KNN and SVM. Pipelines help prevent scaling from using validation/test information.
- The regression data was intentionally generated with a quadratic pattern, so polynomial regression may represent it better than a straight line. This is a designed teaching example, not evidence about real-world data.
- A single random split can produce variable scores. Small datasets may not represent future data well.
- Accuracy alone does not describe every type of classification error. Class-wise precision/recall should also be reviewed in the classification report.
- These results do not prove causation or guarantee performance after deployment. Real projects need domain review, representative data, and further validation.

## Reproducibility
Fixed random seeds are used for splitting and synthetic-data generation so results can be reproduced with compatible library versions.
