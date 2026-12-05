# Breast Cancer Diagnosis Prediction Using Machine Learning

Predicts whether a breast tumour is **malignant** or **benign** from measurements of cell nuclei taken
from a fine-needle aspirate (FNA) image. Data science mini project for EGCO4261 (UTAS, 2026).

## Results

Test set: 114 patients (20 % hold-out, `random_state=42`), 30 features, standardised.

| Model | Accuracy |
|---|---|
| **Logistic Regression** | **98.2 %** |
| Random Forest (100 trees, depth 5) | 96.5 % |
| Decision Tree (depth 4) | 94.7 % |
| Logistic Regression, top 5 features only | 97.4 % |

The best model misclassified only 2 of 114 test patients: one false positive and one false negative.

<p>
  <img src="figures/model_comparison.png" width="48%" alt="Model accuracy comparison">
  <img src="figures/confusion_matrix.png" width="48%" alt="Confusion matrix, logistic regression">
</p>

## What the notebook does

1. **Load** the Breast Cancer Wisconsin (Diagnostic) data: 569 patients, 30 features, 357 benign / 212 malignant.
2. **Clean**: drop the empty `Unnamed: 32` column and the `id` column, label-encode the diagnosis (B = 0, M = 1).
3. **Outliers**: find them with the IQR rule and cap them at the IQR limits.
4. **Explore**: class balance, histograms, box plots, a scatter plot and correlation heatmaps.
   Malignant tumours are larger (mean radius 17.3 vs 12.1) and have about 3× more concave points.
5. **Model**: Logistic Regression, Decision Tree and Random Forest, compared on accuracy,
   precision, recall and confusion matrices. Random Forest feature importance is plotted.
6. **Feature selection**: keep the 5 features most correlated with the diagnosis
   (`perimeter_worst`, `area_worst`, `radius_worst`, `concave points_worst`, `concave points_mean`).
   Accuracy stays at 97.4 %, so a person only has to type 5 values.
7. **New patients**: save the 5-feature model with `joblib` and predict two new cases.
8. **GUI**: a small tkinter window where you type the 5 readings and press *Predict*.

![Correlation of each feature with the diagnosis](figures/feature_correlation.png)

## Run it

```bash
pip install -r requirements.txt
jupyter notebook Breast_Cancer_Prediction.ipynb
```

To open the GUI, set `RUN_GUI = True` in the last code cell and run it on a desktop (not in Colab).

## Data

`data.csv` is the [Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic)
dataset by W. Wolberg, O. Mangasarian, N. Street and W. Street, UCI Machine Learning Repository,
licensed CC BY 4.0. DOI: [10.24432/C5DW2B](https://doi.org/10.24432/C5DW2B).

> Coursework project, not a medical device. Do not use it to diagnose anyone.
