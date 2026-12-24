# Predicting Credit Card Default Using Logistic Regression in R

**Author:** Ekow Orleans de-Graft  
**Language:** R | **Method:** Binary logistic regression | **Task:** Classification

## Project overview

This project investigates credit card default using statistical inference and supervised machine learning. It examines associations between customer characteristics and default, evaluates predictive performance, and explores strategies for handling class imbalance, selecting classification thresholds, and assessing probability calibration.

## Objectives

- Examine the associations of student status, credit card balance and income with default.
- Develop and evaluate a binary logistic regression classifier.
- Assess model fit, assumptions and sensitivity to influential observations.
- Investigate cross-validation, oversampling and threshold selection.
- Evaluate the reliability of predicted probabilities.

## Dataset

The simulated `Default` dataset from the `ISLR2` R package contains 10,000 observations and four variables.

| Variable | Description | Type |
|---|---|---|
| default | Whether the customer defaulted | Binary outcome |
| student | Whether the customer is a student | Categorical |
| balance | Average remaining credit card balance ($) | Numeric |
| income | Customer income ($) | Numeric |

There are 333 defaults (3.33%) and 9,667 non-defaults (96.67%). The dataset is highly imbalanced.

![Default distribution](figures/01_default_distribution.png)

![Balance by default status](figures/02_balance_by_default.png)

## Methodology

The data were randomly divided into 8,000 training observations (271 defaults) and 2,000 test observations (62 defaults). The original row indices were saved to reproduce the split. The model was fitted on training data using `glm()` with a binomial family and logit link:

```r
model <- glm(default ~ student + balance + income,
             data = train, family = binomial(link = "logit"))
```

Five-fold cross-validation was conducted on the training set with seed 123. Oversampling was performed within training folds, not on validation or test observations.

## Regression results

| Predictor | Coefficient | Odds ratio | 95% odds ratio CI | p-value |
|---|---:|---:|---|---:|
| Student (Yes) | -0.613867 | 0.541254 | 0.323673–0.908442 | 0.0196 |
| Balance | 0.005744 | 1.005761 | 1.005267–1.006288 | < 0.001 |
| Income | 0.000005504 | 1.000006 | 0.999988–1.000023 | 0.5476 |

Holding other predictors constant, a $100 increase in balance is associated with approximately 77.61% higher estimated odds of default. Students have approximately 45.87% lower estimated odds than non-students after adjustment. Income is not statistically significant at the 5% level. These are associations, not causal effects.

[Full regression results](results/01_regression_coefficients.csv)

## Model evaluation

### Test-set classification performance

| Metric | Threshold 0.50 | Threshold 0.30 |
|---|---:|---:|
| Accuracy | 97.45% | 97.00% |
| Precision | 70.37% | 51.92% |
| Recall | 30.65% | 43.55% |
| Specificity | 99.59% | 98.71% |
| F1-score | 42.70% | 47.37% |

At the 0.50 threshold, the confusion matrix is:

| Actual / Predicted | No | Yes |
|---|---:|---:|
| No | 1930 | 8 |
| Yes | 43 | 19 |

The majority-class baseline accuracy is 96.90%. The model improves accuracy by only 0.55 percentage points, illustrating why accuracy alone is insufficient for imbalanced classification. Lowering the threshold to 0.30 increases recall but reduces precision and specificity. This test-set threshold comparison is exploratory.

### Discrimination

- ROC-AUC: **0.9514**
- PR-AUC (PRROC integral): **0.5041**
- Precision-recall baseline: **0.0310**

![ROC curve](figures/03_roc_curve.png)

![Precision-recall curve](figures/04_precision_recall_curve.png)

The model distinguishes default from non-default observations well, although detecting defaults at a fixed threshold remains challenging.

## Model diagnostics

| Diagnostic | Result |
|---|---:|
| Natural spline comparison p-value | 0.9235 |
| McFadden pseudo R-squared | 0.4642 |
| Null model AIC | 2369.427 |
| Fitted model AIC | 1276.385 |
| Cook's distance screening cutoff | 0.0005 |
| Observations flagged | 337 |
| Maximum Cook's distance | 0.01647 |

The spline comparison provides no evidence that the tested nonlinear specification improves fit. The fitted model improves substantially on the intercept-only model. McFadden's pseudo R-squared is not a proportion of variance explained.

![Cook's distance](figures/05_cooks_distance.png)

Removing the five most influential observations for sensitivity analysis preserved all coefficient directions. The original model retains every training observation. Cook's distance flags are screening indicators, not automatic grounds for deletion.

Additional diagnostic outputs: [VIF](results/08_vif_results.csv), [diagnostics](results/07_model_diagnostics.csv), and [sensitivity analysis](results/09_sensitivity_analysis.csv).

## Model optimization

### Five-fold cross-validation

| Metric | Original model | Oversampling |
|---|---:|---:|
| ROC-AUC | 94.92% | 94.90% |
| Sensitivity | 30.98% | 88.57% |
| Specificity | 99.55% | 86.73% |

Oversampling substantially increases sensitivity at the expense of specificity, with little change in discrimination. These are mean cross-validation metrics; identical folds were not explicitly enforced across the two runs.

### Threshold selection

Youden's index was maximized using pooled out-of-fold predictions from the original model.

| Metric | Result |
|---|---:|
| Selected threshold | 0.029365 |
| Sensitivity | 90.77% |
| Specificity | 85.65% |
| Youden's index | 0.7643 |

The selected threshold balances sensitivity and specificity under Youden's criterion. It was selected and assessed on the same pooled predictions, so these results are not independent test performance. A practical lending threshold would require explicit error costs and independent validation.

## Model calibration

Calibration was assessed using out-of-fold predictions from the original logistic regression model.

| Metric | Result |
|---|---:|
| Model Brier score | 0.02157048 |
| Prevalence-based baseline Brier score | 0.03272748 |
| Brier skill score | 34.09% |

![Calibration curve](figures/06_calibration_curve.png)

The model reduces mean squared probability prediction error by 34.09% relative to the constant prevalence baseline. The Brier score measures overall probability prediction performance, not calibration alone. Observed and predicted proportions are generally similar, but some higher-probability bins are sparse: the 0.8–0.9 and 0.9–1.0 groups contain only 15 and 12 observations, respectively. The lowest bin contains 7,350 observations.

## Key findings

- Credit card balance is a strong predictor of default in this dataset.
- High accuracy masks limited default detection at the conventional threshold.
- Oversampling and threshold adjustment improve sensitivity while increasing false positives.
- The original model shows strong discrimination and improved probability prediction relative to a prevalence baseline.

## Limitations

The dataset is simulated and findings may not generalize to real lending populations. The analysis uses one train-test split; the test-set threshold comparison is exploratory. Threshold selection requires independent validation, and oversampling may affect probability calibration. Sparse calibration groups limit precision. Statistical diagnostics cannot establish independence or all model assumptions. The project is educational and is not a production credit decision system; real-world deployment would require fairness, regulatory, cost and external validation assessments.

## Repository structure

```text
credit-card-default-logistic-regression/
├── data/
│   └── train_indices.csv
├── figures/                 # Six PNG visualizations
├── results/                 # CSV, HTML and session information
├── scripts/
│   ├── 01_exploratory_analysis.R
│   ├── 02_logistic_regression.R
│   ├── 03_model_evaluation.R
│   ├── 04_model_diagnostics.R
│   ├── 05_model_optimization.R
│   ├── 06_model_calibration.R
│   ├── 07_export_visualizations.R
│   └── 08_export_results.R
├── .gitignore
└── README.md
```

The raw dataset is retrieved from `ISLR2` rather than redistributed. The saved training indices reproduce the original split using the package dataset in its original row order.

## Reproduce the analysis

Install the required R packages:

```r
install.packages(c("ISLR2", "ggplot2", "pROC", "PRROC", "caret", "car", "gt"))
```

Open R or RStudio with the repository root as the working directory, then run:

```r
source("scripts/01_exploratory_analysis.R", print.eval = TRUE)
source("scripts/07_export_visualizations.R")
source("scripts/08_export_results.R")
```

The results export script runs analytical scripts 02–06. Individual scripts can also be run separately from the repository root. See [session information](results/session_info.txt) for the original software environment. Cross-validation results may vary across package versions.

## Technologies

R, RStudio, ISLR2, ggplot2, pROC, PRROC, caret, car, gt and splines (included with R).

## Author

**Ekow Orleans de-Graft**

## References

- James, G., Witten, D., Hastie, T., & Tibshirani, R. (2021). *An Introduction to Statistical Learning: with Applications in R* (2nd ed.). Springer. https://www.statlearning.com/
- ISLR2 R package and `Default` dataset documentation: https://cran.r-project.org/package=ISLR2
- caret package documentation: https://cran.r-project.org/package=caret
- pROC package documentation: https://cran.r-project.org/package=pROC
- PRROC package documentation: https://cran.r-project.org/package=PRROC
