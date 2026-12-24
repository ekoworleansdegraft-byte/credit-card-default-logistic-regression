
# ============================================================
# PROJECT: Predicting Credit Card Default Using Logistic Regression
# AUTHOR: Ekow Orleans de-Graft
# SCRIPT: 05_model_optimization.R
# PURPOSE: Cross-validation, class imbalance and threshold optimization
# DATA SOURCE: ISLR2 Default (simulated dataset)
# ============================================================


# 1. Load required packages ----------------------------------

library(ISLR2)
library(caret)
library(pROC)
library(gt)


# 2. Load data and reproduce the original split ---------------

df <- Default

index <- read.csv(
  "data/train_indices.csv"
)$Row_Index

train <- df[index, ]

test <- df[-index, ]


# 3. Prepare training data for cross-validation ---------------

train_cv <- train

train_cv$default <- factor(
  train_cv$default,
  levels = c("Yes", "No")
)

print(table(train_cv$default))

print(prop.table(table(train_cv$default)))


# 4. Configure five-fold cross-validation ---------------------

set.seed(123)

control <- trainControl(
  method = "cv",
  number = 5,
  classProbs = TRUE,
  summaryFunction = twoClassSummary
)


# 5. Train the original cross-validated model ----------------

cv_model <- caret::train(
  default ~ student + balance + income,
  data = train_cv,
  method = "glm",
  family = binomial,
  trControl = control,
  metric = "ROC"
)

print(cv_model)

print(cv_model$results)


# 6. Configure cross-validation with oversampling ------------

set.seed(123)

control_up <- trainControl(
  method = "cv",
  number = 5,
  classProbs = TRUE,
  summaryFunction = twoClassSummary,
  sampling = "up"
)


# 7. Train the oversampled model -----------------------------

model_up <- caret::train(
  default ~ student + balance + income,
  data = train_cv,
  method = "glm",
  family = binomial,
  trControl = control_up,
  metric = "ROC"
)

print(model_up)

print(model_up$results)


# 8. Compare cross-validation performance --------------------

comparison_cv <- rbind(
  Original = cv_model$results[, c("ROC", "Sens", "Spec")],
  Oversampling = model_up$results[, c("ROC", "Sens", "Spec")]
)

print(round(comparison_cv * 100, 2))


# 9. Create a professional comparison table ------------------

cv_comparison_data <- data.frame(
  Model = c(
    "Original Logistic Regression",
    "Logistic Regression with Oversampling"
  ),
  ROC_AUC = comparison_cv$ROC,
  Sensitivity = comparison_cv$Sens,
  Specificity = comparison_cv$Spec
)

cv_comparison_table <- cv_comparison_data %>%
  gt() %>%
  tab_header(
    title = "Cross-Validation Performance Comparison",
    subtitle = "Original Model vs Oversampling"
  ) %>%
  fmt_percent(
    columns = c(ROC_AUC, Sensitivity, Specificity),
    decimals = 2
  ) %>%
  cols_label(
    Model = "Model",
    ROC_AUC = "ROC-AUC",
    Sensitivity = "Sensitivity",
    Specificity = "Specificity"
  ) %>%
  opt_row_striping() %>%
  tab_source_note(
    source_note = "Five-fold cross-validation on training data"
  )

print(cv_comparison_table)


# 10. Configure cross-validation for threshold selection ------

set.seed(123)

control_threshold <- trainControl(
  method = "cv",
  number = 5,
  classProbs = TRUE,
  summaryFunction = twoClassSummary,
  savePredictions = "final"
)


# 11. Generate out-of-fold predictions -----------------------

cv_threshold <- caret::train(
  default ~ student + balance + income,
  data = train_cv,
  method = "glm",
  family = binomial,
  trControl = control_threshold,
  metric = "ROC"
)

print(head(cv_threshold$pred))


# 12. Generate ROC curve from out-of-fold predictions --------

roc_cv <- roc(
  response = cv_threshold$pred$obs,
  predictor = cv_threshold$pred$Yes,
  levels = c("No", "Yes"),
  direction = "<"
)


# 13. Identify the threshold using Youden's Index ------------

optimal_threshold <- coords(
  roc_cv,
  x = "best",
  best.method = "youden",
  ret = c(
    "threshold",
    "sensitivity",
    "specificity"
  ),
  transpose = FALSE
)

print(optimal_threshold)


# 14. Calculate Youden's Index ------------------------------

youden_index <- optimal_threshold$sensitivity +
  optimal_threshold$specificity - 1

print(youden_index)


# 15. Create threshold optimization results table ------------

threshold_results <- data.frame(
  Threshold = optimal_threshold$threshold,
  Sensitivity = optimal_threshold$sensitivity,
  Specificity = optimal_threshold$specificity,
  Youden_Index = youden_index
)

print(threshold_results)


# ============================================================
# END OF SCRIPT
# ============================================================
