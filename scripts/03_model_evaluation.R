
# ============================================================
# PROJECT: Predicting Credit Card Default Using Logistic Regression
# AUTHOR: Ekow Orleans de-Graft
# SCRIPT: 03_model_evaluation.R
# PURPOSE: Evaluate predictive model performance
# DATA SOURCE: ISLR2 Default (simulated dataset)
# ============================================================


# 1. Load required packages ----------------------------------

library(ISLR2)
library(pROC)
library(PRROC)
library(gt)


# 2. Load data and reproduce the original split ---------------

df <- Default

index <- read.csv(
  "data/train_indices.csv"
)$Row_Index

train <- df[index, ]

test <- df[-index, ]


# 3. Build the logistic regression model ---------------------

model <- glm(
  default ~ student + balance + income,
  data = train,
  family = binomial(link = "logit")
)


# 4. Predict default probabilities ---------------------------

probabilities <- predict(
  model,
  newdata = test,
  type = "response"
)

head(probabilities)


# 5. Classify customers using a threshold of 0.5 --------------

predictions <- ifelse(
  probabilities >= 0.5,
  "Yes",
  "No"
)

results <- data.frame(
  Actual = test$default,
  Probability = probabilities,
  Predicted = predictions
)

head(results)


# 6. Create the confusion matrix -----------------------------

cm_05 <- table(
  Actual = test$default,
  Predicted = factor(
    predictions,
    levels = c("No", "Yes")
  )
)

print(cm_05)


# 7. Extract confusion matrix values -------------------------

TN <- cm_05["No", "No"]
FP <- cm_05["No", "Yes"]
FN <- cm_05["Yes", "No"]
TP <- cm_05["Yes", "Yes"]


# 8. Calculate classification metrics ------------------------

accuracy <- (TP + TN) / (TP + TN + FP + FN)

precision <- TP / (TP + FP)

recall <- TP / (TP + FN)

specificity <- TN / (TN + FP)

f1_score <- 2 * (precision * recall) /
  (precision + recall)


# 9. Create a model performance table ------------------------

metrics <- data.frame(
  Metric = c(
    "Accuracy",
    "Precision",
    "Recall",
    "Specificity",
    "F1-Score"
  ),
  Score = c(
    accuracy,
    precision,
    recall,
    specificity,
    f1_score
  )
)

print(metrics)

performance_table <- metrics %>%
  gt() %>%
  tab_header(
    title = "Logistic Regression Model Performance",
    subtitle = "Credit Card Default Prediction"
  ) %>%
  fmt_percent(
    columns = Score,
    decimals = 2
  ) %>%
  cols_label(
    Metric = "Evaluation Metric",
    Score = "Performance"
  ) %>%
  opt_row_striping() %>%
  tab_source_note(
    source_note = "Test sample: 2,000 customers | Threshold: 0.5"
  )

print(performance_table)


# 10. Compare accuracy with the majority-class baseline ------

baseline_accuracy <- mean(test$default == "No")

print(baseline_accuracy)

print(accuracy - baseline_accuracy)


# 11. Adjust the classification threshold to 0.3 -------------

predictions_03 <- ifelse(
  probabilities >= 0.3,
  "Yes",
  "No"
)

cm_03 <- table(
  Actual = test$default,
  Predicted = factor(
    predictions_03,
    levels = c("No", "Yes")
  )
)

print(cm_03)


# 12. Calculate metrics at threshold 0.3 ----------------------

TN_03 <- cm_03["No", "No"]
FP_03 <- cm_03["No", "Yes"]
FN_03 <- cm_03["Yes", "No"]
TP_03 <- cm_03["Yes", "Yes"]

accuracy_03 <- (TP_03 + TN_03) /
  sum(cm_03)

precision_03 <- TP_03 / (TP_03 + FP_03)

recall_03 <- TP_03 / (TP_03 + FN_03)

specificity_03 <- TN_03 / (TN_03 + FP_03)

f1_03 <- 2 * (precision_03 * recall_03) /
  (precision_03 + recall_03)


# 13. Compare classification thresholds ----------------------

comparison <- data.frame(
  Metric = c(
    "Accuracy",
    "Precision",
    "Recall",
    "Specificity",
    "F1-Score"
  ),
  Threshold_05 = c(
    accuracy,
    precision,
    recall,
    specificity,
    f1_score
  ),
  Threshold_03 = c(
    accuracy_03,
    precision_03,
    recall_03,
    specificity_03,
    f1_03
  )
)

comparison_table <- comparison %>%
  gt() %>%
  tab_header(
    title = "Model Performance Comparison",
    subtitle = "Classification Threshold Adjustment"
  ) %>%
  fmt_percent(
    columns = c(Threshold_05, Threshold_03),
    decimals = 2
  ) %>%
  cols_label(
    Metric = "Evaluation Metric",
    Threshold_05 = "Threshold: 0.5",
    Threshold_03 = "Threshold: 0.3"
  ) %>%
  opt_row_striping()

print(comparison_table)


# 14. Generate the ROC curve ---------------------------------

roc_model <- roc(
  response = test$default,
  predictor = probabilities,
  levels = c("No", "Yes"),
  direction = "<"
)

plot(
  roc_model,
  col = "blue",
  lwd = 3,
  legacy.axes = TRUE,
  main = "ROC Curve for Credit Card Default"
)

roc_auc <- as.numeric(auc(roc_model))

print(roc_auc)


# 15. Generate the Precision-Recall curve ---------------------

positive_scores <- probabilities[
  test$default == "Yes"
]

negative_scores <- probabilities[
  test$default == "No"
]

pr_model <- pr.curve(
  scores.class0 = positive_scores,
  scores.class1 = negative_scores,
  curve = TRUE
)

plot(
  pr_model$curve[, 1],
  pr_model$curve[, 2],
  type = "l",
  col = "blue",
  lwd = 3,
  xlim = c(0, 1),
  ylim = c(0, 1),
  xlab = "Recall",
  ylab = "Precision",
  main = "Precision-Recall Curve for Credit Card Default"
)

abline(
  h = mean(test$default == "Yes"),
  col = "red",
  lty = 2
)

pr_auc <- pr_model$auc.integral

print(pr_auc)


# ============================================================
# END OF SCRIPT
# ============================================================
