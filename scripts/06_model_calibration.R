
# ============================================================
# PROJECT: Predicting Credit Card Default Using Logistic Regression
# AUTHOR: Ekow Orleans de-Graft
# SCRIPT: 06_model_calibration.R
# PURPOSE: Evaluate predicted probability calibration
# DATA SOURCE: ISLR2 Default (simulated dataset)
# ============================================================


# 1. Load required packages ----------------------------------

library(ISLR2)
library(caret)
library(ggplot2)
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


# 4. Configure five-fold cross-validation ---------------------

set.seed(123)

control_threshold <- trainControl(
  method = "cv",
  number = 5,
  classProbs = TRUE,
  summaryFunction = twoClassSummary,
  savePredictions = "final"
)


# 5. Generate out-of-fold predictions ------------------------

cv_threshold <- caret::train(
  default ~ student + balance + income,
  data = train_cv,
  method = "glm",
  family = binomial,
  trControl = control_threshold,
  metric = "ROC"
)


# 6. Prepare calibration data --------------------------------

calibration_data <- data.frame(
  Probability = cv_threshold$pred$Yes,
  Actual = ifelse(
    cv_threshold$pred$obs == "Yes",
    1,
    0
  )
)

print(head(calibration_data))

print(dim(calibration_data))


# 7. Calculate the Brier score -------------------------------

brier_score <- mean(
  (calibration_data$Probability -
     calibration_data$Actual)^2
)

print(brier_score)


# 8. Calculate the baseline Brier score ----------------------

baseline_brier <- mean(
  (mean(calibration_data$Actual) -
     calibration_data$Actual)^2
)

print(baseline_brier)


# 9. Calculate the Brier skill score -------------------------

brier_skill_score <- 1 - (
  brier_score / baseline_brier
)

print(brier_skill_score)

print(brier_skill_score * 100)


# 10. Group predicted probabilities -------------------------

calibration_data$Group <- cut(
  calibration_data$Probability,
  breaks = seq(0, 1, by = 0.1),
  include.lowest = TRUE
)

print(table(calibration_data$Group))


# 11. Calculate observed and predicted probabilities ---------

calibration_summary <- aggregate(
  cbind(Probability, Actual) ~ Group,
  data = calibration_data,
  FUN = mean
)

print(calibration_summary)


# 12. Generate the calibration curve ------------------------

calibration_plot <- ggplot(
  calibration_summary,
  aes(x = Probability, y = Actual)
) +
  geom_point(
    color = "blue",
    size = 3
  ) +
  geom_line(
    color = "blue",
    linewidth = 1
  ) +
  geom_abline(
    intercept = 0,
    slope = 1,
    linetype = "dashed",
    color = "red"
  ) +
  coord_equal(
    xlim = c(0, 1),
    ylim = c(0, 1)
  ) +
  labs(
    title = "Logistic Regression Calibration Curve",
    subtitle = "Five-Fold Cross-Validation",
    x = "Mean Predicted Probability",
    y = "Observed Default Proportion"
  ) +
  theme_minimal()

print(calibration_plot)


# 13. Create a calibration results table --------------------

calibration_metrics <- data.frame(
  Metric = c(
    "Model Brier Score",
    "Baseline Brier Score",
    "Brier Skill Score"
  ),
  Score = c(
    brier_score,
    baseline_brier,
    brier_skill_score
  )
)

print(calibration_metrics)


# 14. Create a professional calibration table ---------------

calibration_table <- calibration_metrics %>%
  gt() %>%
  tab_header(
    title = "Model Calibration Performance",
    subtitle = "Credit Card Default Prediction"
  ) %>%
  fmt_number(
    columns = Score,
    decimals = 5,
    rows = 1:2
  ) %>%
  fmt_percent(
    columns = Score,
    decimals = 2,
    rows = 3
  ) %>%
  cols_label(
    Metric = "Calibration Metric",
    Score = "Performance"
  ) %>%
  opt_row_striping() %>%
  tab_source_note(
    source_note = "Based on out-of-fold predictions from five-fold cross-validation."
  )

print(calibration_table)


# ============================================================
# END OF SCRIPT
# ============================================================
