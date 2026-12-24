
# ============================================================
# PROJECT: Predicting Credit Card Default Using Logistic Regression
# AUTHOR: Ekow Orleans de-Graft
# SCRIPT: 08_export_results.R
# PURPOSE: Export statistical and model evaluation results
# ============================================================


# 1. Load required packages ----------------------------------

library(gt)

options(scipen = 0)


# 2. Generate results from analytical scripts ----------------

source("scripts/02_logistic_regression.R")
source("scripts/03_model_evaluation.R")
source("scripts/04_model_diagnostics.R")
source("scripts/05_model_optimization.R")
source("scripts/06_model_calibration.R")


# 3. Export regression coefficients -------------------------

write.csv(
  coefficient_table,
  "results/01_regression_coefficients.csv",
  row.names = FALSE
)

regression_table <- coefficient_table %>%
  gt() %>%
  tab_header(
    title = "Logistic Regression Results",
    subtitle = "Credit Card Default Prediction"
  ) %>%
  fmt_number(
    columns = c(
      Coefficient,
      Standard_Error,
      Odds_Ratio,
      CI_Lower,
      CI_Upper
    ),
    decimals = 6
  ) %>%
  fmt_number(
    columns = Z_Value,
    decimals = 3
  ) %>%
  fmt_scientific(
    columns = P_Value,
    decimals = 3
  ) %>%
  cols_label(
    Variable = "Predictor",
    Standard_Error = "Standard Error",
    Z_Value = "Z-Value",
    P_Value = "P-Value",
    Odds_Ratio = "Odds Ratio",
    CI_Lower = "95% CI Lower",
    CI_Upper = "95% CI Upper"
  ) %>%
  opt_row_striping()

gtsave(
  regression_table,
  "results/01_regression_coefficients.html"
)


# 4. Export model performance metrics -----------------------

write.csv(
  metrics,
  "results/02_model_performance.csv",
  row.names = FALSE
)

gtsave(
  performance_table,
  "results/02_model_performance.html"
)


# 5. Export confusion matrices ------------------------------

write.csv(
  as.data.frame.matrix(cm_05),
  "results/03_confusion_matrix_threshold_05.csv"
)

write.csv(
  as.data.frame.matrix(cm_03),
  "results/04_confusion_matrix_threshold_03.csv"
)


# 6. Export threshold comparison ----------------------------

write.csv(
  comparison,
  "results/05_threshold_comparison.csv",
  row.names = FALSE
)

gtsave(
  comparison_table,
  "results/05_threshold_comparison.html"
)


# 7. Export ROC-AUC and PR-AUC -------------------------------

auc_results <- data.frame(
  Metric = c(
    "ROC-AUC",
    "PR-AUC",
    "PR Baseline"
  ),
  Score = c(
    roc_auc,
    pr_auc,
    mean(test$default == "Yes")
  )
)

write.csv(
  auc_results,
  "results/06_auc_results.csv",
  row.names = FALSE
)

auc_table <- auc_results %>%
  gt() %>%
  tab_header(
    title = "Model Discrimination Performance",
    subtitle = "ROC and Precision-Recall Analysis"
  ) %>%
  fmt_number(
    columns = Score,
    decimals = 4
  ) %>%
  opt_row_striping()

gtsave(
  auc_table,
  "results/06_auc_results.html"
)


# 8. Export model diagnostics -------------------------------

diagnostic_results <- data.frame(
  Metric = c(
    "McFadden Pseudo R-Squared",
    "Null Model AIC",
    "Logistic Regression AIC",
    "Linearity Test P-Value",
    "Likelihood Ratio Statistic",
    "Likelihood Ratio P-Value",
    "Cooks Distance Cutoff",
    "Maximum Cooks Distance",
    "Potentially Influential Observations",
    "Proportion of Influential Observations"
  ),
  Value = c(
    pseudo_r2,
    aic_comparison["null_model", "AIC"],
    aic_comparison["model", "AIC"],
    linearity_test[2, "Pr(>Chi)"],
    likelihood_ratio_test[2, "Deviance"],
    likelihood_ratio_test[2, "Pr(>Chi)"],
    cutoff,
    max(cook),
    length(influential),
    length(influential) / nrow(train)
  )
)

write.csv(
  diagnostic_results,
  "results/07_model_diagnostics.csv",
  row.names = FALSE
)


# 9. Export VIF results --------------------------------------

vif_table <- data.frame(
  Predictor = names(vif_results),
  VIF = as.numeric(vif_results)
)

write.csv(
  vif_table,
  "results/08_vif_results.csv",
  row.names = FALSE
)


# 10. Export coefficient sensitivity analysis ---------------

sensitivity_results <- data.frame(
  Predictor = rownames(sensitivity_comparison),
  Original = sensitivity_comparison[, 1],
  Sensitivity = sensitivity_comparison[, 2]
)

write.csv(
  sensitivity_results,
  "results/09_sensitivity_analysis.csv",
  row.names = FALSE
)


# 11. Export cross-validation comparison --------------------

write.csv(
  cv_comparison_data,
  "results/10_cross_validation_comparison.csv",
  row.names = FALSE
)

gtsave(
  cv_comparison_table,
  "results/10_cross_validation_comparison.html"
)


# 12. Export optimal threshold results ----------------------

write.csv(
  threshold_results,
  "results/11_optimal_threshold.csv",
  row.names = FALSE
)

optimal_threshold_table <- threshold_results %>%
  gt() %>%
  tab_header(
    title = "Optimal Classification Threshold",
    subtitle = "Youden's Index"
  ) %>%
  fmt_number(
    columns = Threshold,
    decimals = 5
  ) %>%
  fmt_percent(
    columns = c(Sensitivity, Specificity),
    decimals = 2
  ) %>%
  fmt_number(
    columns = Youden_Index,
    decimals = 4
  ) %>%
  opt_row_striping() %>%
  tab_source_note(
    source_note = paste(
      "Threshold selected and assessed using",
      "out-of-fold training predictions."
    )
  )

gtsave(
  optimal_threshold_table,
  "results/11_optimal_threshold.html"
)


# 13. Export calibration performance ------------------------

write.csv(
  calibration_metrics,
  "results/12_calibration_performance.csv",
  row.names = FALSE
)

gtsave(
  calibration_table,
  "results/12_calibration_performance.html"
)


# 14. Export calibration group summary ----------------------

calibration_summary$Count <- as.integer(
  table(calibration_data$Group)[
    as.character(calibration_summary$Group)
  ]
)

write.csv(
  calibration_summary,
  "results/13_calibration_summary.csv",
  row.names = FALSE
)


# 15. Save R session information -----------------------------

capture.output(
  sessionInfo(),
  file = "results/session_info.txt"
)


# 16. Verify exported results -------------------------------

print(list.files("results"))

print(length(list.files("results")))


# ============================================================
# END OF SCRIPT
# ============================================================
