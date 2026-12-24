
# ============================================================
# PROJECT: Predicting Credit Card Default Using Logistic Regression
# AUTHOR: Ekow Orleans de-Graft
# SCRIPT: 07_export_visualizations.R
# PURPOSE: Export high-resolution project visualizations
# ============================================================


# 1. Load required packages ----------------------------------

library(ISLR2)
library(ggplot2)
library(pROC)
library(PRROC)
library(caret)


# 2. Load data and reproduce original split ------------------

df <- Default

index <- read.csv(
  "data/train_indices.csv"
)$Row_Index

train <- df[index, ]

test <- df[-index, ]


# 3. Build logistic regression model -------------------------

model <- glm(
  default ~ student + balance + income,
  data = train,
  family = binomial(link = "logit")
)

probabilities <- predict(
  model,
  newdata = test,
  type = "response"
)


# 4. Export default distribution ----------------------------

default_plot <- ggplot(
  df,
  aes(x = default, fill = default)
) +
  geom_bar(width = 0.6) +
  geom_text(
    stat = "count",
    aes(label = after_stat(count)),
    vjust = -0.5,
    size = 4
  ) +
  scale_fill_manual(
    values = c("No" = "steelblue", "Yes" = "darkorange")
  ) +
  scale_y_continuous(
    expand = expansion(mult = c(0, 0.1))
  ) +
  labs(
    title = "Credit Card Default Distribution",
    subtitle = "10,000 simulated customers",
    x = "Default Status",
    y = "Number of Customers",
    caption = "Data source: ISLR2 Default"
  ) +
  theme_minimal(base_size = 13) +
  theme(legend.position = "none")

ggsave(
  "figures/01_default_distribution.png",
  plot = default_plot,
  width = 8,
  height = 5,
  dpi = 300,
  bg = "white"
)


# 5. Export balance by default status -----------------------

balance_plot <- ggplot(
  df,
  aes(x = default, y = balance, fill = default)
) +
  geom_boxplot(width = 0.6) +
  scale_fill_manual(
    values = c("No" = "steelblue", "Yes" = "darkorange")
  ) +
  labs(
    title = "Credit Card Balance by Default Status",
    x = "Default Status",
    y = "Credit Card Balance ($)",
    caption = "Data source: ISLR2 Default"
  ) +
  theme_minimal(base_size = 13) +
  theme(legend.position = "none")

ggsave(
  "figures/02_balance_by_default.png",
  plot = balance_plot,
  width = 8,
  height = 5,
  dpi = 300,
  bg = "white"
)


# 6. Export ROC curve ----------------------------------------

roc_model <- roc(
  response = test$default,
  predictor = probabilities,
  levels = c("No", "Yes"),
  direction = "<"
)

roc_auc <- as.numeric(auc(roc_model))

png(
  "figures/03_roc_curve.png",
  width = 7,
  height = 6,
  units = "in",
  res = 300
)

plot(
  roc_model,
  col = "steelblue",
  lwd = 3,
  legacy.axes = TRUE,
  main = "ROC Curve for Credit Card Default"
)

legend(
  "bottomright",
  legend = paste("ROC-AUC =", round(roc_auc, 4)),
  bty = "n"
)

dev.off()


# 7. Export Precision-Recall curve --------------------------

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

png(
  "figures/04_precision_recall_curve.png",
  width = 7,
  height = 6,
  units = "in",
  res = 300
)

plot(
  pr_model$curve[, 1],
  pr_model$curve[, 2],
  type = "l",
  col = "steelblue",
  lwd = 3,
  xlim = c(0, 1),
  ylim = c(0, 1),
  xlab = "Recall",
  ylab = "Precision",
  main = "Precision-Recall Curve"
)

abline(
  h = mean(test$default == "Yes"),
  col = "red",
  lty = 2,
  lwd = 2
)

legend(
  "topright",
  legend = c(
    paste("PR-AUC =", round(pr_model$auc.integral, 4)),
    "Baseline = 0.031"
  ),
  col = c("steelblue", "red"),
  lty = c(1, 2),
  lwd = c(3, 2),
  bty = "n"
)

dev.off()


# 8. Export Cook's distance plot -----------------------------

cook <- cooks.distance(model)

cutoff <- 4 / nobs(model)

png(
  "figures/05_cooks_distance.png",
  width = 9,
  height = 5,
  units = "in",
  res = 300
)

plot(
  cook,
  type = "h",
  col = "steelblue",
  main = "Cook's Distance: Influential Observations",
  xlab = "Training Observation",
  ylab = "Cook's Distance"
)

abline(
  h = cutoff,
  col = "red",
  lty = 2,
  lwd = 2
)

legend(
  "topright",
  legend = paste("Cutoff =", cutoff),
  col = "red",
  lty = 2,
  bty = "n"
)

dev.off()


# 9. Generate out-of-fold calibration predictions ------------

train_cv <- train

train_cv$default <- factor(
  train_cv$default,
  levels = c("Yes", "No")
)

set.seed(123)

control <- trainControl(
  method = "cv",
  number = 5,
  classProbs = TRUE,
  summaryFunction = twoClassSummary,
  savePredictions = "final"
)

cv_calibration <- caret::train(
  default ~ student + balance + income,
  data = train_cv,
  method = "glm",
  family = binomial,
  trControl = control,
  metric = "ROC"
)

calibration_data <- data.frame(
  Probability = cv_calibration$pred$Yes,
  Actual = ifelse(
    cv_calibration$pred$obs == "Yes",
    1,
    0
  )
)

calibration_data$Group <- cut(
  calibration_data$Probability,
  breaks = seq(0, 1, by = 0.1),
  include.lowest = TRUE
)

calibration_summary <- aggregate(
  cbind(Probability, Actual) ~ Group,
  data = calibration_data,
  FUN = mean
)


# 10. Export calibration curve -------------------------------

calibration_plot <- ggplot(
  calibration_summary,
  aes(x = Probability, y = Actual)
) +
  geom_point(
    color = "steelblue",
    size = 3
  ) +
  geom_line(
    color = "steelblue",
    linewidth = 1
  ) +
  geom_abline(
    intercept = 0,
    slope = 1,
    color = "red",
    linetype = "dashed"
  ) +
  coord_equal(
    xlim = c(0, 1),
    ylim = c(0, 1)
  ) +
  labs(
    title = "Logistic Regression Calibration Curve",
    subtitle = "Five-Fold Cross-Validation",
    x = "Mean Predicted Probability",
    y = "Observed Default Proportion",
    caption = "Dashed line represents perfect calibration"
  ) +
  theme_minimal(base_size = 13)

ggsave(
  "figures/06_calibration_curve.png",
  plot = calibration_plot,
  width = 7,
  height = 6,
  dpi = 300,
  bg = "white"
)


# 11. Verify exported visualizations -------------------------

print(list.files("figures"))


# ============================================================
# END OF SCRIPT
# ============================================================
