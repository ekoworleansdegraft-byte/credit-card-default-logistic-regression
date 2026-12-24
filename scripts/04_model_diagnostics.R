
# ============================================================
# PROJECT: Predicting Credit Card Default Using Logistic Regression
# AUTHOR: Ekow Orleans de-Graft
# SCRIPT: 04_model_diagnostics.R
# PURPOSE: Statistical assumptions and model diagnostics
# DATA SOURCE: ISLR2 Default (simulated dataset)
# ============================================================


# 1. Load required packages ----------------------------------

library(ISLR2)
library(car)
library(splines)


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


# 4. Check the binary outcome variable -----------------------

print(levels(train$default))

print(table(train$default))


# 5. Examine predictor correlation ---------------------------

correlation_matrix <- cor(
  train[, c("balance", "income")]
)

print(correlation_matrix)


# 6. Check multicollinearity using VIF -----------------------

vif_results <- vif(model)

print(vif_results)


# 7. Examine linearity of the log-odds -----------------------

model_nonlinear <- glm(
  default ~ student +
    ns(balance, df = 3) +
    ns(income, df = 3),
  data = train,
  family = binomial(link = "logit")
)


# 8. Compare linear and nonlinear models ---------------------

linearity_test <- anova(
  model,
  model_nonlinear,
  test = "Chisq"
)

print(linearity_test)


# 9. Calculate Cook's distance -------------------------------

cook <- cooks.distance(model)

cutoff <- 4 / nobs(model)


# 10. Visualize Cook's distance ------------------------------

plot(
  cook,
  type = "h",
  main = "Cook's Distance",
  xlab = "Observation",
  ylab = "Cook's Distance",
  col = "steelblue"
)

abline(
  h = cutoff,
  col = "red",
  lty = 2
)


# 11. Identify potentially influential observations ----------

influential <- which(cook > cutoff)

print(cutoff)

print(length(influential))

print(max(cook))

print(
  length(influential) / nrow(train) * 100
)


# 12. Examine the five most influential observations ---------

top5 <- order(
  cook,
  decreasing = TRUE
)[1:5]

print(train[top5, ])


# 13. Conduct sensitivity analysis ---------------------------

model_sensitivity <- glm(
  default ~ student + balance + income,
  data = train[-top5, ],
  family = binomial(link = "logit")
)


# 14. Compare original and sensitivity coefficients ----------

sensitivity_comparison <- cbind(
  Original = coef(model),
  Sensitivity = coef(model_sensitivity)
)

print(sensitivity_comparison)


# 15. Build an intercept-only model --------------------------

null_model <- glm(
  default ~ 1,
  data = train,
  family = binomial(link = "logit")
)


# 16. Conduct likelihood ratio test --------------------------

likelihood_ratio_test <- anova(
  null_model,
  model,
  test = "Chisq"
)

print(likelihood_ratio_test)


# 17. Calculate McFadden's pseudo R-squared -------------------

pseudo_r2 <- 1 - (
  as.numeric(logLik(model)) /
    as.numeric(logLik(null_model))
)

print(pseudo_r2)


# 18. Compare Akaike Information Criterion --------------------

aic_comparison <- AIC(
  null_model,
  model
)

print(aic_comparison)


# ============================================================
# END OF SCRIPT
# ============================================================
