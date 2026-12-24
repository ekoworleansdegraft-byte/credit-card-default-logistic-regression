
# ============================================================
# PROJECT: Predicting Credit Card Default Using Logistic Regression
# AUTHOR: Ekow Orleans de-Graft
# SCRIPT: 02_logistic_regression.R
# PURPOSE: Model building and coefficient interpretation
# DATA SOURCE: ISLR2 Default (simulated dataset)
# ============================================================


# 1. Load the dataset ----------------------------------------

library(ISLR2)

df <- Default


# 2. Reproduce the original training-test split ---------------

index <- read.csv(
  "data/train_indices.csv"
)$Row_Index

train <- df[index, ]

test <- df[-index, ]


# 3. Verify the training and testing datasets -----------------

print(dim(train))

print(dim(test))


# 4. Check the dependent variable -----------------------------

print(class(train$default))

print(levels(train$default))

print(table(train$default))


# 5. Build the logistic regression model ---------------------

options(scipen = 999)

model <- glm(
  default ~ student + balance + income,
  data = train,
  family = binomial(link = "logit")
)


# 6. Examine the model summary -------------------------------

summary(model)


# 7. Extract regression coefficients --------------------------

print(coef(model))


# 8. Calculate odds ratios -----------------------------------

odds_ratios <- exp(coef(model))

print(odds_ratios)


# 9. Calculate 95% confidence intervals for odds ratios -------

odds_ci <- exp(confint(model))

print(odds_ci)


# 10. Create a regression results table -----------------------

coefficient_table <- data.frame(
  Variable = names(coef(model)),
  Coefficient = coef(model),
  Standard_Error = summary(model)$coefficients[, 2],
  Z_Value = summary(model)$coefficients[, 3],
  P_Value = summary(model)$coefficients[, 4],
  Odds_Ratio = odds_ratios,
  CI_Lower = odds_ci[, 1],
  CI_Upper = odds_ci[, 2]
)

print(coefficient_table)


# 11. Interpret the effect of a $100 increase in balance ------

balance_or_100 <- exp(coef(model)["balance"] * 100)

print(balance_or_100)

balance_percentage_change <- (balance_or_100 - 1) * 100

print(balance_percentage_change)


# ============================================================
# END OF SCRIPT
# ============================================================
