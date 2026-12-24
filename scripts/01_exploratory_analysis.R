# ============================================================
# PROJECT: Predicting Credit Card Default Using Logistic Regression
# AUTHOR: Ekow Orleans de-Graft
# SCRIPT: 01_exploratory_analysis.R
# PURPOSE: Data preparation and exploratory data analysis
# DATA SOURCE: ISLR2 Default (simulated dataset)
# ============================================================


# 1. Load the dataset ----------------------------------------

library(ISLR2)

df <- Default


# 2. Inspect the dataset -------------------------------------

head(df)

names(df)

dim(df)

str(df)

summary(df)

sapply(df, class)


# 3. Check for missing values --------------------------------

colSums(is.na(df))


# 4. Examine the target variable -----------------------------

table(df$default)

prop.table(table(df$default))

round(prop.table(table(df$default)) * 100, 2)


# 5. Examine student status ----------------------------------

table(df$student)

table(df$student, df$default)

prop.table(
  table(df$student, df$default),
  margin = 1
)


# 6. Visualize credit card default distribution --------------

barplot(
  table(df$default),
  col = c("skyblue", "orange"),
  main = "Credit Card Default Distribution",
  xlab = "Default Status",
  ylab = "Number of Customers"
)


# 7. Examine credit card balance by default status -----------

boxplot(
  balance ~ default,
  data = df,
  col = c("skyblue", "orange"),
  main = "Credit Card Balance by Default Status",
  xlab = "Default Status",
  ylab = "Credit Card Balance ($)"
)


# 8. Examine income by default status ------------------------

boxplot(
  income ~ default,
  data = df,
  col = c("skyblue", "orange"),
  main = "Income by Default Status",
  xlab = "Default Status",
  ylab = "Annual Income ($)"
)


# 9. Examine numerical predictor correlation -----------------

cor(df[, c("balance", "income")])


# 10. Reproduce the original training-test split -------------

index <- read.csv(
  "data/train_indices.csv"
)$Row_Index

train <- df[index, ]

test <- df[-index, ]


# 11. Verify training and testing datasets --------------------

dim(train)

dim(test)

table(train$default)

table(test$default)


# ============================================================
# END OF SCRIPT
# ============================================================




































