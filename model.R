if (!requireNamespace("rpart", quietly = TRUE)) {
  install.packages("rpart", repos = "https://cloud.r-project.org")
}
library(rpart)


# ==========================================
# SPOTIFY MUSIC PREFERENCE PREDICTION SYSTEM
# ==========================================

cat("\nSPOTIFY ML PROJECT STARTED\n")

# 1. LOAD LIBRARY

library(rpart)

# 2. IMPORT DATASET

data <- read.csv("data.csv", stringsAsFactors = FALSE)

cat("\nOriginal Dataset:\n")
print(dim(data))


# 3. DATA CLEANING

# Clean column names
names(data) <- tolower(trimws(names(data)))

# Check required columns
required <- c(
  "danceability", "energy", "key", "loudness",
  "mode", "speechiness", "acousticness",
  "instrumentalness", "liveness", "valence",
  "tempo", "duration_ms", "time_signature", "liked"
)

if (!all(required %in% names(data))) {
  stop("Required columns are missing. Check your CSV.")
}

# Keep required columns
data <- data[, required]

# Convert columns to numeric
for (col in required) {
  data[[col]] <- suppressWarnings(as.numeric(data[[col]]))
}

# Remove rows with missing target
data <- data[!is.na(data$liked), ]

# Replace invalid audio feature values with NA
audio_features <- c(
  "danceability", "energy", "speechiness",
  "acousticness", "instrumentalness",
  "liveness", "valence"
)

for (col in audio_features) {
  data[[col]][data[[col]] < 0 | data[[col]] > 1] <- NA
}

# Handle invalid tempo and duration
data$tempo[data$tempo <= 0] <- NA
data$duration_ms[data$duration_ms <= 0] <- NA

# Remove duplicate rows
data <- unique(data)

# Remove rows with invalid target values
data <- data[data$liked %in% c(0, 1), ]

# Fill missing predictor values with median
predictors <- setdiff(required, "liked")

for (col in predictors) {

  median_value <- median(data[[col]], na.rm = TRUE)

  if (is.finite(median_value)) {
    data[[col]][is.na(data[[col]])] <- median_value
  }
}

# Remove remaining incomplete rows
data <- na.omit(data)

# Save cleaned dataset
write.csv(data, "cleaned_data.csv", row.names = FALSE)

cat("\nDATA CLEANING COMPLETED\n")
cat("Cleaned rows:", nrow(data), "\n")


# 4. EXPLORATORY DATA ANALYSIS

cat("\nLIKE/DISLIKE DISTRIBUTION:\n")
print(table(data$liked))

# Create plots folder
dir.create("plots", showWarnings = FALSE)

# Plot 1: Like distribution
png("plots/like_distribution.png")

barplot(
  table(data$liked),
  names.arg = c("Disliked", "Liked"),
  col = c("grey", "darkgreen"),
  main = "Music Preference Distribution",
  ylab = "Number of Songs"
)

dev.off()

# Plot 2: Energy distribution
png("plots/energy_distribution.png")

boxplot(
  energy ~ liked,
  data = data,
  names = c("Disliked", "Liked"),
  col = c("grey", "lightgreen"),
  main = "Energy vs Music Preference",
  ylab = "Energy"
)

dev.off()

cat("\nDATA ANALYSIS COMPLETED\n")


# 5. PREPARE TRAINING AND TESTING DATA

set.seed(123)

# Stratified split
train_indices <- unlist(
  lapply(split(seq_len(nrow(data)), data$liked), function(x) {
    sample(x, max(1, floor(0.8 * length(x))))
  })
)

train_data <- data[train_indices, ]
test_data <- data[-train_indices, ]

# Ensure both classes are represented
if (length(unique(train_data$liked)) < 2 ||
    length(unique(test_data$liked)) < 2) {
  stop("Not enough examples in both classes for training/testing.")
}

# Remove constant predictors
predictors <- predictors[
  sapply(train_data[predictors], function(x) {
    length(unique(x)) > 1
  })
]

if (length(predictors) == 0) {
  stop("No usable predictors available.")
}

formula <- reformulate(predictors, response = "factor(liked)")


# 6. TRAIN LOGISTIC REGRESSION MODEL

train_data$liked <- factor(
  train_data$liked,
  levels = c(0, 1)
)

test_data$liked <- factor(
  test_data$liked,
  levels = c(0, 1)
)

logistic_model <- glm(
  liked ~ .,
  data = train_data[, c("liked", predictors)],
  family = binomial
)

cat("\nLOGISTIC REGRESSION TRAINED\n")


# 7. TRAIN DECISION TREE MODEL

tree_model <- rpart(
  liked ~ .,
  data = train_data[, c("liked", predictors)],
  method = "class",
  control = rpart.control(
    minsplit = 10,
    cp = 0.01
  )
)

cat("\nDECISION TREE TRAINED\n")


# 8. MODEL PREDICTIONS

logistic_prob <- predict(
  logistic_model,
  newdata = test_data,
  type = "response"
)

tree_prediction <- predict(
  tree_model,
  newdata = test_data,
  type = "class"
)

logistic_prediction <- factor(
  ifelse(logistic_prob >= 0.5, 1, 0),
  levels = c(0, 1)
)

actual <- test_data$liked


# 9. MODEL EVALUATION

calculate_metrics <- function(actual, predicted) {

  cm <- table(
    Actual = actual,
    Predicted = predicted
  )

  TP <- cm["1", "1"]
  TN <- cm["0", "0"]
  FP <- cm["0", "1"]
  FN <- cm["1", "0"]

  accuracy <- (TP + TN) / sum(cm)

  precision <- ifelse(TP + FP == 0, 0, TP / (TP + FP))

  recall <- ifelse(TP + FN == 0, 0, TP / (TP + FN))

  f1 <- ifelse(
    precision + recall == 0,
    0,
    2 * precision * recall / (precision + recall)
  )

  return(c(
    Accuracy = accuracy,
    Precision = precision,
    Recall = recall,
    F1_Score = f1
  ))
}

logistic_metrics <- calculate_metrics(
  actual,
  logistic_prediction
)

tree_metrics <- calculate_metrics(
  actual,
  tree_prediction
)

cat("\nLOGISTIC REGRESSION RESULTS:\n")
print(logistic_metrics)

cat("\nDECISION TREE RESULTS:\n")
print(tree_metrics)

# Save comparison
comparison <- data.frame(
  Model = c("Logistic Regression", "Decision Tree"),
  rbind(logistic_metrics, tree_metrics)
)

write.csv(
  comparison,
  "model_comparison.csv",
  row.names = FALSE
)


# 10. SAVE TEST PREDICTIONS

prediction_results <- data.frame(
  Actual = actual,
  Logistic_Prediction = logistic_prediction,
  Like_Probability = round(logistic_prob, 3),
  Tree_Prediction = tree_prediction
)

write.csv(
  prediction_results,
  "predictions.csv",
  row.names = FALSE
)


# 11. RECOMMEND SONGS

# Rank unseen test records using Logistic Regression
recommendations <- test_data

recommendations$Like_Probability <- logistic_prob

recommendations$Prediction <- ifelse(
  logistic_prob >= 0.5,
  "Liked",
  "Disliked"
)

recommendations <- recommendations[
  order(-recommendations$Like_Probability),
]

# Select top 10 recommendations
top_recommendations <- head(
  recommendations[recommendations$Prediction == "Liked", ],
  10
)

write.csv(
  top_recommendations,
  "recommendations.csv",
  row.names = FALSE
)


# 12. SAVE TRAINED MODELS

saveRDS(
  logistic_model,
  "model_logistic.rds"
)

saveRDS(
  tree_model,
  "model_tree.rds"
)


# 13. FINAL OUTPUT

cat("\n================================\n")
cat("SPOTIFY ML PROJECT COMPLETED\n")
cat("================================\n")

cat("\nModel comparison:\n")
print(comparison)

cat("\nTop song recommendations:\n")
print(top_recommendations)

cat("\nFiles generated successfully!\n")
cat("1. cleaned_data.csv\n")
cat("2. predictions.csv\n")
cat("3. recommendations.csv\n")
cat("4. model_comparison.csv\n")
cat("5. model_logistic.rds\n")
cat("6. model_tree.rds\n")
cat("7. plots/\n")

cat("\nPROJECT FINISHED!\n")
