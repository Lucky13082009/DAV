# -----------------------------------------------------------
# Task: Data Visualization and Preprocessing using R
# Dataset: mtcars (Built-in R dataset)
# -----------------------------------------------------------

# 1. LOAD LIBRARIES
# If ggplot2 is not installed, uncomment the line below:
# install.packages("ggplot2")
library(ggplot2)

# 2. LOAD AND INSPECT DATA
data(mtcars)
print("--- First 5 rows of Dataset ---")
head(mtcars)

# 3. DATA CLEANING & PREPROCESSING
# A. Check for missing values (NAs)
print("Missing values per column:")
print(colSums(is.na(mtcars)))

# B. Convert 'cyl' and 'am' to factors (Categorical Data)
# This is crucial for proper plotting in R
mtcars$cyl <- as.factor(mtcars$cyl)
mtcars$am <- as.factor(mtcars$am) # 0 = Automatic, 1 = Manual

# 4. DATA VISUALIZATION

# --- Plot A: Histogram (Univariate Analysis) ---
# Purpose: To see the distribution of Horsepower (hp)
hist(mtcars$hp, 
     col="salmon", 
     border="white",
     main="Distribution of Horsepower", 
     xlab="Horsepower", 
     ylab="Frequency")

# --- Plot B: Boxplot (Outlier Detection) ---
# Purpose: To check MPG spread and outliers across different Cylinder types
ggplot(mtcars, aes(x=cyl, y=mpg, fill=cyl)) +
  geom_boxplot() +
  labs(title="MPG Distribution by Cylinder Count", 
       x="Number of Cylinders", 
       y="Miles Per Gallon") +
  theme_minimal()

# --- Plot C: Scatter Plot with Regression Line (Bivariate Analysis) ---
# Purpose: To see the relationship between Weight and MPG
ggplot(mtcars, aes(x=wt, y=mpg)) +
  geom_point(color="darkblue", size=2) +
  geom_smooth(method="lm", color="red", se=TRUE) + # Adds Linear Regression Line
  labs(title="Weight vs. MPG with Regression Line",
       x="Weight (1000 lbs)", 
       y="Miles Per Gallon") +
  theme_bw()

# --- Plot D: Correlation Heatmap (Multivariate Analysis) ---
# Purpose: To identify relationships between all numerical variables
# We need to use only numeric columns for correlation
numeric_data <- mtcars[, sapply(mtcars, is.numeric)]
corr_matrix <- cor(numeric_data)

# Simple Heatmap
heatmap(corr_matrix, 
        main="Feature Correlation Heatmap", 
        col=heat.colors(256), 
        scale="column")

# 5. FINAL SUMMARY
summary(mtcars)