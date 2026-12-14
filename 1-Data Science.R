house<-read.csv("house_price_regression_dataset.csv")
str(house)
# Data cleaning
colSums(is.na(house))
####no missing data
sum(duplicated(house))
# No duplicates

# Proper variable types
str(house)
summary(house)
dim(house)
house$Year_Built<-as.numeric(house$Year_Built)

house$Garage_Size <- factor(
  house$Garage_Size,
  levels = c(0, 1, 2),
  labels = c("No_Garage", "One_Car_Garage", "Two_Car_Garage"), ordered= TRUE)

house$Num_Bathrooms <- factor(
  house$Num_Bathrooms,
  levels = c(1, 2, 3),
  labels = c("One_Bathroom", "Two_Bathrooms", "Three_Bathrooms"), ordered=TRUE
)

house$Num_Bedrooms <- factor(
  house$Num_Bedrooms,
  levels = c(1, 2, 3, 4, 5),
  labels = c("One_Bedroom", "Two_Bedrooms", "Three_Bedrooms",
    "Four_Bedrooms", "Five_Bedrooms"), ordered = TRUE)

house$Neighborhood_Quality <- as.numeric(house$Neighborhood_Quality)
house$House_Price<-as.numeric(house$House_Price)

write.csv(house, "house_cleaned.csv")  # to extract the df to xlsx file

# Outliers check 
BPH <- boxplot(
  house$House_Price,
  main = "House Price",
  ylab = "House Price",
  col = "lightblue"
)
BPH$out
# No outliers

BPF <- boxplot(
  house$Square_Footage,
  main = "Square Footage",
  ylab = "Square Footage (sq ft)",
  col = "lightgreen"
)
BPF$out
# No outliers

BPL <- boxplot(
  house$Lot_Size,
  main = "Lot Size",
  ylab = "Lot Size",
  col = "lightpink"
)
BPL$out
par(mfrow = c(1, 3))
###############
#descriptive measures for HOUSE data

library(DescTools)
library(psych)
library(moments)

# Dimensions of the dataset
dim(house)

# Structure of the dataset
str(house)

# Summary statistics
summary(house)

### For the continuous variables ###

# Descriptive Statistics 
describe(
  house[, c("House_Price",
            "Square_Footage",
            "Lot_Size",
            "Year_Built")]
)

# House Price
mean(house$House_Price)
median(house$House_Price)
sd(house$House_Price)
var(house$House_Price)
range(house$House_Price)
IQR(house$House_Price)

# Square Footage
mean(house$Square_Footage)
median(house$Square_Footage)
sd(house$Square_Footage)
var(house$Square_Footage)
range(house$Square_Footage)
IQR(house$Square_Footage)

# Lot Size
mean(house$Lot_Size)
median(house$Lot_Size)
sd(house$Lot_Size)
var(house$Lot_Size)
range(house$Lot_Size)
IQR(house$Lot_Size)

# Year Built
mean(house$Year_Built)
median(house$Year_Built)
sd(house$Year_Built)
range(house$Year_Built)
IQR(house$Year_Built)

# Trimmed mean 
mean(house$House_Price, trim = 0.10)
mean(house$Square_Footage, trim = 0.10)
mean(house$Lot_Size, trim = 0.10)

# Skewness and kurtosis
skewness(house$House_Price)
kurtosis(house$House_Price)

skewness(house$Square_Footage)
kurtosis(house$Square_Footage)

skewness(house$Lot_Size)
kurtosis(house$Lot_Size)

### For the categorical variables ###

# Frequency tables

barplot(table(house$Num_Bedrooms),
        main = "Number of Bedrooms",
        xlab = "Bedrooms",
        ylab = "Frequency",
        col = "lightblue")

barplot(table(house$Num_Bathrooms),
        main = "Number of Bathrooms",
        xlab = "Bathrooms",
        ylab = "Frequency",
        col = "lightgreen")

barplot(table(house$Garage_Size),
        main = "Garage Size",
        xlab = "Garage Type",
        ylab = "Frequency",
        col = "lightpink")

# Mode

Mode(house$Num_Bedrooms)
Mode(house$Num_Bathrooms)
Mode(house$Garage_Size)

# Quantiles

quantile(house$Square_Footage, probs = seq(0, 1, 0.10))
quantile(house$Lot_Size, probs = seq(0, 1, 0.10))
quantile(house$House_Price, probs = seq(0, 1, 0.10))

### Visual Descriptives ###

# Histograms
hist(house$House_Price,
     main = "Distribution of House Prices",
     xlab = "House Price",
     col = "lightblue")

hist(house$Square_Footage,
     main = "Distribution of Square Footage",
     xlab = "Square Footage",
     col = "lightgreen")

hist(house$Lot_Size,
     main = "Distribution of Lot Size",
     xlab = "Lot Size",
     col = "lightpink")

hist(house$Year_Built,
     main = "Distribution of Years Built",
     xlab = "Years Built",
     col = "orange")
# Q-Q Plots
qqnorm(house$House_Price,
       main = "Q–Q Plot of House Prices")
qqline(house$House_Price, col = "red", lwd = 2)

qqnorm(house$Square_Footage,
       main = "Q–Q Plot of Square Footage")
qqline(house$Square_Footage, col = "red", lwd = 2)

qqnorm(house$Lot_Size,
       main = "Q–Q Plot of Lot Size")
qqline(house$Lot_Size, col = "red", lwd = 2)

qqnorm(house$Year_Built,
       main = "Q–Q Plot of Years Built")
qqline(house$Year_Built, col = "red", lwd = 2)

# Scatter plot
plot(house$Square_Footage, house$House_Price,
     xlab = "Square Footage",
     ylab = "House Price",
     main = "House Price vs Square Footage")
plot(house$Lot_Size, house$House_Price,
     xlab = "Lot Size",
     ylab = "House Price",
     main = "House Price vs Lot Size")

plot(house$Year_Built, house$House_Price,
     xlab = "Year Built",
     ylab = "House Price",
     main = "House Price vs Year Built")

#############

# Regresiion model
lm_model <- lm(
  House_Price ~ Square_Footage + Lot_Size +
    Num_Bedrooms + Num_Bathrooms +
    Garage_Size + Neighborhood_Quality,
  data = house
)

summary(lm_model)

# Test assumptions
plot(lm_model)
shapiro.test(residuals(lm_model))
library(car)
vif(lm_model)

summary(house)

# Cleaning
set.seed(123)

house_ml <- house |>
  transform(
    Num_Bedrooms = factor(Num_Bedrooms),
    Num_Bathrooms = factor(Num_Bathrooms),
    Garage_Size = factor(Garage_Size),
    Neighborhood_Quality = factor(Neighborhood_Quality),
    Year_Built = as.numeric(as.character(Year_Built))
  )

# Train–test split
library(caret)

train_index <- createDataPartition(
  house_ml$House_Price,
  p = 0.8,
  list = FALSE
)

train_data <- house_ml[train_index, ]
test_data  <- house_ml[-train_index, ]

# Baseline ML model (Linear Regression as ML)
ml_lm <- train(
  House_Price ~ Square_Footage + Lot_Size +
    Num_Bedrooms + Num_Bathrooms +
    Garage_Size + Neighborhood_Quality,
  data = train_data,
  method = "lm"
)

# Evaluate on test data
pred <- predict(ml_lm, test_data)

RMSE  <- sqrt(mean((pred - test_data$House_Price)^2))
MAE   <- mean(abs(pred - test_data$House_Price))
R2    <- cor(pred, test_data$House_Price)^2

RMSE
MAE
R2

# Decision tree
library(rpart)
library(rpart.plot)

set.seed(123)

train_index <- sample(1:nrow(house), 0.7*nrow(house))
train <- house[train_index, ]
test  <- house[-train_index, ]

tree_model <- rpart(
  House_Price ~ Square_Footage + Lot_Size +
    Num_Bedrooms + Num_Bathrooms +
    Garage_Size + Neighborhood_Quality,
  data = train,
  method = "anova"
)

rpart.plot(tree_model)

# Predictive tree
pred_tree <- predict(tree_model, test)
rmse_tree <- sqrt(mean((test$House_Price - pred_tree)^2))
rmse_tree




# Creating user define function
# 1. Predict_house_price()
predict_house_price <- function(square_footage,
                                lot_size,
                                bedrooms,
                                bathrooms,
                                garage_size,
                                neighborhood_quality) {
  
  # Map numeric inputs to factor levels used in the model
  Num_Bedrooms <- factor(
    c("One_Bedroom", "Two_Bedrooms", "Three_Bedrooms",
      "Four_Bedrooms", "Five_Bedrooms")[bedrooms],
    levels = levels(house$Num_Bedrooms)
  )
  
  Num_Bathrooms <- factor(
    c("One_Bathroom", "Two_Bathrooms", "Three_Bathrooms")[bathrooms],
    levels = levels(house$Num_Bathrooms)
  )
  
  Garage_Size <- factor(
    c("No_Garage", "One_Car_Garage", "Two_Car_Garage")[garage_size + 1],
    levels = levels(house$Garage_Size)
  )
  
  # Create new data frame for prediction
  new_house <- data.frame(
    Square_Footage = square_footage,
    Lot_Size = lot_size,
    Num_Bedrooms = Num_Bedrooms,
    Num_Bathrooms = Num_Bathrooms,
    Garage_Size = Garage_Size,
    Neighborhood_Quality = neighborhood_quality
  )
  
  # Predict house price using the fitted model
  predicted_price <- predict(lm_model, newdata = new_house)
  
  return(predicted_price)
}
# Ex:
predict_house_price(
  square_footage = 1800,
  lot_size = 0.6,
  bedrooms = 3,
  bathrooms = 2,
  garage_size = 1,
  neighborhood_quality = 5
)

# 2. Find_me_home()
find_me_home <- function(data,
                         bedrooms,
                         bathrooms,
                         wants_garage = TRUE) {
  
  # Valid ranges
  valid_bedrooms  <- 1:5
  valid_bathrooms <- 1:3
  
  # Check if inputs are within valid ranges 
  if (!(bedrooms %in% valid_bedrooms) ||
      !(bathrooms %in% valid_bathrooms)) {
    return("No houses found matching your criteria.")
  }
  
  # Convert numeric inputs to factor labels  (this part was checked with ai to look for how if my values are recoded into factors and i want to make the function)
  bed_map <- c(    # make the user enter number of bedroom as 2 instead of Two_Bedrooms to avoid mistakes
    "One_Bedroom",
    "Two_Bedrooms",
    "Three_Bedrooms",
    "Four_Bedrooms",
    "Five_Bedrooms"
  )
  
  bath_map <- c(
    "One_Bathroom",
    "Two_Bathrooms",
    "Three_Bathrooms"
  )
  
  bed_label  <- bed_map[bedrooms]
  bath_label <- bath_map[bathrooms]
  
  # Filter by bedrooms and bathrooms
  result <- data[
    data$Num_Bedrooms == bed_label &
      data$Num_Bathrooms == bath_label,
  ]
  
  # Apply garage preference (TRUE / FALSE)
  if (wants_garage) {
    result <- result[result$Garage_Size != "No_Garage", ]
  } else {
    result <- result[result$Garage_Size == "No_Garage", ]
  }
  
  # If no matching houses
  if (nrow(result) == 0) {
    return("No houses found matching your criteria.")
  }
  
  # Return selected house information  (we donot need to have a cloumn for bedroom & bathroom any more)
  result[, c(
    "House_Price",
    "Year_Built",
    "Square_Footage",
    "Lot_Size",
    "Garage_Size",
    "Neighborhood_Quality"
  )]
}
# Example to check 
find_me_home(house, bedrooms = 3, bathrooms = 3, wants_garage = TRUE) 
find_me_home(house, bedrooms = 2, bathrooms = 1) # if third argument (wants_garage) left empty (By default will be T)
find_me_home(house, bedrooms = 2, wants_garage = F) # but if other arguments were empty will return error
find_me_home(house, bedrooms = 2, bathrooms = 1, wants_garage = F)
find_me_home(house, bedrooms = 6, bathrooms = 1, wants_garage = F) #enter false numbers

# 3. Extra: Spending simualtion:
budget_spending_simu <- function(house, budget) {
  
  # Sort houses by price (cheapest first)
  house_sorted <- house[order(house$House_Price), ]
  
  total_spent <- 0 #itinialing variable
  count <- 0
  i <- 1
  
  # While loop: keep buying houses until budget is exceeded
  while (i <= nrow(house_sorted) &&
         (total_spent + house_sorted$House_Price[i]) <= budget) {
    
    total_spent <- total_spent + house_sorted$House_Price[i]
    count <- count + 1
    i <- i + 1
  }
  
  # If no houses can be afforded
  if (count == 0) {
    return("Budget is too low to afford any house.")
  }
  
  # Houses that were bought
  bought_houses <- house_sorted[1:count, ]
  
  # Return results as a list
  return(list(
    Houses_Affordable = count,
    Total_Spent = total_spent,
    Remaining_Budget = budget - total_spent,
    Purchased_Houses = bought_houses
  ))
}
# Ex:
budget_spending_simu(house, budget = 500000)
budget_spending_simu(house, budget = 6000) #since our data in sorted whatif the budget below the price

