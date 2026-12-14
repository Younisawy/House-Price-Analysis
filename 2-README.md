# House Price Analysis in R

A statistics course project on a simulated housing dataset: descriptive analysis, a multiple linear regression model with diagnostics, a first comparison against machine learning methods, and three user-defined R functions.

This was a university course project (Data Science, 2026), not commissioned or paid work.

## Data

The analysis uses the **House Price Regression Dataset** from Kaggle (dataset "Home Value Insights" by Prokshitha): <https://www.kaggle.com/datasets/prokshitha/home-value-insights>

It is a simulated but realistic sample of 1,000 single-family houses with 8 variables:

| Variable | Type | Description |
| --- | --- | --- |
| `House_Price` | numeric (target) | Selling price of the house |
| `Square_Footage` | numeric | Living area in square feet |
| `Lot_Size` | numeric | Size of the land parcel |
| `Year_Built` | numeric | Year the house was built |
| `Garage_Size` | ordered factor | 0, 1 or 2 cars (no garage, one-car, two-car) |
| `Num_Bedrooms` | ordered factor | 1 to 5 bedrooms |
| `Num_Bathrooms` | ordered factor | 1 to 3 bathrooms |
| `Neighborhood_Quality` | numeric | Neighborhood rating on a 1 to 10 scale |

The CSV file is not included in this repository. Download `house_price_regression_dataset.csv` from the Kaggle page above and put it in the same folder as the script.

## Files

- `Data Science.R` - the full analysis script
- `README.md` - this file
- `House_Price_Report.pdf` - the written report submitted for the course
- `house_price_regression_dataset.csv` - the data (download from Kaggle, see above)

## Requirements

R, with these packages installed:

```r
install.packages(c("DescTools", "psych", "moments", "car", "caret", "rpart", "rpart.plot"))
```

## How to run

1. Put `house_price_regression_dataset.csv` in the same folder as `Data Science.R`.
2. Open the script in RStudio and set the working directory to the script's folder: **Session > Set Working Directory > To Source File Location**. In plain R, use `setwd()` on that folder.
3. Run the script from top to bottom, or run it section by section.

The script reads the CSV by a relative path, so it runs from the repository folder without edits. It writes `house_cleaned.csv` (the cleaned data frame) to the working directory as a side output.

Two things to expect while running it:

- The figures are base R plots, so they appear one after another in the Plots pane.
- One example line, `find_me_home(house, bedrooms = 2, wants_garage = F)`, raises an error on purpose: the `bathrooms` argument is missing, which the report uses to show that the function needs it. If you source the whole file at once, execution stops there; run the lines after it separately, or skip that line.

## What the script does

1. **Data cleaning.** Checks missing values and duplicates (none of either), and sets variable types: `Year_Built` and `Neighborhood_Quality` as numeric, `Num_Bedrooms`, `Num_Bathrooms` and `Garage_Size` as ordered factors.
2. **Outlier check.** Boxplots of price, square footage and lot size.
3. **Descriptive statistics.** Mean, median, standard deviation, variance, range, IQR, 10% trimmed mean, skewness and kurtosis for the continuous variables; frequency tables, modes and deciles for the categorical ones.
4. **Visual descriptives.** Histograms, Q-Q plots and scatter plots of price against square footage, lot size and year built.
5. **Multiple linear regression.** `House_Price` on square footage, lot size, bedrooms, bathrooms, garage size and neighborhood quality. Bedrooms, bathrooms and garage size enter as ordered factors, so R fits orthogonal polynomial contrasts and the model picks up nonlinear effects. Assumptions are checked with the diagnostic plots, a Shapiro-Wilk test on the residuals and GVIF values from `car::vif()`.
6. **Machine learning comparison.** The data are re-encoded with factors, split 80/20 with `caret::createDataPartition` (seed 123), and a linear regression is trained as a baseline ML model. Performance is measured on the held-out 20% with RMSE, MAE and R-squared.
7. **Decision tree.** An `rpart` regression tree on the same predictors, evaluated by test-set RMSE.
8. **User-defined functions.** `predict_house_price()` turns the fitted model into a price estimate from six inputs; `find_me_home()` filters the data by bedrooms, bathrooms and garage preference with input validation; `budget_spending_simu()` uses a `while` loop to buy the cheapest houses in order until a budget runs out.

## Results

All figures below are from the accompanying report.

**Descriptives.** House prices average about 618,861 with a median of 628,267, a standard deviation of about 253,568 and a range from roughly 112,000 to 1.11 million. Square footage averages about 2,815 sq ft (median 2,863, range 503 to 4,999). Lot size averages 2.78 (median 2.81, range about 0.51 to 4.99). Year built averages 1986.6 with a standard deviation of about 20.6 years. The distributions are close to symmetric with no severe outliers, and the Q-Q plots support approximate normality in the central range.

**Regression.** Adjusted R-squared = 0.992, F(11, 988) = 11,320, p < 0.001, residual standard error 22,620. Holding the other variables constant:

- one more square foot is associated with about 199.6 more in price;
- one more unit of lot size with about 13,992;
- the linear bathroom term adds about 10,971;
- the linear garage term adds about 6,674.

Bedrooms and garage size also show significant nonlinear terms (the fourth-order bedroom term at p = 0.039, the garage quadratic term at p = 0.023), which points to diminishing returns. Neighborhood quality is not significant once the structural variables are controlled for. All GVIF values are below 1.05, so multicollinearity is not a concern, and the diagnostic plots show no serious violation of the regression assumptions.

**Machine learning.** On the 20% test set the linear model gives RMSE 23,067.36, MAE 19,238.73 and R-squared 0.9914.

**Decision tree.** Test RMSE 47,654.93, roughly double the linear model's error, which suggests the relationship in this dataset is largely linear and additive.

**Functions.** The worked example `predict_house_price(square_footage = 1800, lot_size = 0.6, bedrooms = 3, bathrooms = 2, garage_size = 1, neighborhood_quality = 5)` returns 385,459.1. With a budget of 500,000, `budget_spending_simu()` buys the four cheapest houses for 472,096.8 in total; with a budget of 6,000 it reports that no house is affordable.

## Limitations

The dataset is simulated, so the results describe that sample rather than a real housing market. The regression is fitted and interpreted on the full data, and the machine learning part is a baseline linear model plus a single tree rather than a tuned comparison.
