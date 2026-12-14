# House Price Analysis and Prediction

A statistical analysis of 1,000 house sales: describing the data, fitting a
multiple linear regression of house price on size and features, checking the
model assumptions, and comparing the regression against a decision tree.

This was a university course project (Data Science), published here as a
portfolio piece.

## What the project does

The project answers one question: how much of a house's price can be explained
by its size, its lot, its rooms, its garage and the quality of its
neighbourhood, and how well can that model predict a price it has not seen.

It covers the whole path a statistics project normally takes: cleaning and
recoding the data, describing it, plotting its distributions, checking for
outliers, fitting a multiple linear regression, testing the regression
assumptions, and comparing the regression with a machine learning model.

## The dataset

`house_price_regression_dataset.csv`, 1,000 rows and 8 columns.

Source: Kaggle, "Home Value Insights" by prokshitha:
https://www.kaggle.com/datasets/prokshitha/home-value-insights

The data is clean as it arrives: no missing values and no duplicate rows. Each
row is one house.

| Column | Meaning | Values in the data |
| --- | --- | --- |
| `House_Price` | Sale price | 111,626.85 to 1,108,236.84 |
| `Square_Footage` | Living area in square feet | 503 to 4,999 |
| `Lot_Size` | Lot size | 0.51 to 4.99 |
| `Year_Built` | Year the house was built | 1950 to 2022 |
| `Garage_Size` | 0 = no garage, 1 = one car, 2 = two cars | 0, 1, 2 |
| `Num_Bedrooms` | Number of bedrooms | 1 to 5 |
| `Num_Bathrooms` | Number of bathrooms | 1 to 3 |
| `Neighborhood_Quality` | Neighbourhood rating | 1 to 10 |

## Files

- `analysis.py` - the whole analysis in one script, run from top to bottom.
- `README.md` - this file.
- `house_price_regression_dataset.csv` - the data. Download it from the Kaggle
  link above and put it in the same folder as `analysis.py`.
- `House_Price_Report.pdf` - the written report of the project.

## Requirements

Python 3.10 or newer, and these packages:

```
pip install pandas numpy scipy statsmodels scikit-learn matplotlib
```

## How to run

1. Put `house_price_regression_dataset.csv` and `analysis.py` in the same
   folder.
2. Install the packages above.
3. From that folder, run:

```
python analysis.py
```

The script prints every result as it goes and saves its seven figures into a
`figures/` folder next to it. It also writes `house_cleaned.csv`, a copy of the
data after the cleaning step. Nothing else is written and the input file is
never modified.

Every figure is saved as a PNG, so the script also runs on a machine with no
display. If matplotlib can open a window, each figure is shown as well.

## The steps in the analysis

1. **Loading and cleaning.** Read the CSV, check for missing values and
   duplicate rows, look at the structure and a summary of every variable.
2. **Variable types.** `Year_Built`, `Neighborhood_Quality` and `House_Price`
   are numbers. `Num_Bedrooms`, `Num_Bathrooms` and `Garage_Size` are recoded
   into labelled, ordered categories (`One_Bedroom` ... `Five_Bedrooms`,
   `No_Garage` / `One_Car_Garage` / `Two_Car_Garage`).
3. **Outlier check.** Boxplots of house price, square footage and lot size.
   None of the three flags an outlier.
4. **Descriptive statistics.** Mean, median, standard deviation, variance,
   range, interquartile range, 10% trimmed mean, skewness and kurtosis for the
   continuous variables; frequency tables and the mode for the categorical
   ones; deciles for square footage, lot size and price.
5. **Distributions.** Histograms, Q-Q plots and scatter plots of price against
   square footage, lot size and year built.
6. **Multiple linear regression.** Price on square footage, lot size, bedrooms,
   bathrooms, garage size and neighbourhood quality. Then the four diagnostic
   plots, a Shapiro-Wilk test on the residuals and variance inflation factors
   to check for collinearity.
7. **Comparison with machine learning.** A linear regression used as an ML
   baseline on a random 80/20 train-test split, scored on the test data with
   RMSE, MAE and squared correlation. Then a regression tree on a random 70/30
   split, with the same kind of scoring.
8. **Helper functions.** `predict_house_price()` predicts one house from its
   features, `find_me_home()` filters the data for a wanted number of bedrooms
   and bathrooms with or without a garage, and `budget_spending_simu()` works
   out how many of the cheapest houses a budget buys.

## Results

From the full dataset of 1,000 houses:

**The regression explains almost all of the price variation.**

- R-squared 0.992, adjusted R-squared 0.992
- F(11, 988) = 11,319.8
- Residual standard error 22,622.7

**Coefficients that matter** (the three categorical predictors are ordered
factors, so their "linear" term is the change for one step up):

- Square footage: **+199.56** per square foot
- Lot size: **+13,991.91** per unit
- Bedrooms: +31,560 for the linear step
- Bathrooms: +10,970.92 for the linear step
- Garage size: +6,674.02 for the linear step
- Neighbourhood quality: -12.13, p = 0.96, **not significant**

**Assumption checks.**

- No collinearity problem: every GVIF is under 1.05.
- Shapiro-Wilk W = 0.9871, p = 1.09e-07, so the residuals are not perfectly
  normal; the Q-Q plot is close to the line apart from the tails.

**Machine learning comparison.**

- Linear baseline on the test set: RMSE 23,341.16, MAE 19,518.95, R-squared
  0.9918
- Regression tree on the test set: RMSE 53,932.63. The tree is small (3 levels,
  7 leaves) and splits on square footage almost alone, which is why it loses to
  the regression.

**Helper function examples.**

- `predict_house_price(1800 sq ft, lot 0.6, 3 bedrooms, 2 bathrooms, one-car
  garage, quality 5)` gives **385,459.12**
- `budget_spending_simu(house, 500000)` buys the **4** cheapest houses for
  **472,096.85**, leaving 27,903.15

The train-test split is random in both ML steps, so RMSE, MAE and R-squared
move a little from one run to the next. The regression results do not change:
they use all 1,000 rows.

## Notes and limitations

- The data is observational. These coefficients describe the data, they do not
  prove that adding a square foot causes the price to rise by 199.56.
- The regression leaves `Year_Built` out of the predictors. It is described and
  plotted, but not part of the model.
- The dataset is a public Kaggle dataset of 1,000 houses, not a random sample of
  a real housing market, so the results describe this data rather than the
  market as a whole.
- `find_me_home(house, bedrooms = 2, wants_garage = False)` is in the script on
  purpose: it shows the error you get when a required argument is left out.
  The script catches that error and carries on with the remaining examples.
