# =============================================================================
# House Price Analysis and Prediction
# Data Science University Course Project
#
# Python version of the project's analysis: same steps in the same order,
# same modelling choices, same figures.
# Run it from the folder that holds house_price_regression_dataset.csv.
# =============================================================================

import os

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from scipy import stats
import statsmodels.api as sm
from sklearn.tree import DecisionTreeRegressor, plot_tree

# R opens a window for every plot(); here each figure is drawn and also saved
# into figures/ so it can be looked at afterwards. show() is only called when
# the matplotlib backend can actually open a window.
FIGURES_DIR = "figures"
INTERACTIVE = matplotlib.get_backend().lower() not in (
    "agg", "pdf", "ps", "svg", "cairo", "template"
)


def show_plot(name):
    """Finish the current figure: save it in figures/ and show it if possible."""
    os.makedirs(FIGURES_DIR, exist_ok=True)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, name), dpi=120)
    if INTERACTIVE:
        plt.show()
    plt.close()


# -----------------------------------------------------------------------------
# Small helpers that replace the R packages used in the original script
# (DescTools, psych, moments, car)
# -----------------------------------------------------------------------------

def skewness(x):
    """moments::skewness() - the g1 coefficient."""
    x = np.asarray(x, dtype=float)
    m = x - x.mean()
    return float(np.mean(m ** 3) / np.mean(m ** 2) ** 1.5)


def kurtosis(x):
    """moments::kurtosis() - excess kurtosis (g2)."""
    x = np.asarray(x, dtype=float)
    m = x - x.mean()
    return float(np.mean(m ** 4) / np.mean(m ** 2) ** 2 - 3)


def describe(data):
    """psych::describe() for a set of numeric columns."""
    rows = {}
    for col in data.columns:
        x = data[col].to_numpy(dtype=float)
        n = len(x)
        rows[col] = {
            "n": n,
            "mean": x.mean(),
            "sd": x.std(ddof=1),
            "median": float(np.median(x)),
            "trimmed": stats.trim_mean(x, 0.1),
            "mad": stats.median_abs_deviation(x, scale=1.4826),
            "min": x.min(),
            "max": x.max(),
            "range": x.max() - x.min(),
            "skew": skewness(x),
            "kurtosis": kurtosis(x),
            "se": x.std(ddof=1) / np.sqrt(n),
        }
    return pd.DataFrame(rows).T


def mode(x):
    """DescTools::Mode() - the most frequent value, with its frequency."""
    counts = pd.Series(x).value_counts()
    return counts.index[0], int(counts.iloc[0])


def print_str(df):
    """str() - the structure of the data frame."""
    print(df.dtypes.to_string())
    print(f"\n{len(df)} observations of {df.shape[1]} variables\n")


def print_summary(df):
    """summary() - one line per variable, numeric or factor."""
    for col in df.columns:
        s = df[col]
        if isinstance(s.dtype, pd.CategoricalDtype):
            counts = s.value_counts().sort_index()
            print(f"{col:22s} {', '.join(f'{k}:{v}' for k, v in counts.items())}")
        else:
            q = s.quantile([0, 0.25, 0.5, 0.75, 1])
            print(
                f"{col:22s} Min:{q[0]:>10.2f}  1st Qu:{q[0.25]:>10.2f}  "
                f"Median:{q[0.5]:>10.2f}  Mean:{s.mean():>10.2f}  "
                f"3rd Qu:{q[0.75]:>10.2f}  Max:{q[1]:>10.2f}"
            )
    print()


# -----------------------------------------------------------------------------
# Ordered factors and the contrast coding R uses for them
#
# The three factor variables in the R script are ordered factors, and lm()
# codes an ordered factor with orthogonal polynomial contrasts (contr.poly),
# which is why the model summary has terms like Num_Bathrooms.L. To keep the
# same coefficients, the same contrasts are built here.
# -----------------------------------------------------------------------------

FACTOR_LEVELS = {
    "Num_Bedrooms": ["One_Bedroom", "Two_Bedrooms", "Three_Bedrooms",
                     "Four_Bedrooms", "Five_Bedrooms"],
    "Num_Bathrooms": ["One_Bathroom", "Two_Bathrooms", "Three_Bathrooms"],
    "Garage_Size": ["No_Garage", "One_Car_Garage", "Two_Car_Garage"],
}

CONTRAST_LABELS = [".L", ".Q", ".C", "^4", "^5"]


def poly_contrast(levels, name):
    """contr.poly() for a factor with these levels."""
    k = len(levels)
    scores = np.arange(1, k + 1, dtype=float)
    vandermonde = np.vander(scores, k, increasing=True)
    q, _ = np.linalg.qr(vandermonde)
    q = q[:, 1:]
    for j in range(q.shape[1]):
        if q[-1, j] < 0:
            q[:, j] *= -1
    return {f"{name}{CONTRAST_LABELS[j]}": q[:, j] for j in range(k - 1)}


def factor_codes(df, name):
    return pd.Categorical(df[name], categories=FACTOR_LEVELS[name]).codes


def build_lm_design(df):
    """Design matrix of the regression model (ordered factors, quality numeric)."""
    cols = {"Intercept": np.ones(len(df))}
    cols["Square_Footage"] = df["Square_Footage"].to_numpy(dtype=float)
    cols["Lot_Size"] = df["Lot_Size"].to_numpy(dtype=float)
    for name, levels in FACTOR_LEVELS.items():
        codes = factor_codes(df, name)
        for col_name, weights in poly_contrast(levels, name).items():
            cols[col_name] = weights[codes]
    cols["Neighborhood_Quality"] = df["Neighborhood_Quality"].to_numpy(dtype=float)
    return pd.DataFrame(cols, index=df.index)


LM_TERMS = {
    "Square_Footage": ["Square_Footage"],
    "Lot_Size": ["Lot_Size"],
    "Num_Bedrooms": [f"Num_Bedrooms{lab}" for lab in CONTRAST_LABELS[:4]],
    "Num_Bathrooms": [f"Num_Bathrooms{lab}" for lab in CONTRAST_LABELS[:2]],
    "Garage_Size": [f"Garage_Size{lab}" for lab in CONTRAST_LABELS[:2]],
    "Neighborhood_Quality": ["Neighborhood_Quality"],
}


def gvif(model, terms):
    """car::vif() for terms that hold more than one column (GVIF)."""
    cov = np.asarray(model.cov_params())
    params = list(model.params.index)
    sd = np.sqrt(np.diag(cov))
    corr = pd.DataFrame(cov / np.outer(sd, sd), index=params, columns=params)
    out = {}
    for term, cols in terms.items():
        rest = [p for p in params if p != "Intercept" and p not in cols]
        r11 = corr.loc[cols, cols].to_numpy()
        r22 = corr.loc[rest, rest].to_numpy()
        r = corr.loc[cols + rest, cols + rest].to_numpy()
        g = np.linalg.det(r11) * np.linalg.det(r22) / np.linalg.det(r)
        out[term] = {"GVIF": g, "GVIF^(1/(2*Df))": g ** (1 / (2 * len(cols)))}
    return pd.DataFrame(out).T


# =============================================================================
# Load the data
# =============================================================================

house = pd.read_csv("house_price_regression_dataset.csv")
print_str(house)

# =============================================================================
# Data cleaning
# =============================================================================
print("Missing values per column:")
print(house.isna().sum().to_string())
print("####no missing data" if house.isna().sum().sum() == 0 else "")
print()
print("Duplicated rows:", int(house.duplicated().sum()))
print("# No duplicates" if house.duplicated().sum() == 0 else "")
print()

# Proper variable types
print_str(house)
print_summary(house)
print("Dimensions:", house.shape)
print()

house["Year_Built"] = pd.to_numeric(house["Year_Built"])

house["Garage_Size"] = pd.Categorical(
    house["Garage_Size"],
    categories=[0, 1, 2],
    ordered=True,
)
house["Garage_Size"] = house["Garage_Size"].cat.rename_categories(
    ["No_Garage", "One_Car_Garage", "Two_Car_Garage"]
)

house["Num_Bathrooms"] = pd.Categorical(
    house["Num_Bathrooms"],
    categories=[1, 2, 3],
    ordered=True,
)
house["Num_Bathrooms"] = house["Num_Bathrooms"].cat.rename_categories(
    ["One_Bathroom", "Two_Bathrooms", "Three_Bathrooms"]
)

house["Num_Bedrooms"] = pd.Categorical(
    house["Num_Bedrooms"],
    categories=[1, 2, 3, 4, 5],
    ordered=True,
)
house["Num_Bedrooms"] = house["Num_Bedrooms"].cat.rename_categories(
    ["One_Bedroom", "Two_Bedrooms", "Three_Bedrooms",
     "Four_Bedrooms", "Five_Bedrooms"]
)

house["Neighborhood_Quality"] = pd.to_numeric(house["Neighborhood_Quality"])
house["House_Price"] = pd.to_numeric(house["House_Price"])

house.to_csv("house_cleaned.csv", index=False)  # to extract the df to xlsx file

# =============================================================================
# Outliers check
# =============================================================================


def boxplot_check(ax, values, main, ylab, col):
    """boxplot() - draw it and return the outliers it flags."""
    values = np.asarray(values, dtype=float)
    ax.boxplot(
        values,
        patch_artist=True,
        widths=0.4,
        boxprops=dict(facecolor=col),
        medianprops=dict(color="black"),
    )
    ax.set_title(main)
    ax.set_ylabel(ylab)
    ax.set_xticks([])
    q1, q3 = np.percentile(values, [25, 75])
    iqr = q3 - q1
    return values[(values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)]


# In R each boxplot() opened its own window and par(mfrow = c(1, 3)) only took
# effect after them; here the three boxplots are drawn as one row of panels.
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

BPH_out = boxplot_check(axes[0], house["House_Price"], "House Price",
                        "House Price", "lightblue")
print("House Price outliers:", BPH_out)
print("# No outliers" if len(BPH_out) == 0 else "")

BPF_out = boxplot_check(axes[1], house["Square_Footage"], "Square Footage",
                        "Square Footage (sq ft)", "lightgreen")
print("Square Footage outliers:", BPF_out)
print("# No outliers" if len(BPF_out) == 0 else "")

BPL_out = boxplot_check(axes[2], house["Lot_Size"], "Lot Size",
                        "Lot Size", "lightpink")
print("Lot Size outliers:", BPL_out)
print("# No outliers" if len(BPL_out) == 0 else "")
print()

show_plot("01_boxplots.png")

# =============================================================================
# descriptive measures for HOUSE data
# =============================================================================

# Dimensions of the dataset
print("Dimensions:", house.shape)

# Structure of the dataset
print_str(house)

# Summary statistics
print_summary(house)

### For the continuous variables ###

# Descriptive Statistics
print("describe() for the continuous variables:")
print(
    describe(house[["House_Price", "Square_Footage", "Lot_Size", "Year_Built"]])
    .round(4)
    .to_string()
)
print()

for var in ["House_Price", "Square_Footage", "Lot_Size", "Year_Built"]:
    x = house[var]
    print(f"--- {var} ---")
    print("mean   :", round(x.mean(), 4))
    print("median :", round(x.median(), 4))
    print("sd     :", round(x.std(ddof=1), 4))
    print("var    :", round(x.var(ddof=1), 4))
    print("range  :", (round(float(x.min()), 4), round(float(x.max()), 4)))
    print("IQR    :", round(x.quantile(0.75) - x.quantile(0.25), 4))
    print()

# Trimmed mean
print("Trimmed mean (10%)")
print("House_Price   :", round(stats.trim_mean(house["House_Price"], 0.10), 4))
print("Square_Footage:", round(stats.trim_mean(house["Square_Footage"], 0.10), 4))
print("Lot_Size      :", round(stats.trim_mean(house["Lot_Size"], 0.10), 4))
print()

# Skewness and kurtosis
for var in ["House_Price", "Square_Footage", "Lot_Size"]:
    print(f"{var}: skewness = {skewness(house[var]):.4f}   "
          f"kurtosis = {kurtosis(house[var]):.4f}")
print()

### For the categorical variables ###

# Frequency tables
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for ax, var, title, xlabel, col in [
    (axes[0], "Num_Bedrooms", "Number of Bedrooms", "Bedrooms", "lightblue"),
    (axes[1], "Num_Bathrooms", "Number of Bathrooms", "Bathrooms", "lightgreen"),
    (axes[2], "Garage_Size", "Garage Size", "Garage Type", "lightpink"),
]:
    counts = house[var].value_counts().sort_index()
    print(f"table({var}):")
    print(counts.to_string())
    print()
    ax.bar(counts.index.astype(str), counts.values, color=col)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Frequency")
    ax.tick_params(axis="x", rotation=30)

show_plot("02_frequency_tables.png")

# Mode
for var in ["Num_Bedrooms", "Num_Bathrooms", "Garage_Size"]:
    value, freq = mode(house[var])
    print(f"Mode({var}) = {value}  (frequency {freq})")
print()

# Quantiles
for var in ["Square_Footage", "Lot_Size", "House_Price"]:
    q = house[var].quantile(np.arange(0, 1.1, 0.10))
    print(f"quantile({var}):")
    for p, value in q.items():
        print(f"  {int(round(p * 100)):3d}%  {value:>12.4f}")
    print()

### Visual Descriptives ###

# Histograms
fig, axes = plt.subplots(2, 2, figsize=(12, 9))

for ax, var, title, xlabel, col in [
    (axes[0, 0], "House_Price", "Distribution of House Prices", "House Price", "lightblue"),
    (axes[0, 1], "Square_Footage", "Distribution of Square Footage", "Square Footage", "lightgreen"),
    (axes[1, 0], "Lot_Size", "Distribution of Lot Size", "Lot Size", "lightpink"),
    (axes[1, 1], "Year_Built", "Distribution of Years Built", "Years Built", "orange"),
]:
    ax.hist(house[var], bins="sturges", color=col, edgecolor="white")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Frequency")

show_plot("03_histograms.png")

# Q-Q Plots
fig, axes = plt.subplots(2, 2, figsize=(12, 9))

for ax, var, title in [
    (axes[0, 0], "House_Price", "Q-Q Plot of House Prices"),
    (axes[0, 1], "Square_Footage", "Q-Q Plot of Square Footage"),
    (axes[1, 0], "Lot_Size", "Q-Q Plot of Lot Size"),
    (axes[1, 1], "Year_Built", "Q-Q Plot of Years Built"),
]:
    stats.probplot(house[var], dist="norm", plot=ax)
    ax.get_lines()[0].set_linestyle("none")
    ax.get_lines()[0].set_marker("o")
    ax.get_lines()[0].set_markerfacecolor("steelblue")
    ax.get_lines()[0].set_markeredgecolor("steelblue")
    ax.get_lines()[0].set_markersize(4)
    ax.get_lines()[1].set_color("red")
    ax.get_lines()[1].set_linewidth(2)
    ax.set_title(title)
    ax.set_xlabel("Theoretical Quantiles")
    ax.set_ylabel("Sample Quantiles")

show_plot("04_qq_plots.png")

# Scatter plot
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

for ax, var, xlabel, title in [
    (axes[0], "Square_Footage", "Square Footage", "House Price vs Square Footage"),
    (axes[1], "Lot_Size", "Lot Size", "House Price vs Lot Size"),
    (axes[2], "Year_Built", "Year Built", "House Price vs Year Built"),
]:
    ax.scatter(house[var], house["House_Price"], s=12, alpha=0.6)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("House Price")
    ax.set_title(title)

show_plot("05_scatter_plots.png")

# =============================================================================

# Regresiion model
X = build_lm_design(house)
lm_model = sm.OLS(house["House_Price"].rename("House_Price"), X, hasconst=True).fit()

print(lm_model.summary())
print()

# Test assumptions
fitted = lm_model.fittedvalues
resid = lm_model.resid
influence = lm_model.get_influence()
leverage = influence.hat_matrix_diag
cooks = influence.cooks_distance[0]
n_params = X.shape[1]
resid_sd = np.sqrt(np.sum(resid ** 2) / (len(house) - n_params))
std_resid = resid / (resid_sd * np.sqrt(1 - leverage))

fig, axes = plt.subplots(2, 2, figsize=(13, 10))

# Residuals vs Fitted
axes[0, 0].scatter(fitted, resid, s=12, alpha=0.6)
axes[0, 0].axhline(0, linestyle="dashed", color="grey")
lowess = sm.nonparametric.lowess(resid, fitted, frac=2 / 3, it=3)
axes[0, 0].plot(lowess[:, 0], lowess[:, 1], color="red")
axes[0, 0].set_title("Residuals vs Fitted")
axes[0, 0].set_xlabel("Fitted values")
axes[0, 0].set_ylabel("Residuals")

# Normal Q-Q
stats.probplot(std_resid, dist="norm", plot=axes[0, 1])
axes[0, 1].get_lines()[0].set_linestyle("none")
axes[0, 1].get_lines()[0].set_marker("o")
axes[0, 1].get_lines()[0].set_markersize(4)
axes[0, 1].get_lines()[1].set_color("red")
axes[0, 1].set_title("Normal Q-Q")
axes[0, 1].set_xlabel("Theoretical Quantiles")
axes[0, 1].set_ylabel("Standardized residuals")

# Scale-Location
axes[1, 0].scatter(fitted, np.sqrt(np.abs(std_resid)), s=12, alpha=0.6)
lowess = sm.nonparametric.lowess(np.sqrt(np.abs(std_resid)), fitted, frac=2 / 3, it=3)
axes[1, 0].plot(lowess[:, 0], lowess[:, 1], color="red")
axes[1, 0].set_title("Scale-Location")
axes[1, 0].set_xlabel("Fitted values")
axes[1, 0].set_ylabel("sqrt(|Standardized residuals|)")

# Residuals vs Leverage, with the Cook's distance contours R draws
axes[1, 1].scatter(leverage, std_resid, s=12, alpha=0.6)
axes[1, 1].axhline(0, linestyle="dashed", color="grey")
h_grid = np.linspace(leverage.min() * 0.5, leverage.max() * 1.05, 200)
for d in (0.5, 1.0):
    with np.errstate(invalid="ignore"):
        curve = np.sqrt(d * n_params * (1 - h_grid) / h_grid)
    axes[1, 1].plot(h_grid, curve, linestyle="dashed", color="red", linewidth=1)
    axes[1, 1].plot(h_grid, -curve, linestyle="dashed", color="red", linewidth=1)
y_limit = np.max(np.abs(std_resid)) * 1.15
axes[1, 1].set_ylim(-y_limit, y_limit)
axes[1, 1].set_title("Residuals vs Leverage")
axes[1, 1].set_xlabel("Leverage")
axes[1, 1].set_ylabel("Standardized residuals")

show_plot("06_lm_diagnostics.png")

print("Shapiro-Wilk normality test on the residuals:")
shapiro = stats.shapiro(resid)
print(f"  W = {shapiro.statistic:.4f}, p-value = {shapiro.pvalue:.4g}")
print()

print("vif() - GVIF per term:")
print(gvif(lm_model, LM_TERMS).round(4).to_string())
print()

print_summary(house)

# =============================================================================
# Cleaning
# =============================================================================
np.random.seed(123)

# house_ml in R re-created the factor columns and turned Year_Built into a plain
# number. The columns already have those types here, so this is kept as a note.

# =============================================================================
# Train-test split
# =============================================================================

# caret::createDataPartition(p = 0.8) cuts the outcome into five quantile
# groups and takes 80% of each group, so the training set keeps the shape of
# the price distribution. Same idea here.
def create_data_partition(y, p=0.8, groups=5, seed=123):
    rng = np.random.default_rng(seed)
    y = pd.Series(np.asarray(y, dtype=float))
    bins = pd.qcut(y, groups, labels=False, duplicates="drop")
    train = []
    for g in sorted(pd.unique(bins)):
        idx = np.flatnonzero(bins.to_numpy() == g)
        take = max(1, int(round(p * len(idx))))
        train.extend(rng.choice(idx, size=take, replace=False).tolist())
    train = np.sort(np.array(train))
    test = np.setdiff1d(np.arange(len(y)), train)
    return train, test


train_index, test_index = create_data_partition(house["House_Price"], p=0.8)

train_data = house.iloc[train_index]
test_data = house.iloc[test_index]

# The ML part treats every factor as a plain (unordered) factor and
# Neighborhood_Quality as a factor too, the way the R script re-created them
# before the split. Treatment contrasts, first level as the reference.
QUALITY_LEVELS = [int(v) for v in sorted(house["Neighborhood_Quality"].unique())]


def build_ml_design(df):
    cols = {"Intercept": np.ones(len(df))}
    cols["Square_Footage"] = df["Square_Footage"].to_numpy(dtype=float)
    cols["Lot_Size"] = df["Lot_Size"].to_numpy(dtype=float)
    for name, levels in FACTOR_LEVELS.items():
        codes = factor_codes(df, name)
        for j in range(1, len(levels)):
            cols[f"{name}[T.{levels[j]}]"] = (codes == j).astype(float)
    quality = pd.Categorical(df["Neighborhood_Quality"], categories=QUALITY_LEVELS)
    for j in range(1, len(QUALITY_LEVELS)):
        cols[f"Neighborhood_Quality[T.{QUALITY_LEVELS[j]}]"] = (
            quality.codes == j
        ).astype(float)
    return pd.DataFrame(cols, index=df.index)


# Baseline ML model (Linear Regression as ML)
ml_lm = sm.OLS(
    train_data["House_Price"].to_numpy(dtype=float),
    build_ml_design(train_data),
).fit()

# Evaluate on test data
pred = ml_lm.predict(build_ml_design(test_data))
actual = test_data["House_Price"].to_numpy(dtype=float)

RMSE = np.sqrt(np.mean((pred - actual) ** 2))
MAE = np.mean(np.abs(pred - actual))
R2 = np.corrcoef(pred, actual)[0, 1] ** 2

print("ML baseline (linear regression) on the test data")
print("RMSE :", round(RMSE, 4))
print("MAE  :", round(MAE, 4))
print("R2   :", round(R2, 4))
print()

# =============================================================================
# Decision tree
# =============================================================================
np.random.seed(123)

rng = np.random.default_rng(123)
train_index = rng.choice(len(house), size=int(0.7 * len(house)), replace=False)
train = house.iloc[np.sort(train_index)]
test = house.iloc[np.setdiff1d(np.arange(len(house)), train_index)]


def build_tree_design(df):
    """rpart() takes the factor columns as they are; a tree here gets them as
    one-hot columns so it can split on them."""
    X = pd.DataFrame(index=df.index)
    X["Square_Footage"] = df["Square_Footage"].to_numpy(dtype=float)
    X["Lot_Size"] = df["Lot_Size"].to_numpy(dtype=float)
    for name, levels in FACTOR_LEVELS.items():
        for level in levels:
            X[f"{name}={level}"] = (df[name].astype(str) == level).astype(int)
    X["Neighborhood_Quality"] = df["Neighborhood_Quality"].to_numpy(dtype=float)
    return X


# rpart defaults: minsplit = 20, minbucket = round(minsplit/3) = 7, cp = 0.01,
# maxdepth = 30. rpart's cp is measured against the model's starting error,
# while scikit-learn's ccp_alpha is in the units of the impurity (mean squared
# error), so cp = 0.01 has to be scaled by the variance of the training prices.
tree_cp = 0.01
tree_model = DecisionTreeRegressor(
    min_samples_split=20,
    min_samples_leaf=7,
    ccp_alpha=tree_cp * train["House_Price"].var(),
    max_depth=30,
    random_state=123,
)
tree_model.fit(build_tree_design(train), train["House_Price"].to_numpy(dtype=float))

# rpart.plot() squeezes the whole tree into one readable picture; here the
# upper levels are drawn at a size where the labels stay readable, and the
# depth of the fitted tree is printed with it.
fig, ax = plt.subplots(figsize=(26, 11))
plot_tree(
    tree_model,
    max_depth=3,
    feature_names=list(build_tree_design(train).columns),
    filled=True,
    rounded=True,
    impurity=False,
    fontsize=9,
    ax=ax,
)
tree_depth = tree_model.get_depth()
shown_depth = min(tree_depth, 3)
ax.set_title(
    f"Regression tree for House_Price ({tree_depth} levels, "
    f"{tree_model.get_n_leaves()} leaves)"
    + ("" if tree_depth <= shown_depth else f" - top {shown_depth} levels shown")
)
show_plot("07_decision_tree.png")
print("Tree depth:", tree_model.get_depth(), " leaves:", tree_model.get_n_leaves())

# Predictive tree
pred_tree = tree_model.predict(build_tree_design(test))
rmse_tree = np.sqrt(np.mean((test["House_Price"].to_numpy(dtype=float) - pred_tree) ** 2))
print("Decision tree RMSE:", round(rmse_tree, 4))
print()

# =============================================================================
# Creating user define function
# =============================================================================
# 1. Predict_house_price()
def predict_house_price(square_footage,
                        lot_size,
                        bedrooms,
                        bathrooms,
                        garage_size,
                        neighborhood_quality):
    # Map numeric inputs to factor levels used in the model
    new_house = pd.DataFrame({
        "Square_Footage": [square_footage],
        "Lot_Size": [lot_size],
        "Num_Bedrooms": pd.Categorical(
            [FACTOR_LEVELS["Num_Bedrooms"][bedrooms - 1]],
            categories=FACTOR_LEVELS["Num_Bedrooms"],
            ordered=True,
        ),
        "Num_Bathrooms": pd.Categorical(
            [FACTOR_LEVELS["Num_Bathrooms"][bathrooms - 1]],
            categories=FACTOR_LEVELS["Num_Bathrooms"],
            ordered=True,
        ),
        "Garage_Size": pd.Categorical(
            [FACTOR_LEVELS["Garage_Size"][garage_size]],
            categories=FACTOR_LEVELS["Garage_Size"],
            ordered=True,
        ),
        "Neighborhood_Quality": [neighborhood_quality],
    })

    # Predict house price using the fitted model
    predicted_price = lm_model.predict(build_lm_design(new_house))
    return predicted_price


# Ex:
print("predict_house_price(1800, 0.6, 3, 2, 1, 5) =",
      round(float(predict_house_price(
          square_footage=1800,
          lot_size=0.6,
          bedrooms=3,
          bathrooms=2,
          garage_size=1,
          neighborhood_quality=5,
      )[0]), 4))
print()


# 2. Find_me_home()
def find_me_home(data, bedrooms, bathrooms, wants_garage=True):
    # Valid ranges
    valid_bedrooms = range(1, 6)
    valid_bathrooms = range(1, 4)

    # Check if inputs are within valid ranges
    if bedrooms not in valid_bedrooms or bathrooms not in valid_bathrooms:
        return "No houses found matching your criteria."

    # Convert numeric inputs to factor labels  (this part was checked with ai to look for how if my values are recoded into factors and i want to make the function)
    bed_map = [  # make the user enter number of bedroom as 2 instead of Two_Bedrooms to avoid mistakes
        "One_Bedroom",
        "Two_Bedrooms",
        "Three_Bedrooms",
        "Four_Bedrooms",
        "Five_Bedrooms",
    ]

    bath_map = [
        "One_Bathroom",
        "Two_Bathrooms",
        "Three_Bathrooms",
    ]

    bed_label = bed_map[bedrooms - 1]
    bath_label = bath_map[bathrooms - 1]

    # Filter by bedrooms and bathrooms
    result = data[
        (data["Num_Bedrooms"].astype(str) == bed_label)
        & (data["Num_Bathrooms"].astype(str) == bath_label)
    ]

    # Apply garage preference (TRUE / FALSE)
    if wants_garage:
        result = result[result["Garage_Size"].astype(str) != "No_Garage"]
    else:
        result = result[result["Garage_Size"].astype(str) == "No_Garage"]

    # If no matching houses
    if len(result) == 0:
        return "No houses found matching your criteria."

    # Return selected house information  (we donot need to have a cloumn for bedroom & bathroom any more)
    return result[[
        "House_Price",
        "Year_Built",
        "Square_Footage",
        "Lot_Size",
        "Garage_Size",
        "Neighborhood_Quality",
    ]]


# Example to check
print("find_me_home(house, 3, 3, True) - first rows:")
print(find_me_home(house, bedrooms=3, bathrooms=3, wants_garage=True).head().to_string())
print()

print("find_me_home(house, 2, 1) - first rows (wants_garage left empty, by default True):")
print(find_me_home(house, bedrooms=2, bathrooms=1).head().to_string())
print()

print("find_me_home(house, bedrooms=2, wants_garage=False):")
try:
    find_me_home(house, bedrooms=2, wants_garage=False)
except TypeError as error:
    # but if other arguments were empty will return error
    print("  TypeError:", error)
print()

print("find_me_home(house, 2, 1, False) - first rows:")
print(find_me_home(house, bedrooms=2, bathrooms=1, wants_garage=False).head().to_string())
print()

print("find_me_home(house, 6, 1, False):",
      find_me_home(house, bedrooms=6, bathrooms=1, wants_garage=False))  # enter false numbers
print()


# 3. Extra: Spending simualtion:
def budget_spending_simu(house, budget):
    # Sort houses by price (cheapest first)
    house_sorted = house.sort_values("House_Price")

    total_spent = 0  # itinialing variable
    count = 0
    i = 0

    # While loop: keep buying houses until budget is exceeded
    while (i < len(house_sorted)
           and (total_spent + house_sorted["House_Price"].iloc[i]) <= budget):
        total_spent = total_spent + house_sorted["House_Price"].iloc[i]
        count = count + 1
        i = i + 1

    # If no houses can be afforded
    if count == 0:
        return "Budget is too low to afford any house."

    # Houses that were bought
    bought_houses = house_sorted.iloc[:count]

    # Return results as a list
    return {
        "Houses_Affordable": count,
        "Total_Spent": total_spent,
        "Remaining_Budget": budget - total_spent,
        "Purchased_Houses": bought_houses,
    }


# Ex:
simu = budget_spending_simu(house, budget=500000)
print("budget_spending_simu(house, 500000)")
print("  Houses_Affordable:", simu["Houses_Affordable"])
print("  Total_Spent      :", round(simu["Total_Spent"], 4))
print("  Remaining_Budget :", round(simu["Remaining_Budget"], 4))
print()

# since our data in sorted whatif the budget below the price
print("budget_spending_simu(house, 6000):",
      budget_spending_simu(house, budget=6000))
