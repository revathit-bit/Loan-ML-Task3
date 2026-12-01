
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

from xgboost import XGBClassifier

# 1. Load dataset
df = pd.read_csv("loan_data.csv")

print("Dataset shape:", df.shape)
print(df.head())

# 2. Define target and features
TARGET = "default"

X = df.drop(columns=[TARGET, "loan_amount"], errors="ignore")
y = df[TARGET]

# Convert target to numeric if necessary
if y.dtype == "object":
    y = y.astype("category").cat.codes

# 3. Identify numerical and categorical columns
numeric_features = X.select_dtypes(include=np.number).columns.tolist()
categorical_features = X.select_dtypes(exclude=np.number).columns.tolist()

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numeric_features),
    ("cat", categorical_pipeline, categorical_features)
])

# 4. Train-validation split
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

results = []

# 5. Logistic Regression
logistic_model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LogisticRegression(max_iter=1000))
])

logistic_model.fit(X_train, y_train)
log_pred = logistic_model.predict(X_val)

results.append(("Logistic Regression",
                accuracy_score(y_val, log_pred)))

# Print probabilities and predictions for 5 rows
print("\nLogistic Regression - First 5 predictions")
print("Predicted classes:", logistic_model.predict(X_val.iloc[:5]))
print("Predicted probabilities:\n",
      logistic_model.predict_proba(X_val.iloc[:5]))

# 6. Decision Tree
tree_model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", DecisionTreeClassifier(
        max_depth=5, random_state=42
    ))
])

tree_model.fit(X_train, y_train)
tree_pred = tree_model.predict(X_val)

results.append(("Decision Tree",
                accuracy_score(y_val, tree_pred)))

# 7. Random Forest with OOB score
forest_model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(
        n_estimators=200,
        oob_score=True,
        bootstrap=True,
        random_state=42,
        n_jobs=-1
    ))
])

forest_model.fit(X_train, y_train)
forest_pred = forest_model.predict(X_val)

results.append(("Random Forest",
                accuracy_score(y_val, forest_pred)))

print("\nRandom Forest OOB Score:",
      forest_model.named_steps["model"].oob_score_)

# 8. XGBoost with early stopping
# Preprocess train and validation data
X_train_processed = preprocessor.fit_transform(X_train)
X_val_processed = preprocessor.transform(X_val)

xgb_model = XGBClassifier(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=4,
    eval_metric="logloss",
    early_stopping_rounds=20,
    random_state=42
)

xgb_model.fit(
    X_train_processed,
    y_train,
    eval_set=[(X_val_processed, y_val)],
    verbose=False
)

xgb_pred = xgb_model.predict(X_val_processed)

results.append(("XGBoost",
                accuracy_score(y_val, xgb_pred)))

# 9. Validation results
results_df = pd.DataFrame(
    results, columns=["Model", "Validation Score"]
)

print("\nCLASSIFICATION RESULTS")
print(results_df)

results_df.to_csv("model_results.csv", index=False)

# 10. Feature importance
feature_names = preprocessor.get_feature_names_out()

forest_importance = forest_model.named_steps[
    "model"
].feature_importances_

print("\nTop 5 Random Forest Features:")
print(pd.Series(
    forest_importance, index=feature_names
).nlargest(5))

xgb_importance = xgb_model.feature_importances_

print("\nTop 5 XGBoost Features:")
print(pd.Series(
    xgb_importance, index=feature_names
).nlargest(5))

# ==========================================
# PART 2: REGRESSION MODELS
# ==========================================

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import r2_score, mean_squared_error

print("\n========== REGRESSION MODELS ==========")

# Predict loan_amount
X_reg = df.drop(
    columns=["loan_amount", "default", "application_date"],
    errors="ignore"
)
y_reg = df["loan_amount"]

num_reg = X_reg.select_dtypes(include=np.number).columns.tolist()
cat_reg = X_reg.select_dtypes(exclude=np.number).columns.tolist()

reg_preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), num_reg),

    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), cat_reg)
])

Xr_train, Xr_val, yr_train, yr_val = train_test_split(
    X_reg, y_reg, test_size=0.2, random_state=42
)

reg_models = {
    "Linear Regression": LinearRegression(),
    "Ridge": Ridge(alpha=1.0),
    "Lasso": Lasso(alpha=100.0, max_iter=10000)
}

reg_results = []
coefficients = {}

for name, model in reg_models.items():

    pipeline = Pipeline([
        ("preprocessor", reg_preprocessor),
        ("model", model)
    ])

    pipeline.fit(Xr_train, yr_train)

    predictions = pipeline.predict(Xr_val)

    score = r2_score(yr_val, predictions)
    mse = mean_squared_error(yr_val, predictions)

    reg_results.append([name, score, mse])

    feature_names_reg = pipeline.named_steps[
        "preprocessor"
    ].get_feature_names_out()

    coefficients[name] = pipeline.named_steps[
        "model"
    ].coef_

reg_results_df = pd.DataFrame(
    reg_results,
    columns=["Model", "Validation R2 Score", "MSE"]
)

print("\nREGRESSION RESULTS")
print(reg_results_df)

reg_results_df.to_csv("regression_results.csv", index=False)

# Compare coefficients
coef_df = pd.DataFrame(
    coefficients, index=feature_names_reg
)

print("\nREGRESSION COEFFICIENT COMPARISON")
print(coef_df)

print("\nLasso zero coefficients:",
      np.sum(np.isclose(coefficients["Lasso"], 0)))

coef_df.to_csv("regression_coefficients.csv")


# ==========================================
# PART 3: K-MEANS CLUSTERING
# ==========================================

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

print("\n========== K-MEANS CLUSTERING ==========")

# Select three numeric columns
cluster_columns = ["age", "income", "credit_score"]

cluster_data = df[cluster_columns].copy()

# Handle missing values
cluster_data = SimpleImputer(
    strategy="median"
).fit_transform(cluster_data)

# Scale data
cluster_scaled = StandardScaler().fit_transform(cluster_data)

inertias = []
silhouette_scores = []
k_values = range(2, 9)

for k in k_values:

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = kmeans.fit_predict(cluster_scaled)

    inertias.append(kmeans.inertia_)

    silhouette = silhouette_score(
        cluster_scaled, labels
    )

    silhouette_scores.append(silhouette)

    print(
        f"K={k}, Inertia={kmeans.inertia_:.2f}, "
        f"Silhouette Score={silhouette:.4f}"
    )

# Elbow curve
plt.figure(figsize=(8, 5))
plt.plot(list(k_values), inertias, marker="o")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.title("K-Means Elbow Curve")
plt.xticks(list(k_values))
plt.grid(True)
plt.savefig("elbow_curve.png")
plt.show()

# Silhouette plot
plt.figure(figsize=(8, 5))
plt.plot(list(k_values), silhouette_scores, marker="o")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Silhouette Score")
plt.title("K-Means Silhouette Scores")
plt.xticks(list(k_values))
plt.grid(True)
plt.savefig("silhouette_scores.png")
plt.show()

# Select best K based on silhouette score
best_k = list(k_values)[np.argmax(silhouette_scores)]

print("\nBest K based on silhouette score:", best_k)

final_kmeans = KMeans(
    n_clusters=best_k,
    random_state=42,
    n_init=10
)

df["Cluster"] = final_kmeans.fit_predict(cluster_scaled)

# Describe customer segments
print("\nCLUSTER SEGMENT DESCRIPTION")

print(
    df.groupby("Cluster")[cluster_columns].mean().round(2)
)

df.to_csv("loan_clustered_data.csv", index=False)

print("\nALL TASK 3 MODELS COMPLETED SUCCESSFULLY!")
