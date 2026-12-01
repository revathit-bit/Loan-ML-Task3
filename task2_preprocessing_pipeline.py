import pandas as pd
import numpy as np

from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import (
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler
)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.linear_model import LogisticRegression

import joblib

# Load dataset
df = pd.read_csv("loan_data.csv")

# Separate features and target
X = df.drop("default", axis=1)
y = df["default"]

print("Dataset loaded successfully!")
print("Features shape:", X.shape)
print("Target shape:", y.shape)

# ============================================
# TASK 2: PREPROCESSING, FEATURES AND PIPELINE
# ============================================

import pandas as pd
import numpy as np
import joblib

from feature_engineering import LoanFeatureEngineer

from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import (
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler
)

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    cross_val_score,
    StratifiedKFold
)

from sklearn.linear_model import LogisticRegression


# ============================================
# 1. LOAD DATASET
# ============================================

df = pd.read_csv("loan_data.csv")

print("\nDataset loaded successfully!")
print("Dataset shape:", df.shape)


# Separate features and target

X = df.drop("default", axis=1)
y = df["default"]

print("Features shape:", X.shape)
print("Target shape:", y.shape)


# ============================================
# 2. DEFINE FEATURE COLUMNS
# ============================================

numeric_features = [
    "age",
    "income",
    "loan_amount",
    "credit_score",
    "employment_years",
    "existing_loans",
    "application_year",
    "application_month",
    "income_loan_ratio",
    "log_loan_amount"
]

categorical_features = [
    "employment_type"
]

ordinal_features = [
    "education_level"
]


# ============================================
# 3. DEFINE ORDINAL ORDER
# ============================================

education_order = [
    "High School",
    "Graduate",
    "Postgraduate"
]


# ============================================
# 4. CREATE PREPROCESSING FUNCTION
# ============================================

def create_preprocessor(imputation_method="simple"):

    # Numeric imputation
    if imputation_method == "simple":

        numeric_imputer = SimpleImputer(
            strategy="median"
        )

    else:

        numeric_imputer = KNNImputer(
            n_neighbors=5
        )

    numeric_pipeline = Pipeline(steps=[
        ("imputer", numeric_imputer),
        ("scaler", StandardScaler())
    ])

    # Categorical preprocessing
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(
            strategy="most_frequent"
        )),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore"
        ))
    ])

    # Ordinal preprocessing
    ordinal_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(
            strategy="most_frequent"
        )),
        ("encoder", OrdinalEncoder(
            categories=[education_order],
            handle_unknown="use_encoded_value",
            unknown_value=-1
        ))
    ])

    # ColumnTransformer
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline,
             categorical_features),
            ("ordinal", ordinal_pipeline, ordinal_features)
        ]
    )

    return preprocessor


# ============================================
# 5. CREATE SIMPLE IMPUTER PIPELINE
# ============================================

simple_pipeline = Pipeline(steps=[
    ("feature_engineering", LoanFeatureEngineer()),

    ("preprocessing", create_preprocessor("simple")),

    ("model", LogisticRegression(max_iter=2000))
])


# ============================================
# 6. CREATE KNN IMPUTER PIPELINE
# ============================================

knn_pipeline = Pipeline(steps=[
    ("feature_engineering", LoanFeatureEngineer()),

    ("preprocessing", create_preprocessor("knn")),

    ("model", LogisticRegression(max_iter=2000))
])


# ============================================
# 7. CROSS VALIDATION
# ============================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

print("\n================================")
print("CROSS VALIDATION RESULTS")
print("================================")

# SimpleImputer evaluation

simple_scores = cross_val_score(
    simple_pipeline,
    X,
    y,
    cv=cv,
    scoring="accuracy"
)

print("\nSimpleImputer CV accuracy:")
print(simple_scores)

print("Mean SimpleImputer accuracy:",
      round(simple_scores.mean(), 4))


# KNNImputer evaluation

knn_scores = cross_val_score(
    knn_pipeline,
    X,
    y,
    cv=cv,
    scoring="accuracy"
)

print("\nKNNImputer CV accuracy:")
print(knn_scores)

print("Mean KNNImputer accuracy:",
      round(knn_scores.mean(), 4))


# ============================================
# 8. SELECT BEST PIPELINE
# ============================================

if simple_scores.mean() >= knn_scores.mean():

    best_pipeline = simple_pipeline

    print("\nSelected: SimpleImputer Pipeline")

else:

    best_pipeline = knn_pipeline

    print("\nSelected: KNNImputer Pipeline")


# ============================================
# 9. FIT COMPLETE PIPELINE
# ============================================

best_pipeline.fit(X, y)

print("\nPipeline fitted successfully!")


# ============================================
# 10. SAVE PIPELINE USING JOBLIB
# ============================================

joblib.dump(
    best_pipeline,
    "loan_default_pipeline.joblib"
)

print("\nPipeline saved successfully!")


# ============================================
# 11. LOAD SAVED PIPELINE
# ============================================

loaded_pipeline = joblib.load(
    "loan_default_pipeline.joblib"
)

print("Saved pipeline loaded successfully!")


# ============================================
# 12. CREATE THREE NEW RAW LOAN RECORDS
# ============================================

new_loans = pd.DataFrame({

    "age": [28, 42, 35],

    "income": [45000, 85000, 60000],

    "loan_amount": [200000, 500000, 300000],

    "credit_score": [720, 650, 780],

    "employment_years": [3, 12, 7],

    "existing_loans": [1, 2, 0],

    "employment_type": [
        "Salaried",
        "Self-employed",
        "Business"
    ],

    "education_level": [
        "Graduate",
        "Postgraduate",
        "High School"
    ],

    "application_date": [
        "2025-01-15",
        "2025-03-20",
        "2025-06-10"
    ]

})


# ============================================
# 13. PREDICT THREE NEW RECORDS
# ============================================

predictions = loaded_pipeline.predict(new_loans)

print("\n================================")
print("PREDICTIONS FOR 3 NEW LOAN RECORDS")
print("================================")

print("Predictions:", predictions)

for i, prediction in enumerate(predictions, start=1):

    result = "Default" if prediction == 1 else "No Default"

    print(f"Loan {i}: {result}")


# ============================================
# 14. FINAL SUMMARY
# ============================================

print("\n================================")
print("TASK 2 COMPLETED")
print("================================")

print("Number of records:", len(df))

print("SimpleImputer accuracy:",
      round(simple_scores.mean(), 4))

print("KNNImputer accuracy:",
      round(knn_scores.mean(), 4))

print("Model file: loan_default_pipeline.joblib")

print("Predictions completed for 3 new records.")
