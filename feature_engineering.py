
import pandas as pd
import numpy as np

from sklearn.base import BaseEstimator, TransformerMixin


class LoanFeatureEngineer(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        return self

    def transform(self, X):

        X = X.copy()

        # Convert application date into datetime
        X["application_date"] = pd.to_datetime(
            X["application_date"],
            errors="coerce"
        )

        # Feature 1: Application year
        X["application_year"] = (
            X["application_date"].dt.year
        )

        # Feature 2: Application month
        X["application_month"] = (
            X["application_date"].dt.month
        )

        # Feature 3: Income-to-loan ratio
        X["income_loan_ratio"] = (
            X["income"] / X["loan_amount"].replace(0, np.nan)
        )

        # Feature 4: Log transformation of loan amount
        X["log_loan_amount"] = np.log1p(
            X["loan_amount"].clip(lower=0)
        )

        # Remove original date column
        X = X.drop(columns=["application_date"])

        return X
