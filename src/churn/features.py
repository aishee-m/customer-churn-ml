import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

class TotalChargesCleaner(TransformerMixin, BaseEstimator):
    
    """ Convert TotalCharges to numeric and handle missing values when zero-tenure values """
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        
        X = X.copy()
        X["TotalCharges"] = pd.to_numeric( X["TotalCharges"], errors="coerce" )

        mask = ((X["tenure"] == 0) & (X["TotalCharges"].isna()))

        X.loc[mask, "TotalCharges"] = 0.0
        return X
    