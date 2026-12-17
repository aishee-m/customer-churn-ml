
import pandas as pd
from churn.features import TotalChargesCleaner


def test_total_charges_cleaning():
    sample = pd.DataFrame({
        "tenure": [0, 12, 24],
        "TotalCharges": [" ", "500.50", "1200.00"]
    })

    cleaner = TotalChargesCleaner()
    result = cleaner.fit_transform(sample)

    assert result["TotalCharges"].tolist() == [0.0, 500.50, 1200.00]
    assert result["TotalCharges"].dtype == "float64"


def test_original_dataframe_unchanged():
    sample = pd.DataFrame({
        "tenure": [0, 12],
        "TotalCharges": [" ", "500.50"]
    })
    original = sample.copy(deep=True)

    cleaner = TotalChargesCleaner()
    cleaner.transform(sample)
    pd.testing.assert_frame_equal(sample, original)


def test_missing_charges_with_positive_tenure():
    sample = pd.DataFrame({
        "tenure": [0, 10],
        "TotalCharges": [" ", " "]
    })

    result = TotalChargesCleaner().fit_transform(sample)
    assert result.loc[0, "TotalCharges"] == 0.0
    assert pd.isna(result.loc[1, "TotalCharges"])
