
import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def get_shap_explainer(model, background_data):

    """
    Creates a SHAP explainer for a trained ML model.
    """

    explainer = shap.Explainer(
        model,
        background_data
    )

    return explainer


def calculate_shap_values(explainer, input_data):

    """
    Calculates SHAP values for input data.
    """

    shap_values = explainer(input_data)

    return shap_values


def get_feature_importance(shap_values, feature_names):

    """
    Calculates global feature importance.
    """

    values = np.asarray(shap_values.values)

    if values.ndim == 3:
        values = np.abs(values).mean(axis=(0, 2))
    else:
        values = np.abs(values).mean(axis=0)

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "SHAP Importance": values
    })

    return importance_df.sort_values(
        by="SHAP Importance",
        ascending=False
    )
