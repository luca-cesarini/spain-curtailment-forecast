"""Model factory, train/test split and evaluation helpers shared by all model blocks."""
import numpy as np
import pandas as pd
from sklearn import ensemble, neighbors, tree
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
                             mean_squared_error, roc_auc_score)
import xgboost

from . import config as C

_CLASSES = {
    "DecisionTreeRegressor": tree.DecisionTreeRegressor,
    "DecisionTreeClassifier": tree.DecisionTreeClassifier,
    "KNeighborsRegressor": neighbors.KNeighborsRegressor,
    "KNeighborsClassifier": neighbors.KNeighborsClassifier,
    "RandomForestRegressor": ensemble.RandomForestRegressor,
    "RandomForestClassifier": ensemble.RandomForestClassifier,
    "XGBRegressor": xgboost.XGBRegressor,
    "XGBClassifier": xgboost.XGBClassifier,
}


def build(spec):
    cls_name, params = spec
    return _CLASSES[cls_name](**params)


def split(df: pd.DataFrame, window: tuple[str, str]):
    """Restrict to the sample window, then split by year: train 2023-2024, test 2025."""
    d = df.loc[window[0]:window[1]]
    return d[d.index.year < C.TEST_YEAR], d[d.index.year == C.TEST_YEAR]


def regression_metrics(y_true, y_pred) -> dict:
    return {"MAE": mean_absolute_error(y_true, y_pred),
            "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred)))}


def classification_metrics(y_true, y_pred, y_prob) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {"Accuracy": accuracy_score(y_true, y_pred), "F1": f1_score(y_true, y_pred),
            "ROC_AUC": roc_auc_score(y_true, y_prob), "TN": tn, "FP": fp, "FN": fn, "TP": tp}
