"""Explicit, leakage-safe baseline implementations (tabular/text + timm vision)."""

from __future__ import annotations

# Heavy GBDT libraries are imported LAZILY, on first actual model build.
# `import harness.models` is on the `ai-harness status` hot path (the
# plugins section asks for model names); a full lightgbm+xgboost+catboost
# import costs ~1.2 s here and buys nothing for name discovery.
# `importlib.util.find_spec` gives an accurate installed/not-installed
# answer without executing the package (module execution is where the
# seconds go - it loads the compiled runtime).
import importlib.util
import inspect
import os
import warnings
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def _predict_fitted_pipelines(df, fitted_models, label_encoders):
    """Predict without changing serialized pipeline layout or estimator class order."""
    result = {}
    for key, (pipe, inp, features) in fitted_models.items():
        x = inp.compose_text(df) if inp.type in {"text", "text_template"} else df[features]
        labels = np.asarray(pipe.predict(x)).ravel()
        encoder = label_encoders.get(key)

        def decode(values):
            if encoder is None:
                return np.asarray(values)
            raw = np.asarray(values)
            indices = raw.astype(int)
            if not np.array_equal(raw, indices):
                raise ValueError(f"Invalid encoded classes for {key}")
            return encoder.inverse_transform(indices)

        result[key] = decode(labels)
        if hasattr(pipe, "predict_proba"):
            probabilities = np.asarray(pipe.predict_proba(x))
            clf = pipe.named_steps.get("clf")
            classes = getattr(clf, "classes_", None)
            if classes is None or np.asarray(classes).ndim != 1:
                raise ValueError(f"Missing probability class order for {key}")
            classes = decode(classes).tolist()
            if (probabilities.ndim != 2 or probabilities.shape != (len(labels), len(classes))
                    or len(set(classes)) != len(classes) or not classes):
                raise ValueError(f"Inconsistent probability class order for {key}")
            result[f"proba_{key}"] = probabilities
            result[f"classes_{key}"] = classes
    return result


def _library_present(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


HAS_LIGHTGBM = _library_present("lightgbm")
HAS_XGBOOST = _library_present("xgboost")
HAS_CATBOOST = _library_present("catboost")
HAS_TORCH = _library_present("torch")
HAS_TIMM = _library_present("timm")

# Import surface preserved (previously the real classes when installed).
# Callers should use the model classes (LightGBMModel, ...) which import
# the underlying libraries in _build_estimator; these module-level names
# stay None until a model build has actually imported them.
LGBMClassifier = LGBMRegressor = None
XGBClassifier = XGBRegressor = None
CatBoostClassifier = CatBoostRegressor = None


def validate_model_features(features: list, df: pd.DataFrame, forbidden: set, variant: str) -> None:
    """Validate that declared source_columns exist in the DataFrame and contain no forbidden metadata."""
    if not features:
        raise ValueError(
            f"Input variant '{variant}' has no declared source_columns. "
            f"Specify source_columns under data_config / inputs in task.yaml."
        )
    missing = [c for c in features if c not in df.columns]
    if missing:
        raise ValueError(
            f"Declared source_columns for input variant '{variant}' are missing in DataFrame: {missing[:10]} "
            f"(total {len(missing)} missing). Available columns: {list(df.columns[:10])}..."
        )
    overlap = set(features) & forbidden
    if overlap:
        raise ValueError(
            f"Features for input variant '{variant}' contain forbidden columns (targets, IDs, groups, splits): {sorted(overlap)}. "
            f"Remove these from source_columns in task.yaml."
        )


class NativeCategoricalTransformer(BaseEstimator, TransformerMixin):
    """Passes numeric features directly and casts categorical columns to category dtype for native GBDT handling.

    Allows GBDT models (LightGBM, XGBoost) to utilize native categorical splitting and avoids
    forcing StandardScaler or arbitrary OneHotEncoder limits on tabular features.
    """

    def __init__(self):
        self.categories_ = {}
        self.cat_dtypes_ = {}

    def fit(self, X, y=None):
        self.categories_ = {}
        self.cat_dtypes_ = {}
        if hasattr(X, "columns"):
            for c in X.columns:
                if X[c].dtype.kind not in "biuf":
                    if hasattr(X[c], "cat"):
                        cats = list(X[c].cat.categories)
                        ordered = bool(X[c].cat.ordered)
                        cat_dtype = pd.CategoricalDtype(categories=cats, ordered=ordered)
                    else:
                        non_null = X[c].dropna()
                        str_series = non_null.astype(str)
                        cats = sorted(str_series.unique().tolist())
                        cat_dtype = pd.CategoricalDtype(categories=cats, ordered=False)
                    self.categories_[c] = cats
                    self.cat_dtypes_[c] = cat_dtype
        return self

    def transform(self, X):
        if not hasattr(X, "copy"):
            return X
        X_out = X.copy()
        dtypes = getattr(self, "cat_dtypes_", {})
        if dtypes and hasattr(X_out, "columns"):
            for c, cat_dtype in dtypes.items():
                if c in X_out.columns:
                    col = X_out[c]
                    cats = cat_dtype.categories
                    ordered = cat_dtype.ordered
                    if hasattr(col, "cat"):
                        X_out[c] = col.cat.set_categories(cats, ordered=ordered)
                    else:
                        s_str = col.astype(str).where(col.notna(), other=np.nan)
                        s_str = s_str.where(s_str.isin(cats), other=np.nan)
                        X_out[c] = pd.Categorical(s_str, categories=cats, ordered=ordered)
        return X_out


class RobustTabularTransformer(BaseEstimator, TransformerMixin):
    """Encodes categorical columns ordinally and imputes missing numeric values so standard scikit-learn estimators train seamlessly without crashing on strings or NaNs."""

    def __init__(self):
        self.cat_mappings_ = {}
        self.numeric_medians_ = {}
        self.column_order_ = []

    def fit(self, X, y=None):
        self.cat_mappings_ = {}
        self.numeric_medians_ = {}
        self.column_order_ = []
        if not hasattr(X, "columns"):
            return self
        self.column_order_ = list(X.columns)
        for c in self.column_order_:
            col = X[c]
            if col.dtype.kind in "biuf":
                non_null = col.dropna()
                median = non_null.median() if len(non_null) > 0 else 0.0
                self.numeric_medians_[c] = 0.0 if pd.isna(median) else float(median)
            else:
                non_null = col.dropna().astype(str)
                cats = sorted(non_null.unique().tolist())
                self.cat_mappings_[c] = {cat: float(i) for i, cat in enumerate(cats)}
        return self

    def transform(self, X):
        if not hasattr(X, "columns"):
            return X
        cols = getattr(self, "column_order_", list(X.columns))
        arr_list = []
        n_rows = len(X)
        for c in cols:
            if c not in X.columns:
                if c in self.numeric_medians_:
                    arr_list.append(np.full(n_rows, self.numeric_medians_[c], dtype=float))
                else:
                    arr_list.append(np.full(n_rows, -1.0, dtype=float))
                continue

            col = X[c]
            if c in self.cat_mappings_:
                mapping = self.cat_mappings_[c]
                mapped = np.array(col.astype(str).map(mapping).fillna(-1.0), dtype=float, copy=True)
                mapped[col.isna().to_numpy()] = -1.0
                arr_list.append(mapped)
            else:
                median = self.numeric_medians_.get(c, 0.0)
                vals = np.array(pd.to_numeric(col, errors="coerce").fillna(median), dtype=float, copy=True)
                arr_list.append(vals)

        if not arr_list:
            return np.empty((n_rows, 0), dtype=float)
        return np.column_stack(arr_list)


def call_model(model, method, frame, variant):
    fn = getattr(model, method)
    signature = inspect.signature(fn)
    supports = "variant" in signature.parameters or any(
        p.kind == p.VAR_KEYWORD for p in signature.parameters.values()
    )
    return fn(frame, variant=variant) if supports else fn(frame)


class GenericBaselineModel:
    NAMES = {
        "baseline",
        "ridge",
        "ridge_regression",
        "lasso",
        "lasso_regression",
        "linear",
        "linear_regression",
        "linear_model",
        "tfidf_ridge",
        "logistic",
        "logreg",
        "logistic_regression",
        "tfidf_logistic_regression",
    }

    def __init__(self, task_spec, model_name="baseline", **kwargs):
        clean_name = str(model_name).lower()
        if clean_name not in self.NAMES:
            raise ValueError(
                f"Unsupported built-in model {model_name}; configure a plugin/factory"
            )
        self.task_spec, self.model_name, self.kwargs = task_spec, clean_name, kwargs
        self.fitted_models, self.estimator_metadata = {}, {}
        self.seed = task_spec.resolve_seed()

    def fit(self, df, variant=None):
        if variant not in self.task_spec.inputs_dict:
            raise ValueError("Baseline requires an explicitly declared input variant")
        inp = self.task_spec.inputs_dict[variant]
        targets = {s.column or s.id for s in self.task_spec.subtasks.values()}
        targets.update(
            c
            for s in self.task_spec.subtasks.values()
            if s.column_prefix
            for c in df
            if c.startswith(s.column_prefix)
        )
        forbidden = targets | {
            self.task_spec.id_column,
            self.task_spec.group_column,
            "fold",
            "split",
            "input_variant",
            "partition",
            self.task_spec.data_config.get("partition_column"),
            self.task_spec.validation.split_column,
        }
        features = list(inp.source_columns)
        validate_model_features(features, df, forbidden, variant)
        for key, st in self.task_spec.subtasks.items():
            if st.task_type == "multilabel_classification":
                raise ValueError(
                    "Built-in multilabel training requires a task model plugin"
                )
            col = st.column or key
            reg = st.task_type in ("regression", "ranking")
            is_reg_name = any(k in self.model_name for k in ("ridge", "lasso", "linear"))
            if self.model_name != "baseline" and (reg != is_reg_name):
                raise ValueError("Requested model does not match target task type")
            if reg:
                cls = Lasso if "lasso" in self.model_name else Ridge
            else:
                cls = LogisticRegression
            valid = inspect.signature(cls).parameters
            model_kwargs = dict(self.kwargs)
            feat_transform = model_kwargs.pop("feature_transformer", None) or model_kwargs.pop("transform", None)
            if set(model_kwargs) - set(valid):
                raise ValueError(
                    f"Unsupported estimator parameters: {sorted(set(model_kwargs)-set(valid))}"
                )
            if reg:
                params = {"max_iter": 1000} if "lasso" in self.model_name else {"solver": "lsqr"}
            else:
                params = {"max_iter": 500, "class_weight": "balanced"}
            params.update(model_kwargs)
            if "random_state" in valid:
                params["random_state"] = self.seed
            params = {k: v for k, v in params.items() if k in valid}
            estimator = cls(**params)
            if inp.type in {"text", "text_template"}:
                transform = TfidfVectorizer(max_features=20000, ngram_range=(1, 2))
                x = inp.compose_text(df)
            elif inp.type in {"tabular", "features", "passthrough", "multimodal", "categorical"}:
                if feat_transform == "passthrough":
                    transform = "passthrough"
                elif feat_transform is not None:
                    transform = feat_transform
                else:
                    numeric = [c for c in features if df[c].dtype.kind in "biuf"]
                    categorical = [c for c in features if c not in numeric]
                    transform = ColumnTransformer(
                        [
                            (
                                "numeric",
                                Pipeline(
                                    [
                                        ("impute", SimpleImputer(strategy="median")),
                                        ("scale", StandardScaler()),
                                    ]
                                ),
                                numeric,
                            ),
                            (
                                "category",
                                Pipeline(
                                    [
                                        ("impute", SimpleImputer(strategy="most_frequent")),
                                        (
                                            "encode",
                                            OneHotEncoder(
                                                handle_unknown="ignore",
                                                max_categories=30,
                                            ),
                                        ),
                                    ]
                                ),
                                categorical,
                            ),
                        ]
                    )
                x = df[features]
            else:
                raise ValueError(f"Unsupported baseline input type {inp.type}")
            pipe = Pipeline([("features", transform), ("clf", estimator)])
            pipe.fit(x, df[col])
            self.fitted_models[key] = (pipe, inp, features)
            self.estimator_metadata[key] = {
                "class": type(estimator).__name__,
                "params": estimator.get_params(),
                "features": features,
            }
        return self

    def predict(self, df, variant=None):
        result = {}
        for key, (pipe, inp, features) in self.fitted_models.items():
            x = (
                inp.compose_text(df)
                if inp.type in {"text", "text_template"}
                else df[features]
            )
            result[key] = pipe.predict(x)
            if hasattr(pipe, "predict_proba"):
                result[f"proba_{key}"] = pipe.predict_proba(x)
                result[f"classes_{key}"] = list(pipe.classes_)
        return result

    def num_parameters(self):
        return sum(
            pipe.named_steps["clf"].coef_.size
            + np.asarray(pipe.named_steps["clf"].intercept_).size
            for pipe, _, _ in self.fitted_models.values()
        )


class LightGBMModel:
    """Built-in LightGBM gradient boosting wrapper for classification and regression."""

    NAMES = {
        "lightgbm",
        "lgbm",
        "lightgbm_classifier",
        "lightgbm_regressor",
        "lgbm_classifier",
        "lgbm_regressor",
    }

    def __init__(self, task_spec, model_name="lightgbm", **kwargs):
        if not HAS_LIGHTGBM:
            raise ImportError(
                "LightGBM is not installed. Run `pip install lightgbm` to use this model family."
            )
        clean_name = str(model_name).lower()
        if clean_name not in self.NAMES:
            raise ValueError(f"Unsupported LightGBM model name: {model_name}")
        self.task_spec = task_spec
        self.model_name = clean_name
        self.kwargs = kwargs
        self.fitted_models = {}
        self.estimator_metadata = {}
        self.seed = task_spec.resolve_seed()

    def fit(self, df, variant=None):
        if variant not in self.task_spec.inputs_dict:
            raise ValueError("LightGBM requires an explicitly declared input variant")
        inp = self.task_spec.inputs_dict[variant]
        targets = {s.column or s.id for s in self.task_spec.subtasks.values()}
        targets.update(
            c
            for s in self.task_spec.subtasks.values()
            if s.column_prefix
            for c in df
            if c.startswith(s.column_prefix)
        )
        forbidden = targets | {
            self.task_spec.id_column,
            self.task_spec.group_column,
            "fold",
            "split",
            "input_variant",
            "partition",
            self.task_spec.data_config.get("partition_column"),
            self.task_spec.validation.split_column,
        }
        features = list(inp.source_columns)
        validate_model_features(features, df, forbidden, variant)
        for key, st in self.task_spec.subtasks.items():
            if st.task_type == "multilabel_classification":
                raise ValueError(
                    "Built-in multilabel training requires a task model plugin"
                )
            col = st.column or key
            reg = st.task_type in ("regression", "ranking")
            from lightgbm import LGBMClassifier, LGBMRegressor

            cls = LGBMRegressor if reg else LGBMClassifier
            valid = inspect.signature(cls).parameters
            model_kwargs = dict(self.kwargs)
            feat_transform = model_kwargs.pop("feature_transformer", None) or model_kwargs.pop("transform", None)
            if set(model_kwargs) - set(valid):
                raise ValueError(
                    f"Unsupported estimator parameters: {sorted(set(model_kwargs)-set(valid))}"
                )
            params = {"verbosity": -1, "verbose": -1}
            params.update(model_kwargs)
            if "random_state" in valid:
                params["random_state"] = self.seed
            estimator = cls(**params)

            if inp.type in {"text", "text_template"}:
                transform = TfidfVectorizer(max_features=20000, ngram_range=(1, 2))
                x = inp.compose_text(df)
            elif inp.type in {"tabular", "features", "passthrough", "multimodal", "categorical"}:
                if feat_transform == "passthrough":
                    transform = "passthrough"
                elif feat_transform is not None:
                    transform = feat_transform
                else:
                    transform = NativeCategoricalTransformer()
                x = df[features]
            else:
                raise ValueError(f"Unsupported baseline input type {inp.type}")

            pipe = Pipeline([("features", transform), ("clf", estimator)])
            pipe.fit(x, df[col])
            self.fitted_models[key] = (pipe, inp, features)
            self.estimator_metadata[key] = {
                "class": type(estimator).__name__,
                "params": estimator.get_params(),
                "features": features,
            }
        return self

    def predict(self, df, variant=None):
        result = {}
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning, module="sklearn.utils.validation")
            for key, (pipe, inp, features) in self.fitted_models.items():
                x = (
                    inp.compose_text(df)
                    if inp.type in {"text", "text_template"}
                    else df[features]
                )
                result[key] = pipe.predict(x)
                if hasattr(pipe, "predict_proba"):
                    result[f"proba_{key}"] = pipe.predict_proba(x)
                    result[f"classes_{key}"] = list(pipe.classes_)
        return result

    def num_parameters(self):
        total = 0
        for pipe, _, _ in self.fitted_models.values():
            clf = pipe.named_steps["clf"]
            n_trees = getattr(clf, "n_estimators_", getattr(clf, "n_estimators", None)) or 100
            if hasattr(clf, "booster_") and hasattr(clf.booster_, "num_trees"):
                try:
                    n_trees = clf.booster_.num_trees()
                except Exception:
                    pass
            leaves = getattr(clf, "num_leaves", None) or 31
            total += int(n_trees * leaves)
        return max(total, 1)


class XGBoostModel:
    """Built-in XGBoost gradient boosting wrapper for classification and regression."""

    NAMES = {
        "xgboost",
        "xgb",
        "xgboost_classifier",
        "xgboost_regressor",
        "xgb_classifier",
        "xgb_regressor",
    }

    def __init__(self, task_spec, model_name="xgboost", **kwargs):
        if not HAS_XGBOOST:
            raise ImportError(
                "XGBoost is not installed. Run `pip install xgboost` to use this model family."
            )
        clean_name = str(model_name).lower()
        if clean_name not in self.NAMES:
            raise ValueError(f"Unsupported XGBoost model name: {model_name}")
        self.task_spec = task_spec
        self.model_name = clean_name
        self.kwargs = kwargs
        self.fitted_models = {}
        self.label_encoders = {}
        self.estimator_metadata = {}
        self.seed = task_spec.resolve_seed()

    def fit(self, df, variant=None):
        from sklearn.preprocessing import LabelEncoder

        if variant not in self.task_spec.inputs_dict:
            raise ValueError("XGBoost requires an explicitly declared input variant")
        inp = self.task_spec.inputs_dict[variant]
        targets = {s.column or s.id for s in self.task_spec.subtasks.values()}
        targets.update(
            c
            for s in self.task_spec.subtasks.values()
            if s.column_prefix
            for c in df
            if c.startswith(s.column_prefix)
        )
        forbidden = targets | {
            self.task_spec.id_column,
            self.task_spec.group_column,
            "fold",
            "split",
            "input_variant",
            "partition",
            self.task_spec.data_config.get("partition_column"),
            self.task_spec.validation.split_column,
        }
        features = list(inp.source_columns)
        validate_model_features(features, df, forbidden, variant)
        for key, st in self.task_spec.subtasks.items():
            if st.task_type == "multilabel_classification":
                raise ValueError(
                    "Built-in multilabel training requires a task model plugin"
                )
            col = st.column or key
            reg = st.task_type in ("regression", "ranking")
            from xgboost import XGBClassifier, XGBRegressor

            cls = XGBRegressor if reg else XGBClassifier
            valid = inspect.signature(cls).parameters
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in valid.values())
            model_kwargs = dict(self.kwargs)
            feat_transform = model_kwargs.pop("feature_transformer", None) or model_kwargs.pop("transform", None)
            if not has_var_kw and (set(model_kwargs) - set(valid)):
                raise ValueError(
                    f"Unsupported estimator parameters: {sorted(set(model_kwargs)-set(valid))}"
                )
            params = {"verbosity": 0, "enable_categorical": True}
            params.update(model_kwargs)
            if "random_state" in valid or has_var_kw:
                params["random_state"] = self.seed
            estimator = cls(**params)

            if inp.type in {"text", "text_template"}:
                transform = TfidfVectorizer(max_features=20000, ngram_range=(1, 2))
                x = inp.compose_text(df)
            elif inp.type in {"tabular", "features", "passthrough", "multimodal", "categorical"}:
                if feat_transform == "passthrough":
                    transform = "passthrough"
                elif feat_transform is not None:
                    transform = feat_transform
                else:
                    transform = NativeCategoricalTransformer()
                x = df[features]
            else:
                raise ValueError(f"Unsupported baseline input type {inp.type}")

            if not reg:
                le = LabelEncoder()
                y = le.fit_transform(df[col])
                self.label_encoders[key] = le
            else:
                y = df[col]

            pipe = Pipeline([("features", transform), ("clf", estimator)])
            pipe.fit(x, y)
            self.fitted_models[key] = (pipe, inp, features)
            self.estimator_metadata[key] = {
                "class": type(estimator).__name__,
                "params": estimator.get_params(),
                "features": features,
            }
        return self

    def predict(self, df, variant=None):
        result = {}
        for key, (pipe, inp, features) in self.fitted_models.items():
            x = (
                inp.compose_text(df)
                if inp.type in {"text", "text_template"}
                else df[features]
            )
            raw_pred = pipe.predict(x)
            if key in self.label_encoders:
                result[key] = self.label_encoders[key].inverse_transform(raw_pred)
                if hasattr(pipe, "predict_proba"):
                    result[f"proba_{key}"] = pipe.predict_proba(x)
                    result[f"classes_{key}"] = list(self.label_encoders[key].classes_)
            else:
                result[key] = raw_pred
                if hasattr(pipe, "predict_proba"):
                    result[f"proba_{key}"] = pipe.predict_proba(x)
                    result[f"classes_{key}"] = list(pipe.classes_)
        return result

    def num_parameters(self):
        total = 0
        for key, (pipe, _, _) in self.fitted_models.items():
            clf = pipe.named_steps["clf"]
            n_trees = getattr(clf, "n_estimators", None) or 100
            depth = getattr(clf, "max_depth", None) or 6
            try:
                booster = clf.get_booster()
                dump = booster.get_dump()
                n_trees = len(dump)
            except Exception:
                pass
            total += int(n_trees * (2 ** depth))
        return max(total, 1)


class CatBoostModel:
    """Built-in CatBoost gradient boosting wrapper for classification and regression."""

    NAMES = {
        "catboost",
        "cb",
        "catboost_classifier",
        "catboost_regressor",
        "cb_classifier",
        "cb_regressor",
    }

    def __init__(self, task_spec, model_name="catboost", **kwargs):
        if not HAS_CATBOOST:
            raise ImportError(
                "CatBoost is not installed. Run `pip install catboost` to use this model family."
            )
        clean_name = str(model_name).lower()
        if clean_name not in self.NAMES:
            raise ValueError(f"Unsupported CatBoost model name: {model_name}")
        self.task_spec = task_spec
        self.model_name = clean_name
        self.kwargs = kwargs
        self.fitted_models = {}
        self.label_encoders = {}
        self.estimator_metadata = {}
        self.seed = task_spec.resolve_seed()

    def fit(self, df, variant=None):
        from sklearn.preprocessing import LabelEncoder

        if variant not in self.task_spec.inputs_dict:
            raise ValueError("CatBoost requires an explicitly declared input variant")
        inp = self.task_spec.inputs_dict[variant]
        targets = {s.column or s.id for s in self.task_spec.subtasks.values()}
        targets.update(
            c
            for s in self.task_spec.subtasks.values()
            if s.column_prefix
            for c in df
            if c.startswith(s.column_prefix)
        )
        forbidden = targets | {
            self.task_spec.id_column,
            self.task_spec.group_column,
            "fold",
            "split",
            "input_variant",
            "partition",
            self.task_spec.data_config.get("partition_column"),
            self.task_spec.validation.split_column,
        }
        features = list(inp.source_columns)
        validate_model_features(features, df, forbidden, variant)

        for key, st in self.task_spec.subtasks.items():
            if st.task_type == "multilabel_classification":
                raise ValueError(
                    "Built-in multilabel training requires a task model plugin"
                )
            col = st.column or key
            reg = st.task_type in ("regression", "ranking")
            from catboost import CatBoostClassifier, CatBoostRegressor

            cls = CatBoostRegressor if reg else CatBoostClassifier
            valid = inspect.signature(cls).parameters
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in valid.values())
            model_kwargs = dict(self.kwargs)
            feat_transform = model_kwargs.pop("feature_transformer", None) or model_kwargs.pop("transform", None)
            if not has_var_kw and (set(model_kwargs) - set(valid)):
                raise ValueError(
                    f"Unsupported estimator parameters: {sorted(set(model_kwargs)-set(valid))}"
                )
            params = {
                "verbose": 0,
                "random_seed": self.seed,
                "allow_writing_files": False,
            }
            params.update(model_kwargs)
            estimator = cls(**params)

            if inp.type in {"text", "text_template"}:
                transform = TfidfVectorizer(max_features=20000, ngram_range=(1, 2))
                x = inp.compose_text(df)
            elif inp.type in {"tabular", "features", "passthrough", "multimodal", "categorical"}:
                if feat_transform == "passthrough":
                    transform = "passthrough"
                elif feat_transform is not None:
                    transform = feat_transform
                else:
                    transform = NativeCategoricalTransformer()
                x = df[features]
            else:
                transform = StandardScaler()
                x = df[features]

            y = df[col].values
            if not reg and st.classes:
                le = LabelEncoder()
                le.fit(st.classes)
                y = le.transform(y)
                self.label_encoders[key] = le

            pipe = Pipeline([("transform", transform), ("clf", estimator)])
            pipe.fit(x, y)
            self.fitted_models[key] = (pipe, inp, features)
            self.estimator_metadata[key] = {
                "class": cls.__name__,
                "params": params,
                "features": features,
            }
        return self

    def predict(self, df, variant=None):
        return _predict_fitted_pipelines(df, self.fitted_models, self.label_encoders)

    def num_parameters(self):
        total = 0
        for key, (pipe, _, _) in self.fitted_models.items():
            clf = pipe.named_steps["clf"]
            n_trees = 0
            if hasattr(clf, "tree_count_"):
                n_trees = int(clf.tree_count_)
            elif hasattr(clf, "get_tree_count"):
                try:
                    n_trees = int(clf.get_tree_count())
                except Exception:
                    pass
            depth = getattr(clf, "get_param", lambda p, d=6: d)("depth") or 6
            total += int(n_trees * (2 ** int(depth)))
        return max(total, 1)


class RandomForestModel:
    """Built-in Random Forest wrapper for classification and regression on tabular/vectorized features."""

    NAMES = {
        "random_forest",
        "randomforest",
        "rf",
        "rf_classifier",
        "rf_regressor",
    }

    def __init__(self, task_spec, model_name="random_forest", **kwargs):
        clean_name = str(model_name).lower()
        if clean_name not in self.NAMES:
            raise ValueError(f"Unsupported Random Forest model name: {model_name}")
        self.task_spec = task_spec
        self.model_name = clean_name
        self.kwargs = kwargs
        self.fitted_models = {}
        self.label_encoders = {}
        self.estimator_metadata = {}
        self.seed = task_spec.resolve_seed()

    def fit(self, df, variant=None):
        from sklearn.preprocessing import LabelEncoder

        if variant not in self.task_spec.inputs_dict:
            raise ValueError("Random Forest requires an explicitly declared input variant")
        inp = self.task_spec.inputs_dict[variant]
        targets = {s.column or s.id for s in self.task_spec.subtasks.values()}
        targets.update(
            c
            for s in self.task_spec.subtasks.values()
            if s.column_prefix
            for c in df
            if c.startswith(s.column_prefix)
        )
        forbidden = targets | {
            self.task_spec.id_column,
            self.task_spec.group_column,
            "fold",
            "split",
            "input_variant",
            "partition",
            self.task_spec.data_config.get("partition_column"),
            self.task_spec.validation.split_column,
        }
        features = list(inp.source_columns)
        validate_model_features(features, df, forbidden, variant)

        for key, st in self.task_spec.subtasks.items():
            if st.task_type == "multilabel_classification":
                raise ValueError(
                    "Built-in multilabel training requires a task model plugin"
                )
            col = st.column or key
            reg = st.task_type in ("regression", "ranking")
            cls = RandomForestRegressor if reg else RandomForestClassifier
            valid = inspect.signature(cls).parameters
            model_kwargs = dict(self.kwargs)
            feat_transform = model_kwargs.pop("feature_transformer", None) or model_kwargs.pop("transform", None)
            if set(model_kwargs) - set(valid):
                raise ValueError(
                    f"Unsupported estimator parameters: {sorted(set(model_kwargs)-set(valid))}"
                )
            params = {"n_estimators": 100, "random_state": self.seed, "n_jobs": -1}
            params.update(model_kwargs)
            estimator = cls(**params)

            if inp.type in {"text", "text_template"}:
                transform = TfidfVectorizer(max_features=20000, ngram_range=(1, 2))
                x = inp.compose_text(df)
            elif inp.type in {"tabular", "features", "passthrough", "multimodal", "categorical"}:
                if feat_transform == "passthrough":
                    transform = "passthrough"
                elif feat_transform == "native":
                    transform = NativeCategoricalTransformer()
                elif feat_transform is not None:
                    transform = feat_transform
                else:
                    transform = RobustTabularTransformer()
                x = df[features]
            else:
                transform = StandardScaler()
                x = df[features]

            y = df[col].values
            if not reg and st.classes:
                le = LabelEncoder()
                le.fit(st.classes)
                y = le.transform(y)
                self.label_encoders[key] = le

            pipe = Pipeline([("transform", transform), ("clf", estimator)])
            pipe.fit(x, y)
            self.fitted_models[key] = (pipe, inp, features)
            self.estimator_metadata[key] = {
                "class": cls.__name__,
                "params": params,
                "features": features,
            }
        return self

    def predict(self, df, variant=None):
        return _predict_fitted_pipelines(df, self.fitted_models, self.label_encoders)

    def num_parameters(self):
        total = 0
        for key, (pipe, _, _) in self.fitted_models.items():
            clf = pipe.named_steps["clf"]
            n_trees = getattr(clf, "n_estimators", 100)
            max_depth = getattr(clf, "max_depth", None) or 10
            total += int(n_trees * (2 ** int(min(max_depth, 16))))
        return max(total, 1)


class DummyBaselineModel:
    """Fast, zero-overhead dummy estimator for testing, debugging, and rapid orchestration prototyping."""

    NAMES = {
        "dummy",
        "mock",
        "dummy_baseline",
        "dummy_classifier",
        "dummy_regressor",
    }

    def __init__(self, task_spec, model_name="dummy", **kwargs):
        self.task_spec = task_spec
        self.model_name = str(model_name).lower()
        self.kwargs = kwargs
        self.fitted_targets = {}
        self.estimator_metadata = {}
        self.seed = getattr(task_spec, "resolve_seed", lambda: 42)()

    def fit(self, df, variant=None):
        subtasks = getattr(self.task_spec, "subtasks", {})
        if not subtasks:
            target_col = (
                getattr(self.task_spec, "primary_target", None)
                or getattr(self.task_spec, "target_column", None)
                or (self.task_spec.metadata.get("task", {}).get("target_column") if hasattr(self.task_spec, "metadata") else None)
                or "target"
            )
            task_type = str(getattr(self.task_spec, "task_type", "")).lower()
            is_reg = any(r in task_type for r in ("regression", "ranking")) or (target_col in df and df[target_col].dtype.kind in "fc")
            if not is_reg:
                classes = sorted(df[target_col].dropna().unique().tolist()) if target_col in df else [0, 1]
                if not classes:
                    classes = [0, 1]
                self.fitted_targets[target_col] = {
                    "type": "clf",
                    "classes": classes,
                    "default": classes[0],
                }
            else:
                default_val = float(df[target_col].dropna().mean()) if (target_col in df and not df[target_col].dropna().empty) else 0.0
                self.fitted_targets[target_col] = {
                    "type": "reg",
                    "default": default_val,
                }
            self.estimator_metadata[target_col] = {
                "class": "DummyBaselineModel",
                "params": self.kwargs,
                "features": [],
            }
            return self

        for key, st in subtasks.items():
            col = getattr(st, "column", None) or key
            task_type = getattr(st, "task_type", "regression")
            is_reg = task_type in ("regression", "ranking")
            if not is_reg:
                classes = list(getattr(st, "classes", []) or [])
                if not classes and col in df:
                    try:
                        classes = sorted(df[col].dropna().unique().tolist())
                    except Exception:
                        classes = [0, 1]
                if not classes:
                    classes = [0, 1]
                self.fitted_targets[key] = {
                    "type": "clf",
                    "classes": classes,
                    "default": classes[0],
                }
            else:
                default_val = 0.0
                if col in df:
                    try:
                        s = pd.to_numeric(df[col], errors="coerce").dropna()
                        if not s.empty:
                            default_val = float(s.mean())
                    except Exception:
                        default_val = 0.0
                self.fitted_targets[key] = {
                    "type": "reg",
                    "default": default_val,
                }
            self.estimator_metadata[key] = {
                "class": "DummyBaselineModel",
                "params": self.kwargs,
                "features": [],
            }
        return self

    def predict(self, df, variant=None):
        n = len(df)
        result = {}
        for key, info in self.fitted_targets.items():
            if info["type"] == "clf":
                classes = info["classes"]
                k = len(classes)
                result[key] = np.array([info["default"]] * n)
                if k > 1:
                    proba = np.zeros((n, k), dtype=float)
                    proba[:, 0] = 0.6
                    proba[:, 1:] = 0.4 / (k - 1)
                    result[f"proba_{key}"] = proba
                    result[f"classes_{key}"] = list(classes)
            else:
                base = info["default"]
                result[key] = (
                    np.linspace(base, base + 0.01, n, dtype=float)
                    if n > 1
                    else np.full(n, base, dtype=float)
                )
        return result

    def num_parameters(self):
        return max(len(self.fitted_targets), 1)



class _VisionClassificationDataset:
    """Lazy image-path dataset for vision classification (PIL + torchvision)."""

    def __init__(self, paths, targets, label_to_idx, transform):
        self.paths = paths
        self.targets = targets
        self.label_to_idx = label_to_idx
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        from PIL import Image

        img = Image.open(self.paths[i]).convert("RGB")
        tensor = self.transform(img)
        if not self.label_to_idx:
            return tensor, 0
        key = str(self.targets[i])
        if key not in self.label_to_idx:
            raise KeyError(
                f"Target value {self.targets[i]!r} is not among the known classes "
                f"{sorted(self.label_to_idx)}"
            )
        return tensor, self.label_to_idx[key]


class TimmVisionModel:
    """Built-in image-classification backbone via timm (PyTorch).

    Fits one timm classification model per subtask on image-path columns
    resolved through the task spec's media handling (``resolve_media_paths``).
    The built-in contract is per-row classification; segmentation and detection
    outputs require a task model plugin. Torch and timm are imported lazily so
    ``import harness.models`` stays fast on the status hot path.
    """

    NAMES = {"vision", "timm", "cnn", "image_classifier"}

    # ImageNet normalization expected by timm pretrained backbones.
    _IMAGENET_MEAN = (0.485, 0.456, 0.406)
    _IMAGENET_STD = (0.229, 0.224, 0.225)

    def __init__(self, task_spec, model_name="vision", **kwargs):
        if not HAS_TORCH:
            raise ImportError(
                "PyTorch is not installed. Run `pip install '.[vision]'` to use "
                "the vision model family."
            )
        if not HAS_TIMM:
            raise ImportError(
                "timm is not installed. Run `pip install '.[vision]'` to use "
                "the vision model family."
            )
        clean_name = str(model_name).lower()
        if clean_name not in self.NAMES:
            raise ValueError(f"Unsupported vision model name: {model_name}")
        self.task_spec = task_spec
        self.model_name = clean_name
        self.kwargs = kwargs
        self.backbone = str(kwargs.get("backbone", "convnext_tiny"))
        self.img_size = int(kwargs.get("img_size", 224))
        self.epochs = int(kwargs.get("epochs", 5))
        self.batch_size = int(kwargs.get("batch_size", 32))
        self.lr = float(kwargs.get("lr", 1e-3))
        self.weight_decay = float(kwargs.get("weight_decay", 1e-5))
        self.pretrained = bool(kwargs.get("pretrained", True))
        self.augmentation = bool(kwargs.get("augmentation", True))
        self.device = kwargs.get("device", None)
        self.fitted_models = {}
        self.estimator_metadata = {}
        self.seed = task_spec.resolve_seed() if hasattr(task_spec, "resolve_seed") else 42

    def _resolve_device(self):
        import torch

        if self.device is not None:
            return torch.device(self.device)
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @staticmethod
    def _project_root():
        root = os.environ.get("HARNESS_PROJECT_ROOT")
        return Path(root) if root else Path.cwd()

    def _build_transforms(self):
        import torchvision.transforms as T

        normalize = T.Normalize(mean=self._IMAGENET_MEAN, std=self._IMAGENET_STD)
        if self.augmentation:
            train = T.Compose(
                [
                    T.RandomResizedCrop(self.img_size, scale=(0.7, 1.0)),
                    T.HorizontalFlip(p=0.5),
                    T.ToTensor(),
                    normalize,
                ]
            )
        else:
            train = T.Compose(
                [
                    T.Resize(self.img_size),
                    T.CenterCrop(self.img_size),
                    T.ToTensor(),
                    normalize,
                ]
            )
        val = T.Compose(
            [
                T.Resize(self.img_size),
                T.CenterCrop(self.img_size),
                T.ToTensor(),
                normalize,
            ]
        )
        return train, val

    def _resolve_image_paths(self, df, inp):
        paths = inp.resolve_media_paths(df, project_root=self._project_root())
        empty = [p for p in paths.tolist() if not p]
        if empty:
            raise ValueError(
                f"{len(empty)} row(s) have an empty/unresolvable image path. "
                "Check the image column and media_dir in the task spec."
            )
        return paths.tolist()

    def fit(self, df, variant=None):
        import random

        import timm
        import torch
        from torch.utils.data import DataLoader

        if variant not in self.task_spec.inputs_dict:
            raise ValueError("Vision model requires an explicitly declared input variant")
        inp = self.task_spec.inputs_dict[variant]
        if inp.type != "image":
            raise ValueError(
                f"Vision model requires an 'image' input variant, got '{inp.type}'. "
                "Declare an image input variant (image path column + media_dir) in the task spec."
            )
        image_paths = self._resolve_image_paths(df, inp)
        missing_files = [p for p in image_paths if not Path(p).exists()]
        if missing_files:
            raise FileNotFoundError(
                f"{len(missing_files)} image file(s) not found, e.g. {missing_files[:3]}"
            )

        random.seed(self.seed)
        torch.manual_seed(self.seed)
        np.random.seed(int(self.seed) % (2**32))
        device = self._resolve_device()
        train_tf, _ = self._build_transforms()

        for key, st in self.task_spec.subtasks.items():
            task_type = str(getattr(st, "task_type", "")).lower()
            if task_type in ("regression", "ranking", "multilabel_classification", "multilabel"):
                raise ValueError(
                    "Built-in vision model supports single-label classification subtasks only; "
                    f"subtask '{key}' is '{task_type}'. Use a task model plugin for "
                    "regression or multilabel targets."
                )
            col = getattr(st, "column", None) or key
            if col not in df:
                raise ValueError(f"Target column '{col}' not found in the training frame")
            classes = list(getattr(st, "classes", []) or [])
            if not classes:
                classes = sorted(df[col].dropna().unique().tolist(), key=str)
            if not classes:
                raise ValueError(f"Cannot determine classes for vision subtask '{key}'")
            label_to_idx = {str(c): i for i, c in enumerate(classes)}
            targets = df[col].tolist()
            dataset = _VisionClassificationDataset(image_paths, targets, label_to_idx, train_tf)
            loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True, num_workers=0)
            model = timm.create_model(
                self.backbone, num_classes=len(classes), pretrained=self.pretrained
            )
            model = model.to(device)
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=self.lr, weight_decay=self.weight_decay
            )
            criterion = torch.nn.CrossEntropyLoss()
            model.train()
            for _ in range(self.epochs):
                for images, labels in loader:
                    images = images.to(device)
                    labels = labels.to(device)
                    optimizer.zero_grad()
                    loss = criterion(model(images), labels)
                    loss.backward()
                    optimizer.step()
            self.fitted_models[key] = (model, classes)
            self.estimator_metadata[key] = {
                "class": "TimmVisionModel",
                "backbone": self.backbone,
                "num_classes": len(classes),
                "params": dict(self.kwargs),
                "features": list(inp.source_columns),
            }
        return self

    def predict(self, df, variant=None):
        import torch
        from torch.utils.data import DataLoader

        if variant not in self.task_spec.inputs_dict:
            raise ValueError("Vision model requires an explicitly declared input variant")
        inp = self.task_spec.inputs_dict[variant]
        image_paths = self._resolve_image_paths(df, inp)
        device = self._resolve_device()
        _, val_tf = self._build_transforms()
        result = {}
        for key, (model, classes) in self.fitted_models.items():
            dataset = _VisionClassificationDataset(image_paths, [0] * len(image_paths), {}, val_tf)
            loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False, num_workers=0)
            model.eval()
            proba_batches = []
            with torch.no_grad():
                for images, _ in loader:
                    images = images.to(device)
                    proba_batches.append(torch.softmax(model(images), dim=1).cpu().numpy())
            proba = (
                np.concatenate(proba_batches, axis=0)
                if proba_batches
                else np.zeros((0, len(classes)), dtype=float)
            )
            pred_idx = proba.argmax(axis=1)
            result[key] = np.array([classes[i] for i in pred_idx])
            result[f"proba_{key}"] = proba
            result[f"classes_{key}"] = list(classes)
        return result

    def num_parameters(self):
        total = 0
        for model, _ in self.fitted_models.values():
            total += sum(param.numel() for param in model.parameters())
        return max(total, 1)


def available_model_names() -> List[str]:
    """Names accepted by :func:`create_model` (the generic built-in registry).

    Task plugins can serve additional names via their ``build_model`` hook;
    the workspace-level union is assembled by ``ai-harness status``.
    """
    names: set = set()
    for cls in (
        DummyBaselineModel,
        GenericBaselineModel,
        LightGBMModel,
        XGBoostModel,
        CatBoostModel,
        RandomForestModel,
        TimmVisionModel,
    ):
        names.update(getattr(cls, "NAMES", ()))
    return sorted(names)


def create_model(task_spec, model_name="baseline", **kwargs):
    """Unified factory creating built-in models across linear, GBDT, and vision families."""
    name_clean = str(model_name).lower()
    if name_clean in DummyBaselineModel.NAMES:
        return DummyBaselineModel(task_spec, model_name, **kwargs)
    if name_clean in GenericBaselineModel.NAMES:
        return GenericBaselineModel(task_spec, model_name, **kwargs)
    if name_clean in LightGBMModel.NAMES:
        return LightGBMModel(task_spec, model_name, **kwargs)
    if name_clean in XGBoostModel.NAMES:
        return XGBoostModel(task_spec, model_name, **kwargs)
    if name_clean in CatBoostModel.NAMES:
        return CatBoostModel(task_spec, model_name, **kwargs)
    if name_clean in RandomForestModel.NAMES:
        return RandomForestModel(task_spec, model_name, **kwargs)
    if name_clean in TimmVisionModel.NAMES:
        return TimmVisionModel(task_spec, model_name, **kwargs)
    raise ValueError(
        f"Unsupported built-in model {model_name}; configure a plugin/factory"
    )
