"""Feature-wise transforms with Rust fitting and inference."""
import numbers
import numpy as np

from . import _native
from ._base import _array, _features, _integer, _seed, _Transformer, _unpack


def _names(model, input_features):
    model._fitted()
    if input_features is None:
        input_features = [f"x{i}" for i in range(model.n_features_in_)]
    names = np.asarray(input_features, dtype=object)
    if names.shape != (model.n_features_in_,):
        raise ValueError("Expected one name per input feature")
    return names


class _Marginals(_Transformer):
    def _finish(self, x, model):
        self.__dict__.update(model.attributes())
        return self._store(model, x)

    def _apply(self, X, inverse):
        out = _unpack(self._fitted().transform(_features(X), inverse))
        if not self.copy and isinstance(X, np.ndarray) and X.dtype.kind == "f" and X.flags.writeable:
            X[...] = out
            return X
        return out

    def transform(self, X):
        return self._apply(X, False)

    def inverse_transform(self, X):
        return self._apply(X, True)

    def get_feature_names_out(self, input_features=None):
        return _names(self, input_features)


class QuantileTransformer(_Marginals):
    """Learn empirical ranks and map them to a uniform or Gaussian marginal."""
    _sparse_input = True
    _allow_nan = True
    _params = ("n_quantiles", "output_distribution", "ignore_implicit_zeros",
               "subsample", "random_state", "copy")

    def __init__(self, *, n_quantiles=1000, output_distribution="uniform",
                 ignore_implicit_zeros=False, subsample=10_000, random_state=None, copy=True):
        self.n_quantiles, self.output_distribution = n_quantiles, output_distribution
        self.ignore_implicit_zeros, self.subsample = ignore_implicit_zeros, subsample
        self.random_state, self.copy = random_state, copy

    def fit(self, X, y=None, sample_weight=None):
        x = _features(X)
        size = None if self.subsample is None else _integer(self.subsample, "subsample", 1)
        settings = (_integer(self.n_quantiles, "n_quantiles", 1), self.output_distribution,
                    self.ignore_implicit_zeros, size, _seed(self.random_state))
        weight = None if sample_weight is None else _array(sample_weight)
        return self._finish(x, _native.Marginals.quantile(x, settings, weight))

    def fit_transform(self, X, y=None, sample_weight=None):
        return self.fit(X, y, sample_weight).transform(X)


class PowerTransformer(_Marginals):
    """Fit Yeo-Johnson or Box-Cox exponents by profile likelihood."""
    _allow_nan = True
    _params = ("method", "standardize", "copy")

    def __init__(self, method="yeo-johnson", *, standardize=True, copy=True):
        self.method, self.standardize, self.copy = method, standardize, copy

    def fit(self, X, y=None):
        x = _features(X)
        return self._finish(x, _native.Marginals.power(x, self.method, self.standardize))


def _dtype(x, dtype=None):
    if dtype is None:
        return np.float32 if getattr(x, "dtype", None) == np.float32 else np.float64
    if dtype not in (np.float32, np.float64):
        raise ValueError("Expected float32 or float64")
    return dtype


class _Expansion(_Transformer):
    def fit_transform(self, X, y=None, sample_weight=None):
        return self.fit(X, y, sample_weight).transform(X)


class KBinsDiscretizer(_Expansion):
    """Discretize each column, returning sparse indicators by default."""
    _params = ("n_bins", "encode", "strategy", "quantile_method", "dtype",
               "subsample", "random_state")

    def __init__(self, n_bins=5, *, encode="onehot", strategy="quantile",
                 quantile_method="averaged_inverted_cdf", dtype=None,
                 subsample=200_000, random_state=None):
        self.n_bins, self.encode, self.strategy = n_bins, encode, strategy
        self.quantile_method, self.dtype = quantile_method, dtype
        self.subsample, self.random_state = subsample, random_state

    def fit(self, X, y=None, sample_weight=None):
        if self.encode not in ("ordinal", "onehot", "onehot-dense"):
            raise ValueError("Unknown bin encoding")
        _dtype(X, self.dtype)
        x = _features(X)
        counts = [self.n_bins] * x.shape[1] if np.isscalar(self.n_bins) else self.n_bins
        counts = [_integer(k, "n_bins", 2) for k in counts]
        size = None if self.subsample is None else _integer(self.subsample, "subsample", 1)
        settings = (self.strategy, self.quantile_method, self.encode == "ordinal",
                    size, _seed(self.random_state))
        weight = None if sample_weight is None else _array(sample_weight)
        model = _native.Expansion.bins(x, counts, settings, weight)
        edges = model.grids()
        self.bin_edges_ = np.empty(len(edges), dtype=object)
        self.bin_edges_[:] = edges
        self.n_bins_ = np.asarray([len(e) - 1 for e in edges])
        return self._store(model, x)

    def transform(self, X):
        z = _unpack(self._fitted().transform(_features(X), self.encode == "onehot"))
        return z.astype(_dtype(X, self.dtype), copy=False)

    def inverse_transform(self, X):
        return self._fitted().inverse(_features(X)).astype(_dtype(X), copy=False)

    def get_feature_names_out(self, input_features=None):
        names = _names(self, input_features)
        if self.encode == "ordinal":
            return names
        return np.asarray([f"{name}_{j}.0" for name, k in zip(names, self.n_bins_)
                           for j in range(k)], dtype=object)


class SplineTransformer(_Expansion):
    """Local B-spline features. ``knots_`` contains the extended knot vectors."""
    _params = ("n_knots", "degree", "knots", "extrapolation", "include_bias",
               "order", "handle_missing", "sparse_output")

    def __init__(self, n_knots=5, degree=3, *, knots="uniform", extrapolation="constant",
                 include_bias=True, order="C", handle_missing="error", sparse_output=False):
        self.n_knots, self.degree, self.knots = n_knots, degree, knots
        self.extrapolation, self.include_bias = extrapolation, include_bias
        self.order, self.handle_missing, self.sparse_output = order, handle_missing, sparse_output

    def fit(self, X, y=None, sample_weight=None):
        if self.order not in ("C", "F") or self.handle_missing not in ("error", "zeros"):
            raise ValueError("Invalid spline output order or missing-value policy")
        x = _features(X)
        knots = None if isinstance(self.knots, str) else _array(self.knots)
        settings = (_integer(self.n_knots, "n_knots", 2), _integer(self.degree, "degree", 0),
                    self.knots if knots is None else "explicit", self.extrapolation,
                    self.include_bias, self.handle_missing == "zeros")
        weight = None if sample_weight is None else _array(sample_weight)
        model = _native.Expansion.splines(x, settings, knots, weight)
        self.knots_, self.n_features_out_ = model.grids(), model.width()
        return self._store(model, x)

    def transform(self, X):
        z = _unpack(self._fitted().transform(_features(X), self.sparse_output))
        if self.sparse_output:
            return z.astype(_dtype(X), copy=False)
        return np.asarray(z, dtype=_dtype(X), order=self.order)

    def get_feature_names_out(self, input_features=None):
        names = _names(self, input_features)
        width = self.n_features_out_ // len(names)
        return np.asarray([f"{name}_sp_{j}" for name in names for j in range(width)], dtype=object)


def _category_key(value):
    return np.nan if isinstance(value, (float, np.floating)) and np.isnan(value) else value


def _wide_ids(values):
    # Include the endpoints: a query of 2**53 + 1 must not match a learned
    # 2**53 just because both round to the same double.
    return (values.dtype.kind in "iu" and values.itemsize >= 8 and values.size > 0
            and (int(values.max()) >= 2**53 or int(values.min()) <= -(2**53)))


def _category_codes(x, lookups):
    if x.ndim != 2 or x.shape[1] != len(lookups):
        raise ValueError("Expected one column per vocabulary")
    out = np.empty(x.shape, dtype=np.float64)
    for j, table in enumerate(lookups):
        out[:, j] = [table.get(_category_key(v), -1) for v in x[:, j]]
    return out


def _vocabulary(x, categories):
    """Map Python objects to numeric category IDs for the Rust encoder."""
    if x.ndim != 2:
        raise ValueError("Expected a two-dimensional array")
    if isinstance(categories, str):
        if categories != "auto":
            raise ValueError("Expected 'auto' or one vocabulary per feature")
        categories = []
        for column in x.T:
            values = {_category_key(v) for v in column}
            keys = sorted(v for v in values if v is not None and v is not np.nan)
            categories.append(keys + [v for v in (None, np.nan) if v in values])
    vocab = [np.asarray(col, dtype=object) for col in categories]
    tables = [{_category_key(v): i for i, v in enumerate(col)} for col in vocab]
    if any(len(table) != len(col) for table, col in zip(tables, vocab)):
        raise ValueError("Duplicate category")
    return vocab, tables


def _fold_assignments(splits, n):
    """Convert complementary validation splits to one fold ID per row."""
    ids = np.full(n, -1, dtype=np.intp)
    rows = np.arange(n)
    for f, (train, test) in enumerate(splits):
        train, test = rows[train], rows[test]
        if (not len(test) or (ids[test] != -1).any()
                or not np.array_equal(np.sort(np.r_[train, test]), rows)):
            raise ValueError("Expected complementary splits with disjoint validation rows")
        ids[test] = f
    if (ids < 0).any():
        raise ValueError("Validation folds must cover every row")
    return ids.astype(np.uintp)


class TargetEncoder(_Transformer):
    """Use cross-fitted category averages for training, full-data averages for prediction."""
    _allow_nan = True
    _requires_y = True
    _params = ("categories", "target_type", "smooth", "cv", "shuffle", "random_state")

    def __init__(self, categories="auto", target_type="auto", smooth="auto", cv=5,
                 shuffle="deprecated", random_state="deprecated"):
        self.categories, self.target_type, self.smooth = categories, target_type, smooth
        self.cv, self.shuffle, self.random_state = cv, shuffle, random_state

    def _fit(self, X, y, training, groups=None):
        raw = np.asarray(X) if hasattr(X, "dtype") else np.asarray(X, dtype=object)
        vocab = tables = categories = None
        # Send compact codes, not rounded identifiers, through the f64
        # binding. Keep the ordinary numeric path for small integer IDs.
        explicit = not isinstance(self.categories, str)
        wide = _wide_ids(raw) or (explicit and raw.dtype.kind in "iu"
                                  and any(_wide_ids(np.asarray(v)) for v in self.categories))
        if raw.dtype.kind in "biuf" and not wide:
            x = _array(raw)
            if np.isinf(x).any():
                raise ValueError("Infinite category")
            if explicit:
                categories = [_array(v).tolist() for v in self.categories]
            elif self.categories != "auto":
                raise ValueError("Unknown vocabulary option")
        else:
            objects = np.asarray(raw, dtype=object)
            vocab, tables = _vocabulary(objects, self.categories)
            if wide:
                if any(np.any(v[:-1] >= v[1:]) for v in vocab):
                    raise ValueError("Expected a sorted, distinct vocabulary per feature")
                if not explicit:
                    vocab = [v.astype(raw.dtype) for v in vocab]
            x = _category_codes(objects, tables)
            categories = [list(range(len(v))) for v in vocab]
        labels = np.asarray(y)
        if labels.ndim != 1:
            raise ValueError("Expected one target per row")
        classes = None
        # A Python list crossing i64::MAX can infer float64 before we ever
        # see a uint64 array. Recover integer keys from the original list.
        if (self.target_type != "continuous" and not hasattr(y, "dtype")
                and labels.dtype.kind == "f" and labels.size and labels.max() >= 2**63
                and all(isinstance(v, numbers.Integral) for v in y)):
            labels = np.asarray(y, dtype=object)
        if self.target_type != "continuous" and (labels.dtype.kind not in "biuf" or _wide_ids(labels)):
            classes, labels = np.unique(labels, return_inverse=True)
        shuffle = True if self.shuffle == "deprecated" else self.shuffle
        seed = None if self.random_state == "deprecated" else self.random_state
        smooth = None if self.smooth == "auto" else float(self.smooth)
        folds = None
        cv = 5 if self.cv is None else self.cv
        if isinstance(cv, numbers.Integral) and groups is None:
            cv = _integer(cv, "cv", 2)
        else:
            from .model_selection import _cv_splits
            if training:
                folds = _fold_assignments(_cv_splits(cv, raw, y, groups=groups), len(raw))
            cv = 2
        settings = (self.target_type, smooth, cv, shuffle, _seed(seed), training)
        model, z = _native.TargetMeans.fit(x, _array(labels), settings, categories, folds)
        self.__dict__.update(model.attributes())
        self._lookups = tables
        if vocab is not None:
            self.categories_ = vocab
        if classes is not None:
            self.classes_ = classes
        elif self.classes_ is not None:
            self.classes_ = self.classes_.astype(labels.dtype, copy=False)
        self._store(model, x)
        return z

    def fit(self, X, y):
        self._fit(X, y, False)
        return self

    def fit_transform(self, X, y, *, groups=None):
        return self._fit(X, y, True, groups)

    def transform(self, X):
        model = self._fitted()
        if self._lookups is not None:
            return model.transform(_category_codes(np.asarray(X, dtype=object), self._lookups))
        return model.transform(_array(X))

    def get_feature_names_out(self, input_features=None):
        names = _names(self, input_features)
        if self.target_type_ != "multiclass":
            return names
        return np.asarray([f"{name}_{c}" for name in names for c in self.classes_], dtype=object)


class PolynomialFeatures(_Transformer):
    """Generate polynomial and interaction features."""
    _sparse_input = True
    _params = ("degree", "interaction_only", "include_bias")

    def __init__(self, degree=2, *, interaction_only=False, include_bias=True):
        self.degree = degree
        self.interaction_only = interaction_only
        self.include_bias = include_bias

    def fit(self, X, y=None):
        x = _features(X)
        if isinstance(self.degree, tuple):
            min_deg, max_deg = int(self.degree[0]), int(self.degree[1])
        else:
            min_deg, max_deg = 0, int(self.degree)
        model = _native.Poly(x, max_deg, min_deg, bool(self.interaction_only), bool(self.include_bias))
        self.n_output_features_ = model.n_features_out()
        self.powers_ = model.powers()
        return self._store(model, x)

    def transform(self, X):
        from scipy.sparse import issparse
        sparse = issparse(X)
        return _unpack(self._fitted().transform(_features(X), sparse))


def _to_seq_list(y):
    arr = np.asarray(y)
    if arr.ndim != 1:
        raise ValueError("Expected 1D array")
    return arr.tolist(), arr.dtype


def _to_table_list(X):
    if isinstance(X, np.ndarray):
        if X.ndim != 2:
            raise ValueError("Expected 2D array")
        return X.tolist(), X.dtype
    rows = [list(r) for r in X]
    if not rows or not rows[0]:
        raise ValueError("Expected non-empty 2D array")
    return rows, np.dtype(object)


class LabelEncoder(_Transformer):
    """Encode target labels with value between 0 and n_classes-1."""
    def fit(self, y):
        seq, dtype = _to_seq_list(y)
        model = _native.LabelEnc(seq)
        self._dtype = dtype
        self.classes_ = np.asarray(model.classes(), dtype=dtype)
        self._model = model
        return self

    def transform(self, y):
        seq, _ = _to_seq_list(y)
        return self._fitted().transform(seq).astype(np.intp)

    def fit_transform(self, y):
        return self.fit(y).transform(y)

    def inverse_transform(self, y):
        codes = np.asarray(y, dtype=np.uintp)
        out = self._fitted().inverse(codes)
        return np.asarray(out, dtype=self.classes_.dtype)


class LabelBinarizer(_Transformer):
    """Binarize labels in a one-vs-all fashion."""
    _params = ("neg_label", "pos_label", "sparse_output")

    def __init__(self, *, neg_label=0, pos_label=1, sparse_output=False):
        self.neg_label = neg_label
        self.pos_label = pos_label
        self.sparse_output = sparse_output

    def fit(self, y):
        seq, dtype = _to_seq_list(y)
        model = _native.LabelBin(seq, float(self.neg_label), float(self.pos_label))
        self.classes_ = np.asarray(model.classes(), dtype=dtype if dtype.kind in "iuSU" else None)
        self.y_type_ = "binary" if len(self.classes_) <= 2 else "multiclass"
        self.sparse_input_ = False
        self._model = model
        return self

    def transform(self, y):
        seq, _ = _to_seq_list(y)
        return _unpack(self._fitted().transform(seq, bool(self.sparse_output)))

    def fit_transform(self, y):
        return self.fit(y).transform(y)

    def inverse_transform(self, Y, threshold=None):
        arr = _array(Y)
        if arr.ndim == 1:
            arr = arr[:, None]
        out = self._fitted().inverse(arr, None if threshold is None else float(threshold))
        return np.asarray(out, dtype=self.classes_.dtype)


class MultiLabelBinarizer(_Transformer):
    """Transform between iterable of iterables and a multilabel format."""
    _params = ("sparse_output",)

    def __init__(self, *, sparse_output=False):
        self.sparse_output = sparse_output

    def fit(self, y):
        rows = [list(r) for r in y]
        model = _native.MultiLabelBin(rows)
        self.classes_ = np.asarray(model.classes())
        self._model = model
        return self

    def transform(self, y):
        rows = [list(r) for r in y]
        return _unpack(self._fitted().transform(rows, bool(self.sparse_output)))

    def fit_transform(self, y):
        return self.fit(y).transform(y)

    def inverse_transform(self, yt):
        return [tuple(r) for r in self._fitted().inverse(_features(yt))]


def _ordinal_table(X, *, numeric=True):
    # A typed matrix can cross the boundary without a Python object per
    # entry. Keep 64-bit integers on the exact mixed-category path.
    if numeric and isinstance(X, np.ndarray) and (
        X.dtype.kind == "f" and X.itemsize <= 8 or X.dtype.kind in "biu" and X.itemsize <= 4
    ):
        if X.ndim != 2:
            raise ValueError("Expected 2D array")
        return _array(X), X.dtype
    return _to_table_list(X)


class OrdinalEncoder(_Transformer):
    """Encode each column separately, preserving observed NaNs by default.

    A NaN first seen at transform time follows the unknown-category policy.
    A learned None is an ordinary category, distinct from NaN.
    """
    _allow_nan = True
    _params = ("dtype", "handle_unknown", "unknown_value", "encoded_missing_value")

    def __init__(self, *, dtype=np.float64, handle_unknown="error", unknown_value=None,
                 encoded_missing_value=np.nan):
        self.dtype = dtype
        self.handle_unknown = handle_unknown
        self.unknown_value = unknown_value
        self.encoded_missing_value = encoded_missing_value

    @staticmethod
    def _code(value, name):
        if isinstance(value, numbers.Integral) and not isinstance(value, bool):
            return float(value)
        if isinstance(value, (float, np.floating)) and np.isnan(value):
            return np.nan
        raise ValueError(f"{name} must be an integer or np.nan")

    def fit(self, X, y=None):
        if self.handle_unknown not in ("error", "use_encoded_value"):
            raise ValueError("handle_unknown must be 'error' or 'use_encoded_value'")
        output = np.dtype(self.dtype)
        if output.kind not in "iuf":
            raise ValueError("Expected a numeric output dtype")
        missing = self._code(self.encoded_missing_value, "encoded_missing_value")
        if self.handle_unknown == "use_encoded_value":
            unk = self._code(self.unknown_value, "unknown_value")
            if np.isnan(unk) and output.kind != "f":
                raise ValueError("unknown_value=np.nan requires a floating dtype")
        else:
            if self.unknown_value is not None:
                raise ValueError("unknown_value should be None when handle_unknown='error'")
            unk = None
        table, dtype = _ordinal_table(X)
        model = _native.OrdinalEnc(table, unk, missing)
        if output.kind != "f" and np.isnan(missing) and model.has_missing():
            raise ValueError("Set encoded_missing_value to an integer or use a floating dtype")
        # Preserve mixed Python values (including None) and the exact NumPy
        # dtype of typed arrays. Numeric list inputs infer their numeric type.
        values = model.categories()
        if not isinstance(X, np.ndarray):
            inferred = np.result_type(*(np.asarray(c).dtype for c in values))
            if inferred.kind in "biu" or (inferred.kind == "f" and all(
                not isinstance(v, int) or abs(v) <= 2**53 for col in values for v in col
            )):
                dtype = inferred
        categories = [np.asarray(c, dtype=dtype) for c in values]
        self.categories_, self.n_features_in_ = categories, len(categories)
        self._numeric = isinstance(table, np.ndarray)
        self._dtype, self._model = dtype, model
        return self

    def transform(self, X):
        model = self._fitted()
        table, _ = _ordinal_table(X, numeric=self._numeric)
        return model.transform(table).astype(self.dtype, copy=False)

    def inverse_transform(self, X):
        out = self._fitted().inverse(_array(X))
        return np.asarray(out, dtype=object if self.handle_unknown == "use_encoded_value" else self._dtype)

    def get_feature_names_out(self, input_features=None):
        return _names(self, input_features)


class OneHotEncoder(_Transformer):
    """Encode categorical features as a one-hot numeric array."""
    _allow_nan = True
    _params = ("drop", "sparse_output", "handle_unknown")

    def __init__(self, *, drop=None, sparse_output=True, handle_unknown="error"):
        self.drop = drop
        self.sparse_output = sparse_output
        self.handle_unknown = handle_unknown

    def fit(self, X, y=None):
        table, dtype = _to_table_list(X)
        ignore = self.handle_unknown == "ignore"
        if self.handle_unknown not in ("error", "ignore"):
            raise ValueError("handle_unknown must be 'error' or 'ignore'")
        model = _native.OneHotEnc(table, self.drop, ignore)
        self.categories_ = [np.asarray(c, dtype=dtype if dtype.kind in "iuSU" else None) for c in model.categories()]
        self._model = model
        self.n_features_in_ = len(self.categories_)
        return self

    def transform(self, X):
        table, _ = _to_table_list(X)
        return _unpack(self._fitted().transform(table, bool(self.sparse_output)))

    def inverse_transform(self, X):
        return np.asarray(self._fitted().inverse(_features(X)), dtype=object)


class FunctionTransformer(_Transformer):
    """Constructs a transformer from an arbitrary callable."""
    _sparse_input = True
    _params = ("func", "inverse_func", "validate")

    def __init__(self, func=None, inverse_func=None, *, validate=False):
        self.func = func
        self.inverse_func = inverse_func
        self.validate = validate

    def fit(self, X, y=None):
        if self.validate:
            x = _array(X)
            self.n_features_in_ = x.shape[1]
        elif hasattr(X, "shape") and len(X.shape) == 2:
            self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        x = _array(X) if self.validate else X
        return x if self.func is None else self.func(x)

    def inverse_transform(self, X):
        x = _array(X) if self.validate else X
        return x if self.inverse_func is None else self.inverse_func(x)
