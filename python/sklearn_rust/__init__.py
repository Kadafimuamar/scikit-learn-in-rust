"""NumPy interface to the Rust core. No scikit-learn runtime dependency."""

import numpy as np

from . import _native, metrics
from ._base import _array, _Classifier, _Estimator, _Regressor, _Transformer
from .calibration import CalibratedClassifierCV
from .cluster import (
    AffinityPropagation, AgglomerativeClustering, Birch, BisectingKMeans, DBSCAN,
    FeatureAgglomeration, HDBSCAN, KMeans, MeanShift, MiniBatchKMeans, OPTICS,
    SpectralBiclustering, SpectralClustering, SpectralCoclustering,
)
from .compose import ColumnTransformer, TransformedTargetRegressor
from .covariance import (
    EllipticEnvelope, EmpiricalCovariance, GraphicalLasso, GraphicalLassoCV, LedoitWolf,
    MinCovDet, OAS, ShrunkCovariance,
)
from .cross_decomposition import CCA, PLSCanonical, PLSRegression, PLSSVD
from .decomposition import (
    DictionaryLearning, FactorAnalysis, FastICA, IncrementalPCA, KernelPCA, LatentDirichletAllocation,
    MiniBatchDictionaryLearning, MiniBatchNMF, MiniBatchSparsePCA, NMF, PCA, SparseCoder, SparsePCA,
    TruncatedSVD,
)
from .discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from .ensemble import (
    AdaBoostClassifier, AdaBoostRegressor, BaggingClassifier, BaggingRegressor,
    ExtraTreesClassifier, ExtraTreesRegressor, GradientBoostingClassifier,
    GradientBoostingRegressor, HistGradientBoostingClassifier, HistGradientBoostingRegressor,
    IsolationForest, RandomForestClassifier, RandomForestRegressor, RandomTreesEmbedding,
    StackingClassifier, StackingRegressor, VotingClassifier, VotingRegressor,
)
from .feature_extraction import (
    CountVectorizer, DictVectorizer, FeatureHasher, HashingVectorizer, PatchExtractor,
    TfidfTransformer, TfidfVectorizer,
)
from .feature_selection import (
    GenericUnivariateSelect, RFE, RFECV, SelectFdr, SelectFpr, SelectFromModel, SelectFwe,
    SelectKBest, SelectPercentile, SequentialFeatureSelector,
)
from .frozen import FrozenEstimator
from .gaussian_process import GaussianProcessClassifier, GaussianProcessRegressor
from .impute import IterativeImputer, KNNImputer, MissingIndicator, SimpleImputer
from .isotonic import IsotonicRegression
from .kernel_approximation import (
    AdditiveChi2Sampler, KernelCenterer, Nystroem, PolynomialCountSketch, RBFSampler, SkewedChi2Sampler,
)
from .kernel_ridge import KernelRidge
from .linear_model import (
    ARDRegression, BayesianRidge, ElasticNet, ElasticNetCV, GammaRegressor, HuberRegressor, Lars, LarsCV,
    Lasso, LassoCV, LassoLars, LassoLarsCV, LassoLarsIC, LinearRegression, LogisticRegression, LogisticRegressionCV,
    MultiTaskElasticNet, MultiTaskElasticNetCV, MultiTaskLasso, MultiTaskLassoCV,
    OrthogonalMatchingPursuit, OrthogonalMatchingPursuitCV, PoissonRegressor, QuantileRegressor, RANSACRegressor, Ridge,
    Perceptron, RidgeCV, RidgeClassifier, RidgeClassifierCV, SGDClassifier, SGDOneClassSVM,
    SGDRegressor, TheilSenRegressor, TweedieRegressor,
)
from .manifold import ClassicalMDS, Isomap, LocallyLinearEmbedding, MDS, SpectralEmbedding, TSNE
from .mixture import BayesianGaussianMixture, GaussianMixture
from .model_selection import (
    FixedThresholdClassifier, GridSearchCV, RandomizedSearchCV, TunedThresholdClassifierCV,
)
from .multiclass import OneVsOneClassifier, OneVsRestClassifier, OutputCodeClassifier
from .multioutput import (
    ClassifierChain, MultiOutputClassifier, MultiOutputRegressor, RegressorChain,
)
from .naive_bayes import BernoulliNB, CategoricalNB, ComplementNB, MultinomialNB
from .neighbors import (
    KernelDensity, KNeighborsClassifier, KNeighborsRegressor, KNeighborsTransformer,
    LocalOutlierFactor, NearestCentroid, NearestNeighbors, NeighborhoodComponentsAnalysis, RadiusNeighborsClassifier,
    RadiusNeighborsRegressor, RadiusNeighborsTransformer,
)
from .neural_network import BernoulliRBM, MLPClassifier, MLPRegressor
from .pipeline import FeatureUnion, Pipeline
from .preprocessing import (
    FunctionTransformer, KBinsDiscretizer, LabelBinarizer, LabelEncoder, MultiLabelBinarizer,
    OneHotEncoder, OrdinalEncoder, PolynomialFeatures, PowerTransformer, QuantileTransformer,
    SplineTransformer, TargetEncoder,
)
from .random_projection import GaussianRandomProjection, SparseRandomProjection
from .semi_supervised import LabelPropagation, LabelSpreading, SelfTrainingClassifier
from .svm import LinearSVC, LinearSVR, NuSVC, NuSVR, OneClassSVM, SVC, SVR
from .tree import DecisionTreeClassifier, DecisionTreeRegressor, ExtraTreeClassifier, ExtraTreeRegressor

__all__ = [
    "GaussianNB", "AffinityPropagation", "AgglomerativeClustering", "Birch", "BisectingKMeans",
    "DBSCAN", "FeatureAgglomeration", "HDBSCAN", "KMeans", "MeanShift", "MiniBatchKMeans", "OPTICS",
    "SpectralBiclustering", "SpectralClustering", "SpectralCoclustering", "SpectralEmbedding",
    "ClassicalMDS", "Isomap", "LocallyLinearEmbedding", "MDS", "TSNE",
    "KNeighborsClassifier", "KNeighborsRegressor",
    "KernelDensity", "LinearRegression", "NearestCentroid", "Ridge", "StandardScaler",
    "RidgeCV", "RidgeClassifier", "RidgeClassifierCV",
    "MaxAbsScaler", "MinMaxScaler", "RobustScaler", "PowerTransformer", "QuantileTransformer",
    "KBinsDiscretizer", "SplineTransformer", "TargetEncoder",
    "Binarizer", "Normalizer",
    "IterativeImputer", "KNNImputer", "MissingIndicator", "SimpleImputer", "VarianceThreshold",
    "GenericUnivariateSelect", "SelectFdr", "SelectFpr", "SelectFwe", "SelectKBest", "SelectPercentile",
    "DummyClassifier", "DummyRegressor",
    "CountVectorizer", "TfidfTransformer", "TfidfVectorizer",
    "BernoulliNB", "CategoricalNB", "ComplementNB", "MultinomialNB",
    "DictionaryLearning", "FactorAnalysis", "FastICA", "IncrementalPCA", "KernelPCA", "LatentDirichletAllocation",
    "MiniBatchNMF", "NMF", "PCA", "SparseCoder", "SparsePCA", "TruncatedSVD",
    "CCA", "PLSCanonical", "PLSRegression", "PLSSVD",
    "GaussianRandomProjection", "SparseRandomProjection",
    "ARDRegression", "BayesianRidge", "ElasticNet", "Lasso", "LogisticRegression", "LogisticRegressionCV",
    "ElasticNetCV", "LassoCV", "MultiTaskElasticNet", "MultiTaskElasticNetCV",
    "MultiTaskLasso", "MultiTaskLassoCV",
    "Lars", "LarsCV", "LassoLars", "LassoLarsCV", "LassoLarsIC",
    "OrthogonalMatchingPursuit", "OrthogonalMatchingPursuitCV",
    "GammaRegressor", "PoissonRegressor", "TweedieRegressor",
    "HuberRegressor", "QuantileRegressor", "RANSACRegressor", "TheilSenRegressor",
    "Perceptron", "SGDClassifier", "SGDOneClassSVM", "SGDRegressor",
    "DecisionTreeClassifier", "DecisionTreeRegressor", "ExtraTreeClassifier", "ExtraTreeRegressor",
    "RandomForestClassifier", "RandomForestRegressor", "ExtraTreesClassifier", "ExtraTreesRegressor",
    "GradientBoostingClassifier", "GradientBoostingRegressor",
    "NearestNeighbors", "RadiusNeighborsClassifier", "RadiusNeighborsRegressor",
    "LocalOutlierFactor", "KNeighborsTransformer", "RadiusNeighborsTransformer",
    "NeighborhoodComponentsAnalysis",
    "EmpiricalCovariance", "LedoitWolf", "OAS", "ShrunkCovariance",
    "GraphicalLasso", "GraphicalLassoCV",
    "MinCovDet", "EllipticEnvelope",
    "LinearDiscriminantAnalysis", "QuadraticDiscriminantAnalysis",
    "AdditiveChi2Sampler", "KernelCenterer", "PolynomialCountSketch", "RBFSampler",
    "SkewedChi2Sampler",
    "Nystroem", "KernelRidge",
    "LabelPropagation", "LabelSpreading", "SelfTrainingClassifier",
    "IsotonicRegression", "PolynomialFeatures", "FunctionTransformer", "FrozenEstimator",
    "LabelEncoder", "LabelBinarizer", "MultiLabelBinarizer", "OrdinalEncoder", "OneHotEncoder",
    "DictVectorizer", "FeatureHasher", "HashingVectorizer", "PatchExtractor",
    "MiniBatchDictionaryLearning", "MiniBatchSparsePCA",
    "StackingClassifier", "StackingRegressor", "VotingClassifier", "VotingRegressor",
    "HistGradientBoostingClassifier", "HistGradientBoostingRegressor", "IsolationForest",
    "RandomTreesEmbedding", "AdaBoostClassifier", "AdaBoostRegressor",
    "BaggingClassifier", "BaggingRegressor",
    "SVC", "SVR", "LinearSVC", "LinearSVR", "NuSVC", "NuSVR", "OneClassSVM",
    "GaussianMixture", "BayesianGaussianMixture",
    "GaussianProcessClassifier", "GaussianProcessRegressor",
    "MLPClassifier", "MLPRegressor", "BernoulliRBM",
    "Pipeline", "FeatureUnion", "ColumnTransformer", "TransformedTargetRegressor",
    "GridSearchCV", "RandomizedSearchCV", "FixedThresholdClassifier", "TunedThresholdClassifierCV",
    "CalibratedClassifierCV", "OneVsOneClassifier", "OneVsRestClassifier", "OutputCodeClassifier",
    "MultiOutputClassifier", "MultiOutputRegressor", "ClassifierChain", "RegressorChain",
    "RFE", "RFECV", "SelectFromModel", "SequentialFeatureSelector",
]


class VarianceThreshold(_Transformer):
    """Select columns above the training variance threshold."""
    _params = ("threshold",)

    def __init__(self, threshold=0.0):
        self.threshold = threshold

    def fit(self, X, y=None):
        x = _array(X)
        model = _native.Variance(x, self.threshold)
        self.variances_ = np.asarray(model.variances())
        return self._store(model, x)

    def get_support(self, indices=False):
        kept = np.asarray(self._fitted().indices(), dtype=np.intp)
        if indices:
            return kept
        mask = np.zeros(self.n_features_in_, dtype=bool)
        mask[kept] = True
        return mask


class _Stateless(_Transformer):
    def fit(self, X, y=None):
        x = _array(X)
        if x.ndim != 2 or not x.size or not np.isfinite(x).all():
            raise ValueError("Expected a nonempty finite feature matrix")
        return self._store(True, x)

    def transform(self, X):
        x = _array(X)
        if x.ndim != 2 or x.shape[1] != getattr(self, "n_features_in_", x.shape[1]):
            raise ValueError("Expected a matrix with matching feature count")
        return _native.row_transform(x, *self._settings())


class Binarizer(_Stateless):
    """Return one for values strictly greater than the threshold."""
    _params = ("threshold",)

    def __init__(self, *, threshold=0.0):
        self.threshold = threshold

    def _settings(self):
        return "binary", self.threshold


class Normalizer(_Stateless):
    """Normalize each row independently; leave zero rows unchanged."""
    _params = ("norm",)

    def __init__(self, norm="l2"):
        self.norm = norm

    def _settings(self):
        if self.norm not in ("l1", "l2", "max"):
            raise ValueError("norm must be 'l1', 'l2' or 'max'")
        return self.norm, 0.0


class StandardScaler(_Transformer):
    """Population standard deviation, with mergeable training statistics."""

    def _stats(self):
        self.n_samples_seen_ = self._model.count()
        self.mean_ = np.asarray(self._model.mean())
        self.scale_ = np.asarray(self._model.scale())
        self.var_ = np.asarray(self._model.variance())
        return self

    def fit(self, X, y=None):
        x = _array(X)
        return self._store(_native.Scale(x), x)._stats()

    def partial_fit(self, X, y=None):
        if not hasattr(self, "_model"):
            return self.fit(X)
        self._model.update(_array(X))
        return self._stats()

    def inverse_transform(self, X):
        return self._fitted().inverse_transform(_array(X))


class _ScaleFeatures(_Transformer):
    def fit(self, X, y=None):
        x = _array(X)
        self._store(_native.Scaler(x, self._kind), x)
        self._stats()
        return self

    def transform(self, X):
        return self._fitted().transform(_array(X), False)

    def inverse_transform(self, X):
        return self._fitted().transform(_array(X), True)


class _Extrema(_ScaleFeatures):
    def partial_fit(self, X, y=None):
        if not hasattr(self, "_model"):
            return self.fit(X)
        self._model.update(_array(X))
        self._stats()
        return self


class MinMaxScaler(_Extrema):
    """Scale to [0, 1] without clipping held-out rows."""
    _kind = "range"

    def _stats(self):
        self.data_min_, self.data_max_, self.scale_ = map(np.asarray, self._model.stats())
        self.data_range_ = self.data_max_ - self.data_min_
        self.min_ = -self.data_min_ * self.scale_


class MaxAbsScaler(_Extrema):
    """Scale columns while preserving zero."""
    _kind = "max_abs"

    def _stats(self):
        self.max_abs_, self.scale_ = map(np.asarray, self._model.stats())


class RobustScaler(_ScaleFeatures):
    """Center by the median and scale by the interquartile range."""
    _kind = "robust"

    def _stats(self):
        self.center_, self.scale_ = map(np.asarray, self._model.stats())


class DummyClassifier(_Classifier, _Estimator):
    """Predict the most frequent training label, reporting training priors."""

    def fit(self, X, y):
        x = _array(X)
        classes, codes = self._labels(y)
        model = _native.Prior(x, codes)
        self.classes_, self.class_prior_ = classes, np.asarray(model.priors())
        return self._store(model, x)

    def predict_proba(self, X):
        return self._fitted().probabilities(_array(X))


class DummyRegressor(_Regressor, _Estimator):
    """Constant prediction learned from the training targets."""
    _params = ("strategy",)

    def __init__(self, *, strategy="mean"):
        self.strategy = strategy

    def fit(self, X, y):
        x = _array(X)
        model = _native.Constant(x, _array(y), self.strategy)
        self.constant_ = np.array([[model.constant()]])
        return self._store(model, x)


class GaussianNB(_Classifier, _Estimator):
    """Gaussian naive Bayes. Supply all classes on the first partial_fit."""

    def fit(self, X, y):
        return self._start(X, y, np.unique(y))

    @staticmethod
    def _encode(y, classes):
        y = np.asarray(y)
        if y.ndim != 1 or not np.isin(y, classes).all():
            raise ValueError("Expected a vector of known labels")
        return np.searchsorted(classes, y).astype(np.uintp)

    def _start(self, X, y, classes):
        x = _array(X)
        model = _native.Bayes(x, self._encode(y, classes))
        self.classes_ = classes
        return self._store(model, x)

    def partial_fit(self, X, y, classes=None):
        if not hasattr(self, "_model"):
            if classes is None:
                raise ValueError("Supply classes for the first batch")
            return self._start(X, y, np.unique(classes))
        if classes is not None and not np.array_equal(np.unique(classes), self.classes_):
            raise ValueError("Classes cannot change during partial_fit")
        self._model.update(_array(X), self._encode(y, self.classes_))
        return self

    def predict_proba(self, X):
        probs = self._fitted().probabilities(_array(X))
        if probs.shape[1] == self.classes_.size:
            return probs
        out = np.zeros((len(probs), self.classes_.size))
        out[:, self._model.classes()] = probs
        return out

    def predict(self, X):
        indices = self.predict_proba(X).argmax(axis=1)
        return self.classes_[indices]
