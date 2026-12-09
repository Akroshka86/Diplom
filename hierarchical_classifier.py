"""Share observations across contour families and their pitch registers."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.dummy import DummyClassifier
from prosody_marks import REGISTERED


class HierarchicalClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, estimator, balance=False):
        self.estimator = estimator
        self.balance = balance

    def _fit(self, x, y):
        estimator = clone(self.estimator) if len(set(y)) > 1 else DummyClassifier()
        weights = None
        if self.balance:
            counts = {c:sum(y == c) for c in set(y)}
            weights = np.array([min(4., np.sqrt(len(y)/(len(counts)*counts[c]))) for c in y])
        return estimator.fit(x,y,sample_weight=weights)

    def fit(self, x, y):
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        families = np.array([c[0] if c in REGISTERED else c for c in y])
        self.family_ = self._fit(x, families)
        registered = np.array([c in REGISTERED for c in y])
        self.register_ = self._fit(x[registered], np.array([c[1] for c in y[registered]]))
        return self

    def predict_proba(self, x):
        family = self.family_.predict_proba(x)
        register = self.register_.predict_proba(x)
        fi = {c:i for i,c in enumerate(self.family_.classes_)}
        ri = {c:i for i,c in enumerate(self.register_.classes_)}
        probabilities = np.column_stack([
            family[:,fi[c[0]]]*register[:,ri[c[1]]] if c in REGISTERED else family[:,fi[c]]
            for c in self.classes_])
        return probabilities/probabilities.sum(axis=1,keepdims=True)

    def predict(self, x):
        return self.classes_[self.predict_proba(x).argmax(axis=1)]
