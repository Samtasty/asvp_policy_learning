import numpy as np
import numpy as np
import json
import copy
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.multioutput import MultiOutputClassifier
from sklearn.neural_network import MLPClassifier

#
from environment.base import Environment


class tmc2007(Environment):
    """Parent class for Data"""

    def __init__(self, name, mode="quadratic", **kw):
        """Initializes the class

        Attributes:
            name (str): name of the dataset
            n_samples (int): number of samples
            start_mean (float): starting mean of the logging policy
            start_std (float): starting std of the logging policy
            start_sigma (float): starting parameter sigma of the logging policy
            start_mu (float): starting parameter mu of the logging policy
            mus (list): list of means of the potential group labels
            targets_sigma (float): variance of the potential group labels

        Note:
            Setup done in auxiliary private method
        """
        super(tmc2007, self).__init__(**kw)
        self.name = name
        
        self.l = 3
        self.start = 0
        self.mode = mode

        self.logging_scale = 0.5
        self.parameter_scale = 0.01

    def make_baselines_skylines(
        self,
        X_train,
        y_train,
        bonus: float = None,
        mlp=False,
        n_jobs=4,
        skip_skyline: bool = False,
    ):

        if mlp:
            base_clf = MLPClassifier(
                hidden_layer_sizes=(
                    500,
                    100,
                    40,
                    10,
                )
            )
            pistar = MultiOutputClassifier(base_clf, n_jobs=n_jobs)
        else:
            base_clf = LogisticRegressionCV(max_iter=10000, n_jobs=6)
            pistar = MultiOutputClassifier(base_clf, n_jobs=n_jobs)
        if skip_skyline:
            pistar = None
        else:
            try:
                pistar.fit(X_train, y_train)
            except ValueError as exc:
                base_clf = OneClassRobustLogisticRegression()
                pistar = MultiOutputClassifier(base_clf, n_jobs=n_jobs)
                pistar.fit(X_train, y_train)

        n_0 = int(len(X_train) * 0.05)
        # print('learning pi0 on', n_0, 'data points')
        X_0 = X_train[-n_0:, :]
        y_0 = y_train[-n_0:, :]
        pi0 = MultiOutputClassifier(OneClassRobustLogisticRegression(), n_jobs=n_jobs)
        pi0.fit(X_0, y_0)

        # making sure every class has non-zero proba and pi0 is not too good
        if bonus is None:
            bonus = 4
        for i in range(y_train.shape[1]):
            pi0.estimators_[i].coef_ = pi0.estimators_[i].coef_ + bonus

        return pi0, pistar



    def sample_contexts_targets(self, n_samples):
        X=self.X_train[self.start:self.start+n_samples]
        y=self.y_train[self.start:self.start+n_samples]

        return X,y



    def sample_losses(self, actions, contexts,targets):
        n = actions.shape[0]
        k=actions.shape[1]
        rewards = (1 - np.logical_xor(actions, targets)).sum(axis=1).reshape((n,1))

        return  k-rewards 
    




class OneClassRobustLogisticRegression(LogisticRegression):
    def fit(self, X, y, sample_weight=None):
        try:
            LogisticRegression.fit(self, X, y, sample_weight)
            return self
        except ValueError as exc:
            print("WARN: training set has only positive examples")
            self.coef_ = np.zeros(((1, X.shape[1])))
            return self

    def predict_proba(self, X):
        if len(self.classes_) == 1:
            return np.ones((X.shape[0], 2))
        return LogisticRegression.predict_proba(self, X)
    


