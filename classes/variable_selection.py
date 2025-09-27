import random
from random import shuffle
import pandas as pd
import itertools
import time
import numpy as np
import statsmodels.api as sm
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, KFold, cross_val_score

import warnings
warnings.filterwarnings("ignore")

class Feature_selection:
    """
    Feature selection without using sklearn tools, it's made to offer a transparent version of the features selection tools.
    """
    def __init__(self):
        self.backward_results = pd.DataFrame(columns=["model", "number_of_variables", "selected_featured", "metric", "score"])
        return
    
    def processSubset(self, model, metric, X, y, y_type, metric_type, feature_set, nb_folds, shuffle, random_state, fold_method):

        """
        Evaluate a model on a given subset of features using cross-validation.

        This function fits the provided model on the specified feature subset,
        performs cross-validation (K-fold or stratified K-fold depending on 
        the target type), and computes the average performance metric.

        Parameters
        ----------
        model : sklearn-like estimator
            The model implementing `fit` and `predict` (and `predict_proba` if
            metric_type="probability").
        metric : callable
            A scoring function to evaluate predictions. Must accept `(y_true, y_pred)`
            if metric_type="error", or `(X, y_true, y_pred_proba)` if metric_type="probability".
        X : pandas.DataFrame
            Feature matrix.
        y : pandas.Series
            Target vector.
        y_type : {"continuous", "categorical"}
            Type of the target variable. Determines the type of CV split.
        metric_type : {"error", "probability"}
            Indicates whether the metric is an error function or a probability-based
            function.
        feature_set : list of str
            List of feature names to include in the model.
        nb_folds : int
            Number of folds for cross-validation.
        shuffle : bool
            Whether to shuffle samples before splitting.
        random_state : int or None
            Random seed for reproducibility (only relevant if shuffle=True).
        fold_method : {"block-partitioning", "random"}
            How to split data into folds.

        Returns
        -------
        dict
            Dictionary containing:
            - "model": trained model on the last fold
            - "number_of_variables": number of features in the subset
            - "selected_featured": list of feature names
            - "metric": metric name
            - "score": average CV score
        """

        features = list(feature_set)

        if y_type == "continuous":
            cv = cross_validation()
            cv.stratified_kfold(nb_folds,X,y,shuffle=shuffle,random_state=random_state,fold_method=fold_method)
        elif y_type == "categorical":
            cv = cross_validation()
            cv.k_fold(nb_folds,X,y,shuffle=shuffle,random_state=random_state,fold_method=fold_method)

        scores = []
        for train_index, test_index in cv.folds:
            X_train, X_test = X.iloc[train_index], X.iloc[test_index]
            y_train, y_test = y.iloc[train_index], y.iloc[test_index]

            p_model = model.fit(X_train[features], y_train)

            if metric_type == "error":
                y_pred = p_model.predict(X_test[features])
                scores.append(metric(y_test, y_pred))
            elif metric_type == "probability":
                prob = p_model.predict_proba(X_train[features])
                scores.append(metric(X_train, y_train, prob))

        return {
            "model": p_model,
            "number_of_variables": len(features),
            "selected_featured": features,
            "metric": metric.__name__ if hasattr(metric, "__name__") else str(metric),
            "score": sum(scores) / len(scores)
        }
    
    def backward(self, model, metrics, X, y, y_type="continuous", metrics_goal="min", metrics_type="error",
                  nb_folds=10, shuffle=False, random_state=None, fold_method="block-partitioning"):

        """
        Perform backward feature elimination.

        Starting from the full set of features, iteratively removes one feature at a time,
        evaluating model performance at each step using cross-validation. 
        At each iteration, the best-performing subset (based on the metric goal) 
        is kept for the next round until only one feature remains.

        Parameters
        ----------
        model : sklearn-like estimator
            The model to fit on subsets of features.
        metrics : callable or list of callables
            Scoring function(s) to evaluate the model.
        X : pandas.DataFrame
            Feature matrix.
        y : pandas.Series or pandas.DataFrame
            Target variable. If DataFrame, must have exactly one column.
        y_type : {"continuous", "categorical"}, default="continuous"
            Type of the target variable. Determines type of CV split.
        metrics_goal : {"min", "max"} or list of {"min", "max"}, default="min"
            Whether each metric should be minimized or maximized.
        metrics_type : {"error", "probability"} or list, default="error"
            Type of metric(s).
        nb_folds : int, default=10
            Number of folds for cross-validation.
        shuffle : bool, default=False
            Whether to shuffle samples before splitting.
        random_state : int or None, default=None
            Random seed for reproducibility.
        fold_method : {"block-partitioning", "random"}, default="block-partitioning"
            How to split data into folds.

        Returns
        -------
        pandas.DataFrame
            A record of the selected feature subsets and their evaluation results
            at each iteration.

        Example
        -------
        # Single metric (maximize accuracy)
        results = selector.backward(model=LogisticRegression(),metrics=accuracy_score,X=X,y=y,
                                    y_type="categorical",metrics_goal="max",metrics_type="error",
                                    nb_folds=5,shuffle=True,random_state=42)
        # Two metrics 
        results = selector.backward(model=LogisticRegression(),metrics=[accuracy_score,BIC],X=X,y=y,
                                    y_type="categorical",metrics_goal=["max","min],metrics_type=["error","likelihood"],
                                    nb_folds=5)
        """
        
        assert isinstance(X, pd.Series) or isinstance(X, pd.DataFrame), \
            "X must be pandas.Series or pandas.DataFrames."
        assert (isinstance(y, pd.Series) or (isinstance(y, pd.DataFrame) and y.shape[1] == 1)), \
            "y must be pandas.Series or single-column pandas.DataFrames."
        
        if isinstance(metrics, (list, tuple)):
            assert isinstance(metrics_goal, (list, tuple)) and isinstance(metrics_type, (list, tuple)), \
                "metrics_goal and metric_type must be a list/tuple of strings when metrics is a list/tuple of functions"
            assert len(metrics_goal) == len(metrics_type) == len(metrics), \
                "metrics_goal must have the same length as metrics"
            for metric, metric_goal, metric_type in zip(metrics,metrics_goal,metrics_type):
                self.select_variables_for_backward(model,metric,X,y,y_type,metric_goal,metric_type,nb_folds,shuffle,random_state,fold_method)
        else:
            assert isinstance(metrics_goal, str) and isinstance(metrics_type, str), "metrics_goal and metrics_type must be strings when metrics is a single function"
            self.select_variables_for_backward(model,metrics,X,y,y_type,metrics_goal,metrics_type,nb_folds,shuffle,random_state,fold_method)
        return self.backward_results
    
    def select_variables_for_backward(self,model,metric,X,y,y_type,metric_goal,metric_type,nb_folds,shuffle,random_state,fold_method):
        """
        Run backward elimination for a single metric.

        At each iteration, evaluates all possible feature subsets with one fewer 
        variable, selects the best-performing subset, and continues until only 
        one variable remains.

        Parameters
        ----------
        model : sklearn-like estimator
            The model implementing `fit` and `predict`.
        metric : callable
            A scoring function to evaluate the model.
        X : pandas.DataFrame
            Feature matrix.
        y : pandas.Series
            Target vector.
        y_type : {"continuous", "categorical"}
            Type of the target variable.
        metric_goal : {"min", "max"}
            Whether to minimize or maximize the metric.
        metric_type : {"error", "probability"}
            Type of the metric function.
        nb_folds : int
            Number of folds for cross-validation.
        shuffle : bool
            Whether to shuffle samples before splitting.
        random_state : int or None
            Random seed for reproducibility.
        fold_method : {"block-partitioning", "random"}
            How to split data into folds.

        Returns
        -------
        None
            Updates `self.backward_results` with the best models at each step.
        """
        predictors = X.columns

        nov = len(predictors) + 1 #number of variable + 1

        while nov > 1:
            results = []
            
            tic = time.time()
            for feature_set in itertools.combinations(predictors, nov-1):
                #print(list(feature_set))
                #res_2 = cross_val_score(model,X[list(feature_set)], y, scoring="accuracy", cv=nb_folds)
                #print(sum(res_2)/len(res_2))
                result = self.processSubset(model, metric, X, y, y_type, metric_type, feature_set, nb_folds, shuffle, random_state, fold_method) #when metric_type = accurracy, and StratifiedKFold is used instead of my stratified_kfold, it gives same value as cross_val_score(model,X[list(feature_set)], y, scoring="accuracy", cv=nb_folds)
                #print(result["score"])
                results.append(result)

            result_df = pd.DataFrame(results)

            assert isinstance(metric_goal,str), \
                "metrics_goal must be a string or a list of string of value max or min"
            if metric_goal == "min":
                best_model = result_df.loc[result_df['score'].argmin()]
            elif metric_goal == "max":
                best_model = result_df.loc[result_df['score'].argmax()]

            self.backward_results.loc[self.backward_results.shape[0]] = best_model

            toc = time.time()
            print("Processed ", result_df.shape[0], "models on", nov-1, "variables in", (toc-tic), "seconds.")
            
            predictors = best_model["selected_featured"]
            nov = len(predictors)
        return

class Feature_Selection:
    """
    Feature selection using sklearn library
    """

    def __init__(self):
        self.forward_results = pd.DataFrame(columns=["model", "number_of_variables", "selected_featured", "metric", "score"])
        self.backward_results = pd.DataFrame(columns=["model", "number_of_variables", "selected_featured", "metric", "score"])
        return

    def processSubset(self, model, metric, X, y, y_type, metric_type, feature_set, nb_folds, shuffle, random_state):
        """
        Evaluate a model on a given subset of features using cross-validation.

        This function fits the provided model on the specified feature subset,
        performs cross-validation (K-fold or stratified K-fold depending on 
        the target type), and computes the average performance metric.

        Parameters
        ----------
        model : sklearn-like estimator
            The model implementing `fit` and `predict` (and `predict_proba` if
            metric_type="probability").
        metric : callable
            A scoring function to evaluate predictions. Must accept `(y_true, y_pred)`
            if metric_type="error", or `(X, y_true, y_pred_proba)` if metric_type="probability".
        X : pandas.DataFrame
            Feature matrix.
        y : pandas.Series
            Target vector.
        y_type : {"continuous", "categorical"}
            Type of the target variable. Determines the type of CV split.
        metric_type : {"error", "probability"}
            Indicates whether the metric is an error function or a probability-based
            function.
        feature_set : list of str
            List of feature names to include in the model.
        nb_folds : int
            Number of folds for cross-validation.
        shuffle : bool
            Whether to shuffle samples before splitting.
        random_state : int or None
            Random seed for reproducibility (only relevant if shuffle=True).
        fold_method : {"block-partitioning", "random"}
            How to split data into folds.

        Returns
        -------
        dict
            Dictionary containing:
            - "model": trained model on the last fold
            - "number_of_variables": number of features in the subset
            - "selected_featured": list of feature names
            - "metric": metric name
            - "score": average CV score
        """
        features = list(feature_set)

        if y_type == "continuous":
            cv = KFold(n_splits=nb_folds,shuffle=shuffle,random_state=random_state)
        elif y_type == "categorical" :
            cv = StratifiedKFold(n_splits=nb_folds,shuffle=shuffle,random_state=random_state)

        scores = []
        for train_index, test_index in cv.split(X,y):
            X_train, X_test = X.iloc[train_index], X.iloc[test_index]
            y_train, y_test = y.iloc[train_index], y.iloc[test_index]

            p_model = model.fit(X_train[features], y_train)

            if metric_type == "error":
                y_pred = p_model.predict(X_test[features])
                scores.append(metric(y_test, y_pred))
            elif metric_type == "probability":
                prob = p_model.predict_proba(X_train[features])
                scores.append(metric(X_train, y_train, prob))

        return {
            "model": p_model,
            "number_of_variables": len(features),
            "selected_featured": features,
            "metric": metric.__name__ if hasattr(metric, "__name__") else str(metric),
            "score": sum(scores) / len(scores)
        }
    
    def backward(self, model, metrics, X, y, y_type="continuous", metrics_goal="min", metrics_type="error",
                  nb_folds=10, shuffle=False, random_state=None):

        """
        Perform backward feature elimination.

        Starting from the full set of features, iteratively removes one feature at a time,
        evaluating model performance at each step using cross-validation. 
        At each iteration, the best-performing subset (based on the metric goal) 
        is kept for the next round until only one feature remains.

        Parameters
        ----------
        model : sklearn-like estimator
            The model to fit on subsets of features.
        metrics : callable or list of callables
            Scoring function(s) to evaluate the model.
        X : pandas.DataFrame
            Feature matrix.
        y : pandas.Series or pandas.DataFrame
            Target variable. If DataFrame, must have exactly one column.
        y_type : {"continuous", "categorical"}, default="continuous"
            Type of the target variable. Determines type of CV split.
        metrics_goal : {"min", "max"} or list of {"min", "max"}, default="min"
            Whether each metric should be minimized or maximized.
        metrics_type : {"error", "probability"} or list, default="error"
            Type of metric(s).
        nb_folds : int, default=10
            Number of folds for cross-validation.
        shuffle : bool, default=False
            Whether to shuffle samples before splitting.
        random_state : int or None, default=None
            Random seed for reproducibility.
        fold_method : {"block-partitioning", "random"}, default="block-partitioning"
            How to split data into folds.

        Returns
        -------
        pandas.DataFrame
            A record of the selected feature subsets and their evaluation results
            at each iteration.

        Example
        -------
        # Single metric (maximize accuracy)
        results = selector.backward(model=LogisticRegression(),metrics=accuracy_score,X=X,y=y,
                                    y_type="categorical",metrics_goal="max",metrics_type="error",
                                    nb_folds=5,shuffle=True,random_state=42)
        # Two metrics 
        results = selector.backward(model=LogisticRegression(),metrics=[accuracy_score,BIC],X=X,y=y,
                                    y_type="categorical",metrics_goal=["max","min],metrics_type=["error","likelihood"],
                                    nb_folds=5)
        """
        
        assert isinstance(X, pd.Series) or isinstance(X, pd.DataFrame), \
            "X must be pandas.Series or pandas.DataFrames."
        assert (isinstance(y, pd.Series) or (isinstance(y, pd.DataFrame) and y.shape[1] == 1)), \
            "y must be pandas.Series or single-column pandas.DataFrames."
        
        if isinstance(metrics, (list, tuple)):
            assert isinstance(metrics_goal, (list, tuple)) and isinstance(metrics_type, (list, tuple)), \
                "metrics_goal and metric_type must be a list/tuple of strings when metrics is a list/tuple of functions"
            assert len(metrics_goal) == len(metrics_type) == len(metrics), \
                "metrics_goal must have the same length as metrics"
            for metric, metric_goal, metric_type in zip(metrics,metrics_goal,metrics_type):
                self.select_variables_for_backward(model,metric,X,y,y_type,metric_goal,metric_type,nb_folds,shuffle,random_state)
        else:
            assert isinstance(metrics_goal, str) and isinstance(metrics_type, str), "metrics_goal and metrics_type must be strings when metrics is a single function"
            self.select_variables_for_backward(model,metrics,X,y,y_type,metrics_goal,metrics_type,nb_folds,shuffle,random_state)
        return self.backward_results
    
    def select_variables_for_backward(self,model,metric,X,y,y_type,metric_goal,metric_type,nb_folds,shuffle,random_state):
        """
        Run backward elimination for a single metric.

        At each iteration, evaluates all possible feature subsets with one fewer 
        variable, selects the best-performing subset, and continues until only 
        one variable remains.

        Parameters
        ----------
        model : sklearn-like estimator
            The model implementing `fit` and `predict`.
        metric : callable
            A scoring function to evaluate the model.
        X : pandas.DataFrame
            Feature matrix.
        y : pandas.Series
            Target vector.
        y_type : {"continuous", "categorical"}
            Type of the target variable.
        metric_goal : {"min", "max"}
            Whether to minimize or maximize the metric.
        metric_type : {"error", "probability"}
            Type of the metric function.
        nb_folds : int
            Number of folds for cross-validation.
        shuffle : bool
            Whether to shuffle samples before splitting.
        random_state : int or None
            Random seed for reproducibility.
        fold_method : {"block-partitioning", "random"}
            How to split data into folds.

        Returns
        -------
        None
            Updates `self.backward_results` with the best models at each step.
        """
        predictors = X.columns

        nov = len(predictors) + 1 #number of variable + 1
        while nov > 1:
            results = []
            tic = time.time()
            for feature_set in itertools.combinations(predictors, nov-1):
                result = self.processSubset(model, metric, X, y, y_type, metric_type, feature_set, nb_folds, shuffle, random_state) #when metric_type = accurracy, it gives same value as cross_val_score(model,X[list(feature_set)], y, scoring="accuracy", cv=nb_folds)
                results.append(result)

            result_df = pd.DataFrame(results)
            assert isinstance(metric_goal,str), \
                "metrics_goal must be a string or a list of string of value max or min"
            if metric_goal == "min":
                best_model = result_df.loc[result_df['score'].argmin()]
            elif metric_goal == "max":
                best_model = result_df.loc[result_df['score'].argmax()]
            
            self.backward_results.loc[self.backward_results.shape[0]] = best_model

            toc = time.time()
            print("Processed ", result_df.shape[0], "models on", nov-1, "variables in", (toc-tic), "seconds.")
            
            predictors = best_model["selected_featured"]
            nov = len(predictors)
        return
        
    def forward(self, model, metrics, X, y, y_type="continuous", metrics_goal="min", metrics_type="error",
                  nb_folds=10, shuffle=False, random_state=None):
        
        """
        Perform backward feature elimination.
        
        Parameters
        ----------
        model : sklearn-like estimator
            The model to fit on subsets of features.
        metrics : function or list of functions
            Scoring function(s) to evaluate the model.
        metrics_goal : str or list of str, optional (default="min")
            Goal for each metric: "min" to minimize or "max" to maximize.
            If metrics is a list, metrics_goal should be a list of same length.
        
        Example
        -------
        # Single metric
        backward(model, accuracy_score, X_train, X_test, y_train, y_test, metrics_goal="max")

        # Multiple metrics
        backward(model, [accuracy_score, f1_score], X_train, X_test, y_train, y_test,
                metrics_goal=["max", "max"])
        """
        
        assert isinstance(X, pd.Series) or isinstance(X, pd.DataFrame), \
            "X must be pandas.Series or pandas.DataFrames."
        assert (isinstance(y, pd.Series) or (isinstance(y, pd.DataFrame) and y.shape[1] == 1)), \
            "y must be pandas.Series or single-column pandas.DataFrames."
        
        if isinstance(metrics, (list, tuple)):
            assert isinstance(metrics_goal, (list, tuple)) and isinstance(metrics_type, (list, tuple)), \
                "metrics_goal and metric_type must be a list/tuple of strings when metrics is a list/tuple of functions"
            assert len(metrics_goal) == len(metrics_type) == len(metrics), \
                "metrics_goal must have the same length as metrics"
            for metric, metric_goal, metric_type in zip(metrics,metrics_goal,metrics_type):
                self.select_variables_for_forward(model,metric,X,y,y_type,metric_goal,metric_type,nb_folds,shuffle,random_state)
        else:
            assert isinstance(metrics_goal, str) and isinstance(metrics_type, str), "metrics_goal and metrics_type must be strings when metrics is a single function"
            self.select_variables_for_forward(model,metrics,X,y,y_type,metrics_goal,metrics_type,nb_folds,shuffle,random_state)
        return self.forward_results
    
    def select_variables_for_forward(self,model,metric,X,y,y_type,metric_goal,metric_type,nb_folds,shuffle,random_state):
        
        predictors = list(X.columns)
        selected_predictors = []
        nov = 1 #number of variable + 1

        while nov < len(predictors):
            predictor_to_test = [pred for pred in predictors if pred not in selected_predictors]
            results = []

            tic = time.time()
            for feature_set in predictor_to_test:
                feature_set = selected_predictors + [feature_set]
                result = self.processSubset(model, metric, X, y, y_type, metric_type, feature_set, nb_folds, shuffle, random_state) #when metric_type = accurracy, it gives same value as cross_val_score(model,X[list(feature_set)], y, scoring="accuracy", cv=nb_folds)
                results.append(result)
        
            result_df = pd.DataFrame(results)
            assert isinstance(metric_goal,str), \
                "metrics_goal must be a string or a list of string of value max or min"
            if metric_goal == "min":
                best_model = result_df.loc[result_df['score'].argmin()]
            elif metric_goal == "max":
                best_model = result_df.loc[result_df['score'].argmax()]

            self.forward_results.loc[self.forward_results.shape[0]] = best_model

            toc = time.time()
            print("Processed ", len(predictor_to_test), "models on", best_model["number_of_variables"], "variables in", (toc-tic), "seconds.")
            
            selected_predictors = best_model['selected_featured']
            nov = len(selected_predictors)                      

class cross_validation:
    def __init__(self):
        self.folds = []
        return

    def k_fold(self,nb_folds,X,shuffle=False,random_state=None,fold_method="block-partitioning"):
        assert isinstance(X, pd.DataFrame) or isinstance(X, pd.Series), "X must be a pandas.DataFrame or a pandas.Series"
        if shuffle == True:
            X_to_split = X.sample(frac=1, random_state=random_state).reset_index(drop=True) #shuffle my df
        else:
            X_to_split = X
        if fold_method == "round_robin":
            ### round_robin (change the order: folds are made of every k modulo nb_folds numbers)
            folds = [X_to_split.iloc[i::nb_folds] for i in range(nb_folds)] #select all element with index i + k*nb_folds
        else:
            ### block partitioning (conserve the order: folds are made of consecutive numbers)
            folds = np.array_split(X_to_split, nb_folds).tolist()

        self.folds = []
        for i in range(nb_folds):
            test_set = folds[i]
            train_set = pd.concat([folds[j] for j in range(nb_folds) if j != i]) 
            self.folds.append((train_set.index.tolist(), test_set.index.tolist()))

        return
    
    def stratified_kfold(self,nb_folds,X,y,shuffle=False,random_state=None,fold_method="block-partitioning"):
        assert isinstance(X, pd.DataFrame) or isinstance(X, pd.Series), \
            "X must be a pandas.DataFrame or a pandas.Series"
        assert (isinstance(y, pd.Series) or (isinstance(y, pd.DataFrame) and y.shape[1] == 1)), \
            "y must be pandas.Series or single-column pandas.DataFrames."

        nb_observation = X.shape[0]
        indices = np.arange(nb_observation) #create list of index
        if shuffle:
            rng = np.random.default_rng(random_state) 
            rng.shuffle(indices) #shuffle the list if needed

        class_indices = {}
        for index in indices:
            if isinstance(y, pd.Series): 
                key = y.iloc[index]
            else:
                key = y.iloc[index, 0]

            if key in class_indices.keys():
                class_indices[key].append(index)
            else:
                class_indices[key] = [index]
        if fold_method == "round_robin":
            ### round_robin (change the order: folds are made of every k modulo nb_folds numbers)
            folds = [[] for _ in range(nb_folds)]
            for category, category_indices in class_indices.items():
                for i in range(nb_folds):
                    folds[i] += category_indices[i::nb_folds]
        else:
            ### block partitioning (conserve the order: folds are made of consecutive numbers)
            folds = [[] for _ in range(nb_folds)]
            for category, category_indices in class_indices.items():
                # split class indices evenly into folds
                cls_folds = np.array_split(category_indices, nb_folds)
                for i in range(nb_folds):
                    folds[i].extend(cls_folds[i].tolist())

        for i in range(nb_folds):
            test_idx = np.array(folds[i])
            train_idx = np.array([idx for j in range(nb_folds) if j != i for idx in folds[j]])
            self.folds.append((train_idx.tolist(), test_idx.tolist()))

class Metrics:
    def __init__(self):
        return
    
    def RMSE(self,y_test,y_pred):
        e = (y_test - y_pred)**2
        return np.sqrt(sum(e)/len(e))
    
    def MSE(self,y_test,y_pred):
        e = (y_test - y_pred)**2
        return sum(e)/len(e)
    
    def BIC(self,X_train,y_train,probs):
        ll = np.sum(np.log(probs[np.arange(len(y_train)), y_train]))
        k = X_train.shape[1] + 1 
        n = X_train.shape[0]
        return -2 * ll + k * np.log(n)
    
    def AIC(self, X_train, y_train, probs):
        ll = np.sum(np.log(probs[np.arange(len(y_train)), y_train]))
        k = X_train.shape[1] + 1  
        return 2 * k - 2 * ll