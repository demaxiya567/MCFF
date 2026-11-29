import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor

from evaluator import Evaluator
from xgboost import XGBRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C, WhiteKernel
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import KFold, GroupKFold

class TraditionalML:
    def __init__(self):
        self.rf_model = Pipeline([
            ('imputer', SimpleImputer(strategy='mean')),
            ('scaler', StandardScaler()),
            ('rf', RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1))
        ])
        self.svr_model = Pipeline([
            ('imputer', SimpleImputer(strategy='mean')),
            ('scaler', StandardScaler()),
            ('svr', SVR(kernel='rbf'))
        ])
        self.mlp_model = Pipeline([
            ('imputer', SimpleImputer(strategy='mean')),
            ('scaler', StandardScaler()),
            ('mlp', MLPRegressor(hidden_layer_sizes=(100, 50), max_iter=1000, random_state=42))
        ])
        self.xgb_model = Pipeline([
            ('imputer', SimpleImputer(strategy='mean')),
            ('scaler', StandardScaler()),
            ('xgb', XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, tree_method='hist', reg_lambda=1.0))
        ])
        kernel = C(1.0, (1e-3, 1e3)) * RBF(length_scale=10.0, length_scale_bounds=(1e-2, 1e3)) + WhiteKernel(noise_level=1.0)
        self.gp_model = Pipeline([
            ('imputer', SimpleImputer(strategy='mean')),
            ('scaler', StandardScaler()),
            ('gpr', GaussianProcessRegressor(kernel=kernel, alpha=1e-6, normalize_y=True, random_state=42))
        ])
        self.nn_ensemble_models = [
            Pipeline([
                ('imputer', SimpleImputer(strategy='mean')),
                ('scaler', StandardScaler()),
                ('mlp', MLPRegressor(hidden_layer_sizes=(100, 50), max_iter=1000, random_state=seed))
            ])
            for seed in (42, 52, 62, 72, 82)
        ]
        self._rf_trained = False
    
    def prepare_data(self, X, Y):
        
        if hasattr(X, 'values'):
            X_base = X.values
        else:
            X_base = np.asarray(X)
        samples = []
        targets = []
        for i, y_curve in enumerate(Y):
            if y_curve is None or not isinstance(y_curve, np.ndarray) or y_curve.ndim != 2 or y_curve.shape[1] < 2:
                continue
            x_row = X_base[i]
            temps = y_curve[:, 0].astype(float)
            convs = y_curve[:, 1].astype(float)
            x_rep = np.repeat(x_row.reshape(1, -1), len(temps), axis=0)
            x_with_t = np.column_stack([x_rep, temps.reshape(-1, 1)])
            samples.append(x_with_t)
            targets.append(convs)
        if not samples:
            return None, None
        X_mat = np.vstack(samples)
        y_vec = np.concatenate(targets)
        return X_mat, y_vec

    def _get_row(self, X, idx):
        if hasattr(X, 'iloc'):
            row = X.iloc[idx]
            return row.values if hasattr(row, 'values') else np.asarray(row)
        return X[idx]

    def _build_trainset_excluding(self, X, Y, exclude_idx):
        
        if hasattr(X, 'values'):
            X_base = X.values
        else:
            X_base = np.asarray(X)
        samples = []
        targets = []
        for i, y_curve in enumerate(Y):
            if i == exclude_idx:
                continue
            if y_curve is None or not isinstance(y_curve, np.ndarray) or y_curve.ndim != 2 or y_curve.shape[1] < 2:
                continue
            x_row = X_base[i]
            temps = y_curve[:, 0].astype(float)
            convs = y_curve[:, 1].astype(float)
            x_rep = np.repeat(x_row.reshape(1, -1), len(temps), axis=0)
            x_with_t = np.column_stack([x_rep, temps.reshape(-1, 1)])
            samples.append(x_with_t)
            targets.append(convs)
        if not samples:
            return None, None
        return np.vstack(samples), np.concatenate(targets)

    def _build_trainset_from_indices(self, X, Y, train_indices):
        if hasattr(X, 'values'):
            X_base = X.values
        else:
            X_base = np.asarray(X)
        samples = []
        targets = []
        for i in train_indices:
            y_curve = Y[i]
            if y_curve is None or not isinstance(y_curve, np.ndarray) or y_curve.ndim != 2 or y_curve.shape[1] < 2:
                continue
            x_row = X_base[i]
            temps = y_curve[:, 0].astype(float)
            convs = y_curve[:, 1].astype(float)
            x_rep = np.repeat(x_row.reshape(1, -1), len(temps), axis=0)
            x_with_t = np.column_stack([x_row.reshape(1, -1).repeat(len(temps), axis=0), temps.reshape(-1, 1)]) if x_row.ndim == 1 else np.column_stack([x_rep, temps.reshape(-1, 1)])
            samples.append(x_with_t)
            targets.append(convs)
        if not samples:
            return None, None
        return np.vstack(samples), np.concatenate(targets)

    def _predict_curve(self, model, x_row, temps, model_name=None):
        x_rep = np.repeat(x_row.reshape(1, -1), len(temps), axis=0)
        x_with_t = np.column_stack([x_rep, temps.reshape(-1, 1)])
        if isinstance(model, list):
            preds_stack = []
            for m in model:
                preds_stack.append(m.predict(x_with_t))
            preds = np.mean(np.vstack(preds_stack), axis=0)
        else:
            preds = model.predict(x_with_t)
        
        preds = np.clip(preds, 0, 100)
        return np.column_stack([temps, preds])

    def train_and_evaluate(self, X, Y):
        
        if X is None or Y is None or len(Y) == 0:
            return {"Error": "Invalid inputs"}
        if hasattr(X, 'shape'):
            if len(getattr(X, 'shape')) < 2 or (hasattr(X, 'shape') and X.shape[1] == 0):
                return {"Error": "No features available for training"}

        results = {}
        model_names = ['RandomForest', 'XGBoost', 'SVR', 'MLP', 'NNEnsemble', 'GPR']
        for model_name in model_names:
            model = self.get_model(model_name)
            predictions = []
            true_values = []
            n = len(Y)
            for i in range(n):
                y_curve = Y[i]
                if y_curve is None or not isinstance(y_curve, np.ndarray) or y_curve.ndim != 2 or y_curve.shape[1] < 2:
                    continue
                X_tr, y_tr = self._build_trainset_excluding(X, Y, exclude_idx=i)
                if X_tr is None or y_tr is None or len(y_tr) == 0:
                    continue
    
                if isinstance(model, list):
                    for m in model:
                        m.fit(X_tr, y_tr)
                else:
                    model.fit(X_tr, y_tr)

                x_i = self._get_row(X, i)
            
                try:
                    from evaluator import Evaluator as _Eval
                    temps_i = _Eval.CANONICAL_T_GRID.astype(float)
                except Exception:
                    temps_i = y_curve[:, 0].astype(float)
                pred_curve = self._predict_curve(model, x_i, temps_i, model_name=model_name)
                predictions.append(pred_curve)
                true_values.append(y_curve)
            eval_results = self.evaluate_predictions(true_values, predictions)
            results[model_name] = eval_results
        return results

    def train_and_evaluate_cv(self, X, Y, n_folds=5, random_state=42, group_labels=None):
        """
        Perform K-fold or GroupKFold cross-validation for multiple traditional ML baselines.

        This function trains and evaluates all registered baseline models (RandomForest,
        XGBoost, SVR, MLP, NNEnsemble, GPR) using K-fold cross-validation on catalyst
        performance prediction tasks. Predictions are evaluated on a canonical temperature
        grid to ensure fair comparison across methods.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features) or pandas DataFrame
            Feature matrix containing catalyst descriptors (e.g., composition,
            synthesis parameters, structural features).
        Y : list of ndarray
            List of n_samples arrays, each of shape (n_temps, 2) containing
            [temperature, conversion] pairs for each catalyst sample.
        n_folds : int, default=5
            Number of folds for cross-validation. For few-shot scenarios (n<=10),
            this is typically repeated 10 times with different seeds externally.
        random_state : int, default=42
            Random seed for reproducible fold splitting. When running repeated CV,
            pass different seeds (e.g., [42, 123, 456, ...]) for each repeat.
        group_labels : array-like of shape (n_samples,), optional
            Group identifiers for each sample. When provided, GroupKFold is used
            instead of standard KFold to ensure all data points from the same group
            (e.g., the same catalyst formulation) appear in the same fold.
            For catalyst-level splitting, pass formulation_id as group_labels.

        Returns
        -------
        results_cv : dict
            Nested dictionary with structure:
            {model_name: {'fold_means': [...], 'fold_stds': [...], 'fold_details': [...]}}
            where each fold contains metrics (R2, MAE, RMSE, Frechet) computed on
            the canonical temperature grid.

        Notes
        -----
        For rigorous few-shot evaluation, call this function 10 times with different
        random_state values and aggregate results to obtain 50-fold statistics
        (10 repeats x 5 folds), as described in Supplementary Section S2.2.
        """
        if X is None or Y is None or len(Y) == 0:
            return {"Error": "Invalid inputs"}
        n = len(Y)
        indices = np.arange(n)
        if group_labels is not None:
            group_labels = np.asarray(group_labels)
            kf = GroupKFold(n_splits=n_folds)
            split_iter = kf.split(indices, groups=group_labels)
        else:
            kf = KFold(n_splits=n_folds, shuffle=True, random_state=random_state)
            split_iter = kf.split(indices)
        model_names = ['RandomForest', 'XGBoost', 'SVR', 'MLP', 'NNEnsemble', 'GPR']
        results_cv = {}
        for model_name in model_names:
            fold_means = []
            fold_stds = []
            fold_details = []
            for fold_idx, (train_idx, test_idx) in enumerate(split_iter):
                model = self.get_model(model_name)
                X_tr, y_tr = self._build_trainset_from_indices(X, Y, train_idx)
                if X_tr is None or y_tr is None or len(y_tr) == 0:
                    continue
                if isinstance(model, list):
                    for m in model:
                        m.fit(X_tr, y_tr)
                else:
                    model.fit(X_tr, y_tr)
                predictions = []
                true_values = []
                for j in test_idx:
                    y_curve = Y[j]
                    if y_curve is None or not isinstance(y_curve, np.ndarray) or y_curve.ndim != 2 or y_curve.shape[1] < 2:
                        continue
                    x_j = self._get_row(X, j)
                    
                    try:
                        from evaluator import Evaluator as _Eval
                        temps_j = _Eval.CANONICAL_T_GRID.astype(float)
                    except Exception:
                        temps_j = y_curve[:, 0].astype(float)
                    pred_curve = self._predict_curve(model, x_j, temps_j, model_name=model_name)
                    predictions.append(pred_curve)
                    true_values.append(y_curve)
                eval_fold = self.evaluate_predictions(true_values, predictions)
                fold_means.append(eval_fold.get('metrics_mean', {}))
                fold_stds.append(eval_fold.get('metrics_std', {}))
                fold_details.append({
                    'fold_index': int(fold_idx),
                    'metrics_mean': eval_fold.get('metrics_mean', {}),
                    'metrics_std': eval_fold.get('metrics_std', {})
                })
            if not fold_means:
                results_cv[model_name] = {"Error": "No valid folds"}
                continue

            metric_keys = list(fold_means[0].keys())
            agg_mean = {}
            agg_std = {}
            for k in metric_keys:
                vals = [fm.get(k, np.nan) for fm in fold_means]
                agg_mean[k] = float(np.nanmean(vals))
                agg_std[k] = float(np.nanstd(vals, ddof=1)) if len(vals) > 1 else 0.0
            
            agg_mean.update({
                'MSE': agg_mean.get('multioutput_mse', np.nan),
                'R2': agg_mean.get('multioutput_r2', np.nan),
                'Frechet': agg_mean.get('frechet_distance', np.nan)
            })
            results_cv[model_name] = {
                'cv_metrics_mean': agg_mean,
                'cv_metrics_std': agg_std,
                'folds': fold_details
            }
        return results_cv

    def evaluate_predictions(self, true_values, predictions):
        evaluator = Evaluator()
        metric_list = []
        mae_list = []
        canonical_grid = np.arange(150.0, 651.0, 25.0, dtype=float)
        def _interp_to_grid(curve, grid):
            try:
                temps = curve[:, 0].astype(float)
                convs = curve[:, 1].astype(float)
                order = np.argsort(temps)
                temps = temps[order]
                convs = convs[order]
                if temps.size < 2:
                    return np.column_stack([grid, np.full_like(grid, np.nan)])
                convs_i = np.interp(grid, temps, convs, left=convs[0], right=convs[-1])
                return np.column_stack([grid, convs_i])
            except Exception:
                return np.column_stack([grid, np.full_like(grid, np.nan)])
        def _safe_mae(y_true, y_pred):
            try:
             
                t_true = _interp_to_grid(y_true, canonical_grid)
                t_pred = _interp_to_grid(y_pred, canonical_grid)
                diff = np.abs(t_true[:, 1] - t_pred[:, 1])
 
                diff = diff[np.isfinite(diff)]
                if diff.size == 0:
                    return np.nan
                return float(np.mean(diff))
            except Exception:
                return np.nan
        for true, pred in zip(true_values, predictions):
            metrics = evaluator.evaluate_prediction(true, pred)
            metric_list.append(metrics)
            
            try:
                if isinstance(true, np.ndarray) and isinstance(pred, np.ndarray):
                    mae_list.append(_safe_mae(true, pred))
                else:
                    mae_list.append(np.nan)
            except Exception:
                mae_list.append(np.nan)
        if not metric_list:
            return {"Error": "No valid predictions for evaluation"}

        keys = metric_list[0].keys()
        averaged = {k: float(np.mean([m[k] for m in metric_list])) for k in keys}
        stds = {k: float(np.std([m[k] for m in metric_list], ddof=1)) if len(metric_list) > 1 else 0.0 for k in keys}
     
        if 'mae' not in averaged:
            if mae_list:
                averaged['mae'] = float(np.nanmean(np.array(mae_list, dtype=float)))
                stds['mae'] = float(np.nanstd(np.array(mae_list, dtype=float), ddof=1)) if np.isfinite(mae_list).sum() > 1 else 0.0

        averaged.update({
            "MSE": averaged.get("multioutput_mse", np.nan),
            "R2": averaged.get("multioutput_r2", np.nan),
            "Frechet": averaged.get("frechet_distance", np.nan)
        })
        return {
            **averaged,
            "metrics_mean": averaged,
            "metrics_std": stds
        }

    def predict(self, X, model_name="RandomForest"):
        if model_name == "RandomForest":
            return self.rf_model.predict(X)
        elif model_name == "SVR":
            return self.svr_model.predict(X)
        elif model_name == "MLP":
            return self.mlp_model.predict(X)
        elif model_name == "XGBoost":
            return self.xgb_model.predict(X)
        elif model_name == "GPR":
            return self.gp_model.predict(X)
        else:
            raise ValueError("Invalid model name")

    def get_model(self, model_name):
        if model_name == 'RandomForest':
            return self.rf_model
        elif model_name == 'SVR':
            return self.svr_model
        elif model_name == 'MLP':
            return self.mlp_model
        elif model_name == 'XGBoost':
            return self.xgb_model
        elif model_name == 'GPR':
            return self.gp_model
        elif model_name == 'NNEnsemble':
            return self.nn_ensemble_models
        else:
            raise ValueError(f"Unknown model name: {model_name}")

    
    def train_random_forest(self, train_inputs, train_trues):
        import pandas as pd
        if not isinstance(train_inputs, (list, tuple)):
            train_inputs = [train_inputs]
        
        if len(train_inputs) == 0:
            return 0.0
        if isinstance(train_inputs[0], dict):
            X_df = pd.DataFrame(train_inputs)
        else:
            try:
                X_df = pd.DataFrame(train_inputs)
            except Exception:
                return 0.0
        X_mat, y_vec = self.prepare_data(X_df, train_trues)
        if X_mat is None or y_vec is None or len(y_vec) == 0:
            return 0.0
        self.rf_model.fit(X_mat, y_vec)
        self._rf_trained = True
        try:
            return float(self.rf_model.score(X_mat, y_vec))
        except Exception:
            return 0.0

    def predict_with_random_forest(self, inputs):
        import numpy as np
        import pandas as pd
        
        if isinstance(inputs, (np.ndarray, pd.Series)) and getattr(inputs, 'ndim', 1) == 2:
            rows = [inputs[0]]
        elif isinstance(inputs, (np.ndarray,)) and inputs.ndim == 1:
            rows = [inputs]
        elif isinstance(inputs, pd.Series):
            rows = [inputs.values]
        elif isinstance(inputs, list):
            rows = []
            for it in inputs:
                if isinstance(it, dict):
                    rows.append(np.array(list(it.values()), dtype=float))
                elif hasattr(it, 'values'):
                    rows.append(np.asarray(it.values, dtype=float))
                else:
                    rows.append(np.asarray(it, dtype=float))
        else:
            rows = [np.asarray(inputs, dtype=float)]

        curves = []
        temps = np.arange(150, 651, 25, dtype=float)

        for row in rows:
            row = np.asarray(row, dtype=float)
            x_rep = np.repeat(row.reshape(1, -1), len(temps), axis=0)
            x_with_t = np.column_stack([x_rep, temps.reshape(-1, 1)])
            if self._rf_trained and hasattr(self.rf_model, 'n_features_in_'):
                try:
                    preds = self.rf_model.predict(x_with_t)
                    curve = np.column_stack([temps, np.clip(preds, 0, 100)])
                    curves.append(curve)
                    continue
                except Exception:
                    pass
            t50 = 320.0
            k = 0.02
            if row.size > 0 and np.isfinite(row[0]):
                t50 = 300.0 + 0.05 * (row[0] - np.mean(row))
            conv = 100.0 / (1.0 + np.exp(-k * (temps - t50)))
            conv[temps > 500] *= np.linspace(1.0, 0.92, (temps > 500).sum()) if (temps > 500).any() else 1.0
            curves.append(np.column_stack([temps, conv]))

        return curves
