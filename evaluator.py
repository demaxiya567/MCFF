import numpy as np
from scipy import interpolate
import similaritymeasures
import matplotlib.pyplot as plt

from scipy.interpolate import PchipInterpolator
from scipy.spatial.distance import euclidean, directed_hausdorff
from fastdtw import fastdtw
from sklearn.metrics import mutual_info_score, mean_squared_error, r2_score, mean_absolute_error
from scipy.integrate import simpson
import seaborn as sns
from scipy.interpolate import interp1d
from typing import Union
import pandas as pd
from _c_loader import resample_linear_extrap as _resample


class Evaluator:
    def __init__(self):
        self.frechet_distances = {}
        self.dtw_distances = {}
        self.mutual_info_scores = {}
        self.auc_differences = {}
        self.multioutput_mses = {}
        self.multioutput_r2s = {}
        self.multioutput_maes = {}
        self.kl_divergences = {}
        self.max_errors = {}
        self.hausdorff_distances = {}

    CANONICAL_T_GRID = np.arange(150, 651, 25)

    # Temperature grid the published library curves are stored on; see Supplement
    # S2.1. Shape metrics resample onto CANONICAL_T_GRID, but trial-level R2 is
    # computed here so it matches the reported statistic.
    PUBLICATION_T_GRID = np.array([150.0, 233.0, 317.0, 400.0, 483.0, 567.0, 650.0])

    def resample_to_publication_grid(self, curve: np.ndarray) -> np.ndarray:
        """Resample one temperature--conversion curve to PUBLICATION_T_GRID."""
        curve = np.array(curve, dtype=float)
        curve = curve[curve[:, 0].argsort()]
        return _resample(curve[:, 0], curve[:, 1], self.PUBLICATION_T_GRID)

    def calculate_frechet_distance(self, data_true: np.ndarray, data_pred: np.ndarray) -> float:
        if data_true.ndim != 2 or data_pred.ndim != 2:
            raise ValueError("Input data must be 2D arrays")

        x_true, y_true = data_true[:, 0], data_true[:, 1]
        x_pred, y_pred = data_pred[:, 0], data_pred[:, 1]

        x_true = x_true.astype(float)
        y_true = y_true.astype(float)
        x_pred = x_pred.astype(float)
        y_pred = y_pred.astype(float)

        f_true = interpolate.interp1d(x_true, y_true, kind='linear', fill_value='extrapolate')
        f_pred = interpolate.interp1d(x_pred, y_pred, kind='linear', fill_value='extrapolate')

        x_dense = self.CANONICAL_T_GRID
        y_true_fitted = f_true(x_dense)
        y_pred_fitted = f_pred(x_dense)

        curve_true = np.column_stack((x_dense, y_true_fitted))
        curve_pred = np.column_stack((x_dense, y_pred_fitted))

        frechet = similaritymeasures.frechet_dist(curve_true, curve_pred)
        return frechet

    def calculate_dtw(self, data_true: np.ndarray, data_pred: np.ndarray) -> float:
        distance, _ = fastdtw(data_true, data_pred, dist=euclidean)
        return distance

    def calculate_mutual_information(self, data_true: np.ndarray, data_pred: np.ndarray) -> float:
        data_true = data_true[data_true[:, 0].argsort()]
        data_pred = data_pred[data_pred[:, 0].argsort()]

        _, unique_indices_true = np.unique(data_true[:, 0], return_index=True)
        _, unique_indices_pred = np.unique(data_pred[:, 0], return_index=True)
        
        data_true = data_true[unique_indices_true]
        data_pred = data_pred[unique_indices_pred]

        x_dense = np.linspace(max(data_true[0, 0], data_pred[0, 0]), 
                            min(data_true[-1, 0], data_pred[-1, 0]), 
                            num=1000)
        
        f_true = interp1d(data_true[:, 0], data_true[:, 1], kind='linear', bounds_error=False, fill_value='extrapolate')
        f_pred = interp1d(data_pred[:, 0], data_pred[:, 1], kind='linear', bounds_error=False, fill_value='extrapolate')
        
        y_true_interp = f_true(x_dense)
        y_pred_interp = f_pred(x_dense)
        
  
        bins = 50
        y_true_bins = np.digitize(y_true_interp, np.linspace(np.min(y_true_interp), np.max(y_true_interp), bins))
        y_pred_bins = np.digitize(y_pred_interp, np.linspace(np.min(y_pred_interp), np.max(y_pred_interp), bins))
        return mutual_info_score(y_true_bins, y_pred_bins)

    def calculate_auc_difference(self, data_true: np.ndarray, data_pred: np.ndarray) -> float:
        auc_true = simpson(y=data_true[:, 1], x=data_true[:, 0])
        auc_pred = simpson(y=data_pred[:, 1], x=data_pred[:, 0])
        return abs(auc_true - auc_pred)

    def _to_canonical_series(self, data: np.ndarray) -> np.ndarray:
        data = data[data[:, 0].argsort()]
        x, y = data[:, 0], data[:, 1]
        _, uniq_idx = np.unique(x, return_index=True)
        x, y = x[uniq_idx], y[uniq_idx]
        return _resample(x, y, self.CANONICAL_T_GRID)

    def calculate_kl_divergence(self, data_true: np.ndarray, data_pred: np.ndarray,
                                epsilon: float = 1e-12, symmetric: bool = True) -> float:
        y_t = np.clip(self._to_canonical_series(data_true), 0.0, None)
        y_p = np.clip(self._to_canonical_series(data_pred), 0.0, None)

        p = (y_t + epsilon)
        q = (y_p + epsilon)

        p = p / np.sum(p)
        q = q / np.sum(q)

        kl_pq = float(np.sum(p * np.log(p / q)))
        if symmetric:
            kl_qp = float(np.sum(q * np.log(q / p)))
            return 0.5 * (kl_pq + kl_qp)
        return kl_pq

    def calculate_max_error(self, data_true: np.ndarray, data_pred: np.ndarray) -> float:
        y_t = self._to_canonical_series(data_true)
        y_p = self._to_canonical_series(data_pred)
        return float(np.max(np.abs(y_t - y_p)))

    def calculate_hausdorff_distance(self, data_true: np.ndarray, data_pred: np.ndarray) -> float:
        x = self.CANONICAL_T_GRID
        y_t = self._to_canonical_series(data_true)
        y_p = self._to_canonical_series(data_pred)
        curve_t = np.column_stack((x, y_t))
        curve_p = np.column_stack((x, y_p))
        h1 = directed_hausdorff(curve_t, curve_p)[0]
        h2 = directed_hausdorff(curve_p, curve_t)[0]
        return float(max(h1, h2))

    def interpolate_data(self, x, y, num_points=100):
        f = interp1d(x, y, kind='linear', fill_value='extrapolate')
        x_new = np.linspace(x.min(), x.max(), num_points)
        return x_new, f(x_new)

    def evaluate_trial(self, pairs):
        """Pooled R2 over the held-out curves of one split trial.

        `pairs` is an iterable of (y_true, y_pred) curves. Both are resampled to
        PUBLICATION_T_GRID, concatenated, and scored with a single pooled
        SSE/SST about the pooled mean of the true values.
        """
        y_true_all = []
        y_pred_all = []
        for y_true, y_pred in pairs:
            y_true_all.append(self.resample_to_publication_grid(y_true))
            y_pred_all.append(self.resample_to_publication_grid(y_pred))
        if not y_true_all:
            return float("nan")
        y_true_cat = np.concatenate(y_true_all)
        y_pred_cat = np.concatenate(y_pred_all)
        sse = float(np.sum((y_true_cat - y_pred_cat) ** 2))
        sst = float(np.sum((y_true_cat - y_true_cat.mean()) ** 2))
        return 1.0 - sse / sst

    def evaluate_trials(self, trials):
        """Per-trial pooled R2, then mean and sample SD across trials.

        `trials` is an iterable of trial payloads, each one an iterable of
        (y_true, y_pred) curves.
        """
        per_trial = [self.evaluate_trial(t) for t in trials]
        per_trial = np.array([v for v in per_trial if np.isfinite(v)], dtype=float)
        if per_trial.size == 0:
            return {"per_trial": per_trial, "mean": float("nan"), "sd": float("nan")}
        sd = float(per_trial.std(ddof=1)) if per_trial.size > 1 else float("nan")
        return {"per_trial": per_trial, "mean": float(per_trial.mean()), "sd": sd}

    def evaluate_prediction(self, y_true, y_pred):
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)

        y_true_interp = self._to_canonical_series(y_true)
        y_pred_interp = self._to_canonical_series(y_pred)

        mse = mean_squared_error(y_true_interp, y_pred_interp, multioutput='uniform_average')
        r2 = r2_score(y_true_interp, y_pred_interp, multioutput='uniform_average')
        mae = mean_absolute_error(y_true_interp, y_pred_interp, multioutput='uniform_average')

        frechet = self.calculate_frechet_distance(y_true, y_pred)
        dtw = self.calculate_dtw(y_true, y_pred)
        mutual_info = self.calculate_mutual_information(y_true, y_pred)
        auc_diff = self.calculate_auc_difference(y_true, y_pred)
        kl_div = self.calculate_kl_divergence(y_true, y_pred)
        max_err = self.calculate_max_error(y_true, y_pred)
        hausdorff = self.calculate_hausdorff_distance(y_true, y_pred)

        return {
            "multioutput_mse": mse,
            "multioutput_r2": r2,
            "multioutput_mae": mae,
            "frechet_distance": frechet,
            "dtw_distance": dtw,
            "mutual_information": mutual_info,
            "auc_difference": auc_diff,
            "kl_divergence": kl_div,
            "max_error": max_err,
            "hausdorff_distance": hausdorff,
        }

    def visualize_curves(self, data_true: Union[np.ndarray, pd.DataFrame], data_pred: Union[np.ndarray, pd.DataFrame], output_file: str):
        if isinstance(data_true, pd.DataFrame):
            data_true = data_true.values
        if isinstance(data_pred, pd.DataFrame):
            data_pred = data_pred.values

        data_true = data_true[data_true[:, 0].argsort()]
        data_pred = data_pred[data_pred[:, 0].argsort()]

        if data_true.ndim != 2 or data_pred.ndim != 2:
            raise ValueError("Input data must be 2D arrays")

        x_true, y_true = data_true[:, 0], data_true[:, 1]
        x_pred, y_pred = data_pred[:, 0], data_pred[:, 1]
 
        _, unique_indices_true = np.unique(x_true, return_index=True)
        _, unique_indices_pred = np.unique(x_pred, return_index=True)
        
        x_true, y_true = x_true[unique_indices_true], y_true[unique_indices_true]
        x_pred, y_pred = x_pred[unique_indices_pred], y_pred[unique_indices_pred]

        x_dense_true = self.CANONICAL_T_GRID
        x_dense_pred = x_dense_true

        pchip_true = PchipInterpolator(x_true, y_true)
        pchip_pred = PchipInterpolator(x_pred, y_pred)

        y_smooth_true = pchip_true(x_dense_true)
        y_smooth_pred = pchip_pred(x_dense_pred)

        y_smooth_true = np.clip(y_smooth_true, 0, 100)
        y_smooth_pred = np.clip(y_smooth_pred, 0, 100)

        plt.figure(figsize=(10, 6))
        plt.plot(x_dense_true, y_smooth_true, 'b-', label='True (Interpolated)', linewidth=2)
        plt.plot(x_dense_pred, y_smooth_pred, 'r--', label='Predicted (Interpolated)', linewidth=2)
        plt.scatter(x_true, y_true, color='blue', marker='o', label='True (Original)', s=50)
        plt.scatter(x_pred, y_pred, color='red', marker='x', label='Predicted (Original)', s=50)
        plt.xlabel('Temperature')
        plt.ylabel('NOx Conversion')
        plt.title('True vs Predicted NOx Conversion')
        plt.legend()
        plt.grid(True)
        plt.ylim(0, 100)

        frechet = self.calculate_frechet_distance(data_true, data_pred)
        dtw = self.calculate_dtw(data_true, data_pred)
        mutual_info = self.calculate_mutual_information(data_true, data_pred)
        auc_diff = self.calculate_auc_difference(data_true, data_pred)
        kl_div = self.calculate_kl_divergence(data_true, data_pred)
        max_err = self.calculate_max_error(data_true, data_pred)
        hausdorff = self.calculate_hausdorff_distance(data_true, data_pred)

        plt.text(0.05, 0.95, f'Frechet Distance: {frechet:.2f}', transform=plt.gca().transAxes, verticalalignment='top')
        plt.text(0.05, 0.90, f'DTW Distance: {dtw:.2f}', transform=plt.gca().transAxes, verticalalignment='top')
        plt.text(0.05, 0.85, f'Mutual Information: {mutual_info:.2f}', transform=plt.gca().transAxes, verticalalignment='top')
        plt.text(0.05, 0.80, f'AUC Difference: {auc_diff:.2f}', transform=plt.gca().transAxes, verticalalignment='top')
        plt.text(0.05, 0.75, f'KL Divergence: {kl_div:.4f}', transform=plt.gca().transAxes, verticalalignment='top')
        plt.text(0.05, 0.70, f'Max Error: {max_err:.2f}', transform=plt.gca().transAxes, verticalalignment='top')
        plt.text(0.05, 0.65, f'Hausdorff: {hausdorff:.2f}', transform=plt.gca().transAxes, verticalalignment='top')

        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()

    def store_evaluation_metrics(self, x_id, metrics):
        self.frechet_distances[x_id] = metrics["frechet_distance"]
        self.dtw_distances[x_id] = metrics["dtw_distance"]
        self.mutual_info_scores[x_id] = metrics["mutual_information"]
        self.auc_differences[x_id] = metrics["auc_difference"]
        self.multioutput_mses[x_id] = metrics["multioutput_mse"]
        self.multioutput_r2s[x_id] = metrics["multioutput_r2"]
        self.multioutput_maes[x_id] = metrics["multioutput_mae"]
        self.kl_divergences[x_id] = metrics.get("kl_divergence")
        self.max_errors[x_id] = metrics.get("max_error")
        self.hausdorff_distances[x_id] = metrics.get("hausdorff_distance")

    def plot_evaluation_metrics(self, output_file_prefix='evaluation_metrics'):
        metrics = [
            (self.frechet_distances, "Frechet Distance"),
            (self.dtw_distances, "DTW Distance"),
            (self.mutual_info_scores, "Mutual Information"),
            (self.auc_differences, "AUC Difference"),
            (self.kl_divergences, "KL Divergence"),
            (self.max_errors, "Max Error"),
            (self.hausdorff_distances, "Hausdorff Distance"),
            (self.multioutput_mses, "Multioutput MSE"),
            (self.multioutput_r2s, "Multioutput R2"),
            (self.multioutput_maes, "Multioutput MAE"),
        ]

        for data, title in metrics:
            plt.figure(figsize=(12, 6))
            sns.barplot(x=list(data.keys()), y=list(data.values()))
            plt.title(f'{title} for Each Prediction')
            plt.xlabel('X ID')
            plt.ylabel(title)
            plt.savefig(f'{output_file_prefix}_{title.lower().replace(" ", "_")}.png')
            plt.close()

    def plot_evaluation_metrics_bar(self, output_file_prefix='evaluation_metrics_bar'):
        metrics = {
            "Frechet Distance": self.frechet_distances,
            "DTW Distance": self.dtw_distances,
            "Mutual Information": self.mutual_info_scores,
            "AUC Difference": self.auc_differences,
            "KL Divergence": self.kl_divergences,
            "Max Error": self.max_errors,
            "Hausdorff Distance": self.hausdorff_distances,
            "Multioutput MSE": self.multioutput_mses,
            "Multioutput R2": self.multioutput_r2s,
            "Multioutput MAE": self.multioutput_maes,
        }

        for metric_name, metric_data in metrics.items():
            plt.figure(figsize=(12, 6))
            sample_ids = list(metric_data.keys())
            values = [metric_data[id] if id in metric_data else 0 for id in sample_ids]
            plt.bar(range(len(sample_ids)), values, align='center')
            plt.title(f'{metric_name} for Each Sample')
            plt.xlabel('Sample ID')
            plt.ylabel(metric_name)
            plt.xticks(range(len(sample_ids)), sample_ids)
            plt.tight_layout()
            plt.savefig(f'{output_file_prefix}_{metric_name.lower().replace(" ", "_")}.png')
            plt.close()