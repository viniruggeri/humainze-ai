"""Model evaluation metrics and tracking."""
from typing import Any, Dict

import numpy as np
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from app.core.logger import get_logger

logger = get_logger(__name__)


class ModelEvaluator:
    """Evaluate model performance with various metrics."""

    def __init__(self):
        pass

    def evaluate_regression(
        self, y_true: np.ndarray, y_pred: np.ndarray
    ) -> Dict[str, float]:
        """Evaluate regression model performance."""
        logger.info("eval_regression_start", samples=len(y_true))

        metrics = {
            "mae": float(mean_absolute_error(y_true, y_pred)),
            "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "r2": float(r2_score(y_true, y_pred)),
            "mape": float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100),
            "max_error": float(np.max(np.abs(y_true - y_pred))),
            "mean_error": float(np.mean(y_true - y_pred)),
        }

        logger.info("eval_regression_complete", metrics=metrics)
        return metrics

    def evaluate_forecasting(
        self, y_true: np.ndarray, y_pred: np.ndarray, y_lower: np.ndarray, y_upper: np.ndarray
    ) -> Dict[str, float]:
        """Evaluate forecasting model with confidence intervals."""
        logger.info("eval_forecasting_start", samples=len(y_true))

        # Basic metrics
        base_metrics = self.evaluate_regression(y_true, y_pred)

        # Coverage: percentage of true values within confidence interval
        within_interval = np.logical_and(y_true >= y_lower, y_true <= y_upper)
        coverage = float(np.mean(within_interval))

        # Interval width (lower is better for same coverage)
        mean_interval_width = float(np.mean(y_upper - y_lower))

        metrics = {
            **base_metrics,
            "coverage": coverage,
            "mean_interval_width": mean_interval_width,
            "calibration_score": coverage * (1.0 / (1.0 + mean_interval_width)),
        }

        logger.info("eval_forecasting_complete", coverage=coverage)
        return metrics

    def evaluate_anomaly_detection(
        self, y_true: np.ndarray, y_pred: np.ndarray
    ) -> Dict[str, float]:
        """Evaluate anomaly detection performance."""
        logger.info("eval_anomaly_start", samples=len(y_true))

        # Assuming binary classification: 1 = anomaly, -1 or 0 = normal
        y_true_binary = (y_true == 1).astype(int)
        y_pred_binary = (y_pred == 1).astype(int)

        # Calculate confusion matrix components
        tp = np.sum((y_true_binary == 1) & (y_pred_binary == 1))
        tn = np.sum((y_true_binary == 0) & (y_pred_binary == 0))
        fp = np.sum((y_true_binary == 0) & (y_pred_binary == 1))
        fn = np.sum((y_true_binary == 1) & (y_pred_binary == 0))

        # Calculate metrics
        accuracy = float((tp + tn) / (tp + tn + fp + fn)) if (tp + tn + fp + fn) > 0 else 0.0
        precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = (
            float(2 * precision * recall / (precision + recall))
            if (precision + recall) > 0
            else 0.0
        )

        metrics = {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "true_positives": int(tp),
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
        }

        logger.info("eval_anomaly_complete", f1=f1, precision=precision, recall=recall)
        return metrics

    def calculate_confidence_metrics(
        self, confidence_scores: np.ndarray, errors: np.ndarray
    ) -> Dict[str, float]:
        """Analyze relationship between confidence scores and errors."""
        logger.info("confidence_metrics_start", samples=len(confidence_scores))

        # Correlation between confidence and error
        correlation = float(np.corrcoef(confidence_scores, errors)[0, 1])

        # Average error for high vs low confidence
        high_conf_mask = confidence_scores > np.median(confidence_scores)
        high_conf_error = float(np.mean(errors[high_conf_mask]))
        low_conf_error = float(np.mean(errors[~high_conf_mask]))

        metrics = {
            "confidence_error_correlation": correlation,
            "high_confidence_mean_error": high_conf_error,
            "low_confidence_mean_error": low_conf_error,
            "confidence_calibration": 1.0 - abs(correlation),
        }

        logger.info("confidence_metrics_complete", correlation=correlation)
        return metrics
