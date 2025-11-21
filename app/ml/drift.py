"""Drift detection for data and model monitoring."""
from typing import Any, Dict, List, Optional

import numpy as np
from scipy import stats
from scipy.stats import chisquare

from app.core.config import get_settings
from app.core.logger import get_logger

logger = get_logger(__name__)


class DriftDetector:
    """Detect drift in data distributions and model performance."""

    def __init__(self):
        settings = get_settings()
        self.drift_threshold = settings.drift_threshold

    def detect_data_drift(
        self, reference_data: np.ndarray, current_data: np.ndarray
    ) -> Dict[str, Any]:
        """Detect drift in data distribution using KS test."""
        logger.info(
            "drift_detection_start",
            reference_samples=len(reference_data),
            current_samples=len(current_data),
        )

        # Kolmogorov-Smirnov test
        ks_statistic, p_value = stats.ks_2samp(reference_data, current_data)

        # Calculate drift score (1 - p_value)
        drift_score = float(1 - p_value)

        is_drifted = drift_score > self.drift_threshold
        
        # Calculate PSI as well
        psi_value = self.calculate_psi(reference_data, current_data)

        logger.info(
            "drift_detection_complete",
            drift_score=drift_score,
            is_drifted=is_drifted,
            threshold=self.drift_threshold,
            psi=psi_value
        )

        return {
            "drift_type": "data",
            "drift_score": drift_score,
            "threshold": self.drift_threshold,
            "is_drifted": is_drifted,
            "ks_statistic": float(ks_statistic),
            "p_value": float(p_value),
            "psi": psi_value,
            "reference_mean": float(np.mean(reference_data)),
            "current_mean": float(np.mean(current_data)),
            "reference_std": float(np.std(reference_data)),
            "current_std": float(np.std(current_data)),
        }
        
    def detect_categorical_drift(
        self, reference_data: np.ndarray, current_data: np.ndarray
    ) -> Dict[str, Any]:
        """Detect drift in categorical data using Chi-square test."""
        # Get unique categories and counts
        ref_values, ref_counts = np.unique(reference_data, return_counts=True)
        curr_values, curr_counts = np.unique(current_data, return_counts=True)
        
        # Align categories
        all_categories = np.unique(np.concatenate([ref_values, curr_values]))
        
        ref_freq = np.zeros(len(all_categories))
        curr_freq = np.zeros(len(all_categories))
        
        for i, cat in enumerate(all_categories):
            if cat in ref_values:
                ref_freq[i] = ref_counts[np.where(ref_values == cat)[0][0]]
            if cat in curr_values:
                curr_freq[i] = curr_counts[np.where(curr_values == cat)[0][0]]
                
        # Normalize to probabilities
        ref_prob = ref_freq / np.sum(ref_freq)
        curr_prob = curr_freq / np.sum(curr_freq)
        
        # Chi-square test requires frequencies, so we scale current to match reference sample size
        # or just compare distributions. Let's use PSI for categorical as well or Chi-square on counts.
        # For Chi-square, we need expected frequencies.
        
        # Using PSI for categorical is often easier and robust
        psi_value = np.sum((ref_prob - curr_prob) * np.log((ref_prob + 1e-10) / (curr_prob + 1e-10)))
        
        is_drifted = psi_value > 0.2 # Common threshold for PSI
        
        return {
            "drift_type": "categorical",
            "psi": float(psi_value),
            "is_drifted": is_drifted,
            "threshold": 0.2
        }

    def calculate_psi(self, expected: np.ndarray, actual: np.ndarray, buckets: int = 10) -> float:
        """
        Calculate Population Stability Index (PSI).
        A PSI < 0.1 indicates no significant shift.
        A PSI between 0.1 and 0.2 indicates moderate shift.
        A PSI > 0.2 indicates significant shift.
        """
        def scale_range(input, min, max):
            input += -(np.min(input))
            input /= np.max(input) / (max - min)
            input += min
            return input

        breakpoints = np.arange(0, buckets + 1) / (buckets) * 100
        
        if len(expected) == 0 or len(actual) == 0:
            return 0.0

        try:
            breakpoints = np.percentile(expected, breakpoints)
        except ValueError:
            return 0.0

        expected_percents = np.histogram(expected, breakpoints)[0] / len(expected)
        actual_percents = np.histogram(actual, breakpoints)[0] / len(actual)

        def sub_psi(e_perc, a_perc):
            if a_perc == 0:
                a_perc = 0.0001
            if e_perc == 0:
                e_perc = 0.0001

            value = (e_perc - a_perc) * np.log(e_perc / a_perc)
            return value

        psi_value = np.sum([sub_psi(expected_percents[i], actual_percents[i]) for i in range(0, len(expected_percents))])

        return float(psi_value)

    def detect_prediction_drift(
        self, reference_predictions: np.ndarray, current_predictions: np.ndarray
    ) -> Dict[str, Any]:
        """Detect drift in model predictions."""
        logger.info(
            "prediction_drift_start",
            reference_samples=len(reference_predictions),
            current_samples=len(current_predictions),
        )

        # Use KS test on predictions
        ks_statistic, p_value = stats.ks_2samp(reference_predictions, current_predictions)

        drift_score = float(1 - p_value)
        is_drifted = drift_score > self.drift_threshold

        logger.info(
            "prediction_drift_complete",
            drift_score=drift_score,
            is_drifted=is_drifted,
        )

        return {
            "drift_type": "prediction",
            "drift_score": drift_score,
            "threshold": self.drift_threshold,
            "is_drifted": is_drifted,
            "ks_statistic": float(ks_statistic),
            "p_value": float(p_value),
        }

    def detect_performance_drift(
        self, reference_metrics: Dict[str, float], current_metrics: Dict[str, float]
    ) -> Dict[str, Any]:
        """Detect drift in model performance metrics."""
        logger.info("performance_drift_start", metrics=list(reference_metrics.keys()))

        # Calculate relative change in metrics
        drift_scores = {}
        for metric_name in reference_metrics:
            if metric_name in current_metrics:
                ref_value = reference_metrics[metric_name]
                curr_value = current_metrics[metric_name]

                if ref_value != 0:
                    relative_change = abs(curr_value - ref_value) / abs(ref_value)
                    drift_scores[metric_name] = float(relative_change)
                else:
                    drift_scores[metric_name] = 0.0

        # Overall drift score (average of all metrics)
        overall_drift = float(np.mean(list(drift_scores.values())))
        is_drifted = overall_drift > self.drift_threshold

        logger.info(
            "performance_drift_complete",
            overall_drift=overall_drift,
            is_drifted=is_drifted,
        )

        return {
            "drift_type": "performance",
            "drift_score": overall_drift,
            "threshold": self.drift_threshold,
            "is_drifted": is_drifted,
            "metric_drift_scores": drift_scores,
            "reference_metrics": reference_metrics,
            "current_metrics": current_metrics,
        }

    def comprehensive_drift_check(
        self,
        reference_data: Optional[np.ndarray] = None,
        current_data: Optional[np.ndarray] = None,
        reference_predictions: Optional[np.ndarray] = None,
        current_predictions: Optional[np.ndarray] = None,
        reference_metrics: Optional[Dict[str, float]] = None,
        current_metrics: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """Perform comprehensive drift detection."""
        results = {"overall_drifted": False, "checks": []}

        if reference_data is not None and current_data is not None:
            data_drift = self.detect_data_drift(reference_data, current_data)
            results["checks"].append(data_drift)
            if data_drift["is_drifted"]:
                results["overall_drifted"] = True

        if reference_predictions is not None and current_predictions is not None:
            pred_drift = self.detect_prediction_drift(reference_predictions, current_predictions)
            results["checks"].append(pred_drift)
            if pred_drift["is_drifted"]:
                results["overall_drifted"] = True

        if reference_metrics is not None and current_metrics is not None:
            perf_drift = self.detect_performance_drift(reference_metrics, current_metrics)
            results["checks"].append(perf_drift)
            if perf_drift["is_drifted"]:
                results["overall_drifted"] = True

        return results
