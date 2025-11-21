"""
Model Registry Management.
Handles model versioning, stage transitions, and retrieval using MLflow.
"""
import mlflow
from mlflow.tracking import MlflowClient
from typing import Optional, Dict, Any, List
from loguru import logger
from datetime import datetime

class ModelRegistry:
    """
    Manages the lifecycle of models in the MLflow Registry.
    """
    
    def __init__(self, registry_uri: str = None):
        if registry_uri:
            mlflow.set_registry_uri(registry_uri)
        self.client = MlflowClient()
        
    def register_model(
        self, 
        run_id: str, 
        model_name: str, 
        artifact_path: str = "model"
    ) -> Any:
        """
        Registers a model from a run to the registry.
        """
        try:
            model_uri = f"runs:/{run_id}/{artifact_path}"
            model_version = mlflow.register_model(model_uri, model_name)
            logger.info(f"Model registered: {model_name} version {model_version.version}")
            return model_version
        except Exception as e:
            logger.error(f"Failed to register model: {e}")
            raise

    def transition_model_stage(
        self, 
        model_name: str, 
        version: str, 
        stage: str, 
        archive_existing_versions: bool = True
    ):
        """
        Transitions a model version to a new stage (e.g., Staging, Production).
        """
        valid_stages = ["None", "Staging", "Production", "Archived"]
        if stage not in valid_stages:
            raise ValueError(f"Invalid stage: {stage}. Must be one of {valid_stages}")
            
        try:
            self.client.transition_model_version_stage(
                name=model_name,
                version=version,
                stage=stage,
                archive_existing_versions=archive_existing_versions
            )
            logger.success(f"Transitioned {model_name} v{version} to {stage}")
        except Exception as e:
            logger.error(f"Failed to transition model stage: {e}")
            raise

    def get_production_model(self, model_name: str) -> Optional[Any]:
        """
        Loads the current Production model for inference.
        """
        try:
            model_uri = f"models:/{model_name}/Production"
            model = mlflow.sklearn.load_model(model_uri)
            logger.info(f"Loaded Production model for {model_name}")
            return model
        except Exception as e:
            logger.warning(f"No Production model found for {model_name}: {e}")
            return None

    def get_latest_version(self, model_name: str, stages: List[str] = None) -> Optional[str]:
        """Gets the latest version number for a given stage."""
        try:
            versions = self.client.get_latest_versions(model_name, stages=stages)
            if versions:
                return versions[0].version
            return None
        except Exception as e:
            logger.warning(f"Could not get latest version for {model_name}: {e}")
            return None

    def promote_if_better(
        self, 
        model_name: str, 
        new_run_id: str, 
        metric_name: str = "f1_weighted", 
        higher_is_better: bool = True
    ) -> bool:
        """
        Compares a new model run against the current Production model.
        Promotes to Production if the new model is better.
        """
        # 1. Get new model metrics
        new_run = self.client.get_run(new_run_id)
        new_metric = new_run.data.metrics.get(metric_name)
        
        if new_metric is None:
            logger.warning(f"Metric {metric_name} not found in new run.")
            return False
            
        # 2. Get current Production model
        try:
            prod_versions = self.client.get_latest_versions(model_name, stages=["Production"])
        except Exception:
            # Model might not exist yet in registry
            prod_versions = []
        
        if not prod_versions:
            logger.info(f"No Production model exists. Promoting new model automatically.")
            version = self.register_model(new_run_id, model_name)
            self.transition_model_stage(model_name, version.version, "Production")
            return True
            
        prod_run_id = prod_versions[0].run_id
        prod_run = self.client.get_run(prod_run_id)
        prod_metric = prod_run.data.metrics.get(metric_name)
        
        logger.info(f"Comparing models: New ({new_metric:.4f}) vs Production ({prod_metric:.4f})")
        
        # 3. Compare
        is_better = False
        if higher_is_better:
            is_better = new_metric > prod_metric
        else:
            is_better = new_metric < prod_metric
            
        if is_better:
            logger.success("New model is better! Promoting to Production.")
            version = self.register_model(new_run_id, model_name)
            self.transition_model_stage(model_name, version.version, "Production")
            return True
        else:
            logger.info("New model is not better. Keeping current Production model.")
            return False
