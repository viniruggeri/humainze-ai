"""
Automated ML Pipeline.
Orchestrates Data Loading -> Validation -> Feature Engineering -> Training -> Evaluation -> Registration.
"""
import pandas as pd
from pathlib import Path
from loguru import logger
import mlflow

from app.ml.fe import FeatureEngineer, load_and_prepare_dataset
from app.ml.training import HumorPredictor
from app.ml.validation import DataValidator
from app.ml.registry import ModelRegistry
from app.core.config import get_settings

class MLPipeline:
    """
    End-to-end ML Pipeline for Humanize AI.
    """
    
    def __init__(self, experiment_name: str = "humor_prediction_prod"):
        self.experiment_name = experiment_name
        self.registry = ModelRegistry()
        self.fe = FeatureEngineer()
        
        # Ensure experiment exists
        mlflow.set_experiment(experiment_name)
        
    def run(self, data_path: str, model_type: str = "random_forest"):
        """
        Executes the full training pipeline.
        """
        logger.info(f"Starting ML Pipeline for {model_type}...")
        
        # 1. Data Loading
        logger.info("Step 1: Loading Data")
        try:
            # Assuming CSV for now, but could be DB query
            df_raw = pd.read_csv(data_path)
            df_raw['timestamp'] = pd.to_datetime(df_raw['timestamp'])
        except Exception as e:
            logger.error(f"Failed to load data: {e}")
            return
            
        # 2. Data Validation (Raw)
        logger.info("Step 2: Validating Raw Data")
        try:
            DataValidator.validate_raw_data(df_raw)
        except ValueError as e:
            logger.error(f"Pipeline stopped due to validation error: {e}")
            return

        # 3. Feature Engineering
        logger.info("Step 3: Feature Engineering")
        df_processed = self.fe.fit_transform(df_raw)
        
        # 4. Data Validation (Processed)
        logger.info("Step 4: Validating Training Data")
        try:
            DataValidator.validate_training_data(df_processed)
        except Exception as e:
            logger.error(f"Pipeline stopped due to schema error: {e}")
            return

        # Split Data
        # Using a simple time-based split for production simulation
        train_size = int(len(df_processed) * 0.8)
        train_df = df_processed.iloc[:train_size]
        val_df = df_processed.iloc[train_size:]
        
        X_train = train_df[self.fe.feature_columns]
        y_train = train_df['humor']
        X_val = val_df[self.fe.feature_columns]
        y_val = val_df['humor']

        # 5. Training & Evaluation (with MLflow logging inside)
        logger.info(f"Step 5: Training Model ({model_type})")
        predictor = HumorPredictor(model_type=model_type, experiment_name=self.experiment_name)
        
        # This method already logs to MLflow
        results = predictor.train(X_train, y_train, X_val, y_val)
        
        # 6. Model Registry & Promotion
        logger.info("Step 6: Checking for Promotion")
        
        # Get the run_id from the active run (or stored in results if we modified train to return it)
        # Since predictor.train() starts/ends a run, we need to capture the run_id.
        # Let's assume we can get the last run from the experiment for this user/context
        
        last_run = mlflow.search_runs(experiment_names=[self.experiment_name], max_results=1).iloc[0]
        run_id = last_run.run_id
        
        promoted = self.registry.promote_if_better(
            model_name="humor_predictor_prod",
            new_run_id=run_id,
            metric_name="val_f1_weighted"
        )
        
        if promoted:
            logger.success("Pipeline completed successfully: Model Promoted to Production.")
        else:
            logger.info("Pipeline completed: Model trained but not promoted.")

if __name__ == "__main__":
    # Example usage
    pipeline = MLPipeline()
    # Point to your data source
    data_file = Path(__file__).parent.parent / "storage" / "data" / "humanize_synthetic_dataset.csv"
    if data_file.exists():
        pipeline.run(str(data_file))
    else:
        logger.warning("Data file not found. Run synthetic data generator first.")
