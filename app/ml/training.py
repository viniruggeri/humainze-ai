"""
Módulo de treinamento de modelos ML para predição de humor.

Suporta múltiplos algoritmos:
- Random Forest Classifier
- Gradient Boosting
- XGBoost
- LightGBM
- Neural Network (MLP)
"""

import joblib
import json
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import Dict, Optional, Tuple, Any
from loguru import logger

try:
    import mlflow
    from mlflow import sklearn as mlflow_sklearn
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False
    logger.warning("MLflow não disponível. Instale: pip install mlflow")

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.model_selection import cross_val_score

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    logger.warning("XGBoost não disponível")

try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False
    logger.warning("LightGBM não disponível")


class HumorPredictor:
    """
    Classe para treinamento e predição de humor.
    """
    
    def __init__(
        self,
        model_type: str = "random_forest",
        random_state: int = 42,
        experiment_name: str = "humor_prediction"
    ):
        """
        Inicializa o preditor de humor.
        
        Args:
            model_type: Tipo de modelo ('random_forest', 'gradient_boosting', 
                       'xgboost', 'lightgbm', 'mlp')
            random_state: Seed para reprodutibilidade
            experiment_name: Nome do experimento MLflow
        """
        self.model_type = model_type
        self.random_state = random_state
        self.experiment_name = experiment_name
        self.model = None
        self.scaler = StandardScaler()
        self.feature_names: list = []
        self.classes_: np.ndarray = np.array([])
        self.training_metrics: Dict = {}
        self.model_version: str = ""
        
        if MLFLOW_AVAILABLE:
            mlflow.set_experiment(self.experiment_name)
        
        logger.info(f"HumorPredictor inicializado com modelo: {model_type}")
    
    def _create_model(self) -> Any:
        """Cria instância do modelo baseado no tipo especificado."""
        
        if self.model_type == "random_forest":
            return RandomForestClassifier(
                n_estimators=200,
                max_depth=15,
                min_samples_split=10,
                min_samples_leaf=4,
                max_features='sqrt',
                class_weight='balanced',
                random_state=self.random_state,
                n_jobs=-1,
                verbose=0
            )
        
        elif self.model_type == "gradient_boosting":
            return GradientBoostingClassifier(
                n_estimators=150,
                learning_rate=0.1,
                max_depth=7,
                min_samples_split=10,
                min_samples_leaf=4,
                subsample=0.8,
                random_state=self.random_state,
                verbose=0
            )
        
        elif self.model_type == "xgboost":
            if not XGBOOST_AVAILABLE:
                raise ImportError("XGBoost não instalado. Use: pip install xgboost")
            
            return xgb.XGBClassifier(
                n_estimators=150,
                learning_rate=0.1,
                max_depth=7,
                min_child_weight=3,
                subsample=0.8,
                colsample_bytree=0.8,
                gamma=0.1,
                random_state=self.random_state,
                use_label_encoder=False,
                eval_metric='mlogloss',
                n_jobs=-1
            )
        
        elif self.model_type == "lightgbm":
            if not LIGHTGBM_AVAILABLE:
                raise ImportError("LightGBM não instalado. Use: pip install lightgbm")
            
            return lgb.LGBMClassifier(
                n_estimators=150,
                learning_rate=0.1,
                max_depth=7,
                num_leaves=31,
                min_child_samples=20,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=self.random_state,
                verbose=-1,
                n_jobs=-1
            )
        
        elif self.model_type == "mlp":
            return MLPClassifier(
                hidden_layer_sizes=(128, 64, 32),
                activation='relu',
                solver='adam',
                alpha=0.0001,
                batch_size=64,
                learning_rate='adaptive',
                learning_rate_init=0.001,
                max_iter=200,
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=10,
                random_state=self.random_state,
                verbose=False
            )
        
        else:
            raise ValueError(
                f"Modelo '{self.model_type}' não suportado. "
                f"Opções: random_forest, gradient_boosting, xgboost, lightgbm, mlp"
            )
    
    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None
    ) -> Dict:
        """
        Treina o modelo de predição de humor.
        
        Args:
            X_train: Features de treino
            y_train: Target de treino (humor: 1-5)
            X_val: Features de validação (opcional)
            y_val: Target de validação (opcional)
        
        Returns:
            Dict com métricas de treino
        """
        logger.info(
            f"Iniciando treinamento {self.model_type} - "
            f"Samples: {len(X_train)}, Features: {X_train.shape[1]}"
        )
        
        # Armazenar feature names
        self.feature_names = list(X_train.columns)
        
        # Normalizar features
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        # Criar e treinar modelo
        self.model = self._create_model()
        
        start_time = datetime.now()
        
        # MLflow Run
        if MLFLOW_AVAILABLE:
            mlflow.start_run(run_name=f"{self.model_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
            mlflow.log_param("model_type", self.model_type)
            mlflow.log_param("n_samples", len(X_train))
            mlflow.log_param("n_features", X_train.shape[1])
            # Log hyperparameters
            if hasattr(self.model, 'get_params'):
                mlflow.log_params(self.model.get_params())

        try:
            self.model.fit(X_train_scaled, y_train)
            training_time = (datetime.now() - start_time).total_seconds()
            
            # Armazenar classes
            self.classes_ = self.model.classes_
            
            # Predições de treino
            y_train_pred = self.model.predict(X_train_scaled)
            y_train_proba = self.model.predict_proba(X_train_scaled)
            
            # Métricas de treino
            train_metrics = self._calculate_metrics(y_train, y_train_pred, y_train_proba)
            
            if MLFLOW_AVAILABLE:
                for k, v in train_metrics.items():
                    mlflow.log_metric(f"train_{k}", v)
                mlflow.log_metric("training_time", training_time)

            # Cross-validation
            logger.info("Executando cross-validation (5-fold)...")
            cv_scores = cross_val_score(
                self.model, X_train_scaled, y_train, 
                cv=5, scoring='accuracy', n_jobs=-1
            )
            
            if MLFLOW_AVAILABLE:
                mlflow.log_metric("cv_accuracy_mean", float(cv_scores.mean()))
                mlflow.log_metric("cv_accuracy_std", float(cv_scores.std()))

            # Métricas de validação (se fornecidas)
            val_metrics = {}
            if X_val is not None and y_val is not None:
                X_val_scaled = self.scaler.transform(X_val)
                y_val_pred = self.model.predict(X_val_scaled)
                y_val_proba = self.model.predict_proba(X_val_scaled)
                val_metrics = self._calculate_metrics(y_val, y_val_pred, y_val_proba)
                logger.info(f"Validação - Accuracy: {val_metrics['accuracy']:.4f}")
                
                if MLFLOW_AVAILABLE:
                    for k, v in val_metrics.items():
                        mlflow.log_metric(f"val_{k}", v)
            
            # Feature importance (se disponível)
            feature_importance = self._get_feature_importance()
            if MLFLOW_AVAILABLE and feature_importance:
                mlflow.log_dict(feature_importance, "feature_importance.json")
            
            # Gerar versão do modelo
            self.model_version = f"{self.model_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            
            # Log Model to MLflow
            if MLFLOW_AVAILABLE:
                mlflow_sklearn.log_model(self.model, "model")
                # Log scaler as artifact
                joblib.dump(self.scaler, "scaler.pkl")
                mlflow.log_artifact("scaler.pkl")
                Path("scaler.pkl").unlink() # Clean up

            # Consolidar métricas
            self.training_metrics = {
                "model_type": self.model_type,
                "model_version": self.model_version,
                "training_time_seconds": training_time,
                "train_samples": len(X_train),
                "n_features": X_train.shape[1],
                "train_metrics": train_metrics,
                "cv_accuracy_mean": float(cv_scores.mean()),
                "cv_accuracy_std": float(cv_scores.std()),
                "validation_metrics": val_metrics,
                "feature_importance": feature_importance,
                "classes": self.classes_.tolist(),
                "timestamp": datetime.now().isoformat()
            }
            
            logger.success(
                f"Treinamento concluído - Accuracy: {train_metrics['accuracy']:.4f}, "
                f"F1-Score: {train_metrics['f1_weighted']:.4f}"
            )
            
            return self.training_metrics
            
        finally:
            if MLFLOW_AVAILABLE:
                mlflow.end_run()
    
    def predict(
        self,
        X: pd.DataFrame,
        return_proba: bool = False
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Faz predições de humor.
        
        Args:
            X: Features para predição
            return_proba: Se True, retorna também as probabilidades
        
        Returns:
            Tuple (predictions, probabilities) ou apenas predictions
        """
        if self.model is None:
            raise ValueError("Modelo não treinado. Execute .train() primeiro.")
        
        # Garantir mesmas features
        if list(X.columns) != self.feature_names:
            logger.warning("Features diferentes do treino, reordenando...")
            X = X[self.feature_names]
        
        # Normalizar
        X_scaled = self.scaler.transform(X)
        
        # Predição
        predictions = self.model.predict(X_scaled)
        
        if return_proba:
            probabilities = self.model.predict_proba(X_scaled)
            return predictions, probabilities
        
        return predictions, None
    
    def predict_single(
        self,
        features: Dict[str, float]
    ) -> Tuple[int, Dict[int, float], float]:
        """
        Predição para um único registro.
        
        Args:
            features: Dict com valores das features
        
        Returns:
            Tuple (predicted_humor, class_probabilities, confidence)
        """
        # Criar DataFrame
        df = pd.DataFrame([features])
        
        # Garantir todas as features
        for feat in self.feature_names:
            if feat not in df.columns:
                df[feat] = 0.0
        
        df = df[self.feature_names]
        
        # Predição
        predictions, probabilities = self.predict(df, return_proba=True)
        
        predicted_class = int(predictions[0])
        proba_dict = {
            int(cls): float(prob) 
            for cls, prob in zip(self.classes_, probabilities[0])
        }
        confidence = float(probabilities[0].max())
        
        return predicted_class, proba_dict, confidence
    
    def _calculate_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: np.ndarray
    ) -> Dict:
        """Calcula métricas de classificação."""
        
        metrics = {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision_weighted": float(precision_score(y_true, y_pred, average='weighted', zero_division=0)),
            "recall_weighted": float(recall_score(y_true, y_pred, average='weighted', zero_division=0)),
            "f1_weighted": float(f1_score(y_true, y_pred, average='weighted', zero_division=0)),
            "precision_macro": float(precision_score(y_true, y_pred, average='macro', zero_division=0)),
            "recall_macro": float(recall_score(y_true, y_pred, average='macro', zero_division=0)),
            "f1_macro": float(f1_score(y_true, y_pred, average='macro', zero_division=0))
        }
        
        # ROC AUC (multiclass)
        try:
            y_true_bin = label_binarize(y_true, classes=self.classes_)
            if y_true_bin.shape[1] > 1:
                metrics["roc_auc_ovr"] = float(
                    roc_auc_score(y_true_bin, y_proba, average='weighted', multi_class='ovr')
                )
        except Exception as e:
            logger.debug(f"ROC AUC não calculado: {e}")
        
        return metrics
    
    def _get_feature_importance(self) -> Dict[str, float]:
        """Obtém importância das features (se disponível)."""
        
        if hasattr(self.model, 'feature_importances_'):
            importances = self.model.feature_importances_
            
            # Top 20 features
            indices = np.argsort(importances)[::-1][:20]
            
            return {
                self.feature_names[i]: float(importances[i])
                for i in indices
            }
        
        return {}
    
    def save(self, save_dir: str):
        """
        Salva modelo treinado.
        
        Args:
            save_dir: Diretório para salvar o modelo
        """
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        
        # Salvar modelo
        model_file = save_path / f"{self.model_version}.pkl"
        joblib.dump(self.model, model_file)
        
        # Salvar scaler
        scaler_file = save_path / f"{self.model_version}_scaler.pkl"
        joblib.dump(self.scaler, scaler_file)
        
        # Salvar metadados
        metadata = {
            "model_type": self.model_type,
            "model_version": self.model_version,
            "feature_names": self.feature_names,
            "classes": self.classes_.tolist(),
            "training_metrics": self.training_metrics
        }
        
        metadata_file = save_path / f"{self.model_version}_metadata.json"
        with open(metadata_file, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        logger.success(f"Modelo salvo em {save_path}")
    
    def load(self, model_path: str):
        """
        Carrega modelo treinado.
        
        Args:
            model_path: Caminho para o arquivo .pkl do modelo
        """
        model_file = Path(model_path)
        
        if not model_file.exists():
            raise FileNotFoundError(f"Modelo não encontrado: {model_path}")
        
        # Carregar modelo
        self.model = joblib.load(model_file)
        
        # Carregar scaler
        scaler_file = model_file.parent / f"{model_file.stem}_scaler.pkl"
        if scaler_file.exists():
            self.scaler = joblib.load(scaler_file)
        
        # Carregar metadados
        metadata_file = model_file.parent / f"{model_file.stem}_metadata.json"
        if metadata_file.exists():
            with open(metadata_file, 'r') as f:
                metadata = json.load(f)
                self.model_type = metadata.get("model_type", "unknown")
                self.model_version = metadata.get("model_version", "")
                self.feature_names = metadata.get("feature_names", [])
                self.classes_ = np.array(metadata.get("classes", []))
                self.training_metrics = metadata.get("training_metrics", {})
        
        logger.success(f"Modelo carregado: {self.model_version}")


def train_and_evaluate_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_types: list = None,
    save_dir: str = "./models/humor_prediction"
) -> Dict[str, Dict]:
    """
    Treina e avalia múltiplos modelos, retornando o melhor.
    
    Args:
        X_train: Features de treino
        y_train: Target de treino
        X_test: Features de teste
        y_test: Target de teste
        model_types: Lista de tipos de modelo para treinar
        save_dir: Diretório para salvar modelos
    
    Returns:
        Dict com resultados de todos os modelos
    """
    if model_types is None:
        model_types = ["random_forest", "gradient_boosting"]
        if XGBOOST_AVAILABLE:
            model_types.append("xgboost")
        if LIGHTGBM_AVAILABLE:
            model_types.append("lightgbm")
    
    results = {}
    best_model = None
    best_f1 = 0.0
    
    for model_type in model_types:
        logger.info(f"\n{'='*60}")
        logger.info(f"Treinando modelo: {model_type.upper()}")
        logger.info(f"{'='*60}")
        
        try:
            predictor = HumorPredictor(model_type=model_type)
            
            # Treinar
            train_results = predictor.train(X_train, y_train, X_test, y_test)
            
            # Salvar
            predictor.save(save_dir)
            
            # Armazenar resultados
            results[model_type] = train_results
            
            # Verificar se é o melhor
            f1_score = train_results["validation_metrics"].get("f1_weighted", 0)
            if f1_score > best_f1:
                best_f1 = f1_score
                best_model = model_type
        
        except Exception as e:
            logger.error(f"Erro ao treinar {model_type}: {e}")
            continue
    
    logger.info(f"\n{'='*60}")
    logger.success(f"MELHOR MODELO: {best_model} (F1={best_f1:.4f})")
    logger.info(f"{'='*60}\n")
    
    return results


if __name__ == "__main__":
    # Teste do módulo
    from app.ml.fe import load_and_prepare_dataset
    from pathlib import Path
    
    csv_path = Path(__file__).parent.parent / "storage" / "data" / "humanize_synthetic_dataset.csv"
    
    X_train, X_test, y_train, y_test = load_and_prepare_dataset(str(csv_path))
    
    results = train_and_evaluate_models(
        X_train, y_train, X_test, y_test,
        model_types=["random_forest", "gradient_boosting"]
    )
    
    print("\n=== RESUMO DOS RESULTADOS ===")
    for model_type, metrics in results.items():
        print(f"\n{model_type.upper()}:")
        print(f"  Accuracy: {metrics['train_metrics']['accuracy']:.4f}")
        print(f"  F1-Score: {metrics['train_metrics']['f1_weighted']:.4f}")
        if metrics['validation_metrics']:
            print(f"  Val Accuracy: {metrics['validation_metrics']['accuracy']:.4f}")
