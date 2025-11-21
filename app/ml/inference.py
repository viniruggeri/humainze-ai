"""
Módulo de inferência para predição de humor em produção.

Gerencia carregamento de modelos, cache, predições batch e online,
e monitoramento de performance.
"""

import time
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any
from loguru import logger
from collections import deque

from app.ml.training import HumorPredictor
from app.ml.fe import FeatureEngineer
from app.ml.registry import ModelRegistry

try:
    import mlflow
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False


class ModelCache:
    """Cache para modelos carregados em memória."""
    
    def __init__(self, max_size: int = 3):
        self.cache: Dict[str, Any] = {}
        self.access_times: Dict[str, datetime] = {}
        self.max_size = max_size
    
    def get(self, model_version: str) -> Optional[Any]:
        """Obtém modelo do cache."""
        if model_version in self.cache:
            self.access_times[model_version] = datetime.now()
            logger.debug(f"Modelo {model_version} recuperado do cache")
            return self.cache[model_version]
        return None
    
    def set(self, model_version: str, model: Any):
        """Adiciona modelo ao cache."""
        # Limpar cache se estiver cheio
        if len(self.cache) >= self.max_size:
            oldest = min(self.access_times.items(), key=lambda x: x[1])
            self.cache.pop(oldest[0])
            self.access_times.pop(oldest[0])
            logger.info(f"Modelo {oldest[0]} removido do cache (LRU)")
        
        self.cache[model_version] = model
        self.access_times[model_version] = datetime.now()
        logger.info(f"Modelo {model_version} adicionado ao cache")
    
    def clear(self):
        """Limpa todo o cache."""
        self.cache.clear()
        self.access_times.clear()
        logger.info("Cache de modelos limpo")


class InferenceEngine:
    """
    Engine de inferência para predições de humor em produção.
    """
    
    def __init__(
        self,
        models_dir: str = "./models/humor_prediction",
        enable_cache: bool = True,
        monitor_performance: bool = True,
        use_registry: bool = True
    ):
        """
        Inicializa engine de inferência.
        
        Args:
            models_dir: Diretório com modelos salvos (fallback)
            enable_cache: Habilitar cache de modelos
            monitor_performance: Monitorar latência e throughput
            use_registry: Usar MLflow Registry para carregar modelos
        """
        self.models_dir = Path(models_dir)
        self.enable_cache = enable_cache
        self.monitor_performance = monitor_performance
        self.use_registry = use_registry and MLFLOW_AVAILABLE
        
        self.cache = ModelCache() if enable_cache else None
        self.feature_engineer = FeatureEngineer()
        self.registry = ModelRegistry() if self.use_registry else None
        
        # Métricas de performance
        self.prediction_times: deque = deque(maxlen=1000)
        self.prediction_count: int = 0
        self.last_reset: datetime = datetime.now()
        
        # Modelo padrão (carregado na inicialização)
        self.default_model: Optional[Any] = None
        self.default_model_version: str = ""
        
        logger.info(f"InferenceEngine inicializado - Registry: {self.use_registry}")
    
    def load_latest_model(self, model_type: str = "humor_predictor_prod") -> bool:
        """
        Carrega o modelo mais recente disponível (Production).
        
        Args:
            model_type: Nome do modelo no Registry ou tipo de arquivo
        """
        if self.use_registry:
            try:
                logger.info(f"Tentando carregar modelo Production para {model_type} via Registry...")
                model = self.registry.get_production_model(model_type)
                if model:
                    self.default_model = model
                    self.default_model_version = "production"
                    logger.success(f"Modelo Production carregado via Registry: {model_type}")
                    return True
            except Exception as e:
                logger.warning(f"Falha ao carregar do Registry: {e}. Tentando fallback local.")
        
        # Fallback para carregamento local (código antigo)
        return self._load_local_model(model_type)

    def _load_local_model(self, model_type: str) -> bool:
        """
        Carrega modelo do disco local (Legacy/Fallback).
        
        Returns:
            True se carregou com sucesso
        """
        try:
            # Buscar modelos disponíveis
            # Se model_type for o nome do registro (ex: humor_predictor_prod), 
            # tentamos mapear para um tipo de arquivo ou usamos wildcard
            file_pattern = f"*.pkl" if "prod" in model_type else f"{model_type}_*.pkl"
            model_files = list(self.models_dir.glob(file_pattern))
            
            if not model_files:
                logger.error(f"Nenhum modelo encontrado em {self.models_dir}")
                return False
            
            # Pegar o mais recente
            latest_model = max(model_files, key=lambda p: p.stat().st_mtime)
            
            # Carregar modelo
            predictor = HumorPredictor(model_type=model_type)
            predictor.load(str(latest_model))
            
            # Definir como modelo padrão
            self.default_model = predictor
            self.default_model_version = predictor.model_version
            
            # Adicionar ao cache
            if self.enable_cache:
                self.cache.set(predictor.model_version, predictor)
            
            logger.success(
                f"Modelo padrão carregado: {self.default_model_version}"
            )
            
            return True
        
        except Exception as e:
            logger.error(f"Erro ao carregar modelo: {e}")
            return False
    
    def predict(
        self,
        data: pd.DataFrame,
        model_version: Optional[str] = None,
        return_probabilities: bool = False,
        return_features: bool = False
    ) -> Dict[str, Any]:
        """
        Realiza predição de humor.
        
        Args:
            data: DataFrame com dados crus (timestamp, equipe, usuario_id, etc)
            model_version: Versão específica do modelo (None = usar padrão)
            return_probabilities: Se True, retorna probabilidades por classe
            return_features: Se True, retorna features engineered
        
        Returns:
            Dict com predições e metadados
        """
        start_time = time.time()
        
        try:
            # 1. Feature Engineering
            logger.debug(f"Aplicando feature engineering em {len(data)} registros")
            data_transformed = self.feature_engineer.transform(data)
            
            if len(data_transformed) == 0:
                raise ValueError("Nenhum registro válido após feature engineering")
            
            # 2. Selecionar modelo
            if model_version:
                model = self._get_model(model_version)
            else:
                model = self.default_model
            
            if model is None:
                raise ValueError("Nenhum modelo disponível para inferência")
            
            # 3. Preparar features
            X = model.scaler.transform(
                data_transformed[model.feature_names]
            )
            
            # 4. Predição
            predictions = model.model.predict(X)
            probabilities = model.model.predict_proba(X) if return_probabilities else None
            
            # 5. Calcular confiança
            confidence_scores = probabilities.max(axis=1) if probabilities is not None else None
            avg_confidence = float(confidence_scores.mean()) if confidence_scores is not None else None
            
            # 6. Métricas de performance
            inference_time = time.time() - start_time
            
            if self.monitor_performance:
                self.prediction_times.append(inference_time)
                self.prediction_count += len(predictions)
            
            # 7. Montar resposta
            result = {
                "predictions": predictions.tolist(),
                "model_version": model.model_version,
                "model_type": model.model_type,
                "n_samples": len(predictions),
                "inference_time_seconds": inference_time,
                "avg_confidence": avg_confidence,
                "timestamp": datetime.now().isoformat()
            }
            
            if return_probabilities:
                result["probabilities"] = probabilities.tolist()
                result["confidence_scores"] = confidence_scores.tolist()
                result["classes"] = model.classes_.tolist()
            
            if return_features:
                result["features"] = data_transformed[model.feature_names].to_dict('records')
            
            logger.info(
                f"Predição concluída - {len(predictions)} amostras em {inference_time:.3f}s "
                f"({len(predictions)/inference_time:.1f} samples/s)"
            )
            
            return result
        
        except Exception as e:
            logger.error(f"Erro na inferência: {e}")
            raise
    
    def predict_online(
        self,
        record: Dict[str, Any],
        model_version: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Predição online para um único registro.
        
        Args:
            record: Dict com dados do registro
            model_version: Versão do modelo (None = usar padrão)
        
        Returns:
            Dict com predição e probabilidades
        """
        # Converter para DataFrame
        df = pd.DataFrame([record])
        
        # Predição
        result = self.predict(
            df,
            model_version=model_version,
            return_probabilities=True,
            return_features=False
        )
        
        # Simplificar resposta para um único registro
        return {
            "predicted_humor": int(result["predictions"][0]),
            "probabilities": {
                int(cls): float(prob)
                for cls, prob in zip(result["classes"], result["probabilities"][0])
            },
            "confidence": float(result["confidence_scores"][0]),
            "model_version": result["model_version"],
            "inference_time_ms": result["inference_time_seconds"] * 1000
        }
    
    def predict_batch(
        self,
        records: List[Dict[str, Any]],
        batch_size: int = 100,
        model_version: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Predição em batch com processamento por lotes.
        
        Args:
            records: Lista de dicts com dados
            batch_size: Tamanho do batch
            model_version: Versão do modelo
        
        Returns:
            Lista de predições
        """
        results = []
        
        # Processar em batches
        for i in range(0, len(records), batch_size):
            batch = records[i:i + batch_size]
            df = pd.DataFrame(batch)
            
            batch_result = self.predict(
                df,
                model_version=model_version,
                return_probabilities=True
            )
            
            # Formatar resultados individuais
            for j in range(len(batch_result["predictions"])):
                results.append({
                    "predicted_humor": int(batch_result["predictions"][j]),
                    "probabilities": {
                        int(cls): float(batch_result["probabilities"][j][k])
                        for k, cls in enumerate(batch_result["classes"])
                    },
                    "confidence": float(batch_result["confidence_scores"][j])
                })
        
        logger.info(f"Batch prediction concluída: {len(results)} registros")
        
        return results
    
    def _get_model(self, model_version: str) -> HumorPredictor:
        """Obtém modelo (do cache ou carrega do disco)."""
        
        # Tentar cache
        if self.enable_cache:
            cached_model = self.cache.get(model_version)
            if cached_model:
                return cached_model
        
        # Carregar do disco
        logger.info(f"Carregando modelo {model_version} do disco")
        
        model_file = self.models_dir / f"{model_version}.pkl"
        if not model_file.exists():
            raise FileNotFoundError(f"Modelo não encontrado: {model_version}")
        
        # Extrair tipo do modelo do nome do arquivo
        model_type = model_version.split('_')[0]
        
        predictor = HumorPredictor(model_type=model_type)
        predictor.load(str(model_file))
        
        # Adicionar ao cache
        if self.enable_cache:
            self.cache.set(model_version, predictor)
        
        return predictor
    
    def get_performance_metrics(self) -> Dict[str, Any]:
        """
        Retorna métricas de performance da inferência.
        
        Returns:
            Dict com métricas
        """
        if not self.monitor_performance or not self.prediction_times:
            return {}
        
        times = list(self.prediction_times)
        elapsed = (datetime.now() - self.last_reset).total_seconds()
        
        return {
            "total_predictions": self.prediction_count,
            "avg_inference_time_ms": float(np.mean(times) * 1000),
            "p50_inference_time_ms": float(np.percentile(times, 50) * 1000),
            "p95_inference_time_ms": float(np.percentile(times, 95) * 1000),
            "p99_inference_time_ms": float(np.percentile(times, 99) * 1000),
            "throughput_per_second": self.prediction_count / elapsed if elapsed > 0 else 0,
            "uptime_seconds": elapsed,
            "cache_size": len(self.cache.cache) if self.cache else 0
        }
    
    def reset_metrics(self):
        """Reseta métricas de performance."""
        self.prediction_times.clear()
        self.prediction_count = 0
        self.last_reset = datetime.now()
        logger.info("Métricas de performance resetadas")
    
    def list_available_models(self) -> List[Dict[str, Any]]:
        """
        Lista todos os modelos disponíveis.
        
        Returns:
            Lista de dicts com informações dos modelos
        """
        models = []
        
        for model_file in self.models_dir.glob("*.pkl"):
            # Pular arquivos de scaler
            if "_scaler" in model_file.name:
                continue
            
            metadata_file = model_file.parent / f"{model_file.stem}_metadata.json"
            
            if metadata_file.exists():
                import json
                with open(metadata_file, 'r') as f:
                    metadata = json.load(f)
                    
                    models.append({
                        "model_version": metadata.get("model_version"),
                        "model_type": metadata.get("model_type"),
                        "train_accuracy": metadata.get("training_metrics", {}).get("train_metrics", {}).get("accuracy"),
                        "val_accuracy": metadata.get("training_metrics", {}).get("validation_metrics", {}).get("accuracy"),
                        "f1_score": metadata.get("training_metrics", {}).get("train_metrics", {}).get("f1_weighted"),
                        "n_features": metadata.get("training_metrics", {}).get("n_features"),
                        "file_size_mb": model_file.stat().st_size / (1024 * 1024),
                        "created_at": datetime.fromtimestamp(model_file.stat().st_ctime).isoformat()
                    })
        
        # Ordenar por data de criação (mais recente primeiro)
        models.sort(key=lambda x: x["created_at"], reverse=True)
        
        return models
    
    def health_check(self) -> Dict[str, Any]:
        """
        Verifica saúde do engine de inferência.
        
        Returns:
            Dict com status de saúde
        """
        is_healthy = self.default_model is not None
        
        return {
            "status": "healthy" if is_healthy else "unhealthy",
            "default_model_loaded": self.default_model is not None,
            "default_model_version": self.default_model_version,
            "cache_enabled": self.enable_cache,
            "cache_size": len(self.cache.cache) if self.cache else 0,
            "available_models": len(list(self.models_dir.glob("*.pkl"))),
            "total_predictions": self.prediction_count,
            "uptime_seconds": (datetime.now() - self.last_reset).total_seconds()
        }


# Instância global do engine (singleton)
_inference_engine: Optional[InferenceEngine] = None


def get_inference_engine() -> InferenceEngine:
    """
    Retorna instância global do InferenceEngine (singleton).
    
    Returns:
        InferenceEngine
    """
    global _inference_engine
    
    if _inference_engine is None:
        _inference_engine = InferenceEngine()
        _inference_engine.load_latest_model()
    
    return _inference_engine


if __name__ == "__main__":
    # Teste do módulo
    engine = InferenceEngine()
    
    # Carregar modelo
    if engine.load_latest_model():
        # Teste de predição online
        test_record = {
            "timestamp": "2025-01-15 10:30:00",
            "equipe": "IA",
            "usuario_id": 5,
            "categoria": 3,
            "temperatura": 23.5,
            "umidade": 60.0,
            "luminosidade": 320.0,
            "carga_trabalho": 35.0
        }
        
        result = engine.predict_online(test_record)
        
        print("\n=== PREDIÇÃO ONLINE ===")
        print(f"Humor predito: {result['predicted_humor']}")
        print(f"Confiança: {result['confidence']:.2%}")
        print(f"Probabilidades: {result['probabilities']}")
        print(f"Latência: {result['inference_time_ms']:.2f}ms")
        
        # Métricas
        print("\n=== MÉTRICAS DE PERFORMANCE ===")
        metrics = engine.get_performance_metrics()
        for key, value in metrics.items():
            print(f"{key}: {value}")
