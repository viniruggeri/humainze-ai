"""
Detecção de pontos de atenção usando Isolation Forest + SHAP.

Identifica outliers no humor da equipe e explica as causas usando SHAP.
Destaca pontos que requerem atenção do gestor.
"""

import numpy as np
import pandas as pd
from datetime import datetime
from typing import Dict, List, Optional, Any, Tuple
from loguru import logger
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.preprocessing import StandardScaler

try:
    import mlflow
    from mlflow import sklearn as mlflow_sklearn
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False
    logger.warning("MLflow não disponível. Instale: pip install mlflow")

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    logger.warning("SHAP não disponível. Instale: pip install shap")


class AttentionPointDetector:
    """
    Detector de pontos de atenção no humor das equipes.
    
    Usa IsolationForest para detectar anomalias e SHAP para explicar.
    """
    
    def __init__(
        self,
        contamination: float = 0.1,
        random_state: int = 42,
        experiment_name: str = "attention_points"
    ):
        """
        Inicializa detector de pontos de atenção.
        
        Args:
            contamination: Proporção esperada de outliers (0.1 = 10%)
            random_state: Seed para reprodutibilidade
            experiment_name: Nome do experimento MLflow
        """
        self.contamination = contamination
        self.random_state = random_state
        self.experiment_name = experiment_name
        
        self.iforest_models: Dict[str, IsolationForest] = {}
        self.explainer_models: Dict[str, RandomForestRegressor] = {}
        self.scalers: Dict[str, StandardScaler] = {}
        self.feature_names: List[str] = []
        
        if MLFLOW_AVAILABLE:
            mlflow.set_experiment(self.experiment_name)
        
        logger.info(f"AttentionPointDetector inicializado (contamination={contamination})")
    
    def prepare_features(
        self,
        df: pd.DataFrame,
        team_id: Optional[str] = None
    ) -> Tuple[pd.DataFrame, np.ndarray]:
        """
        Prepara features para detecção de anomalias.
        
        Args:
            df: DataFrame com dados [timestamp, equipe, humor, temperatura, umidade, luminosidade, carga_trabalho]
            team_id: Filtrar por equipe específica
        
        Returns:
            Tuple (features_df, humor_values)
        """
        df = df.copy()
        
        # Filtrar por equipe
        if team_id:
            df = df[df['equipe'] == team_id]
        
        if len(df) < 10:
            logger.warning(f"Dados insuficientes para equipe {team_id}: {len(df)} registros")
            return pd.DataFrame(), np.empty((0,))
        
        # Converter timestamp
        if not pd.api.types.is_datetime64_any_dtype(df['timestamp']):
            df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        # Features temporais
        df['hour'] = df['timestamp'].dt.hour
        df['day_of_week'] = df['timestamp'].dt.dayofweek
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        df['is_business_hours'] = ((df['hour'] >= 8) & (df['hour'] <= 18)).astype(int)
        
        # Features ambientais
        df['thermal_comfort'] = (
            -42.379 + 
            2.04901523 * df['temperatura'] + 
            10.14333127 * df['umidade'] -
            0.22475541 * df['temperatura'] * df['umidade']
        )
        df['temp_umid_interaction'] = df['temperatura'] * df['umidade']
        
        # Selecionar features para o modelo
        feature_cols = [
            'temperatura', 'umidade', 'luminosidade', 'carga_trabalho',
            'thermal_comfort', 'temp_umid_interaction',
            'hour', 'day_of_week', 'is_weekend', 'is_business_hours'
        ]
        
        self.feature_names = feature_cols
        
        X = df[feature_cols]
        y = np.asarray(df['humor'].values)
        
        # Adicionar metadata para referência posterior
        cols_to_keep = ['timestamp', 'equipe', 'humor'] + feature_cols
        if 'usuario_id' in df.columns:
            cols_to_keep.insert(2, 'usuario_id')
            
        df_result = df[cols_to_keep].copy()
        
        return df_result, y
    
    def train(
        self,
        df: pd.DataFrame,
        team_id: str
    ) -> Dict[str, Any]:
        """
        Treina IsolationForest e modelo explicador para uma equipe.
        
        Args:
            df: DataFrame com dados históricos
            team_id: ID da equipe
        
        Returns:
            Dict com resultados do treino
        """
        logger.info(f"Treinando detector de anomalias para equipe {team_id}")
        
        # Preparar features
        df_features, y = self.prepare_features(df, team_id)
        
        if len(df_features) < 10:
            return {
                "success": False,
                "error": "insufficient_data",
                "team_id": team_id,
                "samples": len(df_features)
            }
        
        X = df_features[self.feature_names].values
        
        # Normalizar features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Start MLflow run
        if MLFLOW_AVAILABLE:
            mlflow.start_run(run_name=f"attention_{team_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
            mlflow.log_param("team_id", team_id)
            mlflow.log_param("contamination", self.contamination)
            mlflow.log_param("n_samples", len(X))

        try:
            # Treinar Isolation Forest
            iforest = IsolationForest(
                contamination=self.contamination,
                random_state=self.random_state,
                n_estimators=100
            )
            iforest.fit(X_scaled)
            
            # Detectar anomalias no conjunto de treino
            anomaly_labels = iforest.predict(X_scaled)  # -1 = anomalia, 1 = normal
            anomaly_scores = iforest.score_samples(X_scaled)
            
            n_anomalies = np.sum(anomaly_labels == -1)
            anomaly_rate = float(n_anomalies / len(X))
            
            if MLFLOW_AVAILABLE:
                mlflow.log_metric("anomalies_detected", n_anomalies)
                mlflow.log_metric("anomaly_rate", anomaly_rate)
                mlflow_sklearn.log_model(iforest, "iforest_model")

            # Treinar modelo explicador (Random Forest para prever humor)
            explainer = RandomForestRegressor(
                n_estimators=100,
                max_depth=10,
                random_state=self.random_state,
                n_jobs=-1
            )
            explainer.fit(X_scaled, y)
            
            if MLFLOW_AVAILABLE:
                mlflow_sklearn.log_model(explainer, "explainer_model")
                # Log feature importance
                importances = {
                    name: float(imp)
                    for name, imp in zip(self.feature_names, explainer.feature_importances_)
                }
                mlflow.log_dict(importances, "feature_importance.json")

            # Armazenar modelos
            self.iforest_models[team_id] = iforest
            self.explainer_models[team_id] = explainer
            self.scalers[team_id] = scaler
            
            logger.success(
                f"Detector treinado para {team_id} - "
                f"{n_anomalies} anomalias detectadas ({anomaly_rate*100:.1f}%)"
            )
            
            return {
                "success": True,
                "team_id": team_id,
                "training_samples": len(X),
                "anomalies_detected": int(n_anomalies),
                "anomaly_rate": anomaly_rate,
                "feature_importances": {
                    name: float(imp)
                    for name, imp in zip(self.feature_names, explainer.feature_importances_)
                },
                "trained_at": datetime.now().isoformat()
            }
        finally:
            if MLFLOW_AVAILABLE:
                mlflow.end_run()
    
    def detect_attention_points(
        self,
        df: pd.DataFrame,
        team_id: str,
        top_n: int = 10
    ) -> Dict[str, Any]:
        """
        Detecta pontos de atenção para uma equipe.
        
        Args:
            df: DataFrame com dados recentes
            team_id: ID da equipe
            top_n: Número de pontos de atenção a retornar
        
        Returns:
            Dict com pontos de atenção e explicações
        """
        if team_id not in self.iforest_models:
            return {
                "success": False,
                "error": "model_not_trained",
                "team_id": team_id
            }
        
        # Preparar features
        df_features, y = self.prepare_features(df, team_id)
        
        if len(df_features) < 1:
            return {
                "success": False,
                "error": "no_data",
                "team_id": team_id
            }
        
        X = df_features[self.feature_names].values
        
        # Normalizar
        scaler = self.scalers[team_id]
        X_scaled = scaler.transform(X)
        
        # Detectar anomalias
        iforest = self.iforest_models[team_id]
        anomaly_labels = iforest.predict(X_scaled)
        anomaly_scores = iforest.score_samples(X_scaled)
        
        # Adicionar ao DataFrame
        df_features['is_anomaly'] = anomaly_labels == -1
        df_features['anomaly_score'] = -anomaly_scores  # Inverter: maior = mais anômalo
        
        # Filtrar apenas anomalias
        anomalies_df = df_features[df_features['is_anomaly']].copy()
        
        if len(anomalies_df) == 0:
            return {
                "success": True,
                "team_id": team_id,
                "attention_points": [],
                "summary": {
                    "total_samples": len(df_features),
                    "anomalies_detected": 0,
                    "anomaly_rate": 0.0
                },
                "generated_at": datetime.now().isoformat()
            }
        
        # Ordenar por score (mais anômalos primeiro)
        anomalies_df = anomalies_df.nlargest(min(top_n, len(anomalies_df)), 'anomaly_score')
        
        # Gerar explicações para cada ponto de atenção
        attention_points = []
        
        explainer_model = self.explainer_models[team_id]
        
        for idx, row in anomalies_df.iterrows():
            features_dict = row[self.feature_names].to_dict()
            X_point = scaler.transform([list(features_dict.values())])
            predicted_humor = explainer_model.predict(X_point)[0]
            actual_humor = row['humor']
            humor_deviation = actual_humor - predicted_humor
            # Explicação usando SHAP se disponível
            if SHAP_AVAILABLE:
                feature_contributions = self._explain_with_shap(
                    X_point,
                    explainer_model,
                    self.feature_names
                )
            else:
                feature_contributions = self._explain_with_feature_importance(
                    features_dict,
                    explainer_model,
                    self.feature_names
                )
            severity = self._classify_severity(row['anomaly_score'], humor_deviation)
            suggestion = self._generate_suggestion(
                features_dict,
                actual_humor,
                predicted_humor,
                feature_contributions
            )
            attention_points.append({
                "date": row['timestamp'].isoformat(),
                "timestamp": row['timestamp'].isoformat(),
                "usuario_id": int(row['usuario_id']) if 'usuario_id' in row else None,
                "actual_humor": int(actual_humor),
                "expected_humor": float(predicted_humor),
                "deviation": float(humor_deviation),
                "anomaly_score": float(row['anomaly_score']),
                "severity": severity,
                "environmental_factors": {
                    "temperatura": float(row['temperatura']),
                    "umidade": float(row['umidade']),
                    "luminosidade": float(row['luminosidade']),
                    "carga_trabalho": float(row['carga_trabalho']),
                    "thermal_comfort": float(row['thermal_comfort'])
                },
                "temporal_context": {
                    "hour": int(row['hour']),
                    "day_of_week": int(row['day_of_week']),
                    "is_weekend": bool(row['is_weekend']),
                    "is_business_hours": bool(row['is_business_hours'])
                },
                "top_contributing_factors": feature_contributions[:3],
                "suggestion": suggestion
            })
            
        return {
            "success": True,
            "team_id": team_id,
            "attention_points": attention_points,
            "summary": {
                "total_samples": len(df_features),
                "anomalies_detected": int(df_features['is_anomaly'].sum()),
                "anomaly_rate": float(df_features['is_anomaly'].mean()),
                "avg_anomaly_score": float(anomalies_df['anomaly_score'].mean()),
                "severity_distribution": {
                    "critical": sum(1 for ap in attention_points if ap['severity'] == 'critical'),
                    "high": sum(1 for ap in attention_points if ap['severity'] == 'high'),
                    "medium": sum(1 for ap in attention_points if ap['severity'] == 'medium')
                }
            },
            "generated_at": datetime.now().isoformat()
        }

    def _explain_with_shap(self, X_point, model, feature_names):
        """Explica anomalia usando SHAP."""
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_point)
        # Para RandomForestRegressor, shap_values é (n_samples, n_features)
        values = shap_values[0] if isinstance(shap_values, np.ndarray) else shap_values
        contributions = []
        for i, feature_name in enumerate(feature_names):
            contributions.append({
                "factor": feature_name,
                "value": float(X_point[0][i]),
                "shap_value": float(values[i]),
                "description": self._get_factor_description(feature_name, X_point[0][i])
            })
        # Ordena por valor absoluto da contribuição
        contributions.sort(key=lambda x: abs(x["shap_value"]), reverse=True)
        return contributions
    
    def detect_all_teams(
        self,
        df: pd.DataFrame,
        top_n_per_team: int = 5
    ) -> Dict[str, Any]:
        """
        Detecta pontos de atenção para todas as equipes.
        
        Args:
            df: DataFrame com todos os dados
            top_n_per_team: Pontos de atenção por equipe
        
        Returns:
            Dict com pontos de atenção de todas as equipes
        """
        teams = df['equipe'].unique()
        results = {}
        
        logger.info(f"Detectando pontos de atenção em {len(teams)} equipes...")
        
        for team_id in teams:
            # Treinar se necessário
            if team_id not in self.iforest_models:
                train_result = self.train(df, team_id)
                if not train_result['success']:
                    results[team_id] = train_result
                    continue
            
            # Detectar pontos de atenção
            detection = self.detect_attention_points(df, team_id, top_n=top_n_per_team)
            results[team_id] = detection
        
        # Sumário geral
        total_attention_points = sum(
            len(r.get('attention_points', [])) 
            for r in results.values() 
            if r.get('success')
        )
        
        return {
            "summary": {
                "total_teams": len(teams),
                "total_attention_points": total_attention_points
            },
            "teams": results,
            "generated_at": datetime.now().isoformat()
        }
    
    def _explain_with_feature_importance(
        self,
        features: Dict[str, float],
        model: RandomForestRegressor,
        feature_names: List[str]
    ) -> List[Dict[str, Any]]:
        """Explica anomalia usando feature importance."""
        
        importances = model.feature_importances_
        
        # Ordenar features por importância
        feature_importance_pairs = sorted(
            zip(feature_names, importances),
            key=lambda x: x[1],
            reverse=True
        )
        
        contributions = []
        for feature_name, importance in feature_importance_pairs:
            contributions.append({
                "factor": feature_name,
                "value": float(features[feature_name]),
                "importance": float(importance),
                "description": self._get_factor_description(feature_name, features[feature_name])
            })
        
        return contributions
    
    def _get_factor_description(self, factor_name: str, value: float) -> str:
        """Gera descrição legível do fator."""
        
        descriptions = {
            "temperatura": f"Temperatura: {value:.1f}°C",
            "umidade": f"Umidade: {value:.1f}%",
            "luminosidade": f"Luminosidade: {value:.0f} lux",
            "carga_trabalho": f"Carga de trabalho: {value:.1f}%",
            "thermal_comfort": f"Conforto térmico: {value:.1f}",
            "hour": f"Hora do dia: {int(value)}h",
            "day_of_week": f"Dia da semana: {int(value)}",
            "is_weekend": "Fim de semana" if value > 0.5 else "Dia útil",
            "is_business_hours": "Horário comercial" if value > 0.5 else "Fora do horário"
        }
        
        return descriptions.get(factor_name, f"{factor_name}: {value:.2f}")
    
    def _classify_severity(self, anomaly_score: float, humor_deviation: float) -> str:
        """Classifica severidade do ponto de atenção."""
        
        # Score alto e humor muito baixo = crítico
        if anomaly_score > 0.8 and humor_deviation < -1.5:
            return "critical"
        
        # Score alto OU desvio grande
        elif anomaly_score > 0.6 or abs(humor_deviation) > 1.0:
            return "high"
        
        else:
            return "medium"
    
    def _generate_suggestion(
        self,
        features: Dict[str, float],
        actual_humor: float,
        predicted_humor: float,
        contributions: List[Dict]
    ) -> str:
        """Gera sugestão de ação para o gestor."""
        
        # Identificar principal fator contribuinte
        if len(contributions) == 0:
            return "Monitorar situação e coletar mais dados."
        
        top_factor = contributions[0]
        factor_name = top_factor['factor']
        
        suggestions = {
            "carga_trabalho": "Considere redistribuir tarefas ou oferecer suporte adicional à equipe.",
            "temperatura": "Verifique o sistema de climatização. Temperatura pode estar afetando o bem-estar.",
            "umidade": "Ajuste a umidade do ambiente para níveis mais confortáveis (40-60%).",
            "luminosidade": "Verifique a iluminação do ambiente. Pode estar muito clara ou escura.",
            "thermal_comfort": "Conforto térmico comprometido. Ajuste temperatura e/ou umidade.",
            "hour": "Anomalia relacionada ao horário. Verifique se há sobrecarga em horários específicos.",
            "is_weekend": "Padrão incomum para fim de semana. Verifique se há trabalho extra não planejado."
        }
        
        base_suggestion = suggestions.get(
            factor_name,
            "Investigue os fatores ambientais e organizacionais que podem estar afetando a equipe."
        )
        
        if actual_humor <= 2:
            base_suggestion += " ATENÇÃO: Humor muito baixo detectado. Intervenção urgente recomendada."
        
        return base_suggestion


if __name__ == "__main__":
    # Teste do módulo
    from pathlib import Path
    
    csv_path = Path(__file__).parent.parent / "storage" / "data" / "humanize_synthetic_dataset.csv"
    
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        print("\n" + "="*80)
        print("TESTE DE DETECÇÃO DE PONTOS DE ATENÇÃO")
        print("="*80)
        
        detector = AttentionPointDetector(contamination=0.05)
        
        # Detectar para todas as equipes
        results = detector.detect_all_teams(df, top_n_per_team=5)
        
        print(f"\n📊 RESUMO:")
        print(f"  Total de equipes: {results['summary']['total_teams']}")
        print(f"  Pontos de atenção detectados: {results['summary']['total_attention_points']}")
        
        print("\n⚠️  PONTOS DE ATENÇÃO POR EQUIPE:")
        for team_id, detection in results['teams'].items():
            if detection.get('success') and detection.get('attention_points'):
                summary = detection['summary']
                print(f"\n  [{team_id}]")
                print(f"    Total de amostras: {summary['total_samples']}")
                print(f"    Anomalias: {summary['anomalies_detected']} ({summary['anomaly_rate']:.1%})")
                print(f"    Severidade: {summary['severity_distribution']}")
                
                print(f"\n    Top 3 pontos de atenção:")
                for i, ap in enumerate(detection['attention_points'][:3], 1):
                    print(f"\n    {i}. [{ap['severity'].upper()}] {ap['timestamp']}")
                    print(f"       User #{ap['usuario_id']} | Humor: {ap['actual_humor']} (esperado: {ap['expected_humor']:.1f})")
                    print(f"       Score de anomalia: {ap['anomaly_score']:.3f}")
                    print(f"       Principal fator: {ap['top_contributing_factors'][0]['description']}")
                    print(f"       Sugestão: {ap['suggestion'][:100]}...")
        
        print("\n" + "="*80)
