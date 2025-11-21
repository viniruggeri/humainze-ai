"""
Previsão de tendências semanais de humor usando Prophet.

Usa dados da última semana para prever tendência da próxima semana
por equipe (teamId). Não inventa pessoas, apenas agrega humor por equipe.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
from loguru import logger

try:
    import mlflow
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False
    logger.warning("MLflow não disponível. Instale: pip install mlflow")

try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False
    logger.warning("Prophet não disponível. Instale: pip install prophet")


class WeeklyTrendPredictor:
    """
    Preditor de tendências semanais usando Prophet.
    
    Agregação por equipe (teamId), sem criar usuários fictícios.
    """
    
    def __init__(self, experiment_name: str = "weekly_trends"):
        if not PROPHET_AVAILABLE:
            raise ImportError("Prophet não instalado. Use: pip install prophet")
        
        self.models: Dict[str, Prophet] = {}
        self.last_trained: Dict[str, datetime] = {}
        self.experiment_name = experiment_name
        
        if MLFLOW_AVAILABLE:
            mlflow.set_experiment(self.experiment_name)
        
        logger.info("WeeklyTrendPredictor inicializado")
    
    def prepare_data_for_prophet(
        self,
        df: pd.DataFrame,
        team_id: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Prepara dados no formato Prophet (ds, y).
        
        Args:
            df: DataFrame com [timestamp, equipe, humor, ...]
            team_id: Filtrar por equipe específica (None = todas)
        
        Returns:
            DataFrame com colunas [ds, y] (Prophet format)
        """
        df = df.copy()
        
        # Converter timestamp
        if not pd.api.types.is_datetime64_any_dtype(df['timestamp']):
            df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        # Filtrar por equipe se especificado
        if team_id:
            df = df[df['equipe'] == team_id]
        
        if len(df) < 7:
            logger.warning(f"Dados insuficientes para equipe {team_id}: {len(df)} registros")
            return pd.DataFrame(columns=['ds', 'y'])
        
        # Agregar humor médio diário por equipe
        daily_humor = df.groupby(df['timestamp'].dt.date).agg({
            'humor': 'mean'
        }).reset_index()
        
        daily_humor.columns = ['ds', 'y']
        daily_humor['ds'] = pd.to_datetime(daily_humor['ds'])
        
        logger.debug(f"Dados preparados: {len(daily_humor)} dias para equipe {team_id or 'ALL'}")
        
        return daily_humor
    
    def train(
        self,
        df: pd.DataFrame,
        team_id: str,
        seasonality_mode: str = 'additive',
        changepoint_prior_scale: float = 0.05
    ) -> Dict[str, Any]:
        """
        Treina modelo Prophet para uma equipe.
        
        Args:
            df: DataFrame com dados históricos
            team_id: ID da equipe
            seasonality_mode: 'additive' ou 'multiplicative'
            changepoint_prior_scale: Sensibilidade a mudanças de tendência
        
        Returns:
            Dict com métricas de treino
        """
        logger.info(f"Treinando Prophet para equipe {team_id}")
        
        # Preparar dados
        prophet_data = self.prepare_data_for_prophet(df, team_id)
        
        if len(prophet_data) < 7:
            return {
                "success": False,
                "error": "insufficient_data",
                "team_id": team_id,
                "samples": len(prophet_data)
            }
        
        # Start MLflow run
        if MLFLOW_AVAILABLE:
            mlflow.start_run(run_name=f"prophet_{team_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
            mlflow.log_param("team_id", team_id)
            mlflow.log_param("seasonality_mode", seasonality_mode)
            mlflow.log_param("changepoint_prior_scale", changepoint_prior_scale)
            mlflow.log_param("n_samples", len(prophet_data))

        try:
            # Criar e configurar modelo
            model = Prophet(
                seasonality_mode=seasonality_mode,
                changepoint_prior_scale=changepoint_prior_scale,
                daily_seasonality=False,
                weekly_seasonality=True,
                yearly_seasonality=False,
                interval_width=0.95
            )
            
            # Treinar (suprimindo warnings do Prophet)
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(prophet_data)
            
            # Armazenar modelo
            self.models[team_id] = model
            self.last_trained[team_id] = datetime.now()
            
            # Métricas de treino
            in_sample_forecast = model.predict(prophet_data)
            mae = np.mean(np.abs(in_sample_forecast['yhat'] - prophet_data['y']))
            rmse = np.sqrt(np.mean((in_sample_forecast['yhat'] - prophet_data['y']) ** 2))
            
            if MLFLOW_AVAILABLE:
                mlflow.log_metric("mae", float(mae))
                mlflow.log_metric("rmse", float(rmse))
                # Try to log model if mlflow.prophet is available
                try:
                    mlflow.prophet.log_model(model, "model")
                except:
                    pass

            logger.success(
                f"Prophet treinado para {team_id} - MAE: {mae:.4f}, RMSE: {rmse:.4f}"
            )
            
            return {
                "success": True,
                "team_id": team_id,
                "training_samples": len(prophet_data),
                "date_range": {
                    "start": prophet_data['ds'].min().isoformat(),
                    "end": prophet_data['ds'].max().isoformat()
                },
                "metrics": {
                    "mae": float(mae),
                    "rmse": float(rmse)
                },
                "trained_at": self.last_trained[team_id].isoformat()
            }
        finally:
            if MLFLOW_AVAILABLE:
                mlflow.end_run()
    
    def predict_next_week(
        self,
        team_id: str,
        periods: int = 7
    ) -> Dict[str, Any]:
        """
        Prevê humor para os próximos N dias.
        
        Args:
            team_id: ID da equipe
            periods: Número de dias para prever (default: 7)
        
        Returns:
            Dict com previsão semanal
        """
        if team_id not in self.models:
            return {
                "success": False,
                "error": "model_not_trained",
                "team_id": team_id
            }
        
        model = self.models[team_id]
        
        # Criar dataframe futuro
        future = model.make_future_dataframe(periods=periods, freq='D')
        
        # Prever
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            forecast = model.predict(future)
        
        # Pegar apenas previsões futuras
        forecast_future = forecast.tail(periods)
        
        # Extrair componentes
        predictions = []
        for _, row in forecast_future.iterrows():
            predictions.append({
                "date": row['ds'].strftime('%Y-%m-%d'),
                "predicted_humor": float(np.clip(row['yhat'], 1, 5)),  # Limitar entre 1-5
                "lower_bound": float(np.clip(row['yhat_lower'], 1, 5)),
                "upper_bound": float(np.clip(row['yhat_upper'], 1, 5)),
                "uncertainty": float(row['yhat_upper'] - row['yhat_lower'])
            })
        
        # Calcular tendência geral
        avg_prediction = np.mean([p['predicted_humor'] for p in predictions])
        first_pred = predictions[0]['predicted_humor']
        last_pred = predictions[-1]['predicted_humor']
        trend_slope = (last_pred - first_pred) / periods
        
        if abs(trend_slope) < 0.05:
            trend = "stable"
        elif trend_slope > 0:
            trend = "improving"
        else:
            trend = "declining"
        
        return {
            "success": True,
            "team_id": team_id,
            "forecast_period": f"next_{periods}_days",
            "predictions": predictions,
            "summary": {
                "avg_predicted_humor": float(avg_prediction),
                "trend": trend,
                "trend_slope": float(trend_slope),
                "avg_uncertainty": float(np.mean([p['uncertainty'] for p in predictions]))
            },
            "model_last_trained": self.last_trained.get(team_id, datetime.now()).isoformat(),
            "forecast_generated_at": datetime.now().isoformat()
        }
    
    def predict_all_teams(
        self,
        df: pd.DataFrame,
        periods: int = 7,
        min_samples: int = 14
    ) -> Dict[str, Any]:
        """
        Treina e prevê para todas as equipes.
        
        Args:
            df: DataFrame com todos os dados
            periods: Dias para prever
            min_samples: Mínimo de amostras para treinar
        
        Returns:
            Dict com previsões de todas as equipes
        """
        teams = df['equipe'].unique()
        results = {}
        
        logger.info(f"Processando {len(teams)} equipes...")
        
        for team_id in teams:
            team_data = df[df['equipe'] == team_id]
            
            if len(team_data) < min_samples:
                logger.warning(f"Equipe {team_id}: dados insuficientes ({len(team_data)} < {min_samples})")
                results[team_id] = {
                    "success": False,
                    "error": "insufficient_data",
                    "samples": len(team_data)
                }
                continue
            
            # Treinar
            train_result = self.train(df, team_id)
            
            if train_result['success']:
                # Prever
                prediction = self.predict_next_week(team_id, periods)
                results[team_id] = prediction
            else:
                results[team_id] = train_result
        
        # Sumário geral
        successful = sum(1 for r in results.values() if r.get('success', False))
        
        return {
            "summary": {
                "total_teams": len(teams),
                "successful_predictions": successful,
                "failed_predictions": len(teams) - successful
            },
            "teams": results,
            "generated_at": datetime.now().isoformat()
        }


if __name__ == "__main__":
    # Teste do módulo
    from pathlib import Path
    
    csv_path = Path(__file__).parent.parent / "storage" / "data" / "humanize_synthetic_dataset.csv"
    
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        print("\n" + "="*80)
        print("TESTE DE PREVISÃO DE TENDÊNCIAS COM PROPHET")
        print("="*80)
        
        predictor = WeeklyTrendPredictor()
        results = predictor.predict_all_teams(df)
        
        print(f"\n📊 RESUMO:")
        print(f"  Total de equipes: {results['summary']['total_teams']}")
        print(f"  Previsões bem-sucedidas: {results['summary']['successful_predictions']}")
        
        print("\n🔮 PREVISÕES POR EQUIPE:")
        for team_id, prediction in results['teams'].items():
            if prediction.get('success'):
                summary = prediction['summary']
                print(f"\n  [{team_id}]")
                print(f"    Humor médio previsto: {summary['avg_predicted_humor']:.2f}")
                print(f"    Tendência: {summary['trend']}")
                print(f"    Inclinação: {summary['trend_slope']:.4f} pontos/dia")
                print(f"    Incerteza média: ±{summary['avg_uncertainty']:.2f}")
                
                print(f"    Próximos 7 dias:")
                for pred in prediction['predictions'][:3]:
                    print(f"      {pred['date']}: {pred['predicted_humor']:.2f} "
                          f"[{pred['lower_bound']:.2f} - {pred['upper_bound']:.2f}]")
        
        print("\n" + "="*80)
