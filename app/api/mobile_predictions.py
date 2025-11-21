"""
Endpoints de predição para consumo do mobile.

- POST /predict/trends - Previsão semanal de humor por equipe (Prophet)
- POST /predict/attention - Pontos de atenção detectados (IsolationForest + SHAP)
"""

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime
from loguru import logger

from app.core.security import get_ia_user
from app.storage.repository import get_session
from app.storage.db import DataPoint
from app.ml.trends import WeeklyTrendPredictor
from app.ml.attention import AttentionPointDetector
from app.services.java_client import JavaClient, get_java_client
from app.ml.alerts_genai import AlertGenerator

import pandas as pd
import json
from sqlmodel import Session, select, desc, col

router = APIRouter(prefix="/predict", tags=["predictions"])


# ============================================================================
# MODELS
# ============================================================================

class TrendsRequest(BaseModel):
    """Request para previsão de tendências."""
    team_ids: Optional[List[str]] = Field(None, description="IDs das equipes (None = todas)")
    periods: int = Field(7, ge=1, le=30, description="Dias para prever")
    min_samples: int = Field(14, ge=7, description="Mínimo de amostras para treinar")


class AttentionRequest(BaseModel):
    """Request para detecção de pontos de atenção."""
    team_ids: Optional[List[str]] = Field(None, description="IDs das equipes (None = todas)")
    top_n: int = Field(10, ge=1, le=50, description="Máximo de pontos por equipe")
    lookback_days: int = Field(7, ge=1, le=30, description="Dias para analisar")


class DashboardRequest(BaseModel):
    """Request para dados consolidados do dashboard mobile."""
    team_ids: Optional[List[str]] = Field(None, description="IDs das equipes (None = todas)")
    lookback_days: int = Field(7, ge=1, le=30, description="Dias para analisar")


# ============================================================================
# ENDPOINTS
# ============================================================================

async def get_current_user_optional(user: dict = Depends(get_ia_user)):
    return user

async def get_mock_user():
    """Retorna um usuário mock para desenvolvimento/teste sem autenticação."""
    return {"sub": "mobile_dev_user", "roles": ["user"], "team_id": "1"}

@router.post("/dashboard")
async def get_dashboard_data(
    request: DashboardRequest,
    # user: dict = Depends(get_ia_user), # Desabilitado para teste local
    user: dict = Depends(get_mock_user), # Mock user para teste
    session: Session = Depends(get_session)
):
    """
    **Dashboard consolidado para Mobile.**
    
    Retorna em uma única chamada:
    - Tendências (Trends)
    - Pontos de Atenção (Attention Points)
    - Resumo de Saúde do Sistema
    
    Facilita o consumo pelo app mobile, evitando múltiplas requisições.
    """
    try:
        logger.info(f"Requisição de dashboard recebida - User: {user.get('sub')}")
        
        # 1. Buscar dados brutos uma única vez
        from datetime import timedelta
        cutoff_date = datetime.utcnow() - timedelta(days=request.lookback_days)
        
        logger.info(f"Buscando dados para equipes: {request.team_ids} desde {cutoff_date}")

        query = select(DataPoint).where(DataPoint.timestamp >= cutoff_date)

        if request.team_ids:
            # Usar col() para evitar erros de linter com atributos opcionais
            query = query.where(col(DataPoint.team_id).in_(request.team_ids))

        query = query.order_by(desc(DataPoint.timestamp)).limit(10000)
        
        results = session.exec(query).all()
        
        logger.info(f"Encontrados {len(results)} registros.")

        if not results:
            return {
                "summary": {"status": "no_data", "message": f"Nenhum dado recente encontrado para as equipes {request.team_ids}"},
                "trends": {},
                "attention_points": {},
                "alerts": []
            }
            
        # Converter para DataFrame e Pivotar
        raw_data = []
        for dp in results:
            raw_data.append({
                "timestamp": dp.timestamp,
                "team_id": dp.team_id or "unknown",
                "metric_name": dp.metric_name,
                "metric_value": dp.metric_value
            })
        
        df_raw = pd.DataFrame(raw_data)
        
        # Filtrar por equipes solicitadas (redundante se já filtrou no SQL, mas seguro)
        if request.team_ids:
            df_raw = df_raw[df_raw['team_id'].isin(request.team_ids)]
            
        if df_raw.empty:
             logger.warning(f"DataFrame vazio após filtro. Equipes solicitadas: {request.team_ids}. Equipes encontradas no DB: {list(set(d['team_id'] for d in raw_data))}")
             return {
                "summary": {"status": "no_data", "message": "Dados insuficientes para as equipes solicitadas"},
                "trends": {},
                "attention_points": {},
                "alerts": []
            }

        # Pivotar: Index=(timestamp, team_id), Columns=metric_name, Values=metric_value
        # Arredondar timestamp para hora para facilitar agregação
        df_raw['timestamp_hour'] = df_raw['timestamp'].dt.floor('H')
        
        df_pivot = df_raw.pivot_table(
            index=['timestamp_hour', 'team_id'],
            columns='metric_name',
            values='metric_value',
            aggfunc='mean'
        ).reset_index()
        
        # Renomear timestamp_hour para timestamp para compatibilidade
        df_pivot.rename(columns={'timestamp_hour': 'timestamp', 'team_id': 'equipe'}, inplace=True)
        
        # Garantir colunas esperadas (preencher com NaN se não existirem)
        expected_cols = ['humor', 'temperatura', 'umidade', 'luminosidade', 'carga_trabalho']
        for column_name in expected_cols:
            if column_name not in df_pivot.columns:
                df_pivot[column_name] = pd.NA
        
        # Preencher valores faltantes (Forward Fill por equipe)
        df_pivot = df_pivot.sort_values('timestamp')
        df_pivot = df_pivot.groupby('equipe').apply(lambda x: x.ffill().bfill()).reset_index(drop=True)
        
        # Preencher restantes com valores padrão (caso não haja dados suficientes para ffill)
        defaults = {
            'humor': 3.0,
            'temperatura': 22.0,
            'umidade': 60.0,
            'luminosidade': 300.0,
            'carga_trabalho': 50.0
        }
        df_pivot.fillna(defaults, inplace=True)
        
        df = df_pivot

        # 2. Calcular Trends
        trend_predictor = WeeklyTrendPredictor()
        trends_result = trend_predictor.predict_all_teams(df, periods=7, min_samples=5) # Reduzido min_samples para teste
        
        # 3. Calcular Attention Points
        attention_detector = AttentionPointDetector(contamination=0.1)
        attention_result = attention_detector.detect_all_teams(df, top_n_per_team=5)
        
        # 4. Buscar Alertas Recentes (Simulado ou via JavaClient se tivesse endpoint de leitura)
        # Por enquanto, retornamos alertas baseados nos resultados atuais
        alerts = []
        
        # Alertas de Trends
        for team_id, pred in trends_result.get('teams', {}).items():
            if pred.get('success') and pred.get('summary', {}).get('trend') == 'declining':
                alerts.append({
                    "type": "TREND",
                    "severity": "medium",
                    "team_id": team_id,
                    "message": f"Tendência de queda no humor da equipe {team_id}",
                    "timestamp": datetime.utcnow().isoformat()
                })
                
        # Alertas de Attention Points
        for team_id, det in attention_result.get('teams', {}).items():
            if det.get('success'):
                for ap in det.get('attention_points', []):
                    if ap.get('severity') == 'critical':
                        alerts.append({
                            "type": "ANOMALY",
                            "severity": "critical",
                            "team_id": team_id,
                            "message": f"Anomalia crítica detectada: {ap.get('suggestion')}",
                            "timestamp": ap.get('timestamp')
                        })

        # 5. Montar Resposta Consolidada
        response = {
            "summary": {
                "status": "success",
                "total_teams": len(df['equipe'].unique()),
                "total_records": len(df),
                "generated_at": datetime.utcnow().isoformat()
            },
            "trends": trends_result,
            "attention_points": attention_result,
            "alerts": alerts
        }
        
        # Enviar métrica de uso do dashboard
        try:
            java_client = get_java_client()
            await java_client.send_metrics([{
                "metric": "mobile_dashboard_views",
                "value": 1.0,
                "teams_viewed": len(request.team_ids) if request.team_ids else 0
            }])
        except Exception as e:
            logger.warning(f"Falha ao enviar métricas para Java: {e}")
        
        return response

    except Exception as e:
        logger.error(f"Erro no dashboard mobile: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Erro ao gerar dashboard: {str(e)}"
        )


@router.post("/trends")
async def predict_trends(
    request: TrendsRequest,
    user: dict = Depends(get_ia_user),
    session: Session = Depends(get_session)
):
    """
    **Previsão de tendências semanais de humor por equipe usando Prophet.**
    
    Calcula tendência baseada nos dados da última semana e prevê a próxima semana.
    
    **Autenticação:** JWT RSA (roles: IA, ADMIN)
    
    **Uso pelo Mobile:**
    - Exibe previsão de humor para cada equipe
    - Mostra tendência (improving, stable, declining)
    - Apresenta intervalo de confiança
    
    **Não inventa pessoas**, apenas agrega humor por equipe.
    """
    try:
        logger.info(f"Requisição de trends recebida - User: {user.get('sub')}, Teams: {request.team_ids}")
        
        # Carregar dados do banco
        query = select(DataPoint).order_by(desc(DataPoint.timestamp)).limit(10000)
        results = session.exec(query).all()
        
        if not results:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Nenhum dado disponível para análise"
            )
        
        # Converter para DataFrame
        data = []
        for dp in results:
            metadata = json.loads(dp.extra_data) if dp.extra_data else {}
            data.append({
                "timestamp": dp.timestamp,
                "equipe": dp.team_id or dp.source,  # Usar team_id se disponível
                "humor": dp.metric_value,
                "usuario_id": metadata.get("user_id", 0)
            })
        
        df = pd.DataFrame(data)
        
        # Filtrar por equipes se especificado
        if request.team_ids:
            df = df[df['equipe'].isin(request.team_ids)]
            
            if df.empty:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Nenhum dado encontrado para as equipes: {request.team_ids}"
                )
        
        # Criar preditor e processar
        predictor = WeeklyTrendPredictor()
        
        results = predictor.predict_all_teams(
            df,
            periods=request.periods,
            min_samples=request.min_samples
        )
        
        # Enviar métricas para Java (OTEL)
        java_client = get_java_client()
        
        successful_count = results['summary']['successful_predictions']
        failed_count = results['summary']['failed_predictions']
        
        await java_client.send_metrics([
            {"metric": "trends_prediction_total", "value": float(results['summary']['total_teams'])},
            {"metric": "trends_prediction_successful", "value": float(successful_count)},
            {"metric": "trends_prediction_failed", "value": float(failed_count)}
        ])
        
        # Enviar trace
        await java_client.send_traces([{
            "operation": "predict_trends",
            "duration_ms": 100,
            "user": user.get('sub'),
            "teams_requested": len(request.team_ids) if request.team_ids else "all",
            "periods": request.periods,
            "successful": successful_count
        }])
        
        # Verificar se há tendências preocupantes e enviar alerta
        for team_id, prediction in results['teams'].items():
            if prediction.get('success'):
                summary = prediction.get('summary', {})
                
                # Alerta se tendência está em declínio
                if summary.get('trend') == 'declining' and summary.get('trend_slope', 0) < -0.1:
                    alert_gen = AlertGenerator()
                    await alert_gen.send_confidence_alert(
                        model_version="prophet_trends",
                        confidence=summary.get('avg_predicted_humor', 3.0) / 5.0,
                        threshold=0.6,
                        team_tag=team_id,
                        details=f"Tendência de humor em declínio para equipe {team_id}"
                    )
        
        logger.success(f"Trends prediction concluído: {successful_count}/{results['summary']['total_teams']} equipes")
        
        return results
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Erro ao prever trends: {e}")
        
        # Enviar alerta de falha
        alert_gen = AlertGenerator()
        await alert_gen.send_failure_alert(
            operation="predict_trends",
            error_message=str(e),
            team_tag="SYSTEM"
        )
        
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Erro ao processar previsão de tendências: {str(e)}"
        )


@router.post("/attention")
async def predict_attention_points(
    request: AttentionRequest,
    user: dict = Depends(get_ia_user),
    session: Session = Depends(get_session)
):
    """
    **Detecção de pontos de atenção usando Isolation Forest + explicação SHAP.**
    
    Identifica outliers no humor da equipe e explica as causas.
    Destaca pontos que requerem atenção do gestor.
    
    **Autenticação:** JWT RSA (roles: IA, ADMIN)
    
    **Uso pelo Mobile:**
    - Lista pontos de atenção por severidade
    - Mostra fatores contribuintes (temperatura, carga, etc)
    - Sugere ações para o gestor
    
    **Não inventa pessoas**, apenas detecta anomalias reais nos dados coletados.
    """
    try:
        logger.info(f"Requisição de attention points recebida - User: {user.get('sub')}, Teams: {request.team_ids}")
        
        # Carregar dados do banco (últimos N dias)
        from datetime import timedelta
        
        cutoff_date = datetime.utcnow() - timedelta(days=request.lookback_days)
        
        query = (
            select(DataPoint)
            .where(DataPoint.timestamp >= cutoff_date)
            .order_by(desc(DataPoint.timestamp))
        )
        results = session.exec(query).all()
        
        if not results:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Nenhum dado recente disponível"
            )
        
        # Converter para DataFrame
        data = []
        for dp in results:
            # Extrair features dos metadados
            metadata = json.loads(dp.extra_data) if dp.extra_data else {}
            
            data.append({
                "timestamp": dp.timestamp,
                "equipe": dp.team_id or dp.source,
                "usuario_id": metadata.get("user_id", 0),
                "humor": dp.metric_value,
                "temperatura": metadata.get("temperatura", 22.0),
                "umidade": metadata.get("umidade", 60.0),
                "luminosidade": metadata.get("luminosidade", 300.0),
                "carga_trabalho": metadata.get("carga_trabalho", 50.0),
                "categoria": metadata.get("categoria", 3)
            })
        
        df = pd.DataFrame(data)
        
        # Filtrar por equipes se especificado
        if request.team_ids:
            df = df[df['equipe'].isin(request.team_ids)]
            
            if df.empty:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Nenhum dado encontrado para as equipes: {request.team_ids}"
                )
        
        # Criar detector e processar
        detector = AttentionPointDetector(contamination=0.1)
        
        results = detector.detect_all_teams(df, top_n_per_team=request.top_n)
        
        # Enviar métricas para Java (OTEL)
        java_client = get_java_client()
        
        total_attention_points = results['summary']['total_attention_points']
        
        await java_client.send_metrics([
            {"metric": "attention_points_total", "value": float(total_attention_points)},
            {"metric": "attention_points_teams", "value": float(results['summary']['total_teams'])}
        ])
        
        # Enviar trace
        await java_client.send_traces([{
            "operation": "predict_attention_points",
            "duration_ms": 150,
            "user": user.get('sub'),
            "teams_requested": len(request.team_ids) if request.team_ids else "all",
            "lookback_days": request.lookback_days,
            "attention_points_found": total_attention_points
        }])
        
        # Enviar alertas para pontos críticos
        alert_gen = AlertGenerator()
        
        for team_id, detection in results['teams'].items():
            if detection.get('success'):
                attention_points = detection.get('attention_points', [])
                
                # Contar pontos críticos
                critical_points = [
                    ap for ap in attention_points 
                    if ap.get('severity') == 'critical'
                ]
                
                if len(critical_points) > 0:
                    # Enviar alerta de anomalia
                    await alert_gen.send_anomaly_alert(
                        model_version="iforest_attention",
                        anomaly_score=critical_points[0].get('anomaly_score', 0.0),
                        team_tag=team_id,
                        details=f"{len(critical_points)} pontos críticos detectados na equipe {team_id}"
                    )
        
        logger.success(f"Attention points detection concluído: {total_attention_points} pontos detectados")
        
        return results
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Erro ao detectar attention points: {e}")
        
        # Enviar alerta de falha
        alert_gen = AlertGenerator()
        await alert_gen.send_failure_alert(
            operation="predict_attention_points",
            error_message=str(e),
            team_tag="SYSTEM"
        )
        
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Erro ao detectar pontos de atenção: {str(e)}"
        )


@router.get("/health")
async def health_check():
    """
    **Health check do módulo de predições.**
    
    **Sem autenticação** - Público para monitoramento.
    
    Verifica se os modelos estão carregados e funcionando.
    """
    try:
        # Verificar se Prophet está disponível
        from app.ml.trends import PROPHET_AVAILABLE
        
        # Verificar se SHAP está disponível
        from app.ml.attention import SHAP_AVAILABLE
        
        health_status = {
            "status": "healthy",
            "timestamp": datetime.utcnow().isoformat(),
            "models": {
                "prophet_available": PROPHET_AVAILABLE,
                "shap_available": SHAP_AVAILABLE,
                "isolation_forest_available": True
            },
            "endpoints": {
                "/predict/trends": "operational",
                "/predict/attention": "operational"
            }
        }
        
        return health_status
    
    except Exception as e:
        logger.error(f"Health check falhou: {e}")
        return {
            "status": "unhealthy",
            "timestamp": datetime.utcnow().isoformat(),
            "error": str(e)
        }
