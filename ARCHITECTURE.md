# 🎯 Arquitetura Correta - Projeto Humanize IA

## 📊 Fluxo de Dados

```
┌─────────────┐         ┌──────────────┐
│   .NET      │────────▶│              │
│  Backend    │  Humor  │              │
└─────────────┘         │              │
                        │   Python     │         ┌──────────────┐
┌─────────────┐         │     IA       │────────▶│     Java     │
│  Módulo     │────────▶│   (FastAPI)  │  OTEL   │   Backend    │
│    IoT      │  Ambiente│              │         │   (Oracle)   │
└─────────────┘         │              │────────▶│              │
                        │              │  Alerts │              │
                        └──────┬───────┘         └──────┬───────┘
                               │                        │
                               │ Predictions            │ Display
                               ▼                        ▼
                        ┌─────────────┐         ┌──────────────┐
                        │   Mobile    │◀────────│  Dashboard   │
                        │     App     │   REST  │     Web      │
                        └─────────────┘         └──────────────┘
```

## 🔄 Responsabilidades por Módulo

### 📱 .NET Backend
- Coleta dados de humor e performance **por equipe (teamId)**
- Envia para Python IA via `POST /api/v1/collect/dotnet`
- **NÃO** faz predições ou ML

### 🌡️ Módulo IoT
- Coleta temperatura, umidade, luminosidade **por equipe (teamId)**
- Envia para Python IA via `POST /api/v1/collect/iot`
- **NÃO** faz processamento de dados

### 🤖 Python IA (FastAPI)
**Responsabilidades:**
1. **Feature Engineering** (`/ml/fe.py`)
   - Cria 60+ features a partir dos dados brutos
   - Features temporais, ambientais, interações
   
2. **Previsão de Tendências** (`/ml/trends.py`)
   - **Prophet** calcula tendência semanal de humor por equipe
   - Prevê próxima semana baseada na anterior
   - **Endpoint:** `POST /api/v1/predict/trends`
   
3. **Pontos de Atenção** (`/ml/attention.py`)
   - **Isolation Forest** detecta outliers no humor
   - **Random Forest** explica as anomalias (feature importance)
   - Sugere ações para o gestor
   - **Endpoint:** `POST /api/v1/predict/attention`
   
4. **Alertas Inteligentes** (`/ml/alerts_genai.py`)
   - **OpenAI GPT-4** gera alertas contextuais
   - Envia para Java via `POST /alerts`
   - Triggers:
     * Drift detectado
     * Anomalia severa
     * Confiança baixa
     * Falha na pipeline
     * Ambiente afetando humor drasticamente
   
5. **Observabilidade** (`/services/java_client.py`)
   - Envia **métricas** via `POST /otel/v1/metrics`
   - Envia **traces** via `POST /otel/v1/traces`
   - Envia **logs** via `POST /otel/v1/logs`
   - Formato: **OTLP/HTTP**

### ☕ Java Backend
**Responsabilidades:**
- Recebe OTEL (métricas, traces, logs) do Python
- Recebe alertas do Python via `POST /alerts`
- Salva tudo no **Oracle**
- Exibe no dashboard web
- **NÃO FAZ INFERÊNCIA** nenhuma
- **NÃO FAZ ML** nenhum

### 📱 Mobile App
**Consome APENAS da IA Python:**
- `POST /api/v1/predict/trends` - Tendências semanais
- `POST /api/v1/predict/attention` - Pontos de atenção
- `GET /health` - Status do serviço

**NÃO consome do Java diretamente**

## 🔐 Autenticação

### JWT RSA (Java ↔ Python)
```json
{
  "alg": "RS256",
  "typ": "JWT"
}
{
  "sub": "java-service",
  "roles": ["IA", "ADMIN"],
  "iat": 1234567890,
  "exp": 1234571490
}
```

**Python valida com chave pública RSA:**
```env
JWT_PUBLIC_KEY=-----BEGIN PUBLIC KEY-----
MIIBIjANBgkqhkiG9w0BAQEFAAOCAQ8AMIIBCgKCAQEA...
-----END PUBLIC KEY-----
JWT_ALGORITHM=RS256
```

**Python usa Bearer token para chamar Java:**
```env
IA_TOKEN=eyJhbGciOiJSUzI1NiIs...
```

### Endpoints Públicos
- `GET /health` - **SEM autenticação** (monitoramento)

### Endpoints Protegidos (JWT obrigatório)
- `POST /api/v1/predict/trends`
- `POST /api/v1/predict/attention`
- `POST /api/v1/admin/*`
- `POST /predict` (Java integration)

## 📐 Modelos ML Usados

### 1. Prophet (Tendências)
```python
from prophet import Prophet

# Treina com dados históricos da equipe
model = Prophet(
    weekly_seasonality=True,
    daily_seasonality=False,
    yearly_seasonality=False
)
model.fit(historical_data)

# Prevê próxima semana
forecast = model.predict(future_dates)
```

**Output:**
```json
{
  "team_id": "IA",
  "predictions": [
    {
      "date": "2025-11-21",
      "predicted_humor": 4.2,
      "lower_bound": 3.8,
      "upper_bound": 4.6
    }
  ],
  "summary": {
    "trend": "improving",
    "trend_slope": 0.05
  }
}
```

### 2. Isolation Forest (Anomalias)
```python
from sklearn.ensemble import IsolationForest

# Detecta outliers
iforest = IsolationForest(contamination=0.1)
iforest.fit(features)
anomalies = iforest.predict(new_data)  # -1 = anomalia
```

**Output:**
```json
{
  "team_id": "BACKEND",
  "attention_points": [
    {
      "timestamp": "2025-11-20T14:30:00Z",
      "usuario_id": 5,
      "actual_humor": 2,
      "expected_humor": 4.1,
      "severity": "critical",
      "top_contributing_factors": [
        {
          "factor": "carga_trabalho",
          "value": 85.5,
          "importance": 0.35
        }
      ],
      "suggestion": "Considere redistribuir tarefas..."
    }
  ]
}
```

### 3. Random Forest Regressor (Explicação)
```python
from sklearn.ensemble import RandomForestRegressor

# Treina para explicar humor
explainer = RandomForestRegressor()
explainer.fit(features, humor)

# Feature importance explica anomalias
importances = explainer.feature_importances_
```

## 📊 Exemplo de Uso Completo

### 1. IoT envia dados ambientais
```bash
POST http://python-ia:8000/api/v1/collect/iot
Authorization: Bearer <JWT_TOKEN>

{
  "team_id": "IA",
  "timestamp": "2025-11-20T10:00:00Z",
  "temperatura": 26.5,
  "umidade": 65.0,
  "luminosidade": 450
}
```

### 2. .NET envia humor da equipe
```bash
POST http://python-ia:8000/api/v1/collect/dotnet
Authorization: Bearer <JWT_TOKEN>

{
  "team_id": "IA",
  "timestamp": "2025-11-20T10:00:00Z",
  "user_id": 5,
  "humor": 3,
  "categoria": 2,
  "carga_trabalho": 45.0
}
```

### 3. Python faz feature engineering automaticamente

### 4. Mobile pede tendências
```bash
POST http://python-ia:8000/api/v1/predict/trends
Authorization: Bearer <JWT_TOKEN>

{
  "team_ids": ["IA", "BACKEND"],
  "periods": 7
}
```

**Response:**
```json
{
  "teams": {
    "IA": {
      "success": true,
      "predictions": [...],
      "summary": {
        "trend": "improving",
        "avg_predicted_humor": 4.2
      }
    }
  }
}
```

### 5. Mobile pede pontos de atenção
```bash
POST http://python-ia:8000/api/v1/predict/attention
Authorization: Bearer <JWT_TOKEN>

{
  "team_ids": ["IA"],
  "top_n": 5,
  "lookback_days": 7
}
```

**Response:**
```json
{
  "teams": {
    "IA": {
      "success": true,
      "attention_points": [
        {
          "severity": "high",
          "usuario_id": 5,
          "actual_humor": 2,
          "suggestion": "Verifique carga de trabalho..."
        }
      ]
    }
  }
}
```

### 6. Python envia OTEL para Java automaticamente
```bash
POST http://java-backend:8080/otel/v1/traces
Authorization: Bearer <IA_TOKEN>

{
  "resourceSpans": [{
    "scopeSpans": [{
      "spans": [{
        "name": "predict_trends",
        "startTimeUnixNano": "...",
        "attributes": {"teams": 2}
      }]
    }]
  }]
}
```

### 7. Python envia alerta se detectar problema
```bash
POST http://java-backend:8080/alerts
Authorization: Bearer <IA_TOKEN>

{
  "teamTag": "IA",
  "type": "ANOMALY",
  "message": "🔴 ALERTA CRÍTICO - Anomalia Detectada\n\n..."
}
```

## 🎯 Principais Diferenças do Design Anterior

### ❌ Antes (Errado)
- Análise estatística manual de tendências
- Não usava Prophet
- Não tinha explicação de anomalias
- Endpoints genéricos
- Mobile consumia de múltiplas fontes

### ✅ Agora (Correto)
- **Prophet** para tendências semanais
- **Isolation Forest** para detectar anomalias
- **Random Forest** para explicar (feature importance)
- **Endpoints específicos** para mobile
- **Mobile consome APENAS da IA**
- **Não inventa pessoas** - agrega por equipe
- **Java só exibe** - não faz ML

## 📝 Checklist de Implementação

- [x] Feature Engineering (`fe.py`)
- [x] Prophet para tendências (`trends.py`)
- [x] Isolation Forest + explicação (`attention.py`)
- [x] Endpoints mobile (`mobile_predictions.py`)
- [x] Integração com main.py
- [x] Autenticação JWT RSA
- [x] Envio de OTEL para Java
- [x] Alertas automáticos
- [ ] Testes de integração
- [ ] Deploy em produção

## 🚀 Próximos Passos

1. Testar endpoints com dados reais
2. Ajustar threshold de anomalias baseado em feedback
3. Treinar modelos com dados históricos completos
4. Configurar monitoramento no Grafana
5. Deploy em containers (Docker/Kubernetes)
