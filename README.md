# Humanize IA - Módulo de Inteligência Artificial

**Projeto Humanize - Sistema de Previsões, Detecção de Anomalias e Alertas Inteligentes**

---

## 📋 Visão Geral

O módulo Humanize IA é um sistema completo de Machine Learning para:

- **Coleta de Dados**: Endpoints para receber dados de serviços .NET e dispositivos IoT
- **Previsões**: Modelos Prophet (séries temporais), Regressão e Detecção de Anomalias
- **Drift Detection**: Monitoramento de degradação de modelos e dados
- **Auto-Retrain**: Retreinamento automático baseado em thresholds
- **Alertas Inteligentes**: Geração de alertas usando OpenAI GPT
- **Observabilidade**: OpenTelemetry completo (traces, métricas, logs)

---

## 🏗️ Arquitetura

```
/app
  /api              # Endpoints FastAPI
    collect.py      # POST /collect/dotnet, /collect/iot
    predict.py      # POST /predict/prophet, /predict/regression, /predict/alerts
    admin.py        # POST /admin/retrain, GET /admin/status-models

  /core             # Configuração e infraestrutura
    config.py       # Settings com Pydantic
    security.py     # OAuth2, JWT, RBAC
    otel.py         # OpenTelemetry setup
    logger.py       # Logging estruturado

  /ml               # Modelos e algoritmos
    prophet_model.py       # Prophet para séries temporais
    regression_model.py    # Random Forest Regressor
    iforest_model.py       # Isolation Forest (anomalias)
    drift.py              # Detecção de drift
    evals.py              # Métricas de avaliação
    alerts_genai.py       # Alertas via OpenAI
    training_pipeline.py  # Pipeline de treinamento
    preprocessing.py      # Processamento de dados

  /storage          # Persistência
    db.py           # Modelos SQLModel
    repository.py   # Padrão Repository

  /services         # Clientes HTTP
    dotnet_client.py   # Cliente .NET
    iot_client.py      # Cliente IoT
    java_client.py     # Cliente Java (OTEL + Alerts)

main.py             # Aplicação FastAPI
pyproject.toml      # Poetry dependencies
```

---

## 🚀 Instalação

### Requisitos

- Python 3.11+
- Poetry

### Setup

```powershell
# Clone o repositório
git clone https://github.com/viniruggeri/humainze-ai.git

# Instale dependências via Poetry
poetry install

# Ative o ambiente virtual
poetry shell

# Configure variáveis de ambiente (crie arquivo .env)
# Copie .env.example para .env e ajuste os valores
```

### Configuração `.env`

```env
# Application
DEBUG=False
SECRET_KEY=your-secret-key-here

# Database
DATABASE_URL=sqlite:///./data/humanize.db

# External Services  
JAVA_BASE_URL=http://localhost:8080

# Java Integration (obrigatório)
IA_TOKEN=eyJhbGciOiJSUzI1NiIs...  # Token Bearer gerado pelo Java
JWT_PUBLIC_KEY=-----BEGIN PUBLIC KEY-----
MIIBIjANBgkqhkiG9w0BAQEFAAOCAQ8AMIIBCgKCAQEA...
-----END PUBLIC KEY-----
JWT_ALGORITHM=RS256  # Algoritmo RSA usado pelo Java

# OpenTelemetry (enviado para Java automaticamente)
OTEL_ENABLED=True
OTEL_SERVICE_NAME=humanize-ia

# OpenAI (para geração de alertas inteligentes)
OPENAI_API_KEY=sk-your-openai-api-key
OPENAI_MODEL=gpt-4-turbo-preview

# ML Configuration
DRIFT_THRESHOLD=0.15
CONFIDENCE_THRESHOLD=0.75
RETRAIN_COOLDOWN_HOURS=24

# MLflow (opcional)
MLFLOW_TRACKING_URI=http://localhost:5000
```

> **⚠️ Configuração Obrigatória para Integração Java:**
> - `JWT_PUBLIC_KEY`: Chave pública RSA do backend Java (formato PEM)
> - `IA_TOKEN`: Token Bearer gerado pelo Java para autenticar o módulo Python
> - `JWT_ALGORITHM`: RS256 (padrão Java) ou RS384/RS512

---

## ▶️ Execução

### 1. Treinamento Inicial (obrigatório antes de usar)

```powershell
# Iniciar o servidor
poetry run python main.py

# Em outro terminal, treinar os modelos
curl -X POST http://localhost:8000/api/v1/admin/retrain `
  -H "Authorization: Bearer <JWT_TOKEN_ADMIN>" `
  -H "Content-Type: application/json" `
  -d '{\"model_type\": \"all\"}'
```

### 2. Desenvolvimento

```powershell
# Com Poetry
poetry run python main.py

# Ou com uvicorn diretamente
poetry run uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

### 3. Produção

```powershell
poetry run uvicorn main:app --host 0.0.0.0 --port 8000 --workers 4
```

### 4. Documentação Interativa

- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

### 5. Testando a Integração Java

Use o script de testes fornecido:

```python
# Edite test_integration.py e configure:
JWT_TOKEN = "eyJhbGciOiJSUzI1NiIs..."  # Token JWT do Java

# Execute os testes
poetry run python test_integration.py
```

---

## 📡 Endpoints

### Previsão para Java (Integração Principal)

#### POST `/predict`
```json
{
  "model": "prophet_v2",
  "data": [
    {"timestamp": "2025-11-19T10:00:00Z", "value": 25.5},
    {"timestamp": "2025-11-19T11:00:00Z", "value": 26.0}
  ],
  "metadata": {
    "sensor": "DHT22",
    "location": "sala-1"
  }
}
```

**Response:**
```json
{
  "prediction": [
    {
      "timestamp": "2025-11-19T12:00:00Z",
      "predicted_value": 26.5,
      "confidence": 0.95
    }
  ],
  "model_version": "prophet_20251119_100000",
  "drift_detected": false,
  "confidence": 0.95,
  "execution_time_ms": 145.2
}
```

**Autenticação:** Bearer token (JWT do Java)

### Coleta de Dados

#### POST `/api/v1/collect/dotnet`
```json
{
  "metric_name": "cpu_usage",
  "metric_value": 75.5,
  "timestamp": "2024-01-01T12:00:00Z",
  "metadata": {"server": "web-01"}
}
```

#### POST `/api/v1/collect/iot`
```json
{
  "device_id": "sensor-001",
  "metric_name": "temperature",
  "metric_value": 22.5,
  "timestamp": "2024-01-01T12:00:00Z",
  "metadata": {"location": "warehouse"}
}
```

### Previsões

#### POST `/api/v1/predict/prophet`
```json
{
  "periods": 24,
  "freq": "H"
}
```

**Response:**
```json
{
  "status": "success",
  "model_id": "prophet_20240101_120000",
  "predictions": {
    "timestamps": ["2024-01-01T13:00:00", "..."],
    "predictions": [75.5, 76.2, ...],
    "lower_bound": [70.1, ...],
    "upper_bound": [80.9, ...],
    "confidence_score": 0.87
  }
}
```

#### POST `/api/v1/predict/regression`
```json
{
  "features": [
    [14, 0, 15, 1],  // [hour, day_of_week, day_of_month, month]
    [15, 0, 15, 1]
  ]
}
```

#### POST `/api/v1/predict/alerts`
```json
{
  "context": {
    "source": "monitoring",
    "environment": "production"
  }
}
```

**Response:**
```json
{
  "status": "success",
  "alert_id": 123,
  "alert": {
    "severity": "high",
    "message": "Anomalias detectadas com taxa de 15%",
    "recommendations": [
      "Investigar logs do período",
      "Verificar integridade dos sensores"
    ],
    "affected_metrics": ["temperature", "humidity"]
  }
}
```

### Administração (Requer autenticação admin)

#### POST `/api/v1/admin/retrain`
```json
{
  "model_type": "prophet",  // ou "regression", "iforest", "all"
  "force": false
}
```

#### GET `/api/v1/admin/status-models`

**Response:**
```json
{
  "status": "success",
  "total_models": 3,
  "models": [
    {
      "model_type": "prophet",
      "version": "prophet_20240101_120000",
      "trained_at": "2024-01-01T12:00:00",
      "metrics": {"mae": 2.5, "rmse": 3.2},
      "confidence_score": 0.87
    }
  ]
}
```

---

## 🤖 Auto-Retrain

O sistema automaticamente retreina modelos quando:

- **Drift Score** > threshold configurado (padrão: 0.20)
- **Confidence Score** < threshold configurado (padrão: 0.70)
- Respeitando cooldown mínimo (padrão: 24 horas)

Processo:
1. Detecção de drift/baixa confiança
2. Verificação de cooldown
3. Coleta de dados recentes (4 semanas)
4. Retreinamento do modelo
5. Registro no MLflow
6. Atualização no banco de dados
7. Envio de métricas para Java via OTEL

---

## 📊 Observabilidade

### OpenTelemetry

Todos os endpoints enviam:
- **Traces**: Spans detalhados de cada operação
- **Métricas**: Confidence scores, execution time, drift scores
- **Logs**: Eventos estruturados (JSON)

Destino: Serviço Java configurado em `JAVA_BASE_URL`

### Logging Local

- **Console**: Logs coloridos com Loguru
- **Arquivo**: `logs/humanize_ia_{data}.log`
- Rotação diária, retenção 30 dias
- Compressão automática

### MLflow

- Tracking de experimentos
- Métricas de cada treinamento
- Versionamento de modelos
- URI: `sqlite:///./mlruns.db`

---

## 🔒 Segurança

- **OAuth2** com JWT tokens
- **RBAC**: Endpoints admin restritos
- **Validação**: Pydantic schemas
- **Rate Limiting**: Configurável via middleware
- **CORS**: Configurável por ambiente

### Obter Token (exemplo)

```python
# Em produção, implemente endpoint /token com verificação de usuário/senha
from app.core.security import create_access_token

token = create_access_token({"sub": "admin", "scopes": ["admin"]})
```

---

## 🧪 Testes

```powershell
# Testes unitários
poetry run pytest tests/

# Com coverage
poetry run pytest --cov=app tests/
```

---

## 🔍 Monitoramento e Observabilidade

### 1. OpenTelemetry → Java Backend

O módulo Python envia automaticamente telemetria para o backend Java:

- **Traces** (`/otel/v1/traces`): Spans detalhados de cada operação (coleta, predição, treinamento)
- **Metrics** (`/otel/v1/metrics`): Métricas de performance (latência, drift, confiança)
- **Logs** (`/otel/v1/logs`): Logs estruturados em formato JSON com contexto completo

**Formato:** OTLP/HTTP (OpenTelemetry Protocol)  
**Autenticação:** Bearer token configurado em `IA_TOKEN`  
**Fallback:** Quando o Java está indisponível, dados são salvos localmente em SQLite

### 2. Sistema de Alertas Inteligentes

Alertas gerados automaticamente por IA (GPT-4) e enviados para `POST /alerts`:

| Tipo | Trigger | Descrição |
|------|---------|-----------|
| `DRIFT` | KS test p-value < threshold | Degradação detectada nos dados ou predições |
| `LOW_CONFIDENCE` | Confiança < 0.75 | Predições com baixa confiança |
| `ANOMALY` | Isolation Forest score < -0.5 | Anomalias detectadas nos dados |
| `FAILURE` | Exceções em ML pipeline | Falhas em treinamento ou predição |
| `COMMUNICATION_ERROR` | HTTP 5xx/timeout | Problemas de comunicação com Java |
| `RETRAIN` | Auto-retrain executado | Notificação de retreino automático |

**Exemplo de alerta:**

```json
{
  "teamTag": "IA_TEAM",
  "type": "DRIFT",
  "message": "🔴 ALERTA CRÍTICO - Drift Detectado\n\n📊 KS Statistic: 0.18\n🎯 P-Value: 0.03..."
}
```

### 3. Logs Locais

Logs coloridos e estruturados no terminal usando loguru:

```
2025-11-19 10:30:15 | INFO     | Predição Prophet concluída | model_version=prophet_20251119_100000 confidence=0.95
2025-11-19 10:30:16 | WARNING  | Drift detectado nos dados! | ks_statistic=0.18 p_value=0.03
```

### 4. Health Check

```bash
curl http://localhost:8000/health
```

```json
{
  "status": "healthy",
  "timestamp": "2025-11-19T10:30:00Z",
  "model_loaded": true,
  "active_models": 3,
  "last_prediction": "2025-11-19T10:29:45Z"
}
```

---

## 📦 Modelos Salvos

Estrutura de diretórios de modelos:

```
models/
  prophet/
    prophet_20240101_120000.pkl
  regression/
    regression_20240101_120000.pkl
    regression_20240101_120000_params.json
  iforest/
    iforest_20240101_120000.pkl
```

---

## 🔄 Fluxo de Dados

### Coleta de Dados
```
[.NET/IoT] → POST /collect → Validação → SQLite
                                        ↓
                                OTEL Logs → POST /otel/v1/logs → [Java Backend]
```

### Predição (chamada pelo Java)
```
[Java] → POST /predict (JWT Bearer) → Validação de Token → Carregar Modelo
                                                          ↓
                                                      Predição
                                                          ↓
                                    OTEL Traces → POST /otel/v1/traces → [Java]
                                                          ↓
                                          Drift Detection ← Dados Históricos
                                                          ↓
                                              Alerta? → OpenAI GPT-4 → POST /alerts → [Java]
```

### Auto-Retrain
```
[Scheduler/Admin] → POST /admin/retrain → Verificar Condições
                                              ↓
                                    Drift > threshold? OU Confiança baixa?
                                              ↓
                                          Cooldown OK?
                                              ↓
                                    Train Pipeline → MLflow Tracking
                                              ↓
                                          Salvar Modelos
                                              ↓
                                    OTEL Metrics → POST /otel/v1/metrics → [Java]
                                              ↓
                                    Alerta RETRAIN → POST /alerts → [Java]
```

---

## 🛠️ Tecnologias

| Categoria | Tecnologias |
|-----------|-------------|
| **Framework** | FastAPI 0.109+, uvicorn |
| **ML/AI** | Prophet 1.1.5, scikit-learn 1.4.0, OpenAI GPT-4 |
| **Database** | SQLite, SQLModel |
| **Observability** | OpenTelemetry (OTLP/HTTP), Loguru, Structlog |
| **HTTP Client** | httpx (async), tenacity (retry) |
| **Security** | python-jose (JWT RSA), passlib (bcrypt) |
| **Tracking** | MLflow 2.10.0 |
| **Validation** | Pydantic v2 |

---

## 🎯 Próximos Passos para Uso

### 1. Configure o Ambiente

```bash
# Clone o projeto
cd IA

# Instale as dependências
poetry install

# Configure o .env (use .env.example como base)
cp .env.example .env
# Edite .env com:
#   - JWT_PUBLIC_KEY (chave pública RSA do Java)
#   - IA_TOKEN (Bearer token do Java)
#   - JAVA_BASE_URL
#   - OPENAI_API_KEY
```

### 2. Inicie o Servidor

```bash
poetry run python main.py
```

Acesse a documentação interativa:
- **Swagger**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

### 3. Treine os Modelos (Obrigatório)

```bash
curl -X POST http://localhost:8000/api/v1/admin/retrain \
  -H "Authorization: Bearer <JWT_TOKEN_ADMIN>" \
  -H "Content-Type: application/json" \
  -d '{"model_type": "all"}'
```

### 4. Teste a Integração

```bash
# Configure o JWT_TOKEN no arquivo
code test_integration.py

# Execute os testes
poetry run python test_integration.py
```

### 5. Verifique a Integração com Java

- ✅ OTEL traces/metrics/logs chegando em `/otel/v1/*`
- ✅ Alertas aparecendo no sistema de alertas do Java
- ✅ Predições funcionando via `POST /predict`
- ✅ Health check retornando `model_loaded: true`

---

## 📚 Documentação Adicional

📘 **[INTEGRATION.md](./INTEGRATION.md)** - Guia completo de integração Java ↔ Python:
- Autenticação JWT RSA detalhada
- Formato exato dos payloads OTLP
- Exemplos de request/response para todos os endpoints
- Sistema de alertas automáticos
- Troubleshooting e resolução de problemas

---

## 📝 Roadmap

- [ ] Cache com Redis para predições frequentes
- [ ] Suporte a múltiplas séries temporais simultâneas
- [ ] Dashboard de monitoramento (Grafana)
- [ ] Testes de carga e performance (Locust)
- [ ] CI/CD pipeline (GitHub Actions)
- [ ] Containerização (Docker + Kubernetes)
- [ ] Suporte a Langfuse além de MLflow

---

## 📄 Licença

Este projeto é parte do sistema **Humanize** e segue as diretrizes internas da organização.

---

**Pronto para uso! 🚀**

