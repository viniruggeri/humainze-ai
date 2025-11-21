"""
Script de Teste - Integração Python IA → Java Backend

Valida:
1. Autenticação (API Key)
2. Envio de métricas OTEL
3. Envio de alertas
4. Recebimento de métricas

Baseado em: INTEGRATION_GUIDE_JAVA.md
"""
import asyncio
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

# Add app to path
sys.path.insert(0, str(Path(__file__).parent))

from app.core.config import get_settings
from app.core.logger import get_logger
from app.services.java_client import JavaClient

logger = get_logger(__name__)

def ia_team_tag() -> str:
    """Retorna a tag da equipe IA."""
    tag = "IA"
    return tag

class JavaIntegrationTester:
    """Suite de testes para integração com Java."""
    
    def __init__(self):
        self.settings = get_settings()
        self.java_client = JavaClient()
        self.results = {}
        
    def print_config(self):
        """Mostra configuração atual."""
        print("\n" + "="*80)
        print("🔧 CONFIGURAÇÃO")
        print("="*80)
        print(f"Java Base URL: {self.settings.java_base_url}")
        
        # Verificar token
        token_status = '❌ NÃO configurado'
        token_warning = ''
        if self.settings.ia_token and self.settings.ia_token != 'your-ia-token':
            token_status = '✅ Configurado'
            # Tentar decodificar JWT para verificar expiração (opcional)
            try:
                import jwt
                decoded = jwt.decode(self.settings.ia_token, options={"verify_signature": False})
                exp = decoded.get('exp', 0)
                if exp < datetime.now().timestamp():
                    token_status = '⚠️  Configurado mas EXPIRADO'
                    token_warning = f"\n   ⚠️  Token JWT expirou em {datetime.fromtimestamp(exp).strftime('%Y-%m-%d %H:%M:%S')}"
                else:
                    exp_date = datetime.fromtimestamp(exp).strftime('%Y-%m-%d %H:%M:%S')
                    token_warning = f"\n   Expira em: {exp_date}"
            except ImportError:
                # PyJWT não instalado, ignorar verificação de expiração
                pass
            except Exception:
                # Erro ao decodificar, pode ser token inválido
                pass
        
        print(f"IA Token: {token_status}{token_warning}")
        print(f"Team Tag: {self.settings.ia_team_tag}")
        print(f"OpenAI Key: {'✅ Configurado' if self.settings.openai_api_key and self.settings.openai_api_key != 'your-openai-key' else '❌ NÃO configurado'}")
        print()
        
        if self.settings.ia_token == 'your-ia-token':
            print("⚠️  ATENÇÃO: Configure IA_TOKEN no arquivo .env")
            print("   Exemplo: IA_TOKEN=eyJhbGciOiJSUzI1NiIs...")
            print()
        elif '⚠️' in token_status:
            print("⚠️  ATENÇÃO: Token JWT expirado!")
            print("   Solicite um novo token ao time de backend Java")
            print("   Ou gere via: POST http://localhost:8080/auth/token com X-API-KEY")
            print()
    
    async def test_health_check(self):
        """Testa endpoint de health do Java."""
        print("\n" + "="*80)
        print("🏥 TESTE 1: HEALTH CHECK")
        print("="*80)
        
        try:
            import httpx
            
            url = f"{self.settings.java_base_url}/actuator/health"
            print(f"\n📡 Testando: {url}")
            
            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.get(url)
                status = response.status_code
                body = response.text
                
                # 200 = OK, 403 = Forbidden mas servidor online
                is_online = status in [200, 403]
                
                print(f"\n{'✅' if is_online else '❌'} Status: {status}")
                if status == 403:
                    print("   ⚠️  Backend está online mas /health requer autenticação")
                print(f"   Response: {body[:200] if body else '(vazio)'}")
                
                self.results['health_check'] = {
                    'status': 'SUCCESS' if is_online else 'FAILED',
                    'http_status': status,
                    'response': body[:500] if body else ''
                }
                
                return is_online
                
        except Exception as e:
            print(f"\n❌ Health Check FALHOU: {str(e)}")
            print(f"   Verifique se o Java backend está rodando em {self.settings.java_base_url}")
            self.results['health_check'] = {'status': 'FAILED', 'error': str(e)}
            return False
    
    async def test_send_metrics(self):
        """Testa envio de métricas OTEL."""
        print("\n" + "="*80)
        print("📊 TESTE 2: ENVIO DE MÉTRICAS OTEL")
        print("="*80)
        
        try:
            # Preparar métricas de teste (formato simples para Java)
            metrics_data = [
                {
                    'metric': 'test.model.accuracy',
                    'value': 0.95,
                    'model': 'test_model_v1',
                    'dataset': 'test_set',
                    'test_run': 'integration_test'
                },
                {
                    'metric': 'test.inference.latency',
                    'value': 125,
                    'unit': 'ms',
                    'model': 'test_model_v1',
                    'endpoint': '/predict/trends',
                    'test_run': 'integration_test'
                },
                {
                    'metric': 'test.drift.score',
                    'value': 0.23,
                    'model': 'test_model_v1',
                    'method': 'ks_test',
                    'test_run': 'integration_test'
                }
            ]
            
            print("\n📤 Enviando métricas...")
            for metric in metrics_data:
                print(f"   • {metric['metric']}: {metric['value']}")
            
            # Enviar
            response = await self.java_client.send_metrics(metrics_data)
            
            if response:
                print(f"\n✅ Métricas enviadas com sucesso!")
                print(f"   Response: {json.dumps(response, indent=2) if isinstance(response, dict) else response}")
                
                self.results['send_metrics'] = {
                    'status': 'SUCCESS',
                    'metrics_sent': len(metrics_data),
                    'response': response if isinstance(response, dict) else {'ok': True}
                }
                return True
            else:
                print(f"\n❌ Falha ao enviar métricas")
                print(f"   Verifique formato do payload OTLP")
                self.results['send_metrics'] = {'status': 'FAILED', 'error': 'No response or HTTP error'}
                return False
                
        except Exception as e:
            error_msg = str(e)
            print(f"\n❌ Envio de Métricas FALHOU: {error_msg}")
            
            # Detalhar erro 400
            if '400' in error_msg:
                print(f"\n   ⚠️  HTTP 400 - Bad Request")
                print(f"   Possíveis causas:")
                print(f"   1. Formato do payload OTLP incorreto")
                print(f"   2. Campo obrigatório faltando")
                print(f"   3. Tipo de dado inválido")
                print(f"\n   💡 Dica: Verifique logs do Java backend para detalhes")
            
            self.results['send_metrics'] = {'status': 'FAILED', 'error': error_msg}
            return False
    
    async def test_send_traces(self):
        """Testa envio de traces OTEL."""
        print("\n" + "="*80)
        print("🔍 TESTE 3: ENVIO DE TRACES OTEL")
        print("="*80)
        
        try:
            # Preparar trace de teste (formato simples para Java)
            trace_data = {
                'traceId': 'test-trace-12345678',
                'spanId': 'test-span-87654321',
                'operation': 'test.integration.operation',
                'duration_ms': 150,
                'test_run': 'integration_test',
                'model': 'test_model_v1'
            }
            
            print(f"\n📤 Enviando trace...")
            print(f"   Trace ID: {trace_data['traceId']}")
            print(f"   Span ID: {trace_data['spanId']}")
            print(f"   Operation: {trace_data['operation']}")
            
            # Enviar
            response = await self.java_client.send_traces([trace_data])
            
            if response:
                print(f"\n✅ Trace enviado com sucesso!")
                print(f"   Response: {json.dumps(response, indent=2)}")
                
                self.results['send_traces'] = {
                    'status': 'SUCCESS',
                    'traces_sent': 1,
                    'response': response
                }
                return True
            else:
                print(f"\n❌ Falha ao enviar trace")
                self.results['send_traces'] = {'status': 'FAILED', 'error': 'No response'}
                return False
                
        except Exception as e:
            error_msg = str(e)
            print(f"\n❌ Envio de Traces FALHOU: {error_msg}")
            
            if '400' in error_msg:
                print(f"\n   ⚠️  HTTP 400 - Bad Request (formato OTLP)")
            
            self.results['send_traces'] = {'status': 'FAILED', 'error': error_msg}
            return False
    
    async def test_send_alert(self):
        """Testa envio de alerta."""
        print("\n" + "="*80)
        print("🚨 TESTE 4: ENVIO DE ALERTA")
        print("="*80)
        
        try:
            # Preparar alerta de teste
            alert_message = """🧪 TESTE DE INTEGRAÇÃO - Python IA → Java Backend

✅ Pipeline de teste executado com sucesso!

Resultados:
• Feature Engineering: 71 features criadas
• Prophet Trends: 5 equipes previstas
• Attention Points: 22 pontos detectados (1 alto, 21 médios)
• Drift Detection: 1 feature com drift (score: 0.23)

Este é um alerta de teste automático gerado em """ + datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            
            print(f"\n📤 Enviando alerta...")
            print(f"   Team: {self.settings.ia_team_tag}")
            print(f"   Tipo: DRIFT")
            print(f"   Mensagem: {alert_message[:100]}...")
            
            # Enviar
            response = await self.java_client.create_alert(
                team_tag=self.settings.ia_team_tag,
                alert_type="DRIFT",
                message=alert_message
            )
            
            if response:
                print(f"\n✅ Alerta enviado com sucesso!")
                print(f"   Response: {json.dumps(response, indent=2)}")
                
                self.results['send_alert'] = {
                    'status': 'SUCCESS',
                    'alert_id': response.get('id'),
                    'response': response
                }
                return True
            else:
                print(f"\n❌ Falha ao enviar alerta")
                self.results['send_alert'] = {'status': 'FAILED', 'error': 'No response'}
                return False
                
        except Exception as e:
            error_msg = str(e)
            print(f"\n❌ Envio de Alerta FALHOU: {error_msg}")
            
            if '500' in error_msg:
                print(f"\n   ⚠️  HTTP 500 - Internal Server Error")
                print(f"   Problema no backend Java ao processar alerta")
                print(f"   Verifique:")
                print(f"   1. Logs do Java backend")
                print(f"   2. Banco de dados Oracle está acessível")
                print(f"   3. Campos obrigatórios no payload")
            
            self.results['send_alert'] = {'status': 'FAILED', 'error': error_msg}
            return False
    
    async def test_ml_pipeline_integration(self):
        """Testa integração completa do pipeline ML."""
        print("\n" + "="*80)
        print("🤖 TESTE 5: INTEGRAÇÃO DO PIPELINE ML")
        print("="*80)
        
        try:
            # Carregar resultados do teste anterior
            results_file = Path("test_results.json")
            
            if not results_file.exists():
                print("\n⚠️  Arquivo test_results.json não encontrado")
                print("   Execute: python test_ml_pipeline.py primeiro")
                self.results['ml_pipeline'] = {'status': 'SKIPPED', 'reason': 'No test results'}
                return True
            
            with open(results_file, 'r') as f:
                ml_results = json.load(f)
            
            print("\n📊 Resultados do Pipeline ML:")
            print(f"   Total: {ml_results['summary']['total']}")
            print(f"   ✅ Passou: {ml_results['summary']['passed']}")
            print(f"   ❌ Falhou: {ml_results['summary']['failed']}")
            print(f"   ⚠️  Pulou: {ml_results['summary']['skipped']}")
            
            # Enviar métricas do pipeline
            pipeline_metrics = []
            
            # Feature Engineering
            if ml_results['results'].get('feature_engineering', {}).get('status') == 'SUCCESS':
                fe_data = ml_results['results']['feature_engineering']
                pipeline_metrics.append({
                    'metric': 'ml.feature_engineering.features_count',
                    'value': fe_data['num_features'],
                    'pipeline': 'feature_engineering',
                    'train_samples': fe_data['train_shape'][0]
                })
            
            # Prophet Trends
            if ml_results['results'].get('prophet_trends', {}).get('status') == 'SUCCESS':
                prophet_data = ml_results['results']['prophet_trends']
                pipeline_metrics.append({
                    'metric': 'ml.prophet.teams_predicted',
                    'value': prophet_data['teams_predicted'],
                    'pipeline': 'prophet_trends',
                    'model': 'prophet'
                })
            
            # Attention Points
            if ml_results['results'].get('attention_points', {}).get('status') == 'SUCCESS':
                attention_data = ml_results['results']['attention_points']
                pipeline_metrics.append({
                    'metric': 'ml.attention.points_detected',
                    'value': attention_data['total_points'],
                    'pipeline': 'attention_points',
                    'critical': attention_data['critical'],
                    'high': attention_data['high'],
                    'medium': attention_data['medium']
                })
            
            # Drift Detection
            if ml_results['results'].get('drift_detection', {}).get('status') == 'SUCCESS':
                drift_data = ml_results['results']['drift_detection']
                pipeline_metrics.append({
                    'metric': 'ml.drift.score',
                    'value': drift_data['drift_score'],
                    'pipeline': 'drift_detection',
                    'drift_detected': str(drift_data['drift_detected']),
                    'features_with_drift': drift_data['features_with_drift']
                })
            
            # Enviar métricas
            if pipeline_metrics:
                print(f"\n📤 Enviando {len(pipeline_metrics)} métricas do pipeline...")
                response = await self.java_client.send_metrics(pipeline_metrics)
                
                if response:
                    print(f"✅ Métricas do pipeline enviadas!")
                    
                    self.results['ml_pipeline'] = {
                        'status': 'SUCCESS',
                        'metrics_sent': len(pipeline_metrics),
                        'ml_tests_passed': ml_results['summary']['passed'],
                        'ml_tests_failed': ml_results['summary']['failed']
                    }
                    return True
            else:
                print("\n⚠️  Nenhuma métrica para enviar")
                self.results['ml_pipeline'] = {'status': 'SKIPPED', 'reason': 'No metrics'}
                return True
                
        except Exception as e:
            print(f"\n❌ Integração do Pipeline ML FALHOU: {str(e)}")
            self.results['ml_pipeline'] = {'status': 'FAILED', 'error': str(e)}
            import traceback
            traceback.print_exc()
            return False
    
    def print_summary(self):
        """Imprime resumo dos testes."""
        print("\n" + "="*80)
        print("📋 RESUMO DA INTEGRAÇÃO")
        print("="*80)
        
        total = len(self.results)
        passed = len([r for r in self.results.values() if r.get('status') == 'SUCCESS'])
        failed = len([r for r in self.results.values() if r.get('status') == 'FAILED'])
        skipped = len([r for r in self.results.values() if r.get('status') == 'SKIPPED'])
        
        print(f"\nTotal de testes: {total}")
        print(f"✅ Passou: {passed}")
        print(f"❌ Falhou: {failed}")
        print(f"⚠️  Pulou: {skipped}")
        
        print("\n" + "-"*80)
        for test_name, result in self.results.items():
            status_emoji = {
                'SUCCESS': '✅',
                'FAILED': '❌',
                'SKIPPED': '⚠️',
            }.get(result.get('status'), '❓')
            
            print(f"\n{status_emoji} {test_name.upper().replace('_', ' ')}")
            print(f"   Status: {result.get('status', 'UNKNOWN')}")
            
            if result.get('status') == 'FAILED':
                print(f"   Erro: {result.get('error', 'unknown')}")
            elif result.get('status') == 'SKIPPED':
                print(f"   Razão: {result.get('reason', 'unknown')}")
            else:
                # Mostrar métricas específicas
                for key, value in result.items():
                    if key not in ['status', 'error', 'reason', 'response']:
                        print(f"   {key}: {value}")
        
        print("\n" + "="*80)
        
        # Recomendações
        if failed > 0:
            print("\n⚠️  AÇÕES RECOMENDADAS:")
            
            if self.results.get('health_check', {}).get('status') == 'FAILED':
                print(f"\n1. Verifique se o Java backend está rodando:")
                print(f"   curl {self.settings.java_base_url}/health")
            
            if self.settings.ia_token == 'your-ia-token':
                print(f"\n2. Configure IA_TOKEN no .env:")
                print(f"   IA_TOKEN=<seu-token-jwt-aqui>")
            
            print(f"\n3. Verifique logs do Java backend para mais detalhes")
        else:
            print("\n🎉 INTEGRAÇÃO COMPLETA!")
            print(f"\n📊 Próximos passos:")
            print(f"   1. Visualize as métricas no SigNoz: http://localhost:3301")
            print(f"   2. Configure alertas automáticos no dashboard Java")
            print(f"   3. Execute o pipeline ML periodicamente")
        
        print()
    
    async def run_all_tests(self):
        """Executa todos os testes."""
        print("\n" + "="*80)
        print("🚀 TESTE DE INTEGRAÇÃO - Python IA → Java Backend")
        print("="*80)
        print(f"Data: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        # Mostrar config
        self.print_config()
        
        # Executar testes
        tests = [
            self.test_health_check,
            self.test_send_metrics,
            self.test_send_traces,
            self.test_send_alert,
            self.test_ml_pipeline_integration,
        ]
        
        for test in tests:
            try:
                await test()
            except Exception as e:
                print(f"\n❌ ERRO CRÍTICO no teste: {str(e)}")
                import traceback
                traceback.print_exc()
        
        # Resumo
        self.print_summary()
        
        return len([r for r in self.results.values() if r.get('status') == 'FAILED']) == 0


async def main():
    """Main entry point."""
    tester = JavaIntegrationTester()
    success = await tester.run_all_tests()
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    asyncio.run(main())
