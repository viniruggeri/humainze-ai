"""
Pipeline de Teste para Modelos ML - Projeto Humanize

Testa:
1. Feature Engineering (fe.py)
2. Prophet Trends (trends.py)
3. IsolationForest Attention (attention.py)
4. Alertas GenAI (alerts_genai.py)
5. Drift Detection (drift.py)

Dataset: app/storage/data/humanize_synthetic_dataset.csv
"""
import asyncio
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

# Add app to path
sys.path.insert(0, str(Path(__file__).parent))

from app.core.config import get_settings
from app.core.logger import get_logger
from app.ml.attention import AttentionPointDetector
from app.ml.fe import FeatureEngineer
from app.ml.trends import WeeklyTrendPredictor

logger = get_logger(__name__)


class MLPipelineTester:
    """Test suite para validar todos os modelos ML."""

    def __init__(self):
        self.settings = get_settings()
        self.dataset_path = Path("app/storage/data/humanize_synthetic_dataset.csv")
        self.df = None
        self.results = {}

    def load_dataset(self):
        """Carrega dataset sintético."""
        print("\n" + "="*80)
        print("📊 CARREGANDO DATASET")
        print("="*80)
        
        if not self.dataset_path.exists():
            raise FileNotFoundError(f"Dataset não encontrado: {self.dataset_path}")
        
        self.df = pd.read_csv(self.dataset_path)
        self.df['timestamp'] = pd.to_datetime(self.df['timestamp'])
        
        print(f"✅ Dataset carregado: {len(self.df)} registros")
        print(f"   Período: {self.df['timestamp'].min()} até {self.df['timestamp'].max()}")
        print(f"   Equipes: {self.df['equipe'].unique().tolist()}")
        print(f"   Usuários únicos: {self.df['usuario_id'].nunique()}")
        print(f"   Colunas: {list(self.df.columns)}")
        
        return True

    def test_feature_engineering(self):
        """Testa Feature Engineering."""
        print("\n" + "="*80)
        print("🔧 TESTE 1: FEATURE ENGINEERING")
        print("="*80)
        
        try:
            fe = FeatureEngineer()
            
            # Separar treino e teste
            split_date = self.df['timestamp'].max() - timedelta(days=7)
            train_df = self.df[self.df['timestamp'] < split_date].copy()
            test_df = self.df[self.df['timestamp'] >= split_date].copy()
            
            print(f"\n📦 Split de dados:")
            print(f"   Treino: {len(train_df)} registros (até {split_date})")
            print(f"   Teste: {len(test_df)} registros")
            
            # Fit e transform
            print("\n⚙️  Aplicando feature engineering...")
            train_features = fe.fit_transform(train_df)
            test_features = fe.transform(test_df)
            
            print(f"\n✅ Features criadas:")
            print(f"   Treino: {train_features.shape}")
            print(f"   Teste: {test_features.shape}")
            print(f"   Features temporais: {len([c for c in train_features.columns if 'hour' in c or 'day' in c or 'period' in c])}")
            print(f"   Features ambientais: {len([c for c in train_features.columns if 'temp' in c or 'umid' in c or 'lumin' in c])}")
            print(f"   Features lag: {len([c for c in train_features.columns if 'lag' in c])}")
            print(f"   Features rolling: {len([c for c in train_features.columns if 'rolling' in c])}")
            
            # Estatísticas
            print(f"\n📊 Estatísticas das features:")
            print(f"   Valores nulos: {train_features.isnull().sum().sum()}")
            print(f"   Valores infinitos: {(train_features == float('inf')).sum().sum()}")
            
            self.results['feature_engineering'] = {
                'status': 'SUCCESS',
                'train_shape': train_features.shape,
                'test_shape': test_features.shape,
                'num_features': len(train_features.columns),
                'null_values': int(train_features.isnull().sum().sum()),
            }
            
            print("\n✅ Feature Engineering: PASSOU")
            return True
            
        except Exception as e:
            print(f"\n❌ Feature Engineering FALHOU: {str(e)}")
            self.results['feature_engineering'] = {'status': 'FAILED', 'error': str(e)}
            import traceback
            traceback.print_exc()
            return False

    def test_prophet_trends(self):
        """Testa Prophet para tendências semanais."""
        print("\n" + "="*80)
        print("📈 TESTE 2: PROPHET - TENDÊNCIAS SEMANAIS")
        print("="*80)
        
        try:
            predictor = WeeklyTrendPredictor()
            
            # Usar últimas 4 semanas para treino
            train_cutoff = self.df['timestamp'].max() - timedelta(days=28)
            train_df = self.df[self.df['timestamp'] >= train_cutoff].copy()
            
            print(f"\n📦 Dados de treino:")
            print(f"   Período: {train_df['timestamp'].min()} até {train_df['timestamp'].max()}")
            print(f"   Registros: {len(train_df)}")
            print(f"   Equipes: {train_df['equipe'].unique().tolist()}")
            
            # Treinar para cada equipe
            print("\n⚙️  Treinando Prophet por equipe...")
            for team_id in train_df['equipe'].unique():
                team_df = train_df[train_df['equipe'] == team_id]
                print(f"\n   🔹 Equipe: {team_id}")
                print(f"      Registros: {len(team_df)}")
                
                result = predictor.train(team_df, team_id)
                print(f"      Status: {result.get('status', 'unknown')}")
                
                if result.get('status') == 'success':
                    print(f"      Samples: {result.get('samples_used', 0)}")
            
            # Prever próxima semana para todas as equipes
            print("\n🔮 Prevendo próxima semana...")
            predictions = predictor.predict_all_teams(train_df, periods=7)
            
            print(f"\n✅ Previsões geradas para {len(predictions.get('teams', {}))} equipes:")
            for team_id, pred in predictions.get('teams', {}).items():
                if pred.get('success'):
                    summary = pred.get('summary', {})
                    print(f"\n   🔹 Equipe: {team_id}")
                    print(f"      Tendência: {summary.get('trend', 'unknown')}")
                    print(f"      Humor médio previsto: {summary.get('avg_predicted_humor', 0):.2f}")
                    print(f"      Incerteza média: {summary.get('avg_uncertainty', 0):.2f}")
                    
                    # Mostrar primeiros 3 dias
                    preds = pred.get('predictions', [])[:3]
                    for p in preds:
                        print(f"      {p['date']}: {p['predicted_humor']:.2f} ({p['lower_bound']:.2f} - {p['upper_bound']:.2f})")
                else:
                    print(f"\n   ⚠️  Equipe {team_id}: {pred.get('error', 'unknown error')}")
            
            teams_dict = predictions.get('teams', {})
            self.results['prophet_trends'] = {
                'status': 'SUCCESS',
                'teams_predicted': len([p for p in teams_dict.values() if p.get('success')]),
                'teams_failed': len([p for p in teams_dict.values() if not p.get('success')]),
            }
            
            print("\n✅ Prophet Trends: PASSOU")
            return True
            
        except Exception as e:
            print(f"\n❌ Prophet Trends FALHOU: {str(e)}")
            self.results['prophet_trends'] = {'status': 'FAILED', 'error': str(e)}
            import traceback
            traceback.print_exc()
            return False

    def test_attention_points(self):
        """Testa IsolationForest para pontos de atenção."""
        print("\n" + "="*80)
        print("🔍 TESTE 3: ISOLATION FOREST - PONTOS DE ATENÇÃO")
        print("="*80)
        
        try:
            detector = AttentionPointDetector()
            
            # Usar últimas 4 semanas para treino
            train_cutoff = self.df['timestamp'].max() - timedelta(days=28)
            train_df = self.df[self.df['timestamp'] >= train_cutoff].copy()
            
            # Última semana para detecção
            detect_cutoff = self.df['timestamp'].max() - timedelta(days=7)
            detect_df = self.df[self.df['timestamp'] >= detect_cutoff].copy()
            
            print(f"\n📦 Dados:")
            print(f"   Treino: {len(train_df)} registros")
            print(f"   Detecção: {len(detect_df)} registros")
            print(f"   Equipes: {train_df['equipe'].unique().tolist()}")
            
            # Treinar por equipe
            print("\n⚙️  Treinando IsolationForest por equipe...")
            for team_id in train_df['equipe'].unique():
                team_df = train_df[train_df['equipe'] == team_id]
                print(f"\n   🔹 Equipe: {team_id}")
                print(f"      Registros: {len(team_df)}")
                
                result = detector.train(team_df, team_id)
                print(f"      Status: {result.get('status', 'unknown')}")
                
                if result.get('status') == 'success':
                    print(f"      Features: {result.get('num_features', 0)}")
                    print(f"      Contamination: {result.get('contamination', 0):.2%}")
            
            # Detectar anomalias
            print("\n🔍 Detectando pontos de atenção...")
            attention_results = detector.detect_all_teams(
                detect_df,
                top_n_per_team=5
            )
            
            teams_results = attention_results.get('teams', {})
            print(f"\n✅ Detecção completa para {len(teams_results)} equipes:")
            total_points = 0
            critical_count = 0
            high_count = 0
            medium_count = 0
            
            for team_id, result in teams_results.items():
                if result.get('success'):
                    points = result.get('attention_points', [])
                    total_points += len(points)
                    
                    print(f"\n   🔹 Equipe: {team_id}")
                    print(f"      Pontos detectados: {len(points)}")
                    
                    if points:
                        # Contar por severidade
                        team_critical = len([p for p in points if p['severity'] == 'critical'])
                        team_high = len([p for p in points if p['severity'] == 'high'])
                        team_medium = len([p for p in points if p['severity'] == 'medium'])
                        
                        critical_count += team_critical
                        high_count += team_high
                        medium_count += team_medium
                        
                        print(f"      Críticos: {team_critical}, Altos: {team_high}, Médios: {team_medium}")
                        
                        # Mostrar exemplo
                        top_point = points[0]
                        print(f"\n      📍 Exemplo (Severidade: {top_point['severity']}):")
                        print(f"         Usuário: {top_point['usuario_id']}")
                        print(f"         Humor: {top_point['actual_humor']} (esperado: {top_point.get('expected_humor', 'N/A'):.2f})")
                        print(f"         Score: {top_point['anomaly_score']:.2f}")
                        
                        factors = top_point.get('top_contributing_factors', [])[:2]
                        if factors:
                            print(f"         Fatores principais:")
                            for factor in factors:
                                print(f"           - {factor['factor']}: {factor['value']:.2f} (importância: {factor['importance']:.2%})")
                        
                        suggestion = top_point.get('suggestion', '')
                        if suggestion:
                            print(f"         Sugestão: {suggestion[:80]}...")
                else:
                    print(f"\n   ⚠️  Equipe {team_id}: {result.get('error', 'unknown error')}")
            
            print(f"\n📊 Resumo de Severidade:")
            print(f"   Total de pontos: {total_points}")
            print(f"   🔴 Críticos: {critical_count}")
            print(f"   🟠 Altos: {high_count}")
            print(f"   🟡 Médios: {medium_count}")
            
            self.results['attention_points'] = {
                'status': 'SUCCESS',
                'teams_analyzed': len([r for r in teams_results.values() if r.get('success')]),
                'total_points': total_points,
                'critical': critical_count,
                'high': high_count,
                'medium': medium_count,
            }
            
            print("\n✅ Attention Points: PASSOU")
            return True
            
        except Exception as e:
            print(f"\n❌ Attention Points FALHOU: {str(e)}")
            self.results['attention_points'] = {'status': 'FAILED', 'error': str(e)}
            import traceback
            traceback.print_exc()
            return False

    def test_drift_detection(self):
        """Testa detecção de drift."""
        print("\n" + "="*80)
        print("📉 TESTE 4: DRIFT DETECTION")
        print("="*80)
        
        try:
            from app.ml.drift import DriftDetector
            
            detector = DriftDetector()
            
            # Dividir dados em referência e atual
            split_date = self.df['timestamp'].max() - timedelta(days=14)
            reference_df = self.df[self.df['timestamp'] < split_date].copy()
            current_df = self.df[self.df['timestamp'] >= split_date].copy()
            
            print(f"\n📦 Dados:")
            print(f"   Referência: {len(reference_df)} registros")
            print(f"   Atual: {len(current_df)} registros")
            
            # Selecionar features numéricas
            numeric_cols = ['humor', 'temperatura', 'umidade', 'luminosidade', 'carga_trabalho']
            
            print("\n⚙️  Detectando drift por feature...")
            
            drift_results = {}
            features_with_drift = []
            total_drift_score = 0.0
            
            for col in numeric_cols:
                drift_result = detector.detect_data_drift(
                    reference_df[col].values,
                    current_df[col].values
                )
                drift_results[col] = drift_result
                
                if drift_result['is_drifted']:
                    features_with_drift.append(col)
                
                total_drift_score += drift_result['drift_score']
            
            avg_drift_score = total_drift_score / len(numeric_cols)
            
            print(f"\n✅ Resultado:")
            print(f"   Drift detectado: {len(features_with_drift) > 0}")
            print(f"   Score médio: {avg_drift_score:.4f}")
            print(f"   Features com drift: {features_with_drift}")
            
            print(f"\n📊 Drift por feature:")
            for feature, metrics in drift_results.items():
                status = "🔴 DRIFT" if metrics['is_drifted'] else "🟢 OK"
                print(f"   {status} {feature}:")
                print(f"      KS statistic: {metrics['ks_statistic']:.4f} (p-value: {metrics['p_value']:.4f})")
                print(f"      Drift score: {metrics['drift_score']:.4f}")
            
            self.results['drift_detection'] = {
                'status': 'SUCCESS',
                'drift_detected': len(features_with_drift) > 0,
                'drift_score': avg_drift_score,
                'features_with_drift': len(features_with_drift),
            }
            
            print("\n✅ Drift Detection: PASSOU")
            return True
            
        except Exception as e:
            print(f"\n❌ Drift Detection FALHOU: {str(e)}")
            self.results['drift_detection'] = {'status': 'FAILED', 'error': str(e)}
            import traceback
            traceback.print_exc()
            return False

    async def test_alerts_genai(self):
        """Testa geração de alertas com GenAI."""
        print("\n" + "="*80)
        print("🤖 TESTE 5: ALERTAS GENAI (OPCIONAL)")
        print("="*80)
        
        try:
            from app.ml.alerts_genai import AlertGenerator
            
            generator = AlertGenerator()
            
            # Verificar se OpenAI está configurado
            if not self.settings.openai_api_key or self.settings.openai_api_key == "your-openai-key":
                print("\n⚠️  OpenAI API Key não configurada - PULANDO teste")
                self.results['alerts_genai'] = {'status': 'SKIPPED', 'reason': 'OpenAI not configured'}
                return True
            
            # Criar contexto de alerta simulado
            predictions = {'avg_humor': 2.5, 'trend': 'declining'}
            drift_info = {'drift_detected': True, 'drift_score': 0.75}
            anomalies = {'anomalies_detected': 3, 'severity': 'high'}
            context = {
                'team_id': 'IA',
                'description': 'Humor da equipe caiu drasticamente',
                'metrics': {
                    'avg_humor': 2.5,
                    'expected_humor': 4.2,
                    'deviation': -1.7,
                    'top_factors': ['carga_trabalho', 'temperatura'],
                },
            }
            
            print("\n⚙️  Gerando alerta com GPT-4...")
            print(f"   Contexto: {context['description']}")
            
            result = await generator.generate_and_send_alert(
                predictions=predictions,
                drift_info=drift_info,
                anomalies=anomalies,
                context=context,
                team_tag=context['team_id']
            )
            
            alert_message = result.get('alert', {}).get('message', 'No message generated')
            
            print(f"\n✅ Alerta gerado:")
            print(f"\n{alert_message[:500]}...")
            
            self.results['alerts_genai'] = {
                'status': 'SUCCESS',
                'message_length': len(alert_message),
            }
            
            print("\n✅ Alerts GenAI: PASSOU")
            return True
            
        except Exception as e:
            print(f"\n❌ Alerts GenAI FALHOU: {str(e)}")
            self.results['alerts_genai'] = {'status': 'FAILED', 'error': str(e)}
            import traceback
            traceback.print_exc()
            return False

    def print_summary(self):
        """Imprime resumo dos testes."""
        print("\n" + "="*80)
        print("📋 RESUMO DOS TESTES")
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
                    if key not in ['status', 'error', 'reason']:
                        print(f"   {key}: {value}")
        
        print("\n" + "="*80)
        
        # Salvar resultados em JSON
        results_file = Path("test_results.json")
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump({
                'timestamp': datetime.now().isoformat(),
                'summary': {
                    'total': total,
                    'passed': passed,
                    'failed': failed,
                    'skipped': skipped,
                },
                'results': self.results,
            }, f, indent=2, ensure_ascii=False)
        
        print(f"\n💾 Resultados salvos em: {results_file}")
        
        return failed == 0

    async def run_all_tests(self):
        """Executa todos os testes."""
        print("\n" + "="*80)
        print("🚀 PIPELINE DE TESTE - PROJETO HUMANIZE IA")
        print("="*80)
        print(f"Data: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        # Carregar dataset
        if not self.load_dataset():
            return False
        
        # Executar testes
        tests = [
            self.test_feature_engineering,
            self.test_prophet_trends,
            self.test_attention_points,
            self.test_drift_detection,
            self.test_alerts_genai,
        ]
        
        for test in tests:
            try:
                if asyncio.iscoroutinefunction(test):
                    await test()
                else:
                    test()
            except Exception as e:
                print(f"\n❌ ERRO CRÍTICO no teste: {str(e)}")
                import traceback
                traceback.print_exc()
        
        # Resumo
        success = self.print_summary()
        
        if success:
            print("\n🎉 TODOS OS TESTES PASSARAM!")
        else:
            print("\n⚠️  ALGUNS TESTES FALHARAM - Verifique os logs acima")
        
        return success


async def main():
    """Main entry point."""
    tester = MLPipelineTester()
    success = await tester.run_all_tests()
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    asyncio.run(main())
