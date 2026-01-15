"""
Phase 4: Main Executable Application

Application avec différents modes:
- benchmark: Benchmarking du système
- monitor: Monitoring en temps réel
- optimize: Optimisation basée sur les métriques
- report: Rapport complet d'évaluation
"""

import logging
import argparse
import json
from typing import List, Dict, Optional
import time
from pathlib import Path

from src.modules.evaluation import EvaluationEngine
from src.modules.optimization import OptimizationEngine


# Configuration du logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/phase4.log'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)


class Phase4Configuration:
    """Configuration pour Phase 4"""
    
    def __init__(self, profile: str = "balanced"):
        self.profile = profile
        self.load_profile(profile)
    
    def load_profile(self, profile: str):
        """Charge un profil de configuration"""
        profiles = {
            'fast': {
                'cache_size': 500,
                'batch_size': 20,
                'monitoring_interval': 5,
                'alert_threshold': 0.7,
            },
            'balanced': {
                'cache_size': 1000,
                'batch_size': 10,
                'monitoring_interval': 10,
                'alert_threshold': 0.5,
            },
            'thorough': {
                'cache_size': 2000,
                'batch_size': 5,
                'monitoring_interval': 2,
                'alert_threshold': 0.3,
            },
            'production': {
                'cache_size': 5000,
                'batch_size': 50,
                'monitoring_interval': 30,
                'alert_threshold': 0.7,
            },
            'development': {
                'cache_size': 100,
                'batch_size': 3,
                'monitoring_interval': 1,
                'alert_threshold': 0.2,
            },
        }
        
        config = profiles.get(profile, profiles['balanced'])
        
        for key, value in config.items():
            setattr(self, key, value)
        
        logger.info(f"Configuration chargée: {profile}")
        logger.info(f"  Cache size: {self.cache_size}")
        logger.info(f"  Batch size: {self.batch_size}")


class Phase4Application:
    """Application principale Phase 4"""
    
    def __init__(self, profile: str = "balanced"):
        self.config = Phase4Configuration(profile)
        self.evaluation_engine = EvaluationEngine()
        self.optimization_engine = OptimizationEngine()
        self.logger = logging.getLogger(__name__)
    
    def demo_mode(self):
        """Mode démo avec 4 exemples complets"""
        print("\n" + "="*70)
        print("🚀 PHASE 4 - MODE DÉMONSTRATION")
        print("="*70)
        
        demo_queries = [
            {
                'query': "What is machine learning?",
                'response': """Machine learning is a subset of artificial intelligence that enables 
                systems to learn and improve from experience without being explicitly programmed. 
                It focuses on developing algorithms that can access data and use it to learn. 
                Applications include recommendation systems, image recognition, and natural language processing.""",
                'sources': ['ml_paper.pdf', 'ai_guide.txt'],
                'execution_times': {'thinking': 50, 'memory': 30, 'retrieval': 150, 'generation': 120},
                'tokens': {'input': 150, 'output': 200}
            },
            {
                'query': "Compare deep learning and machine learning",
                'response': """Deep learning is a specialized subset of machine learning. The key differences are:
                1. Deep Learning uses neural networks with multiple layers
                2. Machine Learning uses various algorithms (decision trees, SVM, etc.)
                3. Deep Learning requires more data and computational power
                4. Machine Learning is more interpretable
                Both are branches of artificial intelligence.""",
                'sources': ['dl_guide.pdf'],
                'execution_times': {'thinking': 80, 'memory': 40, 'retrieval': 200, 'generation': 150},
                'tokens': {'input': 200, 'output': 250}
            },
            {
                'query': "How to build a neural network?",
                'response': """Building a neural network involves these steps:
                1. Define the architecture (number of layers, neurons)
                2. Initialize weights and biases randomly
                3. Implement forward propagation to compute outputs
                4. Calculate loss using a loss function
                5. Use backpropagation to compute gradients
                6. Update weights using gradient descent
                7. Repeat until convergence
                Popular frameworks: TensorFlow, PyTorch, Keras.""",
                'sources': ['nn_tutorial.pdf', 'code_examples.py'],
                'execution_times': {'thinking': 100, 'memory': 50, 'retrieval': 180, 'generation': 200},
                'tokens': {'input': 250, 'output': 300}
            },
            {
                'query': "What is the future of AI?",
                'response': """The future of AI promises:
                1. More general AI systems (moving towards AGI)
                2. Better interpretability and explainability
                3. Integration with quantum computing
                4. Improved efficiency and lower costs
                5. Enhanced safety and alignment research
                6. Wider adoption across industries
                Challenges remain in ethical deployment and job displacement.""",
                'sources': ['ai_future.pdf', 'research_paper.txt'],
                'execution_times': {'thinking': 120, 'memory': 60, 'retrieval': 220, 'generation': 180},
                'tokens': {'input': 300, 'output': 350}
            }
        ]
        
        for i, demo in enumerate(demo_queries, 1):
            print(f"\n📋 Exemple {i}: {demo['query'][:50]}...")
            print("-" * 70)
            
            # Évaluer la réponse
            result = self.evaluation_engine.evaluate_response(
                query=demo['query'],
                response=demo['response'],
                sources=demo['sources'],
                execution_times=demo['execution_times'],
                tokens=demo['tokens']
            )
            
            # Afficher les résultats
            self._display_evaluation_result(result)
            
            # Cacher la réponse pour optimisation
            self.optimization_engine.cache_response(demo['query'], demo['response'])
            
            # Simuler monitoring
            self.optimization_engine.monitor.record(
                latency_ms=sum(demo['execution_times'].values()),
                memory_mb=150 + i * 50
            )
        
        # Afficher le résumé final
        self._display_summary()
    
    def benchmark_mode(self):
        """Mode benchmark - comparaison de stratégies"""
        print("\n" + "="*70)
        print("📊 PHASE 4 - MODE BENCHMARK")
        print("="*70)
        
        # Requêtes de test
        test_queries = [
            "What is artificial intelligence?",
            "Explain machine learning",
            "How does deep learning work?",
            "What is natural language processing?",
            "Define computer vision",
            "What is reinforcement learning?",
            "Explain neural networks",
            "What is data science?",
        ]
        
        # Benchmark avec cache activé
        print("\n🔄 Benchmark avec cache activé...")
        benchmark_with_cache = self.evaluation_engine.start_benchmark("with_cache")
        
        for query in test_queries:
            # Première requête (pas en cache)
            result = self.evaluation_engine.evaluate_response(
                query=query,
                response=f"Answer to: {query}",
                execution_times={'thinking': 50, 'generation': 100},
                tokens={'input': 100, 'output': 50}
            )
            benchmark_with_cache.add_result(result)
            
            # Ajouter au cache
            self.optimization_engine.cache_response(query, result.response)
        
        stats_with_cache = self.evaluation_engine.end_benchmark("with_cache")
        
        # Benchmark sans cache
        print("\n🔄 Benchmark sans optimisation...")
        benchmark_without = self.evaluation_engine.start_benchmark("without_cache")
        
        for query in test_queries:
            result = self.evaluation_engine.evaluate_response(
                query=query,
                response=f"Answer to: {query}",
                execution_times={'thinking': 100, 'generation': 200},
                tokens={'input': 100, 'output': 50}
            )
            benchmark_without.add_result(result)
        
        stats_without = self.evaluation_engine.end_benchmark("without_cache")
        
        # Afficher la comparaison
        print("\n📊 Résultats du Benchmark:")
        print("-" * 70)
        print(f"{'Métrique':<30} {'Avec Cache':<20} {'Sans Cache':<20}")
        print("-" * 70)
        
        metrics_to_compare = ['count', 'avg_quality', 'avg_latency_ms']
        for metric in metrics_to_compare:
            with_val = stats_with_cache.get(metric, 0)
            without_val = stats_without.get(metric, 0)
            
            if isinstance(with_val, float):
                with_val = f"{with_val:.2f}"
            if isinstance(without_val, float):
                without_val = f"{without_val:.2f}"
            
            print(f"{metric:<30} {str(with_val):<20} {str(without_val):<20}")
        
        # Calculer les améliorations
        if stats_with_cache.get('avg_latency_ms', 0) > 0:
            improvement = (stats_without.get('avg_latency_ms', 100) / 
                          stats_with_cache.get('avg_latency_ms', 100))
            print(f"\n✨ Amélioration de latence: {improvement:.2f}x")
    
    def monitor_mode(self, duration: int = 30):
        """Mode monitoring en temps réel"""
        print("\n" + "="*70)
        print("📈 PHASE 4 - MODE MONITORING")
        print(f"Monitoring pendant {duration}s...")
        print("="*70)
        
        queries = [
            "What is AI?",
            "Machine learning basics",
            "Neural networks explained",
        ]
        
        start_time = time.time()
        query_index = 0
        
        while time.time() - start_time < duration:
            # Évaluer une requête
            query = queries[query_index % len(queries)]
            result = self.evaluation_engine.evaluate_response(
                query=query,
                response=f"Answer to: {query}",
                execution_times={'thinking': 50, 'generation': 100},
                tokens={'input': 100, 'output': 50}
            )
            
            # Enregistrer les métriques
            self.optimization_engine.monitor.record(
                latency_ms=result.performance_metrics.latency_ms,
                memory_mb=200 + (query_index % 5) * 50,
                error_rate=0.01
            )
            
            query_index += 1
            time.sleep(2)  # Simuler le temps d'exécution
        
        # Afficher le rapport de monitoring
        stats = self.optimization_engine.monitor.get_statistics()
        
        print("\n📊 Statistiques de Monitoring:")
        print("-" * 70)
        print(f"Nombre de mesures: {stats.get('measurements', 0)}")
        print(f"Latence moyenne: {stats.get('avg_latency_ms', 0):.2f}ms")
        print(f"P95 latence: {stats.get('p95_latency_ms', 0):.2f}ms")
        print(f"P99 latence: {stats.get('p99_latency_ms', 0):.2f}ms")
        print(f"Mémoire moyenne: {stats.get('avg_memory_mb', 0):.2f}MB")
        print(f"Pic de mémoire: {stats.get('peak_memory_mb', 0):.2f}MB")
        print(f"Débit moyen: {stats.get('avg_throughput', 0):.2f} req/s")
        print(f"Taux d'erreur: {stats.get('avg_error_rate', 0):.4f}")
        print(f"Alertes déclenché: {stats.get('alerts', 0)}")
    
    def optimize_mode(self):
        """Mode optimisation"""
        print("\n" + "="*70)
        print("⚙️ PHASE 4 - MODE OPTIMISATION")
        print("="*70)
        
        # Évaluer quelques requêtes
        print("\n🔍 Analyse des performances...")
        
        queries = [
            "What is machine learning?",
            "How does AI work?",
            "Explain neural networks",
            "What is deep learning?",
            "Define data science",
        ]
        
        for query in queries:
            result = self.evaluation_engine.evaluate_response(
                query=query,
                response=f"Response: {query}",
                execution_times={'thinking': 80, 'generation': 120},
                tokens={'input': 150, 'output': 100}
            )
            
            self.optimization_engine.cache_response(query, result.response)
            self.optimization_engine.monitor.record(
                latency_ms=result.performance_metrics.latency_ms,
                memory_mb=300
            )
        
        # Obtenir les statistiques
        stats = self.optimization_engine.get_full_stats()
        
        print("\n📊 État du Système:")
        print("-" * 70)
        print(f"Cache: {stats['cache']['hits']} hits, {stats['cache']['misses']} misses")
        print(f"Taux de hit du cache: {stats['cache']['hit_rate']}")
        print(f"Requêtes indexées: {stats['indexer']['indexed_queries']}")
        print(f"Taux de hit de l'index: {stats['indexer']['cache_hit_rate']}")
        
        # Obtenir les recommandations
        recommendations = self.optimization_engine.get_recommendations()
        
        if recommendations:
            print("\n💡 Recommandations:")
            print("-" * 70)
            for i, rec in enumerate(recommendations, 1):
                print(f"\n{i}. {rec['category']} - {rec['issue']}")
                print(f"   Suggestion: {rec['suggestion']}")
                print(f"   Priorité: {rec['priority'].upper()}")
        else:
            print("\n✅ Le système fonctionne optimalement!")
    
    def report_mode(self):
        """Mode rapport"""
        print("\n" + "="*70)
        print("📄 PHASE 4 - RAPPORT FINAL")
        print("="*70)
        
        # Évaluer plusieurs requêtes
        test_cases = [
            {
                'query': 'What is machine learning?',
                'response': 'Machine learning is a subset of AI...',
                'sources': ['source1.pdf'],
                'tokens': {'input': 150, 'output': 100}
            },
            {
                'query': 'How does deep learning work?',
                'response': 'Deep learning uses neural networks...',
                'sources': ['source2.pdf', 'source3.txt'],
                'tokens': {'input': 200, 'output': 150}
            },
            {
                'query': 'What is NLP?',
                'response': 'Natural Language Processing enables computers to understand text...',
                'sources': ['source4.pdf'],
                'tokens': {'input': 100, 'output': 80}
            },
        ]
        
        print("\n🔄 Évaluation des cas de test...")
        
        for test_case in test_cases:
            result = self.evaluation_engine.evaluate_response(
                query=test_case['query'],
                response=test_case['response'],
                sources=test_case['sources'],
                execution_times={'thinking': 60, 'generation': 100},
                tokens=test_case['tokens']
            )
        
        # Générer le rapport
        summary = self.evaluation_engine.get_summary()
        
        print("\n📊 RAPPORT GLOBAL:")
        print("="*70)
        print(f"\nTotal d'évaluations: {summary['total_evaluations']}")
        print(f"\n✨ QUALITÉ:")
        print(f"  Moyenne: {summary['quality']['average']:.2f}")
        print(f"  Min: {summary['quality']['min']:.2f}")
        print(f"  Max: {summary['quality']['max']:.2f}")
        print(f"\n⚡ PERFORMANCE:")
        print(f"  Latence moyenne: {summary['performance']['avg_latency_ms']:.2f}ms")
        print(f"  Latence min: {summary['performance']['min_latency_ms']:.2f}ms")
        print(f"  Latence max: {summary['performance']['max_latency_ms']:.2f}ms")
        print(f"\n💰 COÛT:")
        print(f"  Coût total: ${summary['cost']['total_cost_usd']:.4f}")
        print(f"  Coût par requête: ${summary['cost']['avg_cost_per_request']:.4f}")
        
        # Sauvegarder le rapport
        report_file = Path('reports/phase4_report.json')
        report_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(report_file, 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"\n📄 Rapport sauvegardé: {report_file}")
    
    def _display_evaluation_result(self, result):
        """Affiche les résultats d'une évaluation"""
        print(f"  Query: {result.query}")
        
        if result.quality_scores:
            print(f"\n  ✨ Scores de Qualité:")
            print(f"    Overall: {result.quality_scores.overall_score:.2f}")
            print(f"    Quality: {result.quality_scores.response_quality:.2f}")
            print(f"    Relevance: {result.quality_scores.relevance:.2f}")
            print(f"    Coherence: {result.quality_scores.coherence:.2f}")
            print(f"    Completeness: {result.quality_scores.completeness:.2f}")
        
        if result.performance_metrics:
            print(f"\n  ⚡ Performance:")
            print(f"    Latency: {result.performance_metrics.latency_ms:.2f}ms")
            print(f"    Thinking: {result.performance_metrics.thinking_time_ms:.2f}ms")
            print(f"    Generation: {result.performance_metrics.generation_time_ms:.2f}ms")
        
        if result.cost_metrics:
            print(f"\n  💰 Coût:")
            print(f"    Total tokens: {result.cost_metrics.total_tokens}")
            print(f"    Cost: ${result.cost_metrics.cost_usd:.4f}")
    
    def _display_summary(self):
        """Affiche le résumé"""
        summary = self.evaluation_engine.get_summary()
        
        print("\n" + "="*70)
        print("📊 RÉSUMÉ GLOBAL")
        print("="*70)
        
        print(f"\nTotal d'évaluations: {summary['total_evaluations']}")
        print(f"\nQualité moyenne: {summary['quality']['average']:.2f}")
        print(f"Latence moyenne: {summary['performance']['avg_latency_ms']:.2f}ms")
        print(f"Coût total: ${summary['cost']['total_cost_usd']:.4f}")
        
        opt_stats = self.optimization_engine.get_full_stats()
        print(f"\nCache hit rate: {opt_stats['cache']['hit_rate']}")
        print(f"Index hit rate: {opt_stats['indexer']['cache_hit_rate']}")


def main():
    """Point d'entrée principal"""
    parser = argparse.ArgumentParser(
        description="Phase 4: Evaluation & Optimization"
    )
    
    parser.add_argument(
        '--mode',
        choices=['demo', 'benchmark', 'monitor', 'optimize', 'report'],
        default='demo',
        help='Mode d\'exécution'
    )
    
    parser.add_argument(
        '--profile',
        choices=['fast', 'balanced', 'thorough', 'production', 'development'],
        default='balanced',
        help='Profil de configuration'
    )
    
    parser.add_argument(
        '--duration',
        type=int,
        default=30,
        help='Durée du monitoring en secondes'
    )
    
    args = parser.parse_args()
    
    # Créer l'application
    app = Phase4Application(profile=args.profile)
    
    # Exécuter le mode demandé
    if args.mode == 'demo':
        app.demo_mode()
    elif args.mode == 'benchmark':
        app.benchmark_mode()
    elif args.mode == 'monitor':
        app.monitor_mode(args.duration)
    elif args.mode == 'optimize':
        app.optimize_mode()
    elif args.mode == 'report':
        app.report_mode()
    
    print("\n✅ Phase 4 terminée!\n")


if __name__ == '__main__':
    main()
