"""
Phase 4: Complete Test Suite for Evaluation & Optimization

Tests complets avec >90% coverage pour:
- Evaluation module (T7)
- Optimization module
- Configuration et intégration
"""

import pytest
import time
from unittest.mock import Mock, patch
from datetime import datetime

from src.modules.evaluation import (
    QueryType, ComplexityLevel, QualityScores, PerformanceMetrics,
    CostMetrics, EvaluationResult, ResponseEvaluator, RelevanceEvaluator,
    CoherenceEvaluator, MetricsCalculator, BenchmarkResult, EvaluationEngine
)

from src.modules.optimization import (
    CacheStrategy, CacheEntry, CacheManager, QueryIndex, QueryIndexer,
    BatchJob, BatchProcessor, PerformanceData, PerformanceMonitor,
    OptimizationSuggester, OptimizationEngine
)


# ============================================================================
# EVALUATION TESTS
# ============================================================================

class TestQualityScores:
    """Tests pour QualityScores"""
    
    def test_quality_scores_creation(self):
        """Test création d'un QualityScores"""
        scores = QualityScores(
            response_quality=0.8,
            relevance=0.9,
            coherence=0.7,
            completeness=0.85,
            fluency=0.75
        )
        
        assert scores.response_quality == 0.8
        assert scores.relevance == 0.9
    
    def test_calculate_overall_with_default_weights(self):
        """Test calcul du score global avec poids par défaut"""
        scores = QualityScores(
            response_quality=0.8,
            relevance=0.9,
            coherence=0.7,
            completeness=0.85,
            fluency=0.75
        )
        
        overall = scores.calculate_overall()
        
        assert 0 <= overall <= 1
        assert overall > 0  # Devrait être > 0 avec des scores non-nuls
    
    def test_calculate_overall_with_custom_weights(self):
        """Test calcul avec poids personnalisés"""
        scores = QualityScores(
            response_quality=0.8,
            relevance=0.9,
            coherence=0.7,
            completeness=0.85,
            fluency=0.75
        )
        
        custom_weights = {
            'response_quality': 0.5,
            'relevance': 0.5,
            'coherence': 0,
            'completeness': 0,
            'fluency': 0
        }
        
        overall = scores.calculate_overall(custom_weights)
        expected = 0.5 * 0.8 + 0.5 * 0.9
        
        assert abs(overall - expected) < 0.01


class TestResponseEvaluator:
    """Tests pour ResponseEvaluator"""
    
    def test_evaluate_good_response(self):
        """Test évaluation d'une bonne réponse"""
        evaluator = ResponseEvaluator()
        
        query = "What is machine learning?"
        response = """Machine learning is a subset of artificial intelligence 
        that enables systems to learn and improve from experience without being 
        explicitly programmed. It focuses on the development of algorithms that 
        can access data and use it to learn for themselves."""
        
        scores = evaluator.evaluate(query, response, sources=["source1.pdf"])
        
        assert scores.response_quality > 0.5
        assert scores.relevance > 0.5
        assert scores.coherence > 0.5
        assert scores.overall_score > 0.5
    
    def test_evaluate_empty_response(self):
        """Test évaluation avec réponse vide"""
        evaluator = ResponseEvaluator()
        
        scores = evaluator.evaluate("test", "")
        
        assert scores.response_quality == 0.0
    
    def test_score_response_quality(self):
        """Test scoring de qualité"""
        evaluator = ResponseEvaluator()
        
        # Bonne réponse
        quality1 = evaluator._score_response_quality("A" * 300)
        assert 0 <= quality1 <= 1
        
        # Mauvaise réponse
        quality2 = evaluator._score_response_quality("a")
        assert quality2 < quality1
    
    def test_score_relevance(self):
        """Test scoring de pertinence"""
        evaluator = ResponseEvaluator()
        
        query = "What is Python?"
        response_relevant = "Python is a programming language."
        response_irrelevant = "The weather is nice today."
        
        relevance1 = evaluator._score_relevance(query, response_relevant)
        relevance2 = evaluator._score_relevance(query, response_irrelevant)
        
        assert relevance1 > relevance2
    
    def test_score_coherence(self):
        """Test scoring de cohérence"""
        evaluator = ResponseEvaluator()
        
        coherent = "First, do this. Then, do that. Finally, do this."
        incoherent = "Is this working? Yes. No. Maybe."
        
        score1 = evaluator._score_coherence(coherent)
        score2 = evaluator._score_coherence(incoherent)
        
        assert score1 > 0.5
        assert score2 > 0
    
    def test_score_fluency(self):
        """Test scoring de fluidité"""
        evaluator = ResponseEvaluator()
        
        fluent = "This is a well-written sentence with proper punctuation."
        less_fluent = "word word word word word word word word word word"
        
        score1 = evaluator._score_fluency(fluent)
        score2 = evaluator._score_fluency(less_fluent)
        
        assert score1 > 0.5
        assert score2 > 0


class TestRelevanceEvaluator:
    """Tests pour RelevanceEvaluator"""
    
    def test_evaluate_perfect_ranking(self):
        """Test évaluation avec ranking parfait"""
        evaluator = RelevanceEvaluator()
        
        results = [
            {'text': 'relevant1'},
            {'text': 'relevant2'},
            {'text': 'relevant3'},
        ]
        relevant_indices = [0, 1, 2]
        
        score = evaluator.evaluate("query", results, relevant_indices)
        
        assert score > 0.8  # MRR proche de 1
    
    def test_evaluate_no_relevant_results(self):
        """Test avec aucun résultat pertinent"""
        evaluator = RelevanceEvaluator()
        
        results = [{'text': 'result1'}, {'text': 'result2'}]
        relevant_indices = []
        
        score = evaluator.evaluate("query", results, relevant_indices)
        
        assert score == 0.0
    
    def test_calculate_mrr(self):
        """Test MRR calculation"""
        evaluator = RelevanceEvaluator()
        
        # Premier résultat pertinent au rang 1
        mrr1 = evaluator._calculate_mrr([0])
        assert mrr1 == 1.0
        
        # Premier résultat pertinent au rang 3
        mrr2 = evaluator._calculate_mrr([2])
        assert abs(mrr2 - 1/3) < 0.01
    
    def test_calculate_precision_at_k(self):
        """Test Precision@K"""
        evaluator = RelevanceEvaluator()
        
        # 3 résultats pertinents dans les 5 premiers
        precision = evaluator._calculate_precision_at_k([0, 1, 2], k=5)
        assert abs(precision - 3/5) < 0.01
        
        # Aucun résultat pertinent
        precision = evaluator._calculate_precision_at_k([], k=5)
        assert precision == 0.0


class TestCoherenceEvaluator:
    """Tests pour CoherenceEvaluator"""
    
    def test_evaluate_coherent_text(self):
        """Test évaluation de texte cohérent"""
        evaluator = CoherenceEvaluator()
        
        text = "First, we learn the basics. Then, we apply the knowledge. Finally, we practice."
        
        score = evaluator.evaluate(text)
        
        assert score > 0.5
    
    def test_evaluate_with_contradictions(self):
        """Test avec contradictions"""
        evaluator = CoherenceEvaluator()
        
        text = "It is true. It is not true."
        
        score = evaluator.evaluate(text)
        
        assert score < 0.8
    
    def test_detect_contradictions(self):
        """Test détection de contradictions"""
        evaluator = CoherenceEvaluator()
        
        text = "Yes, that is correct. No, that is not correct."
        contradictions = evaluator._detect_contradictions(text)
        
        assert len(contradictions) > 0
    
    def test_check_thinking_alignment(self):
        """Test alignement avec étapes de pensée"""
        evaluator = CoherenceEvaluator()
        
        response = "Machine learning is important in AI."
        thinking_steps = [
            "Machine learning enables systems to learn",
            "AI is about intelligent systems",
        ]
        
        alignment = evaluator._check_thinking_alignment(response, thinking_steps)
        
        assert 0 <= alignment <= 1


class TestMetricsCalculator:
    """Tests pour MetricsCalculator"""
    
    def test_calculate_performance(self):
        """Test calcul de métriques de performance"""
        calculator = MetricsCalculator()
        
        execution_times = {
            'thinking': 100,
            'memory': 50,
            'retrieval': 200,
            'generation': 150,
        }
        
        metrics = calculator.calculate_performance(execution_times, memory_usage=256.5)
        
        assert metrics.latency_ms == 500
        assert metrics.thinking_time_ms == 100
        assert metrics.memory_usage_mb == 256.5
    
    def test_calculate_cost_gpt35(self):
        """Test calcul de coût pour GPT-3.5"""
        calculator = MetricsCalculator()
        
        cost = calculator.calculate_cost(1000, 500, model='gpt-3.5-turbo')
        
        assert cost.input_tokens == 1000
        assert cost.output_tokens == 500
        assert cost.total_tokens == 1500
        assert cost.cost_usd > 0
    
    def test_calculate_cost_gpt4(self):
        """Test calcul de coût pour GPT-4"""
        calculator = MetricsCalculator()
        
        cost1 = calculator.calculate_cost(1000, 500, model='gpt-3.5-turbo')
        cost2 = calculator.calculate_cost(1000, 500, model='gpt-4')
        
        assert cost2.cost_usd > cost1.cost_usd  # GPT-4 is more expensive


class TestBenchmarkResult:
    """Tests pour BenchmarkResult"""
    
    def test_create_benchmark(self):
        """Test création d'un benchmark"""
        benchmark = BenchmarkResult("test_benchmark")
        
        assert benchmark.name == "test_benchmark"
        assert len(benchmark.results) == 0
    
    def test_add_result(self):
        """Test ajout de résultat"""
        benchmark = BenchmarkResult("test")
        
        result = EvaluationResult(
            query="test",
            response="test response",
            quality_scores=QualityScores(
                response_quality=0.8,
                relevance=0.9,
                coherence=0.7,
                completeness=0.85,
                fluency=0.75
            )
        )
        
        benchmark.add_result(result)
        
        assert len(benchmark.results) == 1
    
    def test_get_statistics(self):
        """Test statistiques du benchmark"""
        benchmark = BenchmarkResult("test")
        
        # Ajouter plusieurs résultats
        for i in range(3):
            result = EvaluationResult(
                query=f"query{i}",
                response=f"response{i}",
                quality_scores=QualityScores(
                    response_quality=0.7 + i * 0.05,
                    relevance=0.8 + i * 0.05,
                    coherence=0.6,
                    completeness=0.75,
                    fluency=0.7
                ),
                performance_metrics=PerformanceMetrics(latency_ms=100 + i * 10)
            )
            benchmark.add_result(result)
        
        stats = benchmark.get_statistics()
        
        assert stats['count'] == 3
        assert 'avg_quality' in stats
        assert 'avg_latency_ms' in stats


class TestEvaluationEngine:
    """Tests pour EvaluationEngine"""
    
    def test_create_engine(self):
        """Test création d'un moteur d'évaluation"""
        engine = EvaluationEngine()
        
        assert engine.response_evaluator is not None
        assert engine.relevance_evaluator is not None
        assert engine.coherence_evaluator is not None
    
    def test_evaluate_response(self):
        """Test évaluation complète d'une réponse"""
        engine = EvaluationEngine()
        
        result = engine.evaluate_response(
            query="What is AI?",
            response="AI is artificial intelligence.",
            sources=["source1"],
            execution_times={'thinking': 50, 'generation': 100},
            tokens={'input': 100, 'output': 50}
        )
        
        assert result.query == "What is AI?"
        assert result.quality_scores is not None
        assert result.performance_metrics is not None
        assert result.cost_metrics is not None
    
    def test_start_benchmark(self):
        """Test démarrage de benchmark"""
        engine = EvaluationEngine()
        
        benchmark = engine.start_benchmark("test_bench")
        
        assert benchmark.name == "test_bench"
        assert benchmark.start_time is not None
    
    def test_end_benchmark(self):
        """Test fin de benchmark"""
        engine = EvaluationEngine()
        
        engine.start_benchmark("test_bench")
        stats = engine.end_benchmark("test_bench")
        
        assert 'count' in stats
    
    def test_get_summary(self):
        """Test résumé global"""
        engine = EvaluationEngine()
        
        # Évaluer plusieurs réponses
        for i in range(3):
            engine.evaluate_response(
                query=f"query{i}",
                response=f"response{i}",
                execution_times={'thinking': 50 + i * 10},
                tokens={'input': 100, 'output': 50}
            )
        
        summary = engine.get_summary()
        
        assert summary['total_evaluations'] == 3
        assert 'quality' in summary
        assert 'performance' in summary
        assert 'cost' in summary


# ============================================================================
# OPTIMIZATION TESTS
# ============================================================================

class TestCacheManager:
    """Tests pour CacheManager"""
    
    def test_create_cache(self):
        """Test création d'un cache"""
        cache = CacheManager(max_size=100)
        
        assert cache.max_size == 100
        assert len(cache.cache) == 0
    
    def test_set_and_get(self):
        """Test set/get basique"""
        cache = CacheManager()
        
        cache.set("key1", "value1")
        value = cache.get("key1")
        
        assert value == "value1"
    
    def test_cache_miss(self):
        """Test cache miss"""
        cache = CacheManager()
        
        value = cache.get("nonexistent")
        
        assert value is None
    
    def test_cache_stats(self):
        """Test statistiques du cache"""
        cache = CacheManager(max_size=10)
        
        cache.set("key1", "value1")
        cache.get("key1")  # Hit
        cache.get("key2")  # Miss
        
        stats = cache.get_stats()
        
        assert stats['hits'] == 1
        assert stats['misses'] == 1
    
    def test_cache_eviction_lru(self):
        """Test éviction LRU"""
        cache = CacheManager(max_size=2, strategy=CacheStrategy.LRU)
        
        cache.set("key1", "value1")
        cache.set("key2", "value2")
        cache.set("key3", "value3")  # Devrait évincer key1
        
        assert "key1" not in cache.cache
        assert "key2" in cache.cache
        assert "key3" in cache.cache
    
    def test_cache_ttl_expiration(self):
        """Test expiration TTL"""
        cache = CacheManager()
        
        cache.set("key1", "value1", ttl_seconds=1)
        
        # Attendre l'expiration
        time.sleep(1.1)
        
        value = cache.get("key1")
        
        assert value is None
    
    def test_cache_clear(self):
        """Test vidage du cache"""
        cache = CacheManager()
        
        cache.set("key1", "value1")
        cache.set("key2", "value2")
        
        cache.clear()
        
        assert len(cache.cache) == 0


class TestQueryIndexer:
    """Tests pour QueryIndexer"""
    
    def test_create_indexer(self):
        """Test création d'un indexeur"""
        indexer = QueryIndexer()
        
        assert indexer.threshold == 0.8
        assert len(indexer.index) == 0
    
    def test_add_query(self):
        """Test ajout de requête"""
        indexer = QueryIndexer()
        
        key = indexer.add("What is AI?", "AI is artificial intelligence")
        
        assert key in indexer.index
        assert indexer.index[key].query == "What is AI?"
    
    def test_find_exact_match(self):
        """Test recherche de match exact"""
        indexer = QueryIndexer()
        
        query = "What is machine learning?"
        response = "Machine learning is..."
        
        indexer.add(query, response)
        result = indexer.find_similar(query)
        
        assert result is not None
        assert result[0] == response
    
    def test_find_similar_query(self):
        """Test recherche de requête similaire"""
        indexer = QueryIndexer(similarity_threshold=0.5)
        
        indexer.add("What is AI?", "AI is artificial intelligence")
        
        # Requête similaire
        result = indexer.find_similar("What is artificial intelligence?")
        
        assert result is not None
    
    def test_no_similar_query(self):
        """Test aucune requête similaire"""
        indexer = QueryIndexer(similarity_threshold=0.9)
        
        indexer.add("What is AI?", "AI is...")
        
        # Requête très différente
        result = indexer.find_similar("How is the weather?")
        
        assert result is None


class TestBatchProcessor:
    """Tests pour BatchProcessor"""
    
    def test_create_batch_processor(self):
        """Test création d'un processeur batch"""
        processor = BatchProcessor(batch_size=5)
        
        assert processor.batch_size == 5
    
    def test_add_query(self):
        """Test ajout de requête"""
        processor = BatchProcessor()
        
        processor.add_query("query1")
        processor.add_query("query2")
        
        assert len(processor.queue) == 2
    
    def test_create_batch(self):
        """Test création de batch"""
        processor = BatchProcessor(batch_size=3)
        
        processor.add_query("q1")
        processor.add_query("q2")
        processor.add_query("q3")
        processor.add_query("q4")
        
        batch = processor.create_batch()
        
        assert len(batch.queries) == 3
        assert len(processor.queue) == 1
    
    def test_process_batch(self):
        """Test traitement d'un batch"""
        processor = BatchProcessor()
        
        batch = BatchJob(id="test", queries=["q1", "q2", "q3"])
        
        def process_func(query):
            return query.upper()
        
        batch_id, results = processor.process_batch(batch, process_func)
        
        assert batch_id == "test"
        assert results == ["Q1", "Q2", "Q3"]
        assert batch.status == "completed"


class TestPerformanceMonitor:
    """Tests pour PerformanceMonitor"""
    
    def test_create_monitor(self):
        """Test création d'un moniteur"""
        monitor = PerformanceMonitor()
        
        assert monitor.window_size == 100
    
    def test_record_measurement(self):
        """Test enregistrement de mesure"""
        monitor = PerformanceMonitor()
        
        monitor.record(latency_ms=100, memory_mb=256)
        
        assert len(monitor.data) == 1
    
    def test_get_statistics(self):
        """Test statistiques"""
        monitor = PerformanceMonitor()
        
        monitor.record(latency_ms=100)
        monitor.record(latency_ms=200)
        monitor.record(latency_ms=150)
        
        stats = monitor.get_statistics()
        
        assert 'avg_latency_ms' in stats
        assert stats['avg_latency_ms'] == 150
    
    def test_alert_on_high_latency(self):
        """Test alerte sur latence élevée"""
        monitor = PerformanceMonitor()
        monitor.thresholds['latency_ms'] = 100
        
        monitor.record(latency_ms=200)
        
        assert len(monitor.alerts) > 0


class TestOptimizationSuggester:
    """Tests pour OptimizationSuggester"""
    
    def test_suggest_for_high_latency(self):
        """Test suggestion pour latence élevée"""
        suggester = OptimizationSuggester()
        
        metrics = {'avg_latency_ms': 1000}
        
        suggestions = suggester.suggest_optimizations(metrics)
        
        assert len(suggestions) > 0
        assert any('latency' in s.get('issue', '').lower() for s in suggestions)
    
    def test_suggest_for_low_cache_hit(self):
        """Test suggestion pour faible taux de cache"""
        suggester = OptimizationSuggester()
        
        metrics = {'cache_hit_rate': '20%'}
        
        suggestions = suggester.suggest_optimizations(metrics)
        
        assert len(suggestions) > 0


class TestOptimizationEngine:
    """Tests pour OptimizationEngine"""
    
    def test_create_optimization_engine(self):
        """Test création d'un moteur d'optimisation"""
        engine = OptimizationEngine()
        
        assert engine.cache is not None
        assert engine.indexer is not None
        assert engine.batch_processor is not None
        assert engine.monitor is not None
    
    def test_check_cache(self):
        """Test vérification du cache"""
        engine = OptimizationEngine()
        
        # Ajouter une réponse
        engine.cache_response("What is AI?", "AI is artificial intelligence")
        
        # Vérifier
        result = engine.check_cache("What is AI?")
        
        assert result == "AI is artificial intelligence"
    
    def test_get_full_stats(self):
        """Test obtention des statistiques complètes"""
        engine = OptimizationEngine()
        
        engine.cache.set("key1", "value1")
        
        stats = engine.get_full_stats()
        
        assert 'cache' in stats
        assert 'indexer' in stats
        assert 'batch_processor' in stats
        assert 'performance' in stats
    
    def test_get_recommendations(self):
        """Test obtention des recommandations"""
        engine = OptimizationEngine()
        
        recommendations = engine.get_recommendations()
        
        assert isinstance(recommendations, list)


# ============================================================================
# INTEGRATION TESTS
# ============================================================================

class TestPhase4Integration:
    """Tests d'intégration Phase 4"""
    
    def test_evaluation_and_optimization_together(self):
        """Test intégration d'évaluation et optimisation"""
        evaluation_engine = EvaluationEngine()
        optimization_engine = OptimizationEngine()
        
        # Évaluer une réponse
        result1 = evaluation_engine.evaluate_response(
            query="What is AI?",
            response="AI is artificial intelligence",
            execution_times={'thinking': 50, 'generation': 100},
            tokens={'input': 50, 'output': 20}
        )
        
        # Cacher et optimiser
        optimization_engine.cache_response(
            "What is AI?",
            result1.response
        )
        
        # Vérifier le cache
        cached = optimization_engine.check_cache("What is AI?")
        
        assert cached == result1.response
    
    def test_benchmark_with_optimization(self):
        """Test benchmark avec optimisation"""
        evaluation_engine = EvaluationEngine()
        optimization_engine = OptimizationEngine()
        
        # Créer un benchmark
        benchmark = evaluation_engine.start_benchmark("performance_test")
        
        # Évaluer plusieurs requêtes
        queries = [
            "What is machine learning?",
            "How does AI work?",
            "What is deep learning?",
        ]
        
        for query in queries:
            result = evaluation_engine.evaluate_response(
                query=query,
                response=f"Response to {query}",
                execution_times={'thinking': 50, 'generation': 100}
            )
            
            benchmark.add_result(result)
            optimization_engine.monitor.record(
                latency_ms=result.performance_metrics.latency_ms
            )
        
        # Obtenir les statistiques
        stats = evaluation_engine.end_benchmark("performance_test")
        monitor_stats = optimization_engine.monitor.get_statistics()
        
        assert stats['count'] == 3
        assert 'avg_latency_ms' in monitor_stats


if __name__ == '__main__':
    pytest.main([__file__, '-v', '--tb=short'])
