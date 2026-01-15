"""
Phase 4: Evaluation Module (T7)

Évalue la qualité complète du système RAG avec plusieurs dimensions.

Composants:
- Response evaluation (qualité, pertinence, cohérence)
- Performance metrics (latence, coût, mémoire)
- Cost tracking (tokens, requests)
- Quality scoring (score global)
- Benchmarking (comparaisons)
"""

import logging
from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass, field
from enum import Enum
import json
from datetime import datetime
import uuid
import time
import re
from collections import defaultdict

logger = logging.getLogger(__name__)


class EvaluationDimension(str, Enum):
    """Dimensions d'évaluation"""
    RESPONSE_QUALITY = "response_quality"  # Qualité de la réponse
    RELEVANCE = "relevance"  # Pertinence par rapport à la requête
    COHERENCE = "coherence"  # Cohérence interne
    COMPLETENESS = "completeness"  # Complétude
    PERFORMANCE = "performance"  # Latence, throughput
    COST = "cost"  # Coût en tokens/ressources
    SAFETY = "safety"  # Sécurité, filtres


class QualityMetric(str, Enum):
    """Métriques de qualité"""
    ACCURACY = "accuracy"  # Exactitude
    FLUENCY = "fluency"  # Fluidité
    INFORMATIVENESS = "informativeness"  # Informatif
    CONSISTENCY = "consistency"  # Cohérence
    RELEVANCE_SCORE = "relevance_score"  # Score de pertinence


@dataclass
class QualityScores:
    """Scores de qualité détaillés"""
    response_quality: float  # 0-1: Qualité générale
    relevance: float  # 0-1: Pertinence à la requête
    coherence: float  # 0-1: Cohérence interne
    completeness: float  # 0-1: Complétude de la réponse
    fluency: float  # 0-1: Fluidité du texte
    overall_score: float = 0.0  # Score global pondéré
    metrics: Dict[str, float] = field(default_factory=dict)
    
    def calculate_overall(self, weights: Optional[Dict[str, float]] = None) -> float:
        """Calcule le score global avec poids personnalisés"""
        if weights is None:
            weights = {
                'response_quality': 0.25,
                'relevance': 0.30,
                'coherence': 0.20,
                'completeness': 0.15,
                'fluency': 0.10
            }
        
        total = 0.0
        weight_sum = sum(weights.values())
        
        for metric, weight in weights.items():
            if hasattr(self, metric):
                total += getattr(self, metric) * weight
        
        self.overall_score = total / weight_sum if weight_sum > 0 else 0.0
        return self.overall_score


@dataclass
class PerformanceMetrics:
    """Métriques de performance"""
    latency_ms: float  # Temps d'exécution total
    thinking_time_ms: float = 0.0  # Temps de thinking
    memory_time_ms: float = 0.0  # Temps de memory
    retrieval_time_ms: float = 0.0  # Temps de retrieval
    generation_time_ms: float = 0.0  # Temps de génération
    throughput: float = 0.0  # Requêtes/seconde
    memory_usage_mb: float = 0.0  # Mémoire utilisée
    cache_hit_rate: float = 0.0  # Taux de cache
    tokens_input: int = 0  # Tokens d'entrée
    tokens_output: int = 0  # Tokens de sortie


@dataclass
class CostMetrics:
    """Métriques de coût"""
    total_tokens: int = 0  # Total tokens
    input_tokens: int = 0  # Tokens d'entrée
    output_tokens: int = 0  # Tokens de sortie
    cost_usd: float = 0.0  # Coût en USD
    cost_per_request: float = 0.0  # Coût par requête
    requests_count: int = 0  # Nombre de requêtes
    

@dataclass
class EvaluationResult:
    """Résultat complet d'évaluation"""
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    query: str = ""
    response: str = ""
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    quality_scores: Optional[QualityScores] = None
    performance_metrics: Optional[PerformanceMetrics] = None
    cost_metrics: Optional[CostMetrics] = None
    sources: List[str] = field(default_factory=list)
    metadata: Dict = field(default_factory=dict)
    
    def to_dict(self) -> dict:
        """Convertit en dictionnaire"""
        return {
            'id': self.id,
            'query': self.query,
            'response': self.response[:100] + "..." if len(self.response) > 100 else self.response,
            'timestamp': self.timestamp,
            'quality_scores': {
                'overall': self.quality_scores.overall_score if self.quality_scores else 0,
                'details': {
                    'response_quality': self.quality_scores.response_quality if self.quality_scores else 0,
                    'relevance': self.quality_scores.relevance if self.quality_scores else 0,
                    'coherence': self.quality_scores.coherence if self.quality_scores else 0,
                }
            },
            'performance': {
                'latency_ms': self.performance_metrics.latency_ms if self.performance_metrics else 0,
                'memory_mb': self.performance_metrics.memory_usage_mb if self.performance_metrics else 0,
            },
            'cost': {
                'total_tokens': self.cost_metrics.total_tokens if self.cost_metrics else 0,
                'cost_usd': self.cost_metrics.cost_usd if self.cost_metrics else 0,
            }
        }


class ResponseEvaluator:
    """Évalue la qualité globale de la réponse"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def evaluate(self, query: str, response: str, sources: List[str] = None) -> QualityScores:
        """
        Évalue une réponse
        
        Args:
            query: Requête utilisateur
            response: Réponse générée
            sources: Sources utilisées
        
        Returns:
            QualityScores avec tous les scores détaillés
        """
        sources = sources or []
        
        # Évaluation de la qualité générale
        response_quality = self._score_response_quality(response)
        
        # Évaluation de la pertinence
        relevance = self._score_relevance(query, response)
        
        # Évaluation de la cohérence
        coherence = self._score_coherence(response)
        
        # Évaluation de la complétude
        completeness = self._score_completeness(response, sources)
        
        # Évaluation de la fluidité
        fluency = self._score_fluency(response)
        
        scores = QualityScores(
            response_quality=response_quality,
            relevance=relevance,
            coherence=coherence,
            completeness=completeness,
            fluency=fluency
        )
        
        scores.calculate_overall()
        return scores
    
    def _score_response_quality(self, response: str) -> float:
        """Score de qualité générale (0-1)"""
        if not response or len(response.strip()) == 0:
            return 0.0
        
        # Critères de qualité
        score = 0.5  # Base
        
        # Longueur appropriée (150-1000 caractères)
        length = len(response)
        if 150 <= length <= 1000:
            score += 0.2
        elif length > 50:
            score += 0.1
        
        # Pas de répétitions excessives
        words = response.lower().split()
        unique_ratio = len(set(words)) / max(len(words), 1)
        if unique_ratio > 0.5:
            score += 0.15
        
        # Structuration (points, tirets, paragraphes)
        if any(c in response for c in ['.', '!', '?', '-', '•', '\n']):
            score += 0.15
        
        return min(score, 1.0)
    
    def _score_relevance(self, query: str, response: str) -> float:
        """Score de pertinence (0-1)"""
        # Extraction de mots-clés
        query_words = set(w.lower() for w in re.findall(r'\w+', query) if len(w) > 3)
        response_words = set(w.lower() for w in re.findall(r'\w+', response) if len(w) > 3)
        
        if not query_words:
            return 0.5
        
        # Ratio de mots clés trouvés
        overlap = len(query_words & response_words)
        relevance = overlap / len(query_words)
        
        # Longueur de la réponse (plus de contenu = plus pertinent)
        length_bonus = min(len(response) / 500, 0.2)
        
        return min(relevance + length_bonus, 1.0)
    
    def _score_coherence(self, response: str) -> float:
        """Score de cohérence (0-1)"""
        if not response:
            return 0.0
        
        score = 0.7  # Base (la plupart des réponses sont cohérentes)
        
        # Vérifier les transitions
        sentences = [s.strip() for s in response.split('.') if s.strip()]
        if len(sentences) > 1:
            # Moins de répétitions de première phrase = plus cohérent
            first_words = set(sentences[0].lower().split()[:3])
            repetitions = sum(1 for s in sentences[1:] 
                            if len(set(s.lower().split()[:3]) & first_words) > 1)
            score -= min(repetitions * 0.1, 0.2)
        
        score += 0.15  # Bonus si bien structuré
        
        return min(score, 1.0)
    
    def _score_completeness(self, response: str, sources: List[str]) -> float:
        """Score de complétude (0-1)"""
        score = 0.5  # Base
        
        # Avec sources
        if sources and len(sources) > 0:
            score += min(len(sources) * 0.1, 0.3)
        
        # Longueur suffisante (plus de 200 caractères)
        if len(response) > 200:
            score += 0.15
        
        # Mentions spécifiques (nombres, données)
        if any(c.isdigit() for c in response):
            score += 0.05
        
        return min(score, 1.0)
    
    def _score_fluency(self, response: str) -> float:
        """Score de fluidité (0-1)"""
        if not response:
            return 0.0
        
        words = response.split()
        if not words:
            return 0.0
        
        score = 0.7  # Base (la plupart du texte est fluide)
        
        # Longueur moyenne des mots (3-6 caractères optimal)
        avg_word_length = sum(len(w) for w in words) / len(words)
        if 3 <= avg_word_length <= 6:
            score += 0.15
        else:
            score += 0.05
        
        # Variété de ponctuation
        if '.' in response and (',' in response or ';' in response):
            score += 0.15
        
        return min(score, 1.0)


class RelevanceEvaluator:
    """Évalue la pertinence des résultats"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def evaluate(self, query: str, results: List[Dict], 
                relevant_indices: Optional[List[int]] = None) -> float:
        """
        Évalue la pertinence d'un ensemble de résultats
        
        Args:
            query: Requête utilisateur
            results: Liste des résultats (avec scores)
            relevant_indices: Indices des résultats pertinents
        
        Returns:
            Score de pertinence (0-1)
        """
        if not results:
            return 0.0
        
        if relevant_indices is None:
            relevant_indices = []
        
        # Calcul de MRR (Mean Reciprocal Rank)
        mrr = self._calculate_mrr(relevant_indices)
        
        # Calcul de Precision@K
        precision_at_k = self._calculate_precision_at_k(relevant_indices, k=5)
        
        # Score combiné
        relevance_score = 0.6 * mrr + 0.4 * precision_at_k
        
        return relevance_score
    
    def _calculate_mrr(self, relevant_indices: List[int]) -> float:
        """Calcule Mean Reciprocal Rank"""
        if not relevant_indices:
            return 0.0
        
        # Rang du premier résultat pertinent
        first_relevant_rank = min(relevant_indices) + 1
        return 1.0 / first_relevant_rank
    
    def _calculate_precision_at_k(self, relevant_indices: List[int], k: int = 5) -> float:
        """Calcule Precision@K"""
        if not relevant_indices:
            return 0.0
        
        # Nombre de résultats pertinents dans les K premiers
        relevant_in_k = sum(1 for idx in relevant_indices if idx < k)
        return relevant_in_k / k


class CoherenceEvaluator:
    """Évalue la cohérence logique des réponses"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def evaluate(self, response: str, thinking_steps: Optional[List[str]] = None) -> float:
        """
        Évalue la cohérence logique
        
        Args:
            response: Réponse à évaluer
            thinking_steps: Étapes de réflexion (si disponibles)
        
        Returns:
            Score de cohérence (0-1)
        """
        score = 0.7  # Base
        
        # Vérifier les transitions logiques
        sentences = [s.strip() for s in response.split('.') if s.strip()]
        if len(sentences) > 1:
            score += self._check_transitions(sentences) * 0.2
        
        # Vérifier les contradictions
        contradictions = self._detect_contradictions(response)
        score -= min(len(contradictions) * 0.1, 0.3)
        
        # Cohérence avec thinking steps
        if thinking_steps:
            score += self._check_thinking_alignment(response, thinking_steps) * 0.15
        
        return min(max(score, 0.0), 1.0)
    
    def _check_transitions(self, sentences: List[str]) -> float:
        """Vérifie les transitions entre phrases"""
        if len(sentences) < 2:
            return 1.0
        
        transition_words = {'donc', 'ainsi', 'cependant', 'alors', 'puis', 
                          'en effet', 'par ailleurs', 'aussi', 'également'}
        
        transitions_found = 0
        for sentence in sentences[1:]:
            words = set(w.lower() for w in sentence.split()[:2])
            if words & transition_words:
                transitions_found += 1
        
        return transitions_found / max(len(sentences) - 1, 1)
    
    def _detect_contradictions(self, response: str) -> List[str]:
        """Détecte les contradictions logiques"""
        contradictions = []
        
        # Patterns de contradiction simples
        patterns = [
            (r'est.*n[\'e]est pas', 'is/is not'),
            (r'oui.*non', 'yes/no'),
            (r'vrai.*faux', 'true/false'),
        ]
        
        for pattern, name in patterns:
            if re.search(pattern, response, re.IGNORECASE):
                contradictions.append(f"Possible contradiction: {name}")
        
        return contradictions
    
    def _check_thinking_alignment(self, response: str, thinking_steps: List[str]) -> float:
        """Vérifie l'alignement entre réponse et étapes de pensée"""
        if not thinking_steps:
            return 0.5
        
        # Vérifier que les points clés sont mentionnés
        response_words = set(w.lower() for w in response.split())
        thinking_words = set()
        
        for step in thinking_steps:
            step_words = set(w.lower() for w in step.split())
            thinking_words.update(step_words)
        
        overlap = len(response_words & thinking_words)
        return min(overlap / max(len(thinking_words), 1), 1.0)


class MetricsCalculator:
    """Calcule les métriques de performance et de coût"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def calculate_performance(self, execution_times: Dict[str, float],
                            memory_usage: float = 0.0) -> PerformanceMetrics:
        """
        Calcule les métriques de performance
        
        Args:
            execution_times: Dict avec latences par composant
            memory_usage: Mémoire utilisée en MB
        
        Returns:
            PerformanceMetrics
        """
        total_latency = sum(execution_times.values())
        
        return PerformanceMetrics(
            latency_ms=total_latency,
            thinking_time_ms=execution_times.get('thinking', 0.0),
            memory_time_ms=execution_times.get('memory', 0.0),
            retrieval_time_ms=execution_times.get('retrieval', 0.0),
            generation_time_ms=execution_times.get('generation', 0.0),
            memory_usage_mb=memory_usage
        )
    
    def calculate_cost(self, input_tokens: int, output_tokens: int,
                      model: str = 'gpt-3.5-turbo') -> CostMetrics:
        """
        Calcule le coût des requêtes
        
        Args:
            input_tokens: Tokens d'entrée
            output_tokens: Tokens de sortie
            model: Modèle utilisé
        
        Returns:
            CostMetrics
        """
        # Prix par modèle (USD par 1K tokens)
        pricing = {
            'gpt-4': {'input': 0.03, 'output': 0.06},
            'gpt-3.5-turbo': {'input': 0.0005, 'output': 0.0015},
            'claude': {'input': 0.008, 'output': 0.024},
        }
        
        price_config = pricing.get(model, pricing['gpt-3.5-turbo'])
        
        input_cost = (input_tokens / 1000) * price_config['input']
        output_cost = (output_tokens / 1000) * price_config['output']
        total_cost = input_cost + output_cost
        
        return CostMetrics(
            total_tokens=input_tokens + output_tokens,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=total_cost,
            cost_per_request=total_cost
        )


class BenchmarkResult:
    """Résultat d'un benchmark"""
    
    def __init__(self, name: str):
        self.name = name
        self.results: List[EvaluationResult] = []
        self.start_time = None
        self.end_time = None
    
    def add_result(self, result: EvaluationResult):
        """Ajoute un résultat"""
        self.results.append(result)
    
    def get_statistics(self) -> Dict[str, float]:
        """Calcule les statistiques du benchmark"""
        if not self.results:
            return {}
        
        stats = {
            'count': len(self.results),
            'avg_quality': 0.0,
            'avg_latency_ms': 0.0,
            'avg_cost_usd': 0.0,
            'min_quality': 1.0,
            'max_quality': 0.0,
            'min_latency_ms': float('inf'),
            'max_latency_ms': 0.0,
        }
        
        quality_scores = []
        latencies = []
        costs = []
        
        for result in self.results:
            if result.quality_scores:
                score = result.quality_scores.overall_score
                quality_scores.append(score)
                stats['min_quality'] = min(stats['min_quality'], score)
                stats['max_quality'] = max(stats['max_quality'], score)
            
            if result.performance_metrics:
                latency = result.performance_metrics.latency_ms
                latencies.append(latency)
                stats['min_latency_ms'] = min(stats['min_latency_ms'], latency)
                stats['max_latency_ms'] = max(stats['max_latency_ms'], latency)
            
            if result.cost_metrics:
                costs.append(result.cost_metrics.cost_usd)
        
        if quality_scores:
            stats['avg_quality'] = sum(quality_scores) / len(quality_scores)
        if latencies:
            stats['avg_latency_ms'] = sum(latencies) / len(latencies)
        if costs:
            stats['avg_cost_usd'] = sum(costs) / len(costs)
        
        return stats


class EvaluationEngine:
    """Moteur d'évaluation principal"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.response_evaluator = ResponseEvaluator()
        self.relevance_evaluator = RelevanceEvaluator()
        self.coherence_evaluator = CoherenceEvaluator()
        self.metrics_calculator = MetricsCalculator()
        self.benchmarks: Dict[str, BenchmarkResult] = {}
        self.results_history: List[EvaluationResult] = []
    
    def evaluate_response(self, query: str, response: str, 
                         sources: List[str] = None,
                         execution_times: Dict[str, float] = None,
                         tokens: Dict[str, int] = None,
                         thinking_steps: List[str] = None) -> EvaluationResult:
        """
        Évalue une réponse complète
        
        Args:
            query: Requête
            response: Réponse
            sources: Sources utilisées
            execution_times: Temps d'exécution par composant
            tokens: Tokens d'entrée/sortie
            thinking_steps: Étapes de réflexion
        
        Returns:
            EvaluationResult complet
        """
        sources = sources or []
        execution_times = execution_times or {}
        tokens = tokens or {'input': 0, 'output': 0}
        
        # Évaluation de qualité
        quality_scores = self.response_evaluator.evaluate(query, response, sources)
        
        # Évaluation de cohérence
        coherence = self.coherence_evaluator.evaluate(response, thinking_steps)
        quality_scores.coherence = coherence
        quality_scores.calculate_overall()
        
        # Métriques de performance
        performance_metrics = self.metrics_calculator.calculate_performance(
            execution_times
        )
        
        # Métriques de coût
        cost_metrics = self.metrics_calculator.calculate_cost(
            tokens['input'], tokens['output']
        )
        
        # Création du résultat
        result = EvaluationResult(
            query=query,
            response=response,
            quality_scores=quality_scores,
            performance_metrics=performance_metrics,
            cost_metrics=cost_metrics,
            sources=sources
        )
        
        # Historique
        self.results_history.append(result)
        
        return result
    
    def start_benchmark(self, name: str) -> BenchmarkResult:
        """Crée un nouveau benchmark"""
        benchmark = BenchmarkResult(name)
        benchmark.start_time = time.time()
        self.benchmarks[name] = benchmark
        self.logger.info(f"Benchmark démarré: {name}")
        return benchmark
    
    def end_benchmark(self, name: str) -> Dict[str, float]:
        """Termine un benchmark et retourne les statistiques"""
        if name not in self.benchmarks:
            return {}
        
        benchmark = self.benchmarks[name]
        benchmark.end_time = time.time()
        
        stats = benchmark.get_statistics()
        self.logger.info(f"Benchmark terminé: {name} - {stats['count']} résultats")
        
        return stats
    
    def get_summary(self) -> Dict[str, Any]:
        """Résumé global des évaluations"""
        if not self.results_history:
            return {'message': 'Pas de résultats évalués'}
        
        quality_scores = []
        latencies = []
        costs = []
        
        for result in self.results_history:
            if result.quality_scores:
                quality_scores.append(result.quality_scores.overall_score)
            if result.performance_metrics:
                latencies.append(result.performance_metrics.latency_ms)
            if result.cost_metrics:
                costs.append(result.cost_metrics.cost_usd)
        
        return {
            'total_evaluations': len(self.results_history),
            'quality': {
                'average': sum(quality_scores) / len(quality_scores) if quality_scores else 0,
                'min': min(quality_scores) if quality_scores else 0,
                'max': max(quality_scores) if quality_scores else 0,
            },
            'performance': {
                'avg_latency_ms': sum(latencies) / len(latencies) if latencies else 0,
                'min_latency_ms': min(latencies) if latencies else 0,
                'max_latency_ms': max(latencies) if latencies else 0,
            },
            'cost': {
                'total_cost_usd': sum(costs) if costs else 0,
                'avg_cost_per_request': sum(costs) / len(costs) if costs else 0,
            },
            'benchmarks': {name: self.benchmarks[name].get_statistics() 
                          for name in self.benchmarks},
        }
