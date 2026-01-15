"""
Phase 4: Monitoring & Optimization Module

Surveillance en temps réel et optimisations du système RAG.

Composants:
- Cache management (caching optimisé)
- Query indexing (indexation)
- Batch processing (traitement par lot)
- Performance monitoring (monitoring)
- Optimization suggestions (suggestions)
"""

import logging
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime, timedelta
import time
from collections import defaultdict, OrderedDict
import json

logger = logging.getLogger(__name__)


class CacheStrategy(str, Enum):
    """Stratégies de cache"""
    LRU = "lru"  # Least Recently Used
    LFU = "lfu"  # Least Frequently Used
    FIFO = "fifo"  # First In First Out
    TTL = "ttl"  # Time To Live


@dataclass
class CacheEntry:
    """Entrée de cache"""
    key: str
    value: Any
    created_at: float
    last_accessed: float
    access_count: int = 0
    ttl_seconds: Optional[int] = None
    
    def is_expired(self) -> bool:
        """Vérifie si l'entrée est expirée"""
        if self.ttl_seconds is None:
            return False
        
        age = time.time() - self.created_at
        return age > self.ttl_seconds


class CacheManager:
    """Gère un système de cache multi-stratégies"""
    
    def __init__(self, max_size: int = 1000, strategy: CacheStrategy = CacheStrategy.LRU):
        self.logger = logging.getLogger(__name__)
        self.max_size = max_size
        self.strategy = strategy
        self.cache: Dict[str, CacheEntry] = OrderedDict()
        self.stats = {
            'hits': 0,
            'misses': 0,
            'evictions': 0,
        }
    
    def get(self, key: str) -> Optional[Any]:
        """Récupère une valeur du cache"""
        if key not in self.cache:
            self.stats['misses'] += 1
            return None
        
        entry = self.cache[key]
        
        # Vérifier l'expiration
        if entry.is_expired():
            del self.cache[key]
            self.stats['misses'] += 1
            return None
        
        # Mettre à jour les statistiques
        entry.last_accessed = time.time()
        entry.access_count += 1
        self.stats['hits'] += 1
        
        # Réorganiser si LRU
        if self.strategy == CacheStrategy.LRU:
            self.cache.move_to_end(key)
        
        return entry.value
    
    def set(self, key: str, value: Any, ttl_seconds: Optional[int] = None):
        """Ajoute une valeur au cache"""
        if key in self.cache:
            self.cache[key].value = value
            self.cache[key].last_accessed = time.time()
            self.cache[key].access_count += 1
            return
        
        # Vérifier la taille
        if len(self.cache) >= self.max_size:
            self._evict()
        
        # Ajouter l'entrée
        self.cache[key] = CacheEntry(
            key=key,
            value=value,
            created_at=time.time(),
            last_accessed=time.time(),
            ttl_seconds=ttl_seconds
        )
    
    def _evict(self):
        """Supprime une entrée selon la stratégie"""
        if not self.cache:
            return
        
        if self.strategy == CacheStrategy.LRU:
            # Supprimer la moins récemment utilisée
            key = next(iter(self.cache))
        elif self.strategy == CacheStrategy.LFU:
            # Supprimer la moins fréquemment utilisée
            key = min(self.cache.keys(), 
                     key=lambda k: self.cache[k].access_count)
        elif self.strategy == CacheStrategy.FIFO:
            # Supprimer la plus ancienne
            key = next(iter(self.cache))
        else:
            key = next(iter(self.cache))
        
        del self.cache[key]
        self.stats['evictions'] += 1
    
    def clear(self):
        """Vide le cache"""
        self.cache.clear()
    
    def get_stats(self) -> Dict[str, Any]:
        """Retourne les statistiques"""
        total = self.stats['hits'] + self.stats['misses']
        hit_rate = (self.stats['hits'] / total * 100) if total > 0 else 0
        
        return {
            'size': len(self.cache),
            'max_size': self.max_size,
            'hits': self.stats['hits'],
            'misses': self.stats['misses'],
            'evictions': self.stats['evictions'],
            'hit_rate': f"{hit_rate:.2f}%",
        }


@dataclass
class QueryIndex:
    """Index de requête"""
    query: str
    response: str
    timestamp: float
    cached_at: float = field(default_factory=time.time)
    access_count: int = 0


class QueryIndexer:
    """Indexe et retrouve les requêtes similaires"""
    
    def __init__(self, similarity_threshold: float = 0.8):
        self.logger = logging.getLogger(__name__)
        self.threshold = similarity_threshold
        self.index: Dict[str, QueryIndex] = {}
        self.stats = {
            'queries_indexed': 0,
            'cache_hits': 0,
        }
    
    def add(self, query: str, response: str) -> str:
        """Ajoute une requête à l'index"""
        # Normalisation
        normalized = self._normalize(query)
        
        # Créer une clé unique
        key = self._hash_query(normalized)
        
        if key not in self.index:
            self.index[key] = QueryIndex(query=query, response=response)
            self.stats['queries_indexed'] += 1
        else:
            self.index[key].access_count += 1
        
        return key
    
    def find_similar(self, query: str) -> Optional[Tuple[str, float]]:
        """Trouve une requête similaire"""
        normalized = self._normalize(query)
        
        best_match = None
        best_score = 0.0
        
        for key, indexed_query in self.index.items():
            score = self._calculate_similarity(
                normalized,
                self._normalize(indexed_query.query)
            )
            
            if score > self.threshold and score > best_score:
                best_match = key
                best_score = score
        
        if best_match:
            self.index[best_match].access_count += 1
            self.stats['cache_hits'] += 1
            return (self.index[best_match].response, best_score)
        
        return None
    
    def _normalize(self, query: str) -> str:
        """Normalise une requête"""
        return ' '.join(query.lower().split())
    
    def _hash_query(self, query: str) -> str:
        """Crée une clé de hash"""
        import hashlib
        return hashlib.md5(query.encode()).hexdigest()
    
    def _calculate_similarity(self, q1: str, q2: str) -> float:
        """Calcule la similarité entre deux requêtes"""
        if q1 == q2:
            return 1.0
        
        # Simple Jaccard similarity
        words1 = set(q1.split())
        words2 = set(q2.split())
        
        if not words1 or not words2:
            return 0.0
        
        intersection = len(words1 & words2)
        union = len(words1 | words2)
        
        return intersection / union if union > 0 else 0.0
    
    def get_stats(self) -> Dict[str, Any]:
        """Retourne les statistiques"""
        total = self.stats['queries_indexed'] + self.stats['cache_hits']
        hit_rate = (self.stats['cache_hits'] / total * 100) if total > 0 else 0
        
        return {
            'indexed_queries': self.stats['queries_indexed'],
            'cache_hits': self.stats['cache_hits'],
            'cache_hit_rate': f"{hit_rate:.2f}%",
            'index_size': len(self.index),
        }


@dataclass
class BatchJob:
    """Job de traitement par lot"""
    id: str
    queries: List[str]
    created_at: float = field(default_factory=time.time)
    processed_at: Optional[float] = None
    duration_ms: float = 0.0
    status: str = "pending"  # pending, processing, completed, failed


class BatchProcessor:
    """Traite les requêtes par lots pour optimiser"""
    
    def __init__(self, batch_size: int = 10):
        self.logger = logging.getLogger(__name__)
        self.batch_size = batch_size
        self.jobs: Dict[str, BatchJob] = {}
        self.queue: List[str] = []
    
    def add_query(self, query: str) -> str:
        """Ajoute une requête à la file d'attente"""
        self.queue.append(query)
        return query
    
    def create_batch(self, queries: List[str] = None) -> BatchJob:
        """Crée un batch"""
        if queries is None:
            # Utiliser la file d'attente
            if not self.queue:
                return None
            
            queries = self.queue[:self.batch_size]
            self.queue = self.queue[self.batch_size:]
        
        job = BatchJob(
            id=self._generate_id(),
            queries=queries
        )
        
        self.jobs[job.id] = job
        return job
    
    def process_batch(self, job: BatchJob, processor_func) -> Tuple[str, List[Any]]:
        """Traite un batch"""
        job.status = "processing"
        start_time = time.time()
        
        results = []
        for query in job.queries:
            try:
                result = processor_func(query)
                results.append(result)
            except Exception as e:
                self.logger.error(f"Erreur dans batch: {e}")
                results.append(None)
        
        job.processed_at = time.time()
        job.duration_ms = (job.processed_at - start_time) * 1000
        job.status = "completed"
        
        return job.id, results
    
    def _generate_id(self) -> str:
        """Génère un ID unique"""
        import uuid
        return str(uuid.uuid4())[:8]
    
    def get_stats(self) -> Dict[str, Any]:
        """Retourne les statistiques"""
        completed_jobs = [j for j in self.jobs.values() 
                         if j.status == "completed"]
        
        total_duration = sum(j.duration_ms for j in completed_jobs)
        avg_duration = (total_duration / len(completed_jobs) * 1.0
                       if completed_jobs else 0.0)
        
        return {
            'total_jobs': len(self.jobs),
            'completed_jobs': len(completed_jobs),
            'pending_queries': len(self.queue),
            'batch_size': self.batch_size,
            'avg_batch_duration_ms': avg_duration,
        }


@dataclass
class PerformanceData:
    """Données de performance"""
    timestamp: float
    latency_ms: float
    memory_mb: float
    throughput: float
    error_rate: float


class PerformanceMonitor:
    """Monitore les performances en temps réel"""
    
    def __init__(self, window_size: int = 100):
        self.logger = logging.getLogger(__name__)
        self.window_size = window_size
        self.data: List[PerformanceData] = []
        self.alerts: List[Dict[str, Any]] = []
        self.thresholds = {
            'latency_ms': 1000,  # Alerte si > 1s
            'error_rate': 0.05,  # Alerte si > 5%
            'memory_mb': 500,  # Alerte si > 500MB
        }
    
    def record(self, latency_ms: float, memory_mb: float = 0.0,
              throughput: float = 0.0, error_rate: float = 0.0):
        """Enregistre une mesure"""
        data = PerformanceData(
            timestamp=time.time(),
            latency_ms=latency_ms,
            memory_mb=memory_mb,
            throughput=throughput,
            error_rate=error_rate
        )
        
        self.data.append(data)
        
        # Garder seulement les N dernières mesures
        if len(self.data) > self.window_size:
            self.data.pop(0)
        
        # Vérifier les seuils
        self._check_thresholds(data)
    
    def _check_thresholds(self, data: PerformanceData):
        """Vérifie les seuils d'alerte"""
        alerts = []
        
        if data.latency_ms > self.thresholds['latency_ms']:
            alerts.append({
                'type': 'latency',
                'value': data.latency_ms,
                'threshold': self.thresholds['latency_ms'],
                'timestamp': data.timestamp
            })
        
        if data.error_rate > self.thresholds['error_rate']:
            alerts.append({
                'type': 'error_rate',
                'value': data.error_rate,
                'threshold': self.thresholds['error_rate'],
                'timestamp': data.timestamp
            })
        
        if data.memory_mb > self.thresholds['memory_mb']:
            alerts.append({
                'type': 'memory',
                'value': data.memory_mb,
                'threshold': self.thresholds['memory_mb'],
                'timestamp': data.timestamp
            })
        
        self.alerts.extend(alerts)
    
    def get_statistics(self) -> Dict[str, float]:
        """Calcule les statistiques"""
        if not self.data:
            return {}
        
        latencies = [d.latency_ms for d in self.data]
        memory_usage = [d.memory_mb for d in self.data]
        throughputs = [d.throughput for d in self.data]
        error_rates = [d.error_rate for d in self.data]
        
        return {
            'avg_latency_ms': sum(latencies) / len(latencies),
            'min_latency_ms': min(latencies),
            'max_latency_ms': max(latencies),
            'p95_latency_ms': sorted(latencies)[int(len(latencies) * 0.95)],
            'p99_latency_ms': sorted(latencies)[int(len(latencies) * 0.99)],
            'avg_memory_mb': sum(memory_usage) / len(memory_usage),
            'peak_memory_mb': max(memory_usage),
            'avg_throughput': sum(throughputs) / len(throughputs),
            'avg_error_rate': sum(error_rates) / len(error_rates),
            'measurements': len(self.data),
            'alerts': len(self.alerts),
        }


class OptimizationSuggester:
    """Suggest des optimisations basées sur les métriques"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def suggest_optimizations(self, metrics: Dict[str, Any]) -> List[Dict[str, str]]:
        """
        Suggère des optimisations
        
        Args:
            metrics: Métriques globales du système
        
        Returns:
            Liste de suggestions
        """
        suggestions = []
        
        # Analyse de latence
        if metrics.get('avg_latency_ms', 0) > 500:
            suggestions.append({
                'category': 'Performance',
                'issue': 'Latence élevée',
                'suggestion': 'Activer le caching ou augmenter batch_size',
                'priority': 'high'
            })
        
        # Analyse de cache
        cache_hit_rate = float(metrics.get('cache_hit_rate', '0%').strip('%'))
        if cache_hit_rate < 30:
            suggestions.append({
                'category': 'Caching',
                'issue': 'Taux de hit du cache faible',
                'suggestion': 'Augmenter cache_size ou améliorer la similarité des requêtes',
                'priority': 'medium'
            })
        
        # Analyse de mémoire
        if metrics.get('peak_memory_mb', 0) > 800:
            suggestions.append({
                'category': 'Memory',
                'issue': 'Consommation mémoire élevée',
                'suggestion': 'Réduire batch_size ou implémenter streaming',
                'priority': 'high'
            })
        
        # Analyse de coût
        if metrics.get('avg_cost_per_request', 0) > 0.01:
            suggestions.append({
                'category': 'Cost',
                'issue': 'Coût par requête élevé',
                'suggestion': 'Utiliser un modèle moins cher ou implémenter le caching',
                'priority': 'medium'
            })
        
        # Analyse de throughput
        if metrics.get('avg_throughput', 0) < 5:
            suggestions.append({
                'category': 'Throughput',
                'issue': 'Débit faible',
                'suggestion': 'Augmenter batch_size ou paralléliser les requêtes',
                'priority': 'medium'
            })
        
        return suggestions


class OptimizationEngine:
    """Moteur principal d'optimisation"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.cache = CacheManager(max_size=1000)
        self.indexer = QueryIndexer()
        self.batch_processor = BatchProcessor(batch_size=10)
        self.monitor = PerformanceMonitor()
        self.suggester = OptimizationSuggester()
    
    def check_cache(self, query: str) -> Optional[Any]:
        """Vérifie si la requête est en cache"""
        similar = self.indexer.find_similar(query)
        if similar:
            response, score = similar
            if score > 0.85:
                return response
        
        return None
    
    def cache_response(self, query: str, response: Any):
        """Cache une réponse"""
        key = self.indexer.add(query, response)
        self.cache.set(key, response, ttl_seconds=3600)
    
    def get_full_stats(self) -> Dict[str, Any]:
        """Retourne les statistiques complètes"""
        return {
            'cache': self.cache.get_stats(),
            'indexer': self.indexer.get_stats(),
            'batch_processor': self.batch_processor.get_stats(),
            'performance': self.monitor.get_statistics(),
            'recent_alerts': self.monitor.alerts[-10:],
        }
    
    def get_recommendations(self) -> List[Dict[str, str]]:
        """Obtient les recommandations"""
        metrics = self.get_full_stats()
        return self.suggester.suggest_optimizations(metrics)
