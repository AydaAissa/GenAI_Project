"""
Phase 2: Re-ranking Module (T4)

Améliore la pertinence des résultats récupérés grâce au re-ranking
avec des modèles cross-encoder.

Composants:
- Cross-encoder scoring
- Score fusion (vectoriel + re-ranking)
- Diversity filtering
- Dynamic k optimization
"""

import logging
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field
from enum import Enum
import numpy as np
from datetime import datetime
import uuid

logger = logging.getLogger(__name__)


class RankingStrategy(str, Enum):
    """Stratégies de ranking"""
    VECTOR_ONLY = "vector_only"
    RERANK_ONLY = "rerank_only"
    HYBRID = "hybrid"  # Fusion vectoriel + reranking
    CASCADE = "cascade"  # Filtre vectoriel puis reranking


@dataclass
class RankedResult:
    """Résultat avec score de ranking"""
    chunk_id: str
    text: str
    vector_score: float  # Score de similarité vectorielle (0-1)
    rerank_score: Optional[float] = None  # Score du cross-encoder (0-1)
    final_score: float = 0.0  # Score final (0-1)
    rank: int = 0
    diversity_score: float = 1.0  # Score de diversité (0-1)
    source_document: Optional[str] = None
    metadata: Dict = field(default_factory=dict)
    
    def to_dict(self) -> dict:
        """Convertir en dictionnaire"""
        return {
            "chunk_id": self.chunk_id,
            "text": self.text,
            "vector_score": round(self.vector_score, 4),
            "rerank_score": round(self.rerank_score, 4) if self.rerank_score else None,
            "final_score": round(self.final_score, 4),
            "rank": self.rank,
            "diversity_score": round(self.diversity_score, 4),
            "source_document": self.source_document,
            "metadata": self.metadata
        }


class MockCrossEncoder:
    """Mock d'un cross-encoder (remplace sentence-transformers)"""
    
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-12-v2"):
        """Initialiser le mock"""
        self.model_name = model_name
        logger.info(f"Cross-encoder mock initialisé: {model_name}")
    
    def predict(self, query_text_pairs: List[Tuple[str, str]]) -> np.ndarray:
        """
        Scorer les paires query-text
        Mock: Basé sur la similarité textuelle simple
        """
        scores = []
        
        for query, text in query_text_pairs:
            # Score basé sur:
            # - Nombre de mots communs
            # - Longueur du texte (optimal ~200-300 mots)
            # - Chevauchement de termes
            
            query_words = set(query.lower().split())
            text_words = set(text.lower().split())
            
            # Intersection / Union (Jaccard)
            intersection = len(query_words & text_words)
            union = len(query_words | text_words)
            jaccard_similarity = intersection / union if union > 0 else 0
            
            # Bonus pour longueur optimale
            text_length = len(text.split())
            length_bonus = 1.0 if 150 <= text_length <= 400 else 0.8
            
            # Score final (0-1)
            score = jaccard_similarity * length_bonus
            scores.append(score)
        
        return np.array(scores)


class ReRanker:
    """Module de re-ranking"""
    
    def __init__(
        self,
        strategy: RankingStrategy = RankingStrategy.HYBRID,
        vector_weight: float = 0.4,
        rerank_weight: float = 0.6,
        diversity_penalty: float = 0.1
    ):
        """Initialiser le re-ranker"""
        self.strategy = strategy
        self.vector_weight = vector_weight
        self.rerank_weight = rerank_weight
        self.diversity_penalty = diversity_penalty
        
        # Charger le cross-encoder (mock)
        self.cross_encoder = MockCrossEncoder()
        
        logger.info(f"ReRanker initialisé: {strategy}, "
                   f"poids vectoriel={vector_weight}, reranking={rerank_weight}")
    
    def rerank(
        self,
        query: str,
        chunks: List[Dict],
        vector_scores: Optional[List[float]] = None,
        use_diversity: bool = True
    ) -> List[RankedResult]:
        """
        Re-ranker les chunks
        
        Args:
            query: La requête
            chunks: Liste des chunks avec texte
            vector_scores: Scores vectoriels optionnels
            use_diversity: Appliquer le filtrage de diversité
        
        Returns:
            Liste des chunks rankés
        """
        if not chunks:
            return []
        
        # Scores vectoriels par défaut
        if vector_scores is None:
            vector_scores = [1.0 / (i + 1) for i in range(len(chunks))]
        
        # Créer les résultats initiaux
        results = []
        for i, chunk in enumerate(chunks):
            result = RankedResult(
                chunk_id=chunk.get("chunk_id", f"chunk_{i}"),
                text=chunk.get("text", ""),
                vector_score=vector_scores[i],
                source_document=chunk.get("source_document"),
                metadata=chunk.get("metadata", {})
            )
            results.append(result)
        
        # Appliquer la stratégie de ranking
        if self.strategy == RankingStrategy.VECTOR_ONLY:
            results = self._rank_vector_only(results)
        elif self.strategy == RankingStrategy.RERANK_ONLY:
            results = self._rank_rerank_only(results, query)
        elif self.strategy == RankingStrategy.HYBRID:
            results = self._rank_hybrid(results, query)
        elif self.strategy == RankingStrategy.CASCADE:
            results = self._rank_cascade(results, query)
        
        # Appliquer la diversité
        if use_diversity:
            results = self._apply_diversity_filter(results)
        
        # Assigner les rangs
        for rank, result in enumerate(results, 1):
            result.rank = rank
        
        return results
    
    def _rank_vector_only(self, results: List[RankedResult]) -> List[RankedResult]:
        """Ranking basé sur le score vectoriel uniquement"""
        results.sort(key=lambda r: r.vector_score, reverse=True)
        
        for result in results:
            result.final_score = result.vector_score
        
        return results
    
    def _rank_rerank_only(
        self,
        results: List[RankedResult],
        query: str
    ) -> List[RankedResult]:
        """Ranking basé sur le cross-encoder uniquement"""
        # Préparer les paires pour le cross-encoder
        pairs = [(query, r.text) for r in results]
        
        # Obtenir les scores
        rerank_scores = self.cross_encoder.predict(pairs)
        
        # Assigner les scores
        for result, score in zip(results, rerank_scores):
            result.rerank_score = float(score)
            result.final_score = result.rerank_score
        
        # Trier par score final
        results.sort(key=lambda r: r.final_score, reverse=True)
        
        return results
    
    def _rank_hybrid(
        self,
        results: List[RankedResult],
        query: str
    ) -> List[RankedResult]:
        """Hybrid: Fusion du scoring vectoriel et du cross-encoder"""
        # Obtenir les scores de reranking
        pairs = [(query, r.text) for r in results]
        rerank_scores = self.cross_encoder.predict(pairs)
        
        # Normaliser les scores
        vector_scores_normalized = self._normalize_scores(
            [r.vector_score for r in results]
        )
        rerank_scores_normalized = self._normalize_scores(rerank_scores)
        
        # Fusion pondérée
        for result, v_score, r_score in zip(
            results,
            vector_scores_normalized,
            rerank_scores_normalized
        ):
            result.rerank_score = float(r_score)
            result.final_score = (
                self.vector_weight * v_score +
                self.rerank_weight * r_score
            )
        
        # Trier par score final
        results.sort(key=lambda r: r.final_score, reverse=True)
        
        return results
    
    def _rank_cascade(
        self,
        results: List[RankedResult],
        query: str,
        vector_threshold: float = 0.5
    ) -> List[RankedResult]:
        """Cascade: Filtre vectoriel puis reranking"""
        # Étape 1: Filtre vectoriel
        filtered = [r for r in results if r.vector_score >= vector_threshold]
        
        if not filtered:
            # Si aucun résultat, utiliser tous les résultats
            filtered = results
        
        # Étape 2: Re-ranking sur les résultats filtrés
        pairs = [(query, r.text) for r in filtered]
        rerank_scores = self.cross_encoder.predict(pairs)
        
        for result, score in zip(filtered, rerank_scores):
            result.rerank_score = float(score)
            result.final_score = result.rerank_score
        
        # Trier par score final
        filtered.sort(key=lambda r: r.final_score, reverse=True)
        
        return filtered
    
    def _apply_diversity_filter(
        self,
        results: List[RankedResult],
        diversity_threshold: float = 0.7
    ) -> List[RankedResult]:
        """Filtrer les résultats redondants"""
        filtered = []
        
        for result in results:
            # Vérifier la similarité avec les résultats déjà sélectionnés
            is_diverse = True
            
            for selected in filtered:
                similarity = self._text_similarity(result.text, selected.text)
                if similarity > diversity_threshold:
                    is_diverse = False
                    result.diversity_score = similarity
                    break
            
            if is_diverse:
                filtered.append(result)
        
        return filtered
    
    @staticmethod
    def _normalize_scores(scores: List[float]) -> np.ndarray:
        """Normaliser les scores entre 0 et 1"""
        scores = np.array(scores)
        min_score = scores.min()
        max_score = scores.max()
        
        if max_score == min_score:
            return np.ones_like(scores)
        
        return (scores - min_score) / (max_score - min_score)
    
    @staticmethod
    def _text_similarity(text1: str, text2: str) -> float:
        """Similarité textuelle simple (Jaccard)"""
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())
        
        intersection = len(words1 & words2)
        union = len(words1 | words2)
        
        return intersection / union if union > 0 else 0.0


class DynamicKOptimizer:
    """Optimisation dynamique du paramètre k"""
    
    def __init__(self):
        """Initialiser l'optimiseur"""
        self.query_history = []
    
    def optimize_k(
        self,
        query: str,
        default_k: int = 5,
        max_k: int = 20
    ) -> int:
        """
        Déterminer le k optimal basé sur la requête
        
        Heuristiques:
        - Requête courte/simple → k petit (3-5)
        - Requête longue/complexe → k plus grand (8-15)
        - Question ouverte → k moyen (5-10)
        """
        # Analyse simple de la requête
        query_length = len(query.split())
        
        # Comptage des mots-clés complexes
        complex_indicators = ["how", "why", "when", "where", "what", "which"]
        complexity = sum(1 for word in query.lower().split() 
                        if word in complex_indicators)
        
        # Estimation du k
        if query_length < 5:
            estimated_k = 3
        elif query_length < 10:
            estimated_k = 5 + complexity
        else:
            estimated_k = 10 + complexity
        
        # Limiter au range
        optimal_k = min(max(estimated_k, 3), max_k)
        
        logger.info(f"K optimisé pour requête ({query_length} mots, "
                   f"complexité {complexity}): {optimal_k}")
        
        return optimal_k
    
    def adjust_by_feedback(
        self,
        query: str,
        k_used: int,
        feedback: str  # "helpful", "insufficient", "verbose"
    ) -> int:
        """Ajuster k basé sur le feedback utilisateur"""
        if feedback == "insufficient":
            return min(k_used + 3, 20)
        elif feedback == "verbose":
            return max(k_used - 2, 3)
        else:
            return k_used


class RetrievalPipeline:
    """Pipeline complet de retrieval avec re-ranking"""
    
    def __init__(
        self,
        reranker: Optional[ReRanker] = None,
        use_graph: bool = False,
        graph_retriever: Optional[object] = None
    ):
        """Initialiser le pipeline"""
        self.reranker = reranker or ReRanker(strategy=RankingStrategy.HYBRID)
        self.k_optimizer = DynamicKOptimizer()
        self.use_graph = use_graph
        self.graph_retriever = graph_retriever
    
    def retrieve_and_rerank(
        self,
        query: str,
        vector_results: List[Dict],
        vector_scores: List[float],
        use_diversity: bool = True,
        optimize_k: bool = True
    ) -> Tuple[List[RankedResult], Dict]:
        """Pipeline complet: vector retrieval → reranking → diversité"""
        
        # Optimiser k si demandé
        k = self.k_optimizer.optimize_k(query) if optimize_k else len(vector_results)
        
        # Limiter aux top k résultats vectoriels
        results = vector_results[:k]
        scores = vector_scores[:k]
        
        # Re-ranker
        ranked_results = self.reranker.rerank(
            query=query,
            chunks=results,
            vector_scores=scores,
            use_diversity=use_diversity
        )
        
        # Statistiques
        stats = {
            "query": query,
            "total_retrieved": len(vector_results),
            "after_k_limit": len(results),
            "after_ranking": len(ranked_results),
            "avg_vector_score": float(np.mean(scores)),
            "avg_final_score": float(np.mean([r.final_score for r in ranked_results])),
            "optimization_strategy": "hybrid"
        }
        
        return ranked_results, stats
    
    def retrieve_hybrid(
        self,
        query: str,
        vector_results: List[Dict],
        vector_scores: List[float],
        graph_context: Optional[List[Dict]] = None
    ) -> Tuple[List[RankedResult], Dict]:
        """Retrieval hybride: vecteur + graphe + re-ranking"""
        
        # Démarrer par les résultats vectoriels
        all_results = vector_results.copy()
        all_scores = vector_scores.copy()
        
        # Ajouter les résultats du graphe si disponible
        if self.use_graph and graph_context:
            all_results.extend(graph_context)
            graph_scores = [0.7] * len(graph_context)  # Scores par défaut pour résultats graphe
            all_scores.extend(graph_scores)
        
        # Re-ranker
        ranked_results = self.reranker.rerank(
            query=query,
            chunks=all_results,
            vector_scores=all_scores,
            use_diversity=True
        )
        
        stats = {
            "query": query,
            "vector_results": len(vector_results),
            "graph_results": len(graph_context) if graph_context else 0,
            "total_results": len(all_results),
            "final_ranked": len(ranked_results)
        }
        
        return ranked_results, stats
