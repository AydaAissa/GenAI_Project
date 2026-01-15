"""
Phase 2: Configuration

Configuration centralisée pour tous les modules de Phase 2
(GraphRAG et Re-ranking)
"""

from dataclasses import dataclass, field
from typing import Optional, List
from pydantic import BaseModel, validator
import os
from dotenv import load_dotenv

# Charger .env
load_dotenv()


@dataclass
class GraphRAGConfig:
    """Configuration pour GraphRAG (T1)"""
    # Extraction
    enable_entity_extraction: bool = True
    entity_types: List[str] = field(default_factory=lambda: [
        "PERSON", "LOCATION", "ORGANIZATION", "CONCEPT", "PRODUCT", "EVENT"
    ])
    
    # Relations
    enable_relationship_extraction: bool = True
    min_relationship_strength: float = 0.5  # Confiance minimale
    
    # Graphe
    max_graph_depth: int = 3  # Profondeur de traversée
    enable_graph_statistics: bool = True
    
    # Stockage
    graph_persist_path: str = os.getenv("GRAPH_DB_PATH", "data/graph_store/graph.json")
    
    def __post_init__(self):
        """Validation après initialisation"""
        assert 0 <= self.min_relationship_strength <= 1.0
        assert self.max_graph_depth > 0


@dataclass
class ReRankingConfig:
    """Configuration pour le Re-ranking (T4)"""
    # Stratégie
    ranking_strategy: str = "hybrid"  # "vector_only", "rerank_only", "hybrid", "cascade"
    vector_weight: float = 0.4
    rerank_weight: float = 0.6
    
    # Diversité
    enable_diversity_filter: bool = True
    diversity_threshold: float = 0.7  # Similarité max entre résultats
    diversity_penalty: float = 0.1
    
    # K dynamique
    enable_dynamic_k: bool = True
    default_k: int = 5
    min_k: int = 3
    max_k: int = 20
    
    # Cross-encoder
    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-12-v2"
    
    def __post_init__(self):
        """Validation après initialisation"""
        assert 0 <= self.vector_weight <= 1.0
        assert 0 <= self.rerank_weight <= 1.0
        assert self.vector_weight + self.rerank_weight > 0
        assert 0 <= self.diversity_threshold <= 1.0
        assert self.min_k <= self.default_k <= self.max_k


@dataclass
class Phase2Config:
    """Configuration complète de Phase 2"""
    graph_rag: GraphRAGConfig = field(default_factory=GraphRAGConfig)
    reranking: ReRankingConfig = field(default_factory=ReRankingConfig)
    
    # Logging
    log_level: str = os.getenv("LOG_LEVEL", "INFO")
    log_file: str = os.getenv("LOG_FILE", "logs/phase2.log")
    
    # Général
    enable_metrics: bool = True
    cache_results: bool = True
    cache_ttl: int = 3600  # 1 heure
    
    def __post_init__(self):
        """Validation après initialisation"""
        os.makedirs(os.path.dirname(self.log_file), exist_ok=True)
        os.makedirs(self.graph_rag.graph_persist_path.rsplit('/', 1)[0], exist_ok=True)


# Instance globale
_phase2_config: Optional[Phase2Config] = None


def get_phase2_config() -> Phase2Config:
    """Obtenir la configuration globale de Phase 2"""
    global _phase2_config
    
    if _phase2_config is None:
        _phase2_config = Phase2Config()
    
    return _phase2_config


def update_phase2_config(config: Phase2Config) -> None:
    """Mettre à jour la configuration globale"""
    global _phase2_config
    _phase2_config = config


def reset_phase2_config() -> None:
    """Réinitialiser la configuration par défaut"""
    global _phase2_config
    _phase2_config = None


# Presets de configuration
class Phase2ConfigPresets:
    """Presets de configuration prédéfinis"""
    
    @staticmethod
    def development() -> Phase2Config:
        """Configuration développement"""
        config = Phase2Config()
        config.log_level = "DEBUG"
        config.enable_metrics = True
        config.graph_rag.enable_graph_statistics = True
        config.reranking.ranking_strategy = "hybrid"
        return config
    
    @staticmethod
    def production() -> Phase2Config:
        """Configuration production"""
        config = Phase2Config()
        config.log_level = "WARNING"
        config.enable_metrics = True
        config.cache_results = True
        config.graph_rag.max_graph_depth = 2  # Plus rapide
        config.reranking.ranking_strategy = "cascade"  # Plus efficace
        return config
    
    @staticmethod
    def fast_retrieval() -> Phase2Config:
        """Configuration optimisée pour la rapidité"""
        config = Phase2Config()
        config.graph_rag.max_graph_depth = 1
        config.reranking.ranking_strategy = "vector_only"
        config.reranking.enable_dynamic_k = False
        config.reranking.default_k = 3
        return config
    
    @staticmethod
    def quality_focused() -> Phase2Config:
        """Configuration optimisée pour la qualité"""
        config = Phase2Config()
        config.graph_rag.max_graph_depth = 3
        config.reranking.ranking_strategy = "hybrid"
        config.reranking.vector_weight = 0.3
        config.reranking.rerank_weight = 0.7
        config.reranking.enable_diversity_filter = True
        config.reranking.default_k = 10
        return config
