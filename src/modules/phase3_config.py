"""
Phase 3 Configuration

Centralise la configuration pour le Thinking et la Memory.
"""

from dataclasses import dataclass, field
from typing import Optional, List
from enum import Enum
import os
from dotenv import load_dotenv

load_dotenv()


class ThinkingStrategy(str, Enum):
    """Stratégies de réflexion"""
    SIMPLE = "simple"  # Analyse rapide
    STANDARD = "standard"  # Par défaut
    DEEP = "deep"  # Réflexion profonde


class MemoryPersistence(str, Enum):
    """Modes de persistance"""
    MEMORY_ONLY = "memory_only"  # RAM uniquement
    SQLITE = "sqlite"  # Base de données
    HYBRID = "hybrid"  # RAM + BD


@dataclass
class ThinkingConfig:
    """Configuration du module Thinking"""
    # Général
    enable_query_analysis: bool = True
    enable_decomposition: bool = True
    enable_reasoning: bool = True
    enable_coherence_check: bool = True
    
    # Analyse de requête
    extract_keywords: bool = True
    extract_entities: bool = True
    max_keywords: int = 5
    
    # Décomposition
    max_sub_questions: int = 5
    sub_question_focus: str = "important"  # important, all, minimal
    
    # Raisonnement
    thinking_strategy: ThinkingStrategy = ThinkingStrategy.STANDARD
    max_reasoning_steps: int = 10
    
    # Vérification
    check_contradictions: bool = True
    min_coherence_score: float = 0.7
    
    # Logs
    log_reasoning: bool = True
    save_thinking_process: bool = False
    thinking_dir: str = "data/thinking_logs"


@dataclass
class MemoryConfig:
    """Configuration du module Memory"""
    # Général
    enable_short_term: bool = True
    enable_long_term: bool = True
    enable_contextual: bool = True
    
    # Mémoire CT
    short_term_expiry_minutes: int = 15
    short_term_max_messages: int = 100
    
    # Mémoire LT
    persistence_mode: MemoryPersistence = MemoryPersistence.SQLITE
    db_path: str = "data/memory/conversations.db"
    enable_auto_save: bool = True
    auto_save_interval: int = 10  # Tours
    
    # Mémoire contextuelle
    track_entities: bool = True
    track_topics: bool = True
    max_entities: int = 50
    max_topics: int = 20
    
    # Gestion des sessions
    default_session_title: str = "New Session"
    auto_create_session: bool = True
    cleanup_expired: bool = True
    cleanup_interval_minutes: int = 30
    
    # Logs
    log_conversations: bool = True
    conversations_dir: str = "data/conversations_logs"


@dataclass
class Phase3Config:
    """Configuration complète de Phase 3"""
    thinking: ThinkingConfig = field(default_factory=ThinkingConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    
    # Global
    log_level: str = "INFO"
    enable_metrics: bool = True
    cache_results: bool = True
    verbose: bool = False
    
    def to_dict(self) -> dict:
        """Convertir en dictionnaire"""
        return {
            "thinking": {
                "enable_query_analysis": self.thinking.enable_query_analysis,
                "thinking_strategy": self.thinking.thinking_strategy.value,
                "max_sub_questions": self.thinking.max_sub_questions,
                "check_contradictions": self.thinking.check_contradictions,
            },
            "memory": {
                "enable_short_term": self.memory.enable_short_term,
                "enable_long_term": self.memory.enable_long_term,
                "persistence_mode": self.memory.persistence_mode.value,
                "short_term_expiry_minutes": self.memory.short_term_expiry_minutes,
            },
            "log_level": self.log_level,
            "enable_metrics": self.enable_metrics,
        }


class Phase3ConfigPresets:
    """Presets de configuration pour Phase 3"""
    
    @staticmethod
    def development() -> Phase3Config:
        """Configuration de développement"""
        config = Phase3Config()
        config.log_level = "DEBUG"
        config.thinking.log_reasoning = True
        config.thinking.save_thinking_process = True
        config.memory.log_conversations = True
        config.verbose = True
        return config
    
    @staticmethod
    def production() -> Phase3Config:
        """Configuration de production"""
        config = Phase3Config()
        config.log_level = "WARNING"
        config.thinking.thinking_strategy = ThinkingStrategy.STANDARD
        config.memory.persistence_mode = MemoryPersistence.SQLITE
        config.memory.enable_auto_save = True
        config.memory.cleanup_expired = True
        return config
    
    @staticmethod
    def fast() -> Phase3Config:
        """Configuration rapide (peu de réflexion)"""
        config = Phase3Config()
        config.thinking.thinking_strategy = ThinkingStrategy.SIMPLE
        config.thinking.enable_decomposition = False
        config.thinking.enable_coherence_check = False
        config.memory.persistence_mode = MemoryPersistence.MEMORY_ONLY
        config.memory.short_term_max_messages = 50
        return config
    
    @staticmethod
    def deep() -> Phase3Config:
        """Configuration réflexion profonde"""
        config = Phase3Config()
        config.thinking.thinking_strategy = ThinkingStrategy.DEEP
        config.thinking.max_sub_questions = 10
        config.thinking.max_reasoning_steps = 20
        config.thinking.check_contradictions = True
        config.memory.persistence_mode = MemoryPersistence.SQLITE
        config.memory.enable_contextual = True
        return config
    
    @staticmethod
    def conversational() -> Phase3Config:
        """Configuration pour chat conversationnel"""
        config = Phase3Config()
        config.thinking.thinking_strategy = ThinkingStrategy.STANDARD
        config.memory.enable_short_term = True
        config.memory.enable_long_term = True
        config.memory.enable_contextual = True
        config.memory.auto_save_interval = 5
        config.memory.enable_auto_save = True
        return config


# Configuration globale
_global_config: Optional[Phase3Config] = None


def get_phase3_config() -> Phase3Config:
    """Obtenir la configuration Phase 3"""
    global _global_config
    
    if _global_config is None:
        _global_config = Phase3Config()
    
    return _global_config


def set_phase3_config(config: Phase3Config) -> None:
    """Définir la configuration Phase 3"""
    global _global_config
    _global_config = config


def load_config_preset(preset_name: str) -> Phase3Config:
    """Charger un preset"""
    presets = {
        "development": Phase3ConfigPresets.development,
        "production": Phase3ConfigPresets.production,
        "fast": Phase3ConfigPresets.fast,
        "deep": Phase3ConfigPresets.deep,
        "conversational": Phase3ConfigPresets.conversational,
    }
    
    if preset_name not in presets:
        raise ValueError(f"Unknown preset: {preset_name}")
    
    return presets[preset_name]()


def update_phase3_config(updates: dict) -> None:
    """Mettre à jour la configuration"""
    config = get_phase3_config()
    
    for key, value in updates.items():
        if hasattr(config, key):
            setattr(config, key, value)


def reset_phase3_config() -> None:
    """Réinitialiser la configuration"""
    global _global_config
    _global_config = Phase3Config()
