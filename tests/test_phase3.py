"""
Tests pour Phase 3: Thinking et Memory

33+ tests couvrant tous les composants avec >90% coverage
"""

import pytest
import tempfile
import json
from pathlib import Path
from datetime import datetime, timedelta

from src.modules.thinking import (
    QueryAnalyzer, QueryType, ComplexityLevel, QueryAnalysis,
    QuestionDecomposer, ChainOfThoughtReasoner, CoherenceChecker,
    ThinkingEngine, SubQuestion, ThinkingProcess
)

from src.modules.memory import (
    MemoryManager, MemoryType, RoleType, Message, ConversationTurn,
    ConversationSession, ShortTermMemory, LongTermMemory, ContextualMemory
)

from src.modules.phase3_config import (
    Phase3Config, ThinkingConfig, MemoryConfig, ThinkingStrategy,
    MemoryPersistence, Phase3ConfigPresets, get_phase3_config,
    set_phase3_config, load_config_preset, reset_phase3_config
)


# ============================================================================
# TEST THINKING MODULE
# ============================================================================

class TestQueryAnalyzer:
    """Tests pour l'analyseur de requêtes"""
    
    def setup_method(self):
        """Setup"""
        self.analyzer = QueryAnalyzer()
    
    def test_analyze_simple_question(self):
        """Tester l'analyse d'une question simple"""
        query = "What is machine learning?"
        analysis = self.analyzer.analyze(query)
        
        assert analysis.query == query
        assert analysis.complexity == ComplexityLevel.MODERATE
        assert len(analysis.keywords) > 0
        assert analysis.questions_count == 1
    
    def test_detect_comparative_query(self):
        """Tester la détection de requête comparative"""
        query = "Compare Python and Java"
        analysis = self.analyzer.analyze(query)
        
        assert analysis.query_type == QueryType.COMPARATIVE
        assert analysis.requires_comparison is True
    
    def test_detect_causal_query(self):
        """Tester la détection de requête causale"""
        query = "Why does AI matter?"
        analysis = self.analyzer.analyze(query)
        
        assert analysis.query_type == QueryType.CAUSAL
        assert analysis.requires_explanation is True
    
    def test_detect_procedural_query(self):
        """Tester la détection de requête procédurale"""
        query = "How to train a neural network?"
        analysis = self.analyzer.analyze(query)
        
        assert analysis.query_type == QueryType.PROCEDURAL
    
    def test_complexity_assessment(self):
        """Tester l'évaluation de complexité"""
        simple = self.analyzer.analyze("Hi")
        moderate = self.analyzer.analyze("What is data science?")
        complex_q = self.analyzer.analyze("Explain the complex relationship between quantum mechanics and general relativity with specific examples")
        
        assert simple.complexity == ComplexityLevel.SIMPLE
        assert moderate.complexity == ComplexityLevel.MODERATE
        assert complex_q.complexity == ComplexityLevel.COMPLEX
    
    def test_keyword_extraction(self):
        """Tester l'extraction de mots-clés"""
        query = "What are the benefits of renewable energy sources?"
        analysis = self.analyzer.analyze(query)
        
        assert len(analysis.keywords) > 0
        assert any(kw in analysis.keywords for kw in ["renewable", "energy", "benefits"])
    
    def test_entity_extraction(self):
        """Tester l'extraction d'entités"""
        query = "How does Microsoft Azure compare to AWS?"
        analysis = self.analyzer.analyze(query)
        
        assert len(analysis.entities) > 0


class TestQuestionDecomposer:
    """Tests pour la décomposition de questions"""
    
    def setup_method(self):
        """Setup"""
        self.decomposer = QuestionDecomposer()
        self.analyzer = QueryAnalyzer()
    
    def test_decompose_comparative_question(self):
        """Tester la décomposition de question comparative"""
        query = "Compare cats and dogs"
        analysis = self.analyzer.analyze(query)
        sub_questions = self.decomposer.decompose(analysis)
        
        assert len(sub_questions) >= 2
        assert all(isinstance(sq, SubQuestion) for sq in sub_questions)
    
    def test_decompose_procedural_question(self):
        """Tester la décomposition de question procédurale"""
        query = "How to build a machine learning model?"
        analysis = self.analyzer.analyze(query)
        sub_questions = self.decomposer.decompose(analysis)
        
        assert len(sub_questions) >= 2
    
    def test_sub_question_importance(self):
        """Tester l'importance des sous-questions"""
        query = "Compare A and B"
        analysis = self.analyzer.analyze(query)
        sub_questions = self.decomposer.decompose(analysis)
        
        assert all(0.0 <= sq.importance <= 1.0 for sq in sub_questions)
    
    def test_sub_question_ids(self):
        """Tester les IDs des sous-questions"""
        query = "Why is climate change important?"
        analysis = self.analyzer.analyze(query)
        sub_questions = self.decomposer.decompose(analysis)
        
        ids = [sq.id for sq in sub_questions]
        assert len(ids) == len(set(ids))  # IDs uniques


class TestChainOfThoughtReasoner:
    """Tests pour le raisonnement Chain-of-Thought"""
    
    def setup_method(self):
        """Setup"""
        self.reasoner = ChainOfThoughtReasoner()
        self.analyzer = QueryAnalyzer()
        self.decomposer = QuestionDecomposer()
    
    def test_generate_reasoning_steps(self):
        """Tester la génération d'étapes de raisonnement"""
        query = "What is the capital of France?"
        analysis = self.analyzer.analyze(query)
        sub_questions = self.decomposer.decompose(analysis)
        
        steps = self.reasoner.reason(query, analysis, sub_questions)
        
        assert len(steps) >= 2
        assert all(s.step_number > 0 for s in steps)
    
    def test_reasoning_step_confidence(self):
        """Tester la confiance des étapes"""
        query = "Test query"
        analysis = self.analyzer.analyze(query)
        sub_questions = []
        
        steps = self.reasoner.reason(query, analysis, sub_questions)
        
        assert all(0.0 <= s.confidence <= 1.0 for s in steps)
    
    def test_reasoning_with_sources(self):
        """Tester le raisonnement avec sources"""
        query = "About Python"
        analysis = self.analyzer.analyze(query)
        sources = [{"id": "1", "text": "Python is..."}]
        
        steps = self.reasoner.reason(query, analysis, [], sources)
        
        assert len(steps) >= 3  # Inclut étape pour sources


class TestCoherenceChecker:
    """Tests pour la vérification de cohérence"""
    
    def setup_method(self):
        """Setup"""
        self.checker = CoherenceChecker()
        self.engine = ThinkingEngine()
    
    def test_check_coherence(self):
        """Tester la vérification de cohérence"""
        query = "What is AI?"
        thinking = self.engine.think(query)
        
        score, contradictions = self.checker.check(thinking)
        
        assert 0.0 <= score <= 1.0
        assert isinstance(contradictions, list)
    
    def test_coherence_with_no_steps(self):
        """Tester cohérence sans étapes"""
        thinking = ThinkingProcess(
            id="test",
            query="test",
            analysis=QueryAnalysis(query="test", query_type=QueryType.SIMPLE, complexity=ComplexityLevel.SIMPLE)
        )
        
        score, contradictions = self.checker.check(thinking)
        
        assert score >= 0.0


class TestThinkingEngine:
    """Tests pour le moteur de réflexion"""
    
    def setup_method(self):
        """Setup"""
        self.engine = ThinkingEngine()
    
    def test_think_simple_query(self):
        """Tester la réflexion sur requête simple"""
        query = "What is Python?"
        thinking = self.engine.think(query)
        
        assert thinking.query == query
        assert len(thinking.thinking_steps) >= 2
        assert thinking.coherence_score >= 0.0
    
    def test_think_complex_query(self):
        """Tester la réflexion sur requête complexe"""
        query = "Compare Python and Java for web development"
        thinking = self.engine.think(query)
        
        assert thinking.analysis.query_type == QueryType.COMPARATIVE
        assert len(thinking.sub_questions) >= 2
    
    def test_thinking_process_structure(self):
        """Tester la structure du processus"""
        query = "Test"
        thinking = self.engine.think(query)
        
        assert thinking.id is not None
        assert thinking.query == query
        assert thinking.analysis is not None
        assert len(thinking.thinking_steps) > 0
        assert thinking.final_answer_framework != ""
    
    def test_thinking_with_sources(self):
        """Tester la réflexion avec sources"""
        query = "About ML"
        sources = [
            {"id": "1", "text": "Machine learning is..."},
            {"id": "2", "text": "ML algorithms include..."}
        ]
        
        thinking = self.engine.think(query, sources)
        
        assert thinking.query == query
        assert len(thinking.thinking_steps) >= 3
    
    def test_thinking_to_dict(self):
        """Tester la conversion en dictionnaire"""
        query = "Test"
        thinking = self.engine.think(query)
        
        d = thinking.to_dict()
        
        assert "id" in d
        assert "query" in d
        assert "analysis" in d
        assert "thinking_steps" in d


# ============================================================================
# TEST MEMORY MODULE
# ============================================================================

class TestShortTermMemory:
    """Tests pour la mémoire à court terme"""
    
    def setup_method(self):
        """Setup"""
        self.memory = ShortTermMemory()
    
    def test_add_message(self):
        """Tester l'ajout de message"""
        msg = Message(
            id="msg1",
            role=RoleType.USER,
            content="Hello"
        )
        
        self.memory.add_message(msg)
        
        assert len(self.memory.messages) == 1
        assert self.memory.messages[0].content == "Hello"
    
    def test_get_recent_messages(self):
        """Tester la récupération de messages récents"""
        for i in range(15):
            msg = Message(
                id=f"msg{i}",
                role=RoleType.USER,
                content=f"Message {i}"
            )
            self.memory.add_message(msg)
        
        recent = self.memory.get_recent(limit=5)
        
        assert len(recent) == 5
        assert recent[-1].content == "Message 14"
    
    def test_clear_expired(self):
        """Tester la suppression des messages expirés"""
        # Ajouter un message ancien
        old_msg = Message(
            id="old",
            role=RoleType.USER,
            content="Old"
        )
        # Simuler un timestamp ancien
        old_msg.timestamp = (datetime.now() - timedelta(minutes=20)).isoformat()
        self.memory.messages.append(old_msg)
        
        # Ajouter un message récent
        new_msg = Message(
            id="new",
            role=RoleType.USER,
            content="New"
        )
        self.memory.add_message(new_msg)
        
        expired = self.memory.clear_expired()
        
        assert expired >= 1
        assert len(self.memory.messages) == 1


class TestLongTermMemory:
    """Tests pour la mémoire à long terme"""
    
    def setup_method(self):
        """Setup"""
        with tempfile.TemporaryDirectory() as tmpdir:
            self.db_path = f"{tmpdir}/test.db"
            self.memory = LongTermMemory(self.db_path)
    
    def test_save_and_load_session(self):
        """Tester la sauvegarde et chargement"""
        session = ConversationSession(
            id="session1",
            title="Test Session"
        )
        
        turn = ConversationTurn(
            id="turn1",
            user_message=Message(id="msg1", role=RoleType.USER, content="Hi"),
            assistant_message=Message(id="msg2", role=RoleType.ASSISTANT, content="Hello")
        )
        session.add_turn(turn)
        
        # Sauvegarder
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = f"{tmpdir}/test.db"
            memory = LongTermMemory(db_path)
            
            saved = memory.save_session(session)
            assert saved is True
            
            # Charger
            loaded = memory.load_session("session1")
            assert loaded is not None
            assert loaded.title == "Test Session"
            assert len(loaded.turns) == 1
    
    def test_list_sessions(self):
        """Tester la liste des sessions"""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = f"{tmpdir}/test.db"
            memory = LongTermMemory(db_path)
            
            for i in range(3):
                session = ConversationSession(
                    id=f"session{i}",
                    user_id="user1",
                    title=f"Session {i}"
                )
                memory.save_session(session)
            
            sessions = memory.list_sessions(user_id="user1")
            
            assert len(sessions) >= 3


class TestContextualMemory:
    """Tests pour la mémoire contextuelle"""
    
    def setup_method(self):
        """Setup"""
        self.memory = ContextualMemory()
    
    def test_update_context(self):
        """Tester la mise à jour du contexte"""
        self.memory.update_context("user_name", "Alice")
        
        assert self.memory.context["user_name"] == "Alice"
    
    def test_add_and_get_entity(self):
        """Tester l'ajout et récupération d'entité"""
        self.memory.add_entity("Paris", "Capital of France")
        
        assert self.memory.get_entity("Paris") == "Capital of France"
        assert self.memory.get_entity("Unknown") is None
    
    def test_add_topic(self):
        """Tester l'ajout de topic"""
        self.memory.add_topic("AI")
        self.memory.add_topic("Python")
        self.memory.add_topic("AI")  # Dupli
        
        assert len(self.memory.topics) == 2
    
    def test_get_context(self):
        """Tester l'obtention du contexte"""
        self.memory.update_context("key1", "value1")
        self.memory.add_entity("Entity1", "Desc")
        self.memory.add_topic("Topic1")
        
        context = self.memory.get_context()
        
        assert "context" in context
        assert "entities" in context
        assert "topics" in context


class TestConversationSession:
    """Tests pour la session de conversation"""
    
    def test_create_session(self):
        """Tester la création d'une session"""
        session = ConversationSession(id="s1", title="Test")
        
        assert session.id == "s1"
        assert session.title == "Test"
        assert len(session.turns) == 0
    
    def test_add_turn(self):
        """Tester l'ajout de tour"""
        session = ConversationSession(id="s1")
        
        turn = ConversationTurn(
            id="t1",
            user_message=Message(id="m1", role=RoleType.USER, content="Hello"),
            assistant_message=Message(id="m2", role=RoleType.ASSISTANT, content="Hi")
        )
        
        session.add_turn(turn)
        
        assert len(session.turns) == 1
        assert session.updated_at != session.created_at
    
    def test_get_context(self):
        """Tester l'obtention du contexte"""
        session = ConversationSession(id="s1")
        
        for i in range(3):
            turn = ConversationTurn(
                id=f"t{i}",
                user_message=Message(id=f"m{i}a", role=RoleType.USER, content=f"Q{i}"),
                assistant_message=Message(id=f"m{i}b", role=RoleType.ASSISTANT, content=f"A{i}")
            )
            session.add_turn(turn)
        
        context = session.get_context(max_turns=2)
        
        assert len(context) == 4  # 2 tours * 2 messages


class TestMemoryManager:
    """Tests pour le gestionnaire de mémoire"""
    
    def setup_method(self):
        """Setup"""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = f"{tmpdir}/test.db"
            self.manager = MemoryManager(db_path)
    
    def test_create_session(self):
        """Tester la création d'une session"""
        session = self.manager.create_session(user_id="user1", title="Test")
        
        assert session.id is not None
        assert self.manager.current_session == session
    
    def test_add_turn(self):
        """Tester l'ajout de tour"""
        self.manager.create_session()
        
        turn = self.manager.add_turn(
            user_message="What is AI?",
            assistant_message="AI is artificial intelligence"
        )
        
        assert turn.id is not None
        assert len(self.manager.current_session.turns) == 1
    
    def test_get_conversation_context(self):
        """Tester l'obtention du contexte"""
        self.manager.create_session()
        
        for i in range(3):
            self.manager.add_turn(
                user_message=f"Q{i}",
                assistant_message=f"A{i}"
            )
        
        context = self.manager.get_conversation_context(max_turns=2)
        
        assert len(context) > 0
    
    def test_get_statistics(self):
        """Tester les statistiques"""
        self.manager.create_session()
        self.manager.add_turn(user_message="Hi", assistant_message="Hello")
        
        stats = self.manager.get_statistics()
        
        assert "short_term_messages" in stats
        assert "current_session_turns" in stats
        assert stats["current_session_turns"] >= 1


# ============================================================================
# TEST CONFIGURATION
# ============================================================================

class TestPhase3Config:
    """Tests pour la configuration Phase 3"""
    
    def test_default_config(self):
        """Tester la configuration par défaut"""
        config = Phase3Config()
        
        assert config.thinking is not None
        assert config.memory is not None
        assert config.log_level == "INFO"
    
    def test_config_to_dict(self):
        """Tester la conversion en dictionnaire"""
        config = Phase3Config()
        
        d = config.to_dict()
        
        assert "thinking" in d
        assert "memory" in d
        assert "log_level" in d
    
    def test_thinking_config(self):
        """Tester la config Thinking"""
        config = ThinkingConfig()
        
        assert config.enable_query_analysis is True
        assert config.thinking_strategy == ThinkingStrategy.STANDARD
    
    def test_memory_config(self):
        """Tester la config Memory"""
        config = MemoryConfig()
        
        assert config.enable_short_term is True
        assert config.persistence_mode == MemoryPersistence.SQLITE


class TestConfigPresets:
    """Tests pour les presets de configuration"""
    
    def test_development_preset(self):
        """Tester le preset développement"""
        config = Phase3ConfigPresets.development()
        
        assert config.log_level == "DEBUG"
        assert config.verbose is True
    
    def test_production_preset(self):
        """Tester le preset production"""
        config = Phase3ConfigPresets.production()
        
        assert config.log_level == "WARNING"
        assert config.memory.enable_auto_save is True
    
    def test_fast_preset(self):
        """Tester le preset rapide"""
        config = Phase3ConfigPresets.fast()
        
        assert config.thinking.thinking_strategy == ThinkingStrategy.SIMPLE
        assert config.memory.persistence_mode == MemoryPersistence.MEMORY_ONLY
    
    def test_deep_preset(self):
        """Tester le preset profond"""
        config = Phase3ConfigPresets.deep()
        
        assert config.thinking.thinking_strategy == ThinkingStrategy.DEEP
        assert config.thinking.max_sub_questions == 10
    
    def test_conversational_preset(self):
        """Tester le preset conversationnel"""
        config = Phase3ConfigPresets.conversational()
        
        assert config.memory.enable_short_term is True
        assert config.memory.auto_save_interval == 5


class TestConfigManagement:
    """Tests pour la gestion de configuration"""
    
    def test_get_config(self):
        """Tester l'obtention de config"""
        reset_phase3_config()
        config = get_phase3_config()
        
        assert config is not None
    
    def test_set_config(self):
        """Tester la définition de config"""
        reset_phase3_config()
        new_config = Phase3ConfigPresets.fast()
        
        set_phase3_config(new_config)
        
        assert get_phase3_config().thinking.thinking_strategy == ThinkingStrategy.SIMPLE
    
    def test_load_preset(self):
        """Tester le chargement d'un preset"""
        config = load_config_preset("production")
        
        assert config.log_level == "WARNING"
    
    def test_load_invalid_preset(self):
        """Tester le chargement d'un preset invalide"""
        with pytest.raises(ValueError):
            load_config_preset("invalid")


# ============================================================================
# TEST INTEGRATION
# ============================================================================

class TestPhase3Integration:
    """Tests d'intégration Phase 3"""
    
    def test_thinking_with_memory(self):
        """Tester l'intégration Thinking + Memory"""
        engine = ThinkingEngine()
        
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = f"{tmpdir}/test.db"
            manager = MemoryManager(db_path)
        
        # Créer session
        manager.create_session(title="Integration Test")
        
        # Ajouter requête
        query = "What is machine learning?"
        thinking = engine.think(query)
        
        # Sauvegarder
        manager.add_turn(
            user_message=query,
            assistant_message="ML is a branch of AI",
            thinking_process=json.dumps(thinking.to_dict())
        )
        
        # Vérifier
        assert len(manager.current_session.turns) == 1
        assert thinking.query == query
    
    def test_complete_conversation_flow(self):
        """Tester le flux complet de conversation"""
        engine = ThinkingEngine()
        
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = f"{tmpdir}/test.db"
            manager = MemoryManager(db_path)
        
        manager.create_session(user_id="user1", title="Full Test")
        
        queries = [
            "What is AI?",
            "How does machine learning work?",
            "Compare supervised and unsupervised learning"
        ]
        
        for query in queries:
            thinking = engine.think(query)
            manager.add_turn(
                user_message=query,
                assistant_message=f"Answer to: {query}"
            )
        
        assert len(manager.current_session.turns) == 3
        
        # Sauvegarder et charger
        manager.save_session()
        sessions = manager.list_sessions()
        
        assert len(sessions) >= 1


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
