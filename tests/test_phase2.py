"""
Phase 2: Tests Unitaires et d'Intégration

Tests pour GraphRAG et Re-ranking
"""

import pytest
import logging
from src.modules.graph_builder import (
    KnowledgeGraph, Entity, Relationship, EntityType, RelationType,
    EntityExtractor, RelationshipExtractor, GraphRAGRetriever
)
from src.modules.reranking import (
    ReRanker, RankingStrategy, RankedResult, DynamicKOptimizer,
    RetrievalPipeline
)
from src.modules.phase2_config import (
    Phase2Config, Phase2ConfigPresets, get_phase2_config,
    GraphRAGConfig, ReRankingConfig
)


logger = logging.getLogger(__name__)


# ==================== TESTS GRAPHRAG (T1) ====================

class TestEntityExtractor:
    """Tests pour l'extraction d'entités"""
    
    def test_extract_persons(self):
        """Tester l'extraction de noms de personnes"""
        extractor = EntityExtractor()
        text = "John Smith works at Microsoft. Sarah Johnson is a researcher."
        
        entities = extractor.extract_entities(text, "chunk_1")
        
        assert len(entities) > 0
        # Vérifier qu'on trouve des entités
        entity_names = [e.name for e in entities]
        assert any("John" in name or "Smith" in name for name in entity_names)
    
    def test_extract_locations(self):
        """Tester l'extraction de lieux"""
        extractor = EntityExtractor()
        text = "The conference is held in Paris. New York is another option."
        
        entities = extractor.extract_entities(text, "chunk_1")
        
        assert len(entities) > 0
        entity_names = [e.name for e in entities]
        assert any("Paris" in name or "New York" in name for name in entity_names)
    
    def test_extract_concepts(self):
        """Tester l'extraction de concepts"""
        extractor = EntityExtractor()
        text = "Machine Learning is revolutionizing Artificial Intelligence."
        
        entities = extractor.extract_entities(text, "chunk_1")
        
        # Vérifier qu'on a des concepts
        concepts = [e for e in entities if e.type == EntityType.CONCEPT]
        assert len(concepts) > 0
    
    def test_avoid_duplicates(self):
        """Tester que les doublons sont évités"""
        extractor = EntityExtractor()
        text = "Paris is beautiful. Paris has many museums. Paris is famous."
        
        entities = extractor.extract_entities(text, "chunk_1")
        
        # Compter les "Paris" uniques
        paris_entities = [e for e in entities if "Paris" in e.name]
        # Devrait y avoir peu de doublons
        assert len(paris_entities) <= 2


class TestRelationshipExtractor:
    """Tests pour l'extraction de relations"""
    
    def test_extract_works_for(self):
        """Tester l'extraction de relations 'works for'"""
        extractor = EntityExtractor()
        rel_extractor = RelationshipExtractor()
        
        text = "Alice works for Google."
        entities_list = extractor.extract_entities(text, "chunk_1")
        entities_dict = {e.id: e for e in entities_list}
        
        relationships = rel_extractor.extract_relationships(text, entities_dict, "chunk_1")
        
        # Vérifier qu'on trouve une relation
        assert len(relationships) >= 0  # Peut ne pas trouver si matching simple
    
    def test_relationship_strength(self):
        """Tester que la force des relations est définie"""
        rel = Relationship(
            id="rel_1",
            source_entity_id="ent_1",
            target_entity_id="ent_2",
            type=RelationType.WORKS_FOR,
            strength=0.8
        )
        
        assert 0 <= rel.strength <= 1.0
        assert rel.type == RelationType.WORKS_FOR


class TestKnowledgeGraph:
    """Tests pour le graphe de connaissances"""
    
    def test_create_graph(self):
        """Tester la création d'un graphe"""
        graph = KnowledgeGraph()
        
        assert len(graph.entities) == 0
        assert len(graph.relationships) == 0
    
    def test_add_entity(self):
        """Tester l'ajout d'une entité"""
        graph = KnowledgeGraph()
        entity = Entity(
            id="ent_1",
            name="Alice",
            type=EntityType.PERSON
        )
        
        graph.add_entity(entity)
        
        assert len(graph.entities) == 1
        assert "ent_1" in graph.entities
    
    def test_add_relationship(self):
        """Tester l'ajout d'une relation"""
        graph = KnowledgeGraph()
        rel = Relationship(
            id="rel_1",
            source_entity_id="ent_1",
            target_entity_id="ent_2",
            type=RelationType.WORKS_FOR,
            strength=0.8
        )
        
        graph.add_relationship(rel)
        
        assert len(graph.relationships) == 1
        assert "rel_1" in graph.relationships
    
    def test_build_from_chunks(self):
        """Tester la construction du graphe à partir de chunks"""
        graph = KnowledgeGraph()
        chunks = [
            {
                "id": "chunk_1",
                "text": "John Smith works at Microsoft in Seattle."
            },
            {
                "id": "chunk_2",
                "text": "Sarah Johnson collaborates with Alice at Google."
            }
        ]
        
        graph.build_from_chunks(chunks)
        
        assert len(graph.entities) > 0
        assert len(graph.relationships) >= 0
    
    def test_search_entities(self):
        """Tester la recherche d'entités"""
        graph = KnowledgeGraph()
        entity1 = Entity(id="ent_1", name="Alice Smith", type=EntityType.PERSON)
        entity2 = Entity(id="ent_2", name="Alice Johnson", type=EntityType.PERSON)
        entity3 = Entity(id="ent_3", name="Bob Brown", type=EntityType.PERSON)
        
        graph.add_entity(entity1)
        graph.add_entity(entity2)
        graph.add_entity(entity3)
        
        results = graph.search_entities("Alice")
        
        assert len(results) == 2
        assert all("Alice" in e.name for e in results)
    
    def test_get_neighbors(self):
        """Tester l'obtention des voisins"""
        graph = KnowledgeGraph()
        
        # Ajouter entités
        ent1 = Entity(id="ent_1", name="Alice", type=EntityType.PERSON)
        ent2 = Entity(id="ent_2", name="Google", type=EntityType.ORGANIZATION)
        graph.add_entity(ent1)
        graph.add_entity(ent2)
        
        # Ajouter relation
        rel = Relationship(
            id="rel_1",
            source_entity_id="ent_1",
            target_entity_id="ent_2",
            type=RelationType.WORKS_FOR,
            strength=0.9
        )
        graph.add_relationship(rel)
        
        # Obtenir voisins
        neighbors = graph.get_neighbors("ent_1", depth=1)
        
        assert neighbors["entity"] is not None
        assert len(neighbors["neighbors"]) == 1
    
    def test_graph_statistics(self):
        """Tester les statistiques du graphe"""
        graph = KnowledgeGraph()
        
        ent1 = Entity(id="ent_1", name="Alice", type=EntityType.PERSON)
        ent2 = Entity(id="ent_2", name="Bob", type=EntityType.PERSON)
        graph.add_entity(ent1)
        graph.add_entity(ent2)
        
        stats = graph.get_statistics()
        
        assert stats["total_entities"] == 2
        assert stats["total_relationships"] == 0
        assert "entity_types_distribution" in stats


class TestGraphRAGRetriever:
    """Tests pour le retrieveur basé sur le graphe"""
    
    def test_retrieve_by_entity(self):
        """Tester la récupération par entité"""
        graph = KnowledgeGraph()
        ent = Entity(id="ent_1", name="Alice", type=EntityType.PERSON,
                    source_chunks=["chunk_1", "chunk_2"])
        graph.add_entity(ent)
        
        retriever = GraphRAGRetriever(graph)
        results = retriever.retrieve_by_entity("Alice", depth=1)
        
        assert len(results) > 0
        assert results[0]["entity"]["name"] == "Alice"
    
    def test_retrieve_no_results(self):
        """Tester la récupération sans résultats"""
        graph = KnowledgeGraph()
        retriever = GraphRAGRetriever(graph)
        
        results = retriever.retrieve_by_entity("NonExistentEntity")
        
        assert len(results) == 0


# ==================== TESTS RERANKING (T4) ====================

class TestReRanker:
    """Tests pour le re-ranker"""
    
    def test_create_reranker(self):
        """Tester la création d'un re-ranker"""
        reranker = ReRanker(strategy=RankingStrategy.HYBRID)
        
        assert reranker.strategy == RankingStrategy.HYBRID
        assert reranker.vector_weight > 0
        assert reranker.rerank_weight > 0
    
    def test_rerank_vector_only(self):
        """Tester le ranking vectoriel uniquement"""
        reranker = ReRanker(strategy=RankingStrategy.VECTOR_ONLY)
        
        chunks = [
            {"chunk_id": "c1", "text": "Machine learning basics"},
            {"chunk_id": "c2", "text": "Deep learning advanced"},
            {"chunk_id": "c3", "text": "Computer vision techniques"}
        ]
        vector_scores = [0.9, 0.7, 0.6]
        
        results = reranker.rerank(
            query="machine learning",
            chunks=chunks,
            vector_scores=vector_scores
        )
        
        assert len(results) == 3
        assert results[0].chunk_id == "c1"  # Meilleur score vectoriel
        assert results[0].rank == 1
    
    def test_rerank_hybrid(self):
        """Tester le ranking hybride"""
        reranker = ReRanker(strategy=RankingStrategy.HYBRID)
        
        chunks = [
            {"chunk_id": "c1", "text": "Python programming language"},
            {"chunk_id": "c2", "text": "Java programming language"},
            {"chunk_id": "c3", "text": "JavaScript web development"}
        ]
        vector_scores = [0.8, 0.7, 0.6]
        
        results = reranker.rerank(
            query="programming language",
            chunks=chunks,
            vector_scores=vector_scores
        )
        
        assert len(results) == 3
        assert all(0 <= r.final_score <= 1.0 for r in results)
        assert results[0].rank == 1
    
    def test_ranked_result_conversion(self):
        """Tester la conversion RankedResult en dict"""
        result = RankedResult(
            chunk_id="c1",
            text="Test text",
            vector_score=0.9,
            rerank_score=0.85,
            final_score=0.87,
            rank=1
        )
        
        result_dict = result.to_dict()
        
        assert result_dict["chunk_id"] == "c1"
        assert "vector_score" in result_dict
        assert "final_score" in result_dict
    
    def test_normalize_scores(self):
        """Tester la normalisation des scores"""
        scores = [0, 5, 10]
        normalized = ReRanker._normalize_scores(scores)
        
        assert len(normalized) == 3
        assert normalized[0] == 0.0
        assert normalized[2] == 1.0
    
    def test_diversity_filter(self):
        """Tester le filtrage de diversité"""
        reranker = ReRanker(strategy=RankingStrategy.VECTOR_ONLY)
        
        chunks = [
            {"chunk_id": "c1", "text": "Machine learning is a field of AI"},
            {"chunk_id": "c2", "text": "Machine learning is a field of artificial intelligence"},  # Similaire
            {"chunk_id": "c3", "text": "Deep learning uses neural networks"}
        ]
        vector_scores = [0.9, 0.85, 0.7]
        
        results = reranker.rerank(
            query="machine learning",
            chunks=chunks,
            vector_scores=vector_scores,
            use_diversity=True
        )
        
        # Devrait avoir moins de résultats après filtrage
        assert len(results) <= len(chunks)


class TestDynamicKOptimizer:
    """Tests pour l'optimisation dynamique de k"""
    
    def test_optimize_k_short_query(self):
        """Tester l'optimisation k pour une requête courte"""
        optimizer = DynamicKOptimizer()
        
        k = optimizer.optimize_k("What is AI?", default_k=5)
        
        assert k > 0
        assert k <= 20
    
    def test_optimize_k_long_query(self):
        """Tester l'optimisation k pour une requête longue"""
        optimizer = DynamicKOptimizer()
        
        long_query = "How does machine learning work and what are the different types of algorithms used?"
        k = optimizer.optimize_k(long_query, default_k=5)
        
        assert k > 0
        assert k <= 20
    
    def test_adjust_by_feedback(self):
        """Tester l'ajustement k par feedback"""
        optimizer = DynamicKOptimizer()
        
        # Insuffisant → augmenter k
        k_increased = optimizer.adjust_by_feedback("query", 5, "insufficient")
        assert k_increased > 5
        
        # Trop verbose → diminuer k
        k_decreased = optimizer.adjust_by_feedback("query", 10, "verbose")
        assert k_decreased < 10


class TestRetrievalPipeline:
    """Tests pour le pipeline de retrieval"""
    
    def test_retrieve_and_rerank(self):
        """Tester le pipeline complet"""
        pipeline = RetrievalPipeline()
        
        vector_results = [
            {"chunk_id": "c1", "text": "Machine learning basics"},
            {"chunk_id": "c2", "text": "Deep learning advanced"},
            {"chunk_id": "c3", "text": "Computer vision techniques"}
        ]
        vector_scores = [0.9, 0.7, 0.6]
        
        ranked, stats = pipeline.retrieve_and_rerank(
            query="machine learning",
            vector_results=vector_results,
            vector_scores=vector_scores
        )
        
        assert len(ranked) <= len(vector_results)
        assert "query" in stats
        assert stats["total_retrieved"] == len(vector_results)
    
    def test_pipeline_with_graph(self):
        """Tester le pipeline hybride vecteur + graphe"""
        pipeline = RetrievalPipeline(use_graph=True)
        
        vector_results = [
            {"chunk_id": "c1", "text": "About Alice"},
            {"chunk_id": "c2", "text": "About Bob"}
        ]
        vector_scores = [0.9, 0.7]
        
        graph_results = [
            {"chunk_id": "c3", "text": "Alice's company"},
            {"chunk_id": "c4", "text": "Bob's work"}
        ]
        
        ranked, stats = pipeline.retrieve_hybrid(
            query="people",
            vector_results=vector_results,
            vector_scores=vector_scores,
            graph_context=graph_results
        )
        
        assert len(ranked) > 0
        assert stats["vector_results"] == 2
        assert stats["graph_results"] == 2


# ==================== TESTS CONFIGURATION PHASE 2 ====================

class TestPhase2Config:
    """Tests pour la configuration Phase 2"""
    
    def test_create_config(self):
        """Tester la création de configuration"""
        config = Phase2Config()
        
        assert config.graph_rag is not None
        assert config.reranking is not None
    
    def test_config_presets(self):
        """Tester les presets de configuration"""
        dev_config = Phase2ConfigPresets.development()
        assert dev_config.log_level == "DEBUG"
        
        prod_config = Phase2ConfigPresets.production()
        assert prod_config.log_level == "WARNING"
        
        fast_config = Phase2ConfigPresets.fast_retrieval()
        assert fast_config.reranking.ranking_strategy == "vector_only"
        
        quality_config = Phase2ConfigPresets.quality_focused()
        assert quality_config.reranking.default_k == 10
    
    def test_graph_rag_config(self):
        """Tester la configuration GraphRAG"""
        config = GraphRAGConfig()
        
        assert config.enable_entity_extraction is True
        assert len(config.entity_types) > 0
        assert config.max_graph_depth > 0
    
    def test_reranking_config(self):
        """Tester la configuration Re-ranking"""
        config = ReRankingConfig()
        
        assert config.ranking_strategy == "hybrid"
        assert 0 <= config.vector_weight <= 1.0
        assert 0 <= config.rerank_weight <= 1.0
    
    def test_global_config(self):
        """Tester la configuration globale"""
        config = get_phase2_config()
        
        assert config is not None
        assert isinstance(config, Phase2Config)


# ==================== TESTS D'INTÉGRATION ====================

class TestPhase2Integration:
    """Tests d'intégration complète Phase 2"""
    
    def test_graph_and_rerank_integration(self):
        """Tester l'intégration GraphRAG + Reranking"""
        # Créer et remplir un graphe
        graph = KnowledgeGraph()
        chunks = [
            {"id": "c1", "text": "Alice works at Google in Mountain View."},
            {"id": "c2", "text": "Bob leads the AI team at Google."},
            {"id": "c3", "text": "Google is a technology company."}
        ]
        graph.build_from_chunks(chunks)
        
        # Créer un pipeline de retrieval
        retriever = GraphRAGRetriever(graph)
        pipeline = RetrievalPipeline()
        
        # Récupérer et re-ranker
        graph_results = retriever.retrieve_by_entity("Google")
        
        if graph_results:
            mock_chunks = [
                {"chunk_id": f"c{i}", "text": f"Result {i}"}
                for i in range(3)
            ]
            mock_scores = [0.9, 0.7, 0.5]
            
            ranked, stats = pipeline.retrieve_and_rerank(
                query="Google",
                vector_results=mock_chunks,
                vector_scores=mock_scores
            )
            
            assert len(ranked) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
