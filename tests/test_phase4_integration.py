"""
Integration tests for Phase 4 with Phases 1-3.

Tests the complete integration of evaluation and optimization across all system phases.
"""

import pytest
import sys
from pathlib import Path
from typing import List

# Add src to path
src_path = Path(__file__).parent.parent / "src"
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

from modules.evaluation import EvaluationEngine, QualityScores
from modules.optimization import OptimizationEngine
from modules.phase4_integration import Phase4Coordinator, IntegrationConfig, IntegrationResult


class TestPhase4IntegrationWithPhase1:
    """Tests for Phase 4 integration with Phase 1 (Document Processing)."""

    @pytest.fixture
    def coordinator(self):
        """Create Phase4Coordinator instance."""
        config = IntegrationConfig(
            enable_evaluation=True,
            enable_optimization=True,
            enable_caching=True,
            cache_size_mb=100,
        )
        return Phase4Coordinator(config=config)

    def test_evaluate_document_ingestion(self, coordinator):
        """Test evaluating document ingestion."""
        result = coordinator.evaluate_document_ingestion(
            doc_path="test.pdf",
            content="This is a test document with multiple paragraphs. " * 10,
            chunks=[f"Chunk {i}" for i in range(5)],
            ingestion_time_ms=100,
        )

        assert result.success
        assert result.phase == "1"
        assert result.operation == "document_ingestion"
        assert result.evaluation is not None
        assert result.evaluation.quality_scores.overall_score >= 0.0
        assert result.evaluation.quality_scores.overall_score <= 1.0
        assert result.metadata["chunks_count"] == 5

    def test_document_caching(self, coordinator):
        """Test document caching after ingestion."""
        result = coordinator.evaluate_document_ingestion(
            doc_path="test.pdf",
            content="Test content",
            chunks=["Chunk 1"],
            ingestion_time_ms=50,
        )

        assert result.success
        # Document should be cached
        cached = coordinator.opt_engine.check_cache("test.pdf")
        assert cached is not None


class TestPhase4IntegrationWithPhase2:
    """Tests for Phase 4 integration with Phase 2 (Graph & Reranking)."""

    @pytest.fixture
    def coordinator(self):
        """Create Phase4Coordinator instance."""
        config = IntegrationConfig(
            enable_evaluation=True,
            enable_optimization=True,
        )
        return Phase4Coordinator(config=config)

    def test_evaluate_graph_construction(self, coordinator):
        """Test evaluating graph construction."""
        result = coordinator.evaluate_graph_construction(
            nodes_count=50,
            edges_count=100,
            entities_extracted=30,
            construction_time_ms=200,
        )

        assert result.success
        assert result.phase == "2"
        assert result.operation == "graph_construction"
        assert result.evaluation is not None
        assert result.metadata["nodes"] == 50
        assert result.metadata["edges"] == 100

    def test_evaluate_reranking(self, coordinator):
        """Test evaluating reranking process."""
        relevance_scores = [0.95, 0.87, 0.76, 0.65, 0.54]
        
        result = coordinator.evaluate_reranking(
            original_results=100,
            reranked_results=5,
            reranking_time_ms=150,
            relevance_scores=relevance_scores,
        )

        assert result.success
        assert result.phase == "2"
        assert result.operation == "reranking"
        assert result.metadata["original_count"] == 100
        assert result.metadata["reranked_count"] == 5
        assert result.metadata["avg_relevance"] == pytest.approx(0.754, abs=0.01)

    def test_reranking_caching(self, coordinator):
        """Test caching of reranking results."""
        result = coordinator.evaluate_reranking(
            original_results=50,
            reranked_results=5,
            reranking_time_ms=100,
            relevance_scores=[0.9, 0.8, 0.7, 0.6, 0.5],
        )

        assert result.success
        # Results should be cached
        assert coordinator.opt_engine.cache_manager.get_stats()["items_cached"] > 0


class TestPhase4IntegrationWithPhase3:
    """Tests for Phase 4 integration with Phase 3 (Conversation)."""

    @pytest.fixture
    def coordinator(self):
        """Create Phase4Coordinator instance."""
        config = IntegrationConfig(
            enable_evaluation=True,
            enable_optimization=True,
            enable_caching=True,
        )
        return Phase4Coordinator(config=config)

    def test_evaluate_query_analysis(self, coordinator):
        """Test evaluating query analysis."""
        result = coordinator.evaluate_query_analysis(
            query="What is the capital of France?",
            query_type="FACTUAL",
            complexity="SIMPLE",
            analysis_time_ms=50,
        )

        assert result.success
        assert result.phase == "3"
        assert result.operation == "query_analysis"
        assert result.metadata["type"] == "FACTUAL"
        assert result.metadata["complexity"] == "SIMPLE"

    def test_evaluate_conversation_response(self, coordinator):
        """Test evaluating conversational response."""
        thinking_steps = [
            "Identify question type",
            "Search relevant documents",
            "Extract answer",
            "Verify consistency",
        ]
        
        result = coordinator.evaluate_conversation_response(
            query="Explain quantum computing",
            response="Quantum computing uses quantum bits (qubits) to process information...",
            thinking_steps=thinking_steps,
            response_time_ms=500,
            sources=["quantum_doc1.pdf", "quantum_doc2.pdf"],
        )

        assert result.success
        assert result.phase == "3"
        assert result.operation == "conversation_response"
        assert result.metadata["thinking_steps"] == 4
        assert len(result.metadata["response_length"]) > 0
        assert result.metadata["quality"] >= 0.0

    def test_quality_based_caching(self, coordinator):
        """Test that high-quality responses are cached."""
        result = coordinator.evaluate_conversation_response(
            query="What is AI?",
            response="Artificial Intelligence (AI) is the simulation of human intelligence by machines.",
            thinking_steps=["Analyze question", "Generate response"],
            response_time_ms=300,
        )

        assert result.success
        # High-quality response should be cached
        if result.metadata["quality"] > 0.7:
            cached = coordinator.opt_engine.check_cache("What is AI?")
            assert cached is not None


class TestPhase4CoreFunctionality:
    """Tests for Phase 4 core evaluation and optimization."""

    @pytest.fixture
    def coordinator(self):
        """Create Phase4Coordinator instance."""
        config = IntegrationConfig()
        return Phase4Coordinator(config=config)

    def test_system_stats(self, coordinator):
        """Test getting system statistics."""
        # Run some evaluations
        coordinator.eval_engine.evaluate_response(
            query="Test query",
            response="Test response",
            sources=[],
            execution_times={},
            tokens={"input": 2, "output": 2},
        )

        stats = coordinator.get_system_stats()

        assert "timestamp" in stats
        assert "evaluation" in stats
        assert "optimization" in stats

    def test_recommendations(self, coordinator):
        """Test getting recommendations."""
        recommendations = coordinator.get_recommendations()

        assert isinstance(recommendations, list)
        # May be empty if system is optimized, but should be a list
        assert all(isinstance(r, str) for r in recommendations)

    def test_batch_evaluation(self, coordinator):
        """Test batch evaluation."""
        queries = ["Query 1", "Query 2", "Query 3"]
        responses = ["Response 1", "Response 2", "Response 3"]

        results = coordinator.evaluate_batch_queries(
            queries=queries,
            responses=responses,
            batch_name="test_batch",
        )

        assert len(results) == 3
        assert all(isinstance(r, IntegrationResult) for r in results)
        assert sum(1 for r in results if r.success) > 0

    def test_quality_scoring_range(self, coordinator):
        """Test that quality scores are in valid range."""
        result = coordinator.eval_engine.evaluate_response(
            query="Test",
            response="Test response",
            sources=[],
            execution_times={},
            tokens={"input": 1, "output": 2},
        )

        scores = result.quality_scores
        
        # All scores should be between 0 and 1
        assert 0 <= scores.overall_score <= 1
        assert 0 <= scores.response_quality <= 1
        assert 0 <= scores.relevance <= 1
        assert 0 <= scores.coherence <= 1
        assert 0 <= scores.completeness <= 1
        assert 0 <= scores.fluency <= 1

    def test_cache_hit_tracking(self, coordinator):
        """Test cache hit tracking."""
        query = "Will this be cached?"
        response = "Yes, this will be cached."

        # First evaluation
        result1 = coordinator.evaluate_conversation_response(
            query=query,
            response=response,
            thinking_steps=[],
            response_time_ms=100,
        )

        # Second evaluation (should hit cache)
        result2 = coordinator.evaluate_conversation_response(
            query=query,
            response=response,
            thinking_steps=[],
            response_time_ms=100,
        )

        assert result1.success
        assert result2.success

    def test_performance_under_load(self, coordinator):
        """Test system performance with multiple evaluations."""
        import time

        start_time = time.time()
        
        for i in range(10):
            coordinator.eval_engine.evaluate_response(
                query=f"Query {i}",
                response=f"Response {i}",
                sources=[],
                execution_times={},
                tokens={"input": 2, "output": 2},
            )
        
        elapsed = time.time() - start_time
        
        # Should complete 10 evaluations in reasonable time
        assert elapsed < 10.0  # Less than 10 seconds for 10 evaluations
        assert elapsed > 0.1   # More than 100ms


class TestIntegrationResultContainer:
    """Tests for IntegrationResult data container."""

    def test_integration_result_success(self):
        """Test successful integration result."""
        result = IntegrationResult(
            operation="test",
            phase="1",
            success=True,
        )

        assert result.success
        assert result.operation == "test"
        assert result.phase == "1"
        assert result.error_message is None

    def test_integration_result_failure(self):
        """Test failed integration result."""
        result = IntegrationResult(
            operation="test",
            phase="1",
            success=False,
            error_message="Test error",
        )

        assert not result.success
        assert result.error_message == "Test error"

    def test_integration_result_string_representation(self):
        """Test string representation of result."""
        result = IntegrationResult(
            operation="test",
            phase="2",
            success=True,
        )

        result_str = str(result)
        assert "[2]" in result_str
        assert "test" in result_str


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
