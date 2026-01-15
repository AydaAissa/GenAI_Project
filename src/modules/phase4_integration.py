"""
Phase 4 Integration Module - Coordinator for Quality & Optimization across all phases.

This module provides the main orchestrator for integrating Phase 4 (Evaluation & Optimization)
with Phases 1-3, enabling comprehensive quality assurance and performance optimization
across the entire RAG system.

Classes:
    Phase4Coordinator: Main orchestrator for Phase 4 integration
    IntegrationConfig: Configuration for Phase 4 integration settings
    IntegrationResult: Result container for integrated operations
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List
from datetime import datetime

from src.modules.evaluation import (
    EvaluationEngine,
    EvaluationResult,
    QualityScores,
)
from src.modules.optimization import (
    OptimizationEngine,
)

logger = logging.getLogger(__name__)


@dataclass
class IntegrationConfig:
    """Configuration for Phase 4 integration."""

    # Evaluation settings
    enable_evaluation: bool = True
    evaluate_documents: bool = True
    evaluate_graphs: bool = True
    evaluate_reranking: bool = True
    evaluate_conversations: bool = True

    # Optimization settings
    enable_optimization: bool = True
    enable_caching: bool = True
    enable_batch_processing: bool = True
    enable_monitoring: bool = True

    # Monitoring settings
    monitor_quality_threshold: float = 0.6
    monitor_latency_threshold_ms: float = 500
    monitor_memory_threshold_mb: float = 500
    monitor_error_threshold_pct: float = 5.0

    # Cache settings
    cache_size_mb: int = 1000
    cache_strategy: str = "lru"  # lru, lfu, fifo, ttl
    cache_ttl_seconds: Optional[int] = None

    # Batch settings
    enable_batch_queries: bool = True
    batch_size: int = 10

    # Cost tracking
    track_costs: bool = True
    default_model: str = "gpt-4"


@dataclass
class IntegrationResult:
    """Result container for Phase 4 integrated operations."""

    operation: str
    phase: str  # 1, 2, 3, or 4
    evaluation: Optional[EvaluationResult] = None
    optimization_stats: Optional[Dict[str, Any]] = None
    performance_time_ms: float = 0.0
    success: bool = True
    error_message: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        """String representation of result."""
        base = f"[{self.phase}] {self.operation}"
        if self.evaluation:
            base += f" | Quality: {self.evaluation.quality_scores.overall_score:.2f}"
        if self.optimization_stats:
            base += f" | Cache Hit: {self.optimization_stats.get('cache_hit_rate', 0):.1%}"
        base += f" | Time: {self.performance_time_ms:.1f}ms"
        if not self.success:
            base += f" | ❌ {self.error_message}"
        return base


class Phase4Coordinator:
    """
    Main orchestrator for Phase 4 integration.

    Coordinates evaluation and optimization across all phases of the RAG system.
    Provides unified interface for quality assurance and performance optimization.
    """

    def __init__(self, config: Optional[IntegrationConfig] = None):
        """
        Initialize Phase 4 coordinator.

        Args:
            config: Integration configuration. Uses default if None.
        """
        self.config = config or IntegrationConfig()
        self.eval_engine = EvaluationEngine() if config.enable_evaluation else None
        self.opt_engine = OptimizationEngine() if config.enable_optimization else None

        logger.info("Phase 4 Coordinator initialized")
        logger.debug(f"Config: {self.config}")

    # ========== PHASE 1 INTEGRATION (Document Processing) ==========

    def evaluate_document_ingestion(
        self,
        doc_path: str,
        content: str,
        chunks: List[str],
        ingestion_time_ms: float,
    ) -> IntegrationResult:
        """
        Evaluate document ingestion process.

        Args:
            doc_path: Path to document
            content: Full document content
            chunks: Generated chunks
            ingestion_time_ms: Time taken for ingestion

        Returns:
            IntegrationResult with evaluation
        """
        if not self.config.enable_evaluation:
            return IntegrationResult(
                operation="document_ingestion",
                phase="1",
                success=False,
                error_message="Evaluation disabled",
            )

        start_time = time.time()

        try:
            # Prepare response
            response = f"Ingested {len(chunks)} chunks from {doc_path}"

            # Evaluate
            eval_result = self.eval_engine.evaluate_response(
                query=f"Process document: {doc_path}",
                response=response,
                sources=[doc_path],
                execution_times={"ingestion": ingestion_time_ms / 1000},
                tokens={"input": len(content.split()), "output": len(chunks)},
            )

            # Cache document
            if self.config.enable_caching:
                self.opt_engine.cache_response(doc_path, response)

            elapsed_ms = (time.time() - start_time) * 1000

            result = IntegrationResult(
                operation="document_ingestion",
                phase="1",
                evaluation=eval_result,
                performance_time_ms=elapsed_ms,
                metadata={
                    "doc_path": doc_path,
                    "chunks_count": len(chunks),
                    "content_length": len(content),
                },
            )

            logger.info(f"Phase 1 evaluation: {result}")
            return result

        except Exception as e:
            logger.error(f"Phase 1 evaluation failed: {e}")
            return IntegrationResult(
                operation="document_ingestion",
                phase="1",
                success=False,
                error_message=str(e),
            )

    # ========== PHASE 2 INTEGRATION (Graph RAG & Reranking) ==========

    def evaluate_graph_construction(
        self,
        nodes_count: int,
        edges_count: int,
        entities_extracted: int,
        construction_time_ms: float,
    ) -> IntegrationResult:
        """
        Evaluate graph construction process.

        Args:
            nodes_count: Number of nodes in graph
            edges_count: Number of edges in graph
            entities_extracted: Number of entities extracted
            construction_time_ms: Time taken

        Returns:
            IntegrationResult with evaluation
        """
        if not self.config.enable_evaluation:
            return IntegrationResult(
                operation="graph_construction",
                phase="2",
                success=False,
                error_message="Evaluation disabled",
            )

        start_time = time.time()

        try:
            response = f"Graph: {nodes_count} nodes, {edges_count} edges, {entities_extracted} entities"

            eval_result = self.eval_engine.evaluate_response(
                query="Construct knowledge graph",
                response=response,
                sources=[],
                execution_times={"graph_construction": construction_time_ms / 1000},
                tokens={"input": entities_extracted, "output": nodes_count + edges_count},
            )

            elapsed_ms = (time.time() - start_time) * 1000

            result = IntegrationResult(
                operation="graph_construction",
                phase="2",
                evaluation=eval_result,
                performance_time_ms=elapsed_ms,
                metadata={
                    "nodes": nodes_count,
                    "edges": edges_count,
                    "entities": entities_extracted,
                },
            )

            logger.info(f"Phase 2 graph evaluation: {result}")
            return result

        except Exception as e:
            logger.error(f"Phase 2 graph evaluation failed: {e}")
            return IntegrationResult(
                operation="graph_construction",
                phase="2",
                success=False,
                error_message=str(e),
            )

    def evaluate_reranking(
        self,
        original_results: int,
        reranked_results: int,
        reranking_time_ms: float,
        relevance_scores: List[float],
    ) -> IntegrationResult:
        """
        Evaluate reranking process.

        Args:
            original_results: Original number of results
            reranked_results: Number of results after reranking
            reranking_time_ms: Time taken
            relevance_scores: Relevance scores for results

        Returns:
            IntegrationResult with evaluation
        """
        if not self.config.enable_evaluation:
            return IntegrationResult(
                operation="reranking",
                phase="2",
                success=False,
                error_message="Evaluation disabled",
            )

        start_time = time.time()

        try:
            avg_score = (
                sum(relevance_scores) / len(relevance_scores)
                if relevance_scores
                else 0
            )
            response = f"Reranked {original_results} results to {reranked_results}, avg score: {avg_score:.2f}"

            eval_result = self.eval_engine.evaluate_response(
                query="Rerank search results",
                response=response,
                sources=[],
                execution_times={"reranking": reranking_time_ms / 1000},
                tokens={"input": original_results, "output": reranked_results},
            )

            # Cache similar queries
            if self.config.enable_caching:
                for i, score in enumerate(relevance_scores):
                    self.opt_engine.cache_response(f"result_{i}", f"score_{score:.2f}")

            elapsed_ms = (time.time() - start_time) * 1000

            result = IntegrationResult(
                operation="reranking",
                phase="2",
                evaluation=eval_result,
                performance_time_ms=elapsed_ms,
                metadata={
                    "original_count": original_results,
                    "reranked_count": reranked_results,
                    "avg_relevance": avg_score,
                },
            )

            logger.info(f"Phase 2 reranking evaluation: {result}")
            return result

        except Exception as e:
            logger.error(f"Phase 2 reranking evaluation failed: {e}")
            return IntegrationResult(
                operation="reranking",
                phase="2",
                success=False,
                error_message=str(e),
            )

    # ========== PHASE 3 INTEGRATION (Conversation & Thinking) ==========

    def evaluate_query_analysis(
        self,
        query: str,
        query_type: str,
        complexity: str,
        analysis_time_ms: float,
    ) -> IntegrationResult:
        """
        Evaluate query analysis process.

        Args:
            query: Original query
            query_type: Detected query type
            complexity: Query complexity level
            analysis_time_ms: Time taken

        Returns:
            IntegrationResult with evaluation
        """
        if not self.config.enable_evaluation:
            return IntegrationResult(
                operation="query_analysis",
                phase="3",
                success=False,
                error_message="Evaluation disabled",
            )

        start_time = time.time()

        try:
            response = f"Query type: {query_type}, Complexity: {complexity}"

            # Check cache first
            if self.config.enable_caching:
                cached = self.opt_engine.check_cache(query)
                if cached:
                    logger.info(f"Cache hit for query: {query}")

            eval_result = self.eval_engine.evaluate_response(
                query=query,
                response=response,
                sources=[],
                execution_times={"query_analysis": analysis_time_ms / 1000},
                tokens={"input": len(query.split()), "output": 2},
            )

            # Cache analysis result
            if self.config.enable_caching:
                self.opt_engine.cache_response(query, response)

            elapsed_ms = (time.time() - start_time) * 1000

            result = IntegrationResult(
                operation="query_analysis",
                phase="3",
                evaluation=eval_result,
                performance_time_ms=elapsed_ms,
                metadata={
                    "query": query,
                    "type": query_type,
                    "complexity": complexity,
                },
            )

            logger.info(f"Phase 3 query analysis: {result}")
            return result

        except Exception as e:
            logger.error(f"Phase 3 query analysis failed: {e}")
            return IntegrationResult(
                operation="query_analysis",
                phase="3",
                success=False,
                error_message=str(e),
            )

    def evaluate_conversation_response(
        self,
        query: str,
        response: str,
        thinking_steps: List[str],
        response_time_ms: float,
        sources: Optional[List[str]] = None,
    ) -> IntegrationResult:
        """
        Evaluate conversational response.

        Args:
            query: User query
            response: Generated response
            thinking_steps: List of reasoning steps
            response_time_ms: Time taken
            sources: Source documents

        Returns:
            IntegrationResult with evaluation
        """
        if not self.config.enable_evaluation:
            return IntegrationResult(
                operation="conversation_response",
                phase="3",
                success=False,
                error_message="Evaluation disabled",
            )

        start_time = time.time()

        try:
            eval_result = self.eval_engine.evaluate_response(
                query=query,
                response=response,
                sources=sources or [],
                execution_times={"response_generation": response_time_ms / 1000},
                tokens={"input": len(query.split()), "output": len(response.split())},
                thinking_steps=thinking_steps,
            )

            # Cache good responses
            if (
                self.config.enable_caching
                and eval_result.quality_scores.overall_score > 0.7
            ):
                self.opt_engine.cache_response(query, response)
                self.opt_engine.add_query_to_index(query)

            elapsed_ms = (time.time() - start_time) * 1000

            result = IntegrationResult(
                operation="conversation_response",
                phase="3",
                evaluation=eval_result,
                performance_time_ms=elapsed_ms,
                metadata={
                    "thinking_steps": len(thinking_steps),
                    "response_length": len(response),
                    "quality": eval_result.quality_scores.overall_score,
                },
            )

            logger.info(f"Phase 3 conversation evaluation: {result}")
            return result

        except Exception as e:
            logger.error(f"Phase 3 conversation evaluation failed: {e}")
            return IntegrationResult(
                operation="conversation_response",
                phase="3",
                success=False,
                error_message=str(e),
            )

    # ========== PHASE 4 SPECIFIC OPERATIONS ==========

    def get_system_stats(self) -> Dict[str, Any]:
        """
        Get comprehensive system statistics.

        Returns:
            Dictionary with all system metrics
        """
        stats = {
            "timestamp": datetime.now().isoformat(),
            "evaluation": {},
            "optimization": {},
        }

        if self.eval_engine:
            eval_summary = self.eval_engine.get_summary()
            stats["evaluation"] = {
                "total_evaluations": eval_summary.get("total_evaluations", 0),
                "avg_quality": eval_summary.get("avg_quality", 0),
                "avg_latency_ms": eval_summary.get("avg_latency_ms", 0),
            }

        if self.opt_engine:
            opt_stats = self.opt_engine.get_full_stats()
            stats["optimization"] = opt_stats

        return stats

    def get_recommendations(self) -> List[str]:
        """
        Get optimization recommendations.

        Returns:
            List of actionable recommendations
        """
        if not self.opt_engine:
            return []

        recommendations = self.opt_engine.get_recommendations()
        logger.info(f"Generated {len(recommendations)} recommendations")
        return recommendations

    def reset_stats(self) -> None:
        """Reset all statistics and caches."""
        if self.eval_engine:
            self.eval_engine = EvaluationEngine()
        if self.opt_engine:
            self.opt_engine = OptimizationEngine()
        logger.info("System statistics reset")

    # ========== BATCH OPERATIONS ==========

    def evaluate_batch_queries(
        self,
        queries: List[str],
        responses: List[str],
        batch_name: str = "default",
    ) -> List[IntegrationResult]:
        """
        Evaluate multiple queries in a batch.

        Args:
            queries: List of queries
            responses: List of corresponding responses
            batch_name: Name for batch identification

        Returns:
            List of IntegrationResults
        """
        results = []
        start_time = time.time()

        logger.info(f"Starting batch evaluation: {batch_name} ({len(queries)} items)")

        for i, (query, response) in enumerate(zip(queries, responses)):
            try:
                eval_result = self.eval_engine.evaluate_response(
                    query=query,
                    response=response,
                    sources=[],
                    execution_times={"batch_item": 0.1},
                    tokens={"input": len(query.split()), "output": len(response.split())},
                )

                result = IntegrationResult(
                    operation=f"batch_evaluation_{i}",
                    phase="4",
                    evaluation=eval_result,
                    metadata={"batch": batch_name, "item_index": i},
                )

                results.append(result)

            except Exception as e:
                logger.error(f"Batch item {i} failed: {e}")
                results.append(
                    IntegrationResult(
                        operation=f"batch_evaluation_{i}",
                        phase="4",
                        success=False,
                        error_message=str(e),
                    )
                )

        elapsed_ms = (time.time() - start_time) * 1000
        logger.info(
            f"Batch evaluation complete: {len([r for r in results if r.success])}/{len(results)} passed in {elapsed_ms:.1f}ms"
        )

        return results
