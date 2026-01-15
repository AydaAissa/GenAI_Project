#!/usr/bin/env python3
"""
Phase 2: Main Execution Script

Exécute le pipeline complet Phase 2 avec les améliorations:
- T1: GraphRAG (Graphe de connaissances)
- T4: Re-ranking (Amélioration de pertinence)

Utilisation:
    python main_phase2.py                    # Mode interactif
    python main_phase2.py --demo             # Démo complète
    python main_phase2.py --build-graph file.pdf  # Construire graphe
"""

import sys
import os
import logging
from pathlib import Path
import argparse
from typing import Optional, List

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

# Import Phase 1 modules for compatibility
try:
    from src.modules.enhanced_ingestion import create_pipeline as create_phase1_pipeline
except ImportError:
    create_phase1_pipeline = None

# Import Phase 2 modules
from src.modules.graph_builder import (
    KnowledgeGraph, GraphRAGRetriever, EntityType
)
from src.modules.reranking import (
    ReRanker, RankingStrategy, RetrievalPipeline, DynamicKOptimizer
)
from src.modules.phase2_config import (
    get_phase2_config, Phase2ConfigPresets
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/phase2.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class Phase2Application:
    """Application principale pour Phase 2"""
    
    def __init__(self, config_preset: str = "development"):
        """Initialiser l'application"""
        # Charger la configuration
        if config_preset == "development":
            self.config = Phase2ConfigPresets.development()
        elif config_preset == "production":
            self.config = Phase2ConfigPresets.production()
        elif config_preset == "fast":
            self.config = Phase2ConfigPresets.fast_retrieval()
        elif config_preset == "quality":
            self.config = Phase2ConfigPresets.quality_focused()
        else:
            self.config = get_phase2_config()
        
        # Initialiser les modules
        self.graph = KnowledgeGraph()
        self.graph_retriever = GraphRAGRetriever(self.graph)
        self.reranker = ReRanker(
            strategy=RankingStrategy(self.config.reranking.ranking_strategy),
            vector_weight=self.config.reranking.vector_weight,
            rerank_weight=self.config.reranking.rerank_weight
        )
        self.retrieval_pipeline = RetrievalPipeline(
            reranker=self.reranker,
            use_graph=True,
            graph_retriever=self.graph_retriever
        )
        self.k_optimizer = DynamicKOptimizer()
        
        logger.info("=" * 70)
        logger.info("🚀 MODULAR RAG - PHASE 2: RECHERCHE AVANCÉE")
        logger.info("=" * 70)
        logger.info(f"Profil: {config_preset}")
        logger.info(f"Stratégie ranking: {self.config.reranking.ranking_strategy}")
        logger.info(f"GraphRAG depth: {self.config.graph_rag.max_graph_depth}")
    
    def build_graph_from_chunks(self, chunks: List[dict]) -> None:
        """Construire le graphe à partir de chunks"""
        logger.info(f"\n📊 Construction du graphe à partir de {len(chunks)} chunks...")
        logger.info("-" * 70)
        
        self.graph.build_from_chunks(chunks)
        
        # Afficher les stats
        stats = self.graph.get_statistics()
        logger.info(f"✓ Graphe construit:")
        logger.info(f"  Entités: {stats['total_entities']}")
        logger.info(f"  Relations: {stats['total_relationships']}")
        logger.info(f"  Types d'entités: {stats['entity_types_distribution']}")
        
        if stats['most_connected_entities']:
            logger.info(f"  Entités les plus connectées:")
            for entity_id, degree in stats['most_connected_entities'][:3]:
                entity = self.graph.entities.get(entity_id)
                if entity:
                    logger.info(f"    - {entity.name}: {degree} connexions")
    
    def search_graph(self, query: str, depth: int = 2) -> None:
        """Rechercher dans le graphe"""
        logger.info(f"\n🔍 Recherche dans le graphe: '{query}'")
        logger.info("-" * 70)
        
        # Chercher les entités
        entities = self.graph.search_entities(query)
        
        if not entities:
            logger.warning(f"Aucune entité trouvée pour: {query}")
            return
        
        logger.info(f"Entités trouvées: {len(entities)}")
        
        for i, entity in enumerate(entities[:5], 1):
            logger.info(f"\n{i}. {entity.name} (Type: {entity.type.value})")
            logger.info(f"   ID: {entity.id}")
            logger.info(f"   Chunks sources: {len(entity.source_chunks)}")
            
            # Obtenir les voisins
            neighbors = self.graph.get_neighbors(entity.id, depth=depth)
            if neighbors.get("neighbors"):
                logger.info(f"   Voisins connectés: {len(neighbors['neighbors'])}")
                for neighbor_info in neighbors["neighbors"][:2]:
                    rel = neighbor_info["relationship"]
                    neighbor = neighbor_info["entity"]
                    logger.info(f"     → {neighbor['name']} ({rel['type']})")
    
    def rerank_results(
        self,
        query: str,
        chunks: List[dict],
        vector_scores: List[float],
        strategy: str = "hybrid"
    ) -> None:
        """Re-ranker les résultats"""
        logger.info(f"\n🎯 Re-ranking: {strategy}")
        logger.info("-" * 70)
        logger.info(f"Requête: {query}")
        logger.info(f"Chunks à ranker: {len(chunks)}")
        
        # Re-ranker
        ranked = self.reranker.rerank(
            query=query,
            chunks=chunks,
            vector_scores=vector_scores,
            use_diversity=True
        )
        
        logger.info(f"\n✓ Résultats rankés:")
        for result in ranked[:5]:
            logger.info(f"\n  #{result.rank}: {result.text[:60]}...")
            logger.info(f"     Vector score: {result.vector_score:.3f}")
            if result.rerank_score:
                logger.info(f"     Rerank score: {result.rerank_score:.3f}")
            logger.info(f"     Final score: {result.final_score:.3f}")
    
    def optimize_k(self, query: str) -> int:
        """Obtenir le k optimal"""
        k = self.k_optimizer.optimize_k(query)
        logger.info(f"\n📊 K optimal pour '{query}': {k}")
        return k
    
    def pipeline_hybrid(
        self,
        query: str,
        vector_chunks: List[dict],
        vector_scores: List[float],
        graph_chunks: Optional[List[dict]] = None
    ) -> None:
        """Exécuter le pipeline hybride"""
        logger.info(f"\n🔄 Pipeline Hybride: Vecteur + Graphe + Re-ranking")
        logger.info("-" * 70)
        logger.info(f"Requête: {query}")
        
        ranked, stats = self.retrieval_pipeline.retrieve_hybrid(
            query=query,
            vector_results=vector_chunks,
            vector_scores=vector_scores,
            graph_context=graph_chunks
        )
        
        logger.info(f"✓ Résultats finaux:")
        logger.info(f"  Total: {stats['total_results']}")
        logger.info(f"  Ranked: {stats['final_ranked']}")
        
        for result in ranked[:3]:
            logger.info(f"\n  #{result.rank}: {result.text[:50]}...")
            logger.info(f"     Score final: {result.final_score:.3f}")


def demo_mode(app: Phase2Application) -> None:
    """Exécuter la démo"""
    logger.info("\n" + "=" * 70)
    logger.info("MODE DÉMO - PHASE 2")
    logger.info("=" * 70)
    
    # Créer des chunks de démonstration
    demo_chunks = [
        {
            "id": "chunk_1",
            "text": "Alice Smith is a machine learning engineer at Google. She specializes in deep learning and neural networks."
        },
        {
            "id": "chunk_2",
            "text": "Bob Johnson works at Microsoft as a senior researcher. His expertise is in natural language processing."
        },
        {
            "id": "chunk_3",
            "text": "Google is a technology giant founded in 1998. The company is known for its search engine and AI research."
        },
        {
            "id": "chunk_4",
            "text": "Machine learning is a subset of artificial intelligence that enables computers to learn from data."
        },
        {
            "id": "chunk_5",
            "text": "Deep learning uses neural networks with multiple layers to solve complex problems."
        }
    ]
    
    # Démo 1: Construire le graphe
    logger.info("\n[ÉTAPE 1] Construire le graphe")
    app.build_graph_from_chunks(demo_chunks)
    
    # Démo 2: Rechercher dans le graphe
    logger.info("\n[ÉTAPE 2] Rechercher les entités")
    app.search_graph("Alice", depth=2)
    app.search_graph("Google", depth=2)
    
    # Démo 3: Optimiser k
    logger.info("\n[ÉTAPE 3] Optimiser k")
    app.optimize_k("What is machine learning?")
    app.optimize_k("How does deep learning work and what are the applications?")
    
    # Démo 4: Re-ranker
    logger.info("\n[ÉTAPE 4] Re-ranker les résultats")
    test_chunks = [
        {"chunk_id": "c1", "text": "Machine learning is a field of AI"},
        {"chunk_id": "c2", "text": "Deep learning uses neural networks"},
        {"chunk_id": "c3", "text": "Artificial intelligence applications"}
    ]
    test_scores = [0.9, 0.7, 0.5]
    
    app.rerank_results(
        query="machine learning",
        chunks=test_chunks,
        vector_scores=test_scores,
        strategy="hybrid"
    )
    
    # Démo 5: Pipeline hybride
    logger.info("\n[ÉTAPE 5] Pipeline hybride")
    app.pipeline_hybrid(
        query="Who works in AI at Google?",
        vector_chunks=test_chunks,
        vector_scores=test_scores,
        graph_chunks=[demo_chunks[0], demo_chunks[2]]
    )
    
    logger.info("\n" + "=" * 70)
    logger.info("✅ Démo terminée avec succès!")
    logger.info("=" * 70)


def interactive_mode(app: Phase2Application) -> None:
    """Mode interactif"""
    logger.info("\n" + "=" * 70)
    logger.info("MODE INTERACTIF - PHASE 2")
    logger.info("=" * 70)
    
    while True:
        logger.info("\n" + "-" * 70)
        logger.info("Options:")
        logger.info("  1. Construire le graphe")
        logger.info("  2. Rechercher dans le graphe")
        logger.info("  3. Re-ranker des résultats")
        logger.info("  4. Optimiser k")
        logger.info("  5. Pipeline hybride")
        logger.info("  6. Quitter")
        logger.info("-" * 70)
        
        choice = input("Choisissez une option (1-6): ").strip()
        
        if choice == '1':
            # Démonstration simple
            chunks = [{
                "id": f"chunk_{i}",
                "text": f"Document chunk number {i} with some content."
            } for i in range(3)]
            app.build_graph_from_chunks(chunks)
        
        elif choice == '2':
            query = input("Entité à chercher: ").strip()
            if query:
                app.search_graph(query)
        
        elif choice == '3':
            query = input("Requête: ").strip()
            if query:
                test_chunks = [
                    {"chunk_id": "c1", "text": "Test content one"},
                    {"chunk_id": "c2", "text": "Test content two"}
                ]
                app.rerank_results(query, test_chunks, [0.9, 0.7])
        
        elif choice == '4':
            query = input("Requête: ").strip()
            if query:
                app.optimize_k(query)
        
        elif choice == '5':
            logger.info("Pipeline hybride: démo simple")
            test_chunks = [
                {"chunk_id": "c1", "text": "Sample content"}
            ]
            app.pipeline_hybrid("query", test_chunks, [0.8])
        
        elif choice == '6':
            logger.info("Au revoir! 👋")
            break
        
        else:
            logger.warning("Option invalide")


def main():
    """Fonction principale"""
    parser = argparse.ArgumentParser(
        description="Phase 2 - Recherche Avancée (GraphRAG + Re-ranking)"
    )
    parser.add_argument(
        '--demo',
        action='store_true',
        help='Exécuter la démo complète'
    )
    parser.add_argument(
        '--profile',
        choices=['development', 'production', 'fast', 'quality'],
        default='development',
        help='Profil de configuration'
    )
    parser.add_argument(
        '--interactive',
        action='store_true',
        help='Mode interactif'
    )
    
    args = parser.parse_args()
    
    # Créer l'application
    app = Phase2Application(config_preset=args.profile)
    
    try:
        if args.demo:
            demo_mode(app)
        elif args.interactive:
            interactive_mode(app)
        else:
            # Mode démo par défaut
            demo_mode(app)
    
    except KeyboardInterrupt:
        logger.info("\n\n⏹️ Arrêt par l'utilisateur")
    except Exception as e:
        logger.error(f"\n❌ Erreur: {e}", exc_info=True)
    
    logger.info("\n" + "=" * 70)
    logger.info("Terminé")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
