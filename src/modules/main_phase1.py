#!/usr/bin/env python3
"""
Phase 1: Main Execution Script

Exécute le pipeline complet Modular RAG Version 2 avec les améliorations Phase 1:
- T2: Advanced PDF Parsing
- T3: Optimized Chunking
- T8: Complete History Tracking

Utilisation:
    python main_phase1.py                    # Mode interactif
    python main_phase1.py --document doc.pdf # Traiter un document spécifique
    python main_phase1.py --demo             # Exécuter démo
"""

import sys
import os
import logging
from pathlib import Path
from datetime import datetime
import argparse
from typing import Optional, List

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

# Import Phase 1 modules
from enhanced_ingestion import create_pipeline
from history import HistoryManager, FeedbackType
from phase1_config import get_phase1_config
from chunking_advanced import AdvancedTextChunker

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/phase1.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class Phase1Application:
    """Application principale pour Phase 1"""
    
    def __init__(self):
        """Initialiser l'application"""
        self.config = get_phase1_config()
        self.history_manager = HistoryManager()
        self.pipeline = create_pipeline(history_manager=self.history_manager)
        self.session_id = None
        
        logger.info("=" * 70)
        logger.info("🚀 MODULAR RAG - PHASE 1: FONDATIONS")
        logger.info("=" * 70)
        logger.info(f"Configuration:")
        logger.info(f"  PDF Parser: {self.config.pdf_parsing.parser_engine}")
        logger.info(f"  Chunking Strategy: {self.config.chunking.strategy}")
        logger.info(f"  Chunk Size: {self.config.chunking.chunk_size}")
        logger.info(f"  History Enabled: {self.config.history.enable_history}")
    
    def start_session(self, user_id: Optional[str] = None) -> str:
        """Démarrer une session"""
        self.session_id = self.history_manager.start_session(user_id=user_id)
        logger.info(f"✓ Session démarrée: {self.session_id}")
        return self.session_id
    
    def process_single_document(self, file_path: str) -> None:
        """Traiter un seul document"""
        logger.info(f"\n📄 Traitement du document: {file_path}")
        logger.info("-" * 70)
        
        try:
            chunks, stats = self.pipeline.process_document(
                file_path=file_path,
                session_id=self.session_id
            )
            
            # Afficher résultats
            self._display_stats(stats)
            self._display_chunks(chunks[:3])  # Premiers 3 chunks
            
        except Exception as e:
            logger.error(f"❌ Erreur lors du traitement: {e}")
    
    def process_multiple_documents(self, file_paths: List[str]) -> None:
        """Traiter plusieurs documents"""
        logger.info(f"\n📚 Traitement de {len(file_paths)} documents")
        logger.info("-" * 70)
        
        try:
            chunks, stats = self.pipeline.process_multiple_documents(
                file_paths=file_paths,
                session_id=self.session_id
            )
            
            # Afficher résultats
            logger.info(f"\n✓ Traitement terminé:")
            logger.info(f"  Documents réussis: {stats['successful']}")
            logger.info(f"  Documents échoués: {stats['failed']}")
            logger.info(f"  Total chunks: {stats['total_chunks']}")
            
            # Détails par document
            for doc_stats in stats['documents']:
                logger.info(f"\n  📄 {doc_stats['file_path']}")
                logger.info(f"     Chunks: {doc_stats['total_chunks']}")
                logger.info(f"     Avg length: {doc_stats['avg_length']:.0f}")
        
        except Exception as e:
            logger.error(f"❌ Erreur lors du traitement: {e}")
    
    def display_history(self) -> None:
        """Afficher l'historique de la session"""
        if not self.session_id:
            logger.warning("Aucune session active")
            return
        
        logger.info(f"\n📜 Historique de session: {self.session_id}")
        logger.info("-" * 70)
        
        history = self.history_manager.get_session_history(self.session_id)
        
        for i, result in enumerate(history, 1):
            logger.info(f"\n{i}. Événement: {result.query[:50]}...")
            logger.info(f"   ID: {result.query_id}")
            logger.info(f"   Timestamp: {result.timestamp}")
            logger.info(f"   Réponse: {result.response[:50]}...")
            logger.info(f"   Feedback: {result.feedback}")
    
    def display_statistics(self) -> None:
        """Afficher les statistiques de la session"""
        if not self.session_id:
            logger.warning("Aucune session active")
            return
        
        logger.info(f"\n📊 Statistiques de session")
        logger.info("-" * 70)
        
        stats = self.history_manager.get_statistics(self.session_id)
        
        logger.info(f"Total requêtes: {stats['total_queries']}")
        logger.info(f"Temps moyen: {stats['avg_processing_time']:.2f}s")
        logger.info(f"Temps min: {stats['min_processing_time']:.2f}s")
        logger.info(f"Temps max: {stats['max_processing_time']:.2f}s")
        logger.info(f"Contexte récupéré (avg): {stats['avg_context_retrieved']:.1f}")
        
        if stats['feedback_distribution']:
            logger.info(f"Feedback distribution:")
            for feedback_type, count in stats['feedback_distribution'].items():
                logger.info(f"  {feedback_type}: {count}")
    
    def add_test_query(self, query: str, response: str) -> None:
        """Ajouter une requête de test à l'historique"""
        result = self.history_manager.log_query(
            query=query,
            response=response,
            sources=[{"text": "Source de test", "page": 1}],
            processing_time=0.5,
            model_used="phase1-demo",
            embedding_model="all-MiniLM"
        )
        logger.info(f"✓ Requête enregistrée: {result.query_id}")
        return result
    
    def end_session(self) -> None:
        """Terminer la session"""
        if self.session_id:
            self.history_manager.end_session(self.session_id)
            logger.info(f"✓ Session fermée: {self.session_id}")
    
    @staticmethod
    def _display_stats(stats: dict) -> None:
        """Afficher les statistiques de chunking"""
        logger.info(f"\n✓ Résultats:")
        logger.info(f"  Fichier: {stats.get('file_path', 'N/A')}")
        logger.info(f"  Type: {stats.get('document_type', 'N/A')}")
        logger.info(f"  Pages: {stats.get('total_pages', 'N/A')}")
        logger.info(f"  Chunks créés: {stats['total_chunks']}")
        logger.info(f"  Taille moyenne: {stats['avg_length']:.0f} caractères")
        logger.info(f"  Min/Max: {stats['min_length']}/{stats['max_length']}")
    
    @staticmethod
    def _display_chunks(chunks: list) -> None:
        """Afficher les premiers chunks"""
        logger.info(f"\n📑 Aperçu des chunks (premiers {len(chunks)}):")
        
        for i, chunk in enumerate(chunks, 1):
            logger.info(f"\n  Chunk {i} (ID: {chunk.chunk_id})")
            logger.info(f"    Source: {chunk.source_document}")
            logger.info(f"    Page: {chunk.page_number}")
            logger.info(f"    Section: {chunk.section_title or 'N/A'}")
            logger.info(f"    Texte: {chunk.text[:80]}...")
            logger.info(f"    Taille: {len(chunk.text)} caractères")


def run_interactive_mode(app: Phase1Application) -> None:
    """Mode interactif"""
    logger.info("\n" + "=" * 70)
    logger.info("MODE INTERACTIF - PHASE 1")
    logger.info("=" * 70)
    
    app.start_session(user_id="interactive_user")
    
    while True:
        logger.info("\n" + "-" * 70)
        logger.info("Options:")
        logger.info("  1. Traiter un document")
        logger.info("  2. Traiter plusieurs documents")
        logger.info("  3. Voir l'historique")
        logger.info("  4. Voir les statistiques")
        logger.info("  5. Ajouter une requête test")
        logger.info("  6. Quitter")
        logger.info("-" * 70)
        
        choice = input("Choisissez une option (1-6): ").strip()
        
        if choice == '1':
            file_path = input("Chemin du document: ").strip()
            if os.path.exists(file_path):
                app.process_single_document(file_path)
            else:
                logger.warning(f"❌ Fichier non trouvé: {file_path}")
        
        elif choice == '2':
            files = input("Chemins (séparés par ;): ").strip().split(';')
            files = [f.strip() for f in files if f.strip()]
            app.process_multiple_documents(files)
        
        elif choice == '3':
            app.display_history()
        
        elif choice == '4':
            app.display_statistics()
        
        elif choice == '5':
            query = input("Requête: ").strip()
            response = input("Réponse: ").strip()
            app.add_test_query(query, response)
        
        elif choice == '6':
            logger.info("👋 Au revoir!")
            app.end_session()
            break
        
        else:
            logger.warning("❌ Option invalide")


def run_demo_mode(app: Phase1Application) -> None:
    """Mode démo avec exemples"""
    logger.info("\n" + "=" * 70)
    logger.info("MODE DÉMO - PHASE 1")
    logger.info("=" * 70)
    
    app.start_session(user_id="demo_user")
    
    # Démo 1: Traiter document test
    test_doc = "data/documents/test_document.txt"
    if os.path.exists(test_doc):
        logger.info(f"\n✓ Fichier test trouvé: {test_doc}")
        app.process_single_document(test_doc)
    else:
        logger.warning(f"⚠️ Fichier test non trouvé: {test_doc}")
        logger.info("   Création d'un fichier test...")
        os.makedirs("data/documents", exist_ok=True)
        
        test_content = """Phase 1: Fondations du Modular RAG

Chapitre 1: Introduction

Le Retrieval-Augmented Generation (RAG) est une approche révolutionnaire
qui combine la recherche d'informations avec la génération de texte.

Section 1.1: Qu'est-ce que le RAG?

Le RAG permet aux modèles de langage d'accéder à des documents externes
pour générer des réponses plus précises et à jour.

Chapitre 2: Améliorations Phase 1

Section 2.1: Extraction PDF avancée

Nous utilisons pdfplumber pour une extraction robuste avec métadonnées.

Section 2.2: Chunking sémantique

Cinq stratégies de chunking pour adapter le traitement au type de document.

Section 2.3: Historique persistant

Chaque requête est enregistrée avec feedback pour amélioration continue.
"""
        with open(test_doc, 'w', encoding='utf-8') as f:
            f.write(test_content)
        
        logger.info("✓ Fichier test créé!")
        app.process_single_document(test_doc)
    
    # Démo 2: Ajouter des requêtes test
    logger.info("\n" + "=" * 70)
    logger.info("Ajout de requêtes test...")
    logger.info("=" * 70)
    
    test_queries = [
        ("Qu'est-ce que le RAG?", "RAG combine recherche et génération"),
        ("Quelles sont les améliorations Phase 1?", "Extraction PDF, chunking, historique"),
        ("Comment fonctionne le chunking?", "Texte divisé en chunks avec contexte"),
    ]
    
    for query, response in test_queries:
        result = app.add_test_query(query, response)
        # Ajouter du feedback
        app.history_manager.add_feedback(
            result.query_id,
            "positive",
            "Bonne réponse!"
        )
    
    # Démo 3: Afficher résultats
    logger.info("\n" + "=" * 70)
    logger.info("RÉSULTATS DE LA DÉMO")
    logger.info("=" * 70)
    
    app.display_history()
    app.display_statistics()
    
    app.end_session()
    logger.info("\n✓ Démo terminée!")


def run_document_mode(app: Phase1Application, document_path: str) -> None:
    """Mode traitement d'un document spécifique"""
    logger.info("\n" + "=" * 70)
    logger.info(f"TRAITEMENT D'UN DOCUMENT: {document_path}")
    logger.info("=" * 70)
    
    app.start_session(user_id="document_processor")
    
    if os.path.exists(document_path):
        app.process_single_document(document_path)
        app.display_statistics()
    else:
        logger.error(f"❌ Document non trouvé: {document_path}")
    
    app.end_session()


def main():
    """Fonction principale"""
    parser = argparse.ArgumentParser(
        description="Modular RAG Phase 1 - Exécution du projet avec améliorations"
    )
    parser.add_argument(
        '--document',
        help='Chemin du document à traiter'
    )
    parser.add_argument(
        '--demo',
        action='store_true',
        help='Exécuter mode démo'
    )
    parser.add_argument(
        '--interactive',
        action='store_true',
        help='Exécuter mode interactif (défaut)'
    )
    
    args = parser.parse_args()
    
    # Créer l'application
    app = Phase1Application()
    
    try:
        if args.demo:
            run_demo_mode(app)
        elif args.document:
            run_document_mode(app, args.document)
        else:
            # Mode interactif par défaut
            run_interactive_mode(app)
    
    except KeyboardInterrupt:
        logger.info("\n\n⏹️ Arrêt par l'utilisateur")
        app.end_session()
    except Exception as e:
        logger.error(f"\n❌ Erreur: {e}", exc_info=True)
        app.end_session()
    
    logger.info("\n" + "=" * 70)
    logger.info("Au revoir! 👋")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
