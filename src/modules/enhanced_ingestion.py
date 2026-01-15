"""
Enhanced ingestion pipeline with Phase 1 improvements.

Integrates:
- Advanced PDF parsing (document_pdf_parser.py)
- Enhanced chunking (chunking_advanced.py)
- History tracking (history.py)

This is the main entry point for document processing in Phase 1+.
"""

import os
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import logging
from datetime import datetime

from document_pdf_parser import PDFParser, PDFDocument, PDFEnricher
from chunking_advanced import AdvancedTextChunker, AdvancedChunk
from history import HistoryManager, QueryResult
from phase1_config import get_phase1_config

logger = logging.getLogger(__name__)


class EnhancedDocumentLoader:
    """
    Enhanced document loader with support for advanced PDF parsing.
    
    Features:
    - PDF structure preservation
    - Metadata extraction
    - Multiple file format support
    """
    
    SUPPORTED_EXTENSIONS = {'.pdf', '.txt', '.docx'}
    
    def __init__(self):
        """Initialize enhanced document loader"""
        self.config = get_phase1_config()
        self.pdf_parser = PDFParser(
            parser=self.config.pdf_parsing.parser_engine
        )
        self.loaded_pdfs: Dict[str, PDFDocument] = {}
    
    def load_pdf_enhanced(self, file_path: str) -> PDFDocument:
        """
        Load PDF with advanced parsing.
        
        Args:
            file_path: Path to PDF file
        
        Returns:
            PDFDocument with full metadata and structure
        """
        pdf_doc = self.pdf_parser.parse(file_path)
        
        # Extract structure if enabled
        if self.config.pdf_parsing.preserve_structure:
            self.pdf_parser.extract_section_structure(pdf_doc)
        
        # Cache the document
        self.loaded_pdfs[file_path] = pdf_doc
        
        logger.info(
            f"Loaded PDF: {file_path} "
            f"({len(pdf_doc.pages)} pages, "
            f"{pdf_doc.metadata.pages} metadata pages)"
        )
        
        return pdf_doc
    
    def load_text(self, file_path: str) -> str:
        """Load plain text file"""
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()
    
    def load_document(self, file_path: str) -> Dict:
        """
        Load any supported document type.
        
        Args:
            file_path: Path to document
        
        Returns:
            Dictionary with:
            - 'type': Document type
            - 'content': Text content
            - 'metadata': Document metadata
        """
        path = Path(file_path)
        
        if not path.exists():
            raise FileNotFoundError(f"Document not found: {file_path}")
        
        ext = path.suffix.lower()
        
        if ext == '.pdf':
            pdf_doc = self.load_pdf_enhanced(file_path)
            return {
                'type': 'pdf',
                'content': pdf_doc.total_text,
                'metadata': pdf_doc.metadata.to_dict(),
                'pages': len(pdf_doc.pages),
                'pdf_document': pdf_doc
            }
        elif ext == '.txt':
            return {
                'type': 'text',
                'content': self.load_text(file_path),
                'metadata': {'filename': path.name, 'size': path.stat().st_size},
                'pdf_document': None
            }
        else:
            raise ValueError(f"Unsupported file format: {ext}")


class IngestionPipeline:
    """
    Complete ingestion pipeline for Phase 1.
    
    Pipeline stages:
    1. Load document (with advanced PDF parsing)
    2. Extract metadata and structure
    3. Chunk with advanced strategies
    4. Enrich chunks with context
    5. Log to history
    """
    
    def __init__(self, history_manager: Optional[HistoryManager] = None):
        """
        Initialize ingestion pipeline.
        
        Args:
            history_manager: Optional history manager for tracking ingestions
        """
        self.config = get_phase1_config()
        self.loader = EnhancedDocumentLoader()
        self.chunker = AdvancedTextChunker(
            chunk_size=self.config.chunking.chunk_size,
            chunk_overlap=self.config.chunking.chunk_overlap,
            strategy=self.config.chunking.strategy,
            min_chunk_size=self.config.chunking.min_chunk_size
        )
        self.history_manager = history_manager or HistoryManager()
    
    def process_document(
        self,
        file_path: str,
        session_id: Optional[str] = None
    ) -> Tuple[List[AdvancedChunk], Dict]:
        """
        Process a complete document from file to chunks.
        
        Args:
            file_path: Path to document
            session_id: Optional session ID for tracking
        
        Returns:
            Tuple of (chunks, metadata)
        """
        logger.info(f"Starting ingestion pipeline for: {file_path}")
        
        # Stage 1: Load document
        document = self.loader.load_document(file_path)
        
        # Stage 2: Chunk content
        chunks = self.chunker.chunk(
            text=document['content'],
            metadata=document.get('metadata', {}),
            source_document=Path(file_path).name,
            page_number=None  # Will be enhanced for PDFs
        )
        
        # Stage 3: Enrich chunks (if PDF)
        if document['type'] == 'pdf' and document.get('pdf_document'):
            enricher = PDFEnricher(document['pdf_document'])
            enriched_metadata = enricher.get_enriched_metadata()
            
            for chunk in chunks:
                chunk.metadata.update(enriched_metadata)
                # Add page context if available
                page_context = enricher.add_page_context(chunk.text)
                chunk.metadata.update(page_context)
        
        # Stage 4: Log to history
        if self.config.history.enable_history:
            self._log_ingestion(file_path, chunks, session_id)
        
        # Statistics
        stats = self.chunker.get_chunk_statistics(chunks)
        stats['file_path'] = file_path
        stats['document_type'] = document['type']
        stats['total_pages'] = document.get('pages', 1)
        
        logger.info(
            f"Ingestion complete: {stats['total_chunks']} chunks, "
            f"avg length: {stats['avg_length']:.0f} chars"
        )
        
        return chunks, stats
    
    def process_multiple_documents(
        self,
        file_paths: List[str],
        session_id: Optional[str] = None
    ) -> Tuple[List[AdvancedChunk], Dict]:
        """
        Process multiple documents and combine chunks.
        
        Args:
            file_paths: List of document paths
            session_id: Optional session ID
        
        Returns:
            Tuple of (all_chunks, combined_metadata)
        """
        all_chunks = []
        combined_stats = {
            'total_documents': len(file_paths),
            'successful': 0,
            'failed': 0,
            'documents': []
        }
        
        for file_path in file_paths:
            try:
                chunks, stats = self.process_document(file_path, session_id)
                all_chunks.extend(chunks)
                combined_stats['successful'] += 1
                combined_stats['documents'].append(stats)
            except Exception as e:
                logger.error(f"Failed to process {file_path}: {e}")
                combined_stats['failed'] += 1
        
        combined_stats['total_chunks'] = len(all_chunks)
        return all_chunks, combined_stats
    
    def _log_ingestion(
        self,
        file_path: str,
        chunks: List[AdvancedChunk],
        session_id: Optional[str] = None
    ) -> None:
        """Log ingestion event to history"""
        try:
            session_id = session_id or self.history_manager.current_session_id
            
            # Create a synthetic query result for ingestion event
            result = QueryResult(
                query=f"Ingestion: {Path(file_path).name}",
                response=f"Loaded and chunked document into {len(chunks)} chunks",
                query_id=f"ingest_{datetime.now().isoformat()}",
                timestamp=datetime.now().isoformat(),
                session_id=session_id or "default",
                sources=[],
                context_retrieved=len(chunks),
                metadata={
                    'event_type': 'ingestion',
                    'file_path': file_path,
                    'chunks_created': len(chunks)
                }
            )
            
            self.history_manager.store.save_query_result(result)
        except Exception as e:
            logger.warning(f"Failed to log ingestion to history: {e}")


def create_pipeline(history_manager: Optional[HistoryManager] = None) -> IngestionPipeline:
    """Factory function to create ingestion pipeline"""
    return IngestionPipeline(history_manager)
