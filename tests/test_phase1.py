"""
Test suite for Phase 1 enhancements.

Tests for:
- Advanced PDF parsing
- Enhanced chunking strategies
- History tracking
"""

import pytest
import tempfile
import os
from pathlib import Path
from datetime import datetime

# Import Phase 1 modules
from src.modules.document_pdf_parser import (
    PDFParser, PDFMetadata, PDFDocument, PDFPage, PDFEnricher
)
from src.modules.chunking_advanced import (
    AdvancedTextChunker, AdvancedChunk, ChunkingStrategy, SemanticBoundaryDetector
)
from src.modules.history import (
    HistoryManager, QueryResult, SQLiteHistoryStore, FeedbackType
)
from src.modules.phase1_config import Phase1Config, get_phase1_config


class TestPDFParsing:
    """Test PDF parsing functionality"""
    
    def test_pdf_parser_initialization(self):
        """Test PDF parser can be initialized"""
        parser = PDFParser(parser="pdfplumber")
        assert parser.parser == "pdfplumber"
    
    def test_pdf_metadata_to_dict(self):
        """Test PDF metadata conversion"""
        metadata = PDFMetadata(
            title="Test PDF",
            author="Test Author",
            pages=10
        )
        
        metadata_dict = metadata.to_dict()
        assert metadata_dict['title'] == "Test PDF"
        assert metadata_dict['author'] == "Test Author"
        assert metadata_dict['pages'] == 10
    
    def test_pdf_page_creation(self):
        """Test PDF page creation"""
        page = PDFPage(
            page_number=1,
            text="This is a test page"
        )
        
        assert page.page_number == 1
        assert page.text == "This is a test page"
        assert page.tables == []
    
    def test_pdf_document_total_text(self):
        """Test PDF document text concatenation"""
        pages = [
            PDFPage(page_number=1, text="First page"),
            PDFPage(page_number=2, text="Second page")
        ]
        
        doc = PDFDocument(
            file_path="test.pdf",
            metadata=PDFMetadata(pages=2),
            pages=pages
        )
        
        total = doc.total_text
        assert "First page" in total
        assert "Second page" in total


class TestAdvancedChunking:
    """Test advanced chunking strategies"""
    
    def test_chunker_initialization(self):
        """Test chunker initialization with different strategies"""
        for strategy in ["fixed", "sentence", "semantic", "contextual", "recursive"]:
            chunker = AdvancedTextChunker(strategy=strategy)
            assert chunker.strategy == ChunkingStrategy(strategy)
    
    def test_fixed_chunking(self):
        """Test fixed-size chunking"""
        text = "This is a test. " * 50  # Repeat to make it long
        chunker = AdvancedTextChunker(
            chunk_size=100,
            chunk_overlap=10,
            strategy="fixed"
        )
        
        chunks = chunker.chunk(text)
        
        assert len(chunks) > 0
        assert all(isinstance(c, AdvancedChunk) for c in chunks)
        assert all(len(c.text) <= 100 for c in chunks)
    
    def test_semantic_chunking(self):
        """Test semantic (paragraph-aware) chunking"""
        text = """
        First paragraph with some content.
        Still first paragraph.
        
        Second paragraph starts here.
        And continues here.
        
        Third paragraph.
        """
        
        chunker = AdvancedTextChunker(
            chunk_size=200,
            strategy="semantic"
        )
        
        chunks = chunker.chunk(text)
        
        assert len(chunks) > 0
        assert all(isinstance(c, AdvancedChunk) for c in chunks)
    
    def test_chunk_with_metadata(self):
        """Test chunking with metadata"""
        text = "This is a test text."
        metadata = {"source": "test_document.pdf"}
        
        chunker = AdvancedTextChunker()
        chunks = chunker.chunk(
            text=text,
            metadata=metadata,
            source_document="test.pdf",
            page_number=1,
            section_title="Introduction"
        )
        
        assert len(chunks) > 0
        chunk = chunks[0]
        assert chunk.source_document == "test.pdf"
        assert chunk.page_number == 1
        assert chunk.section_title == "Introduction"
        assert chunk.metadata == metadata
    
    def test_semantic_boundary_detection(self):
        """Test semantic boundary detection"""
        text = "First sentence. Second sentence! Third sentence?"
        
        sent_boundaries = SemanticBoundaryDetector.find_sentence_boundaries(text)
        assert len(sent_boundaries) >= 2  # Should find multiple boundaries
    
    def test_chunk_statistics(self):
        """Test chunk statistics calculation"""
        text = "Chunk 1. " * 10 + "\n\n" + "Chunk 2. " * 10
        chunker = AdvancedTextChunker(chunk_size=100, strategy="semantic")
        chunks = chunker.chunk(text)
        
        stats = chunker.get_chunk_statistics(chunks)
        
        assert 'total_chunks' in stats
        assert 'avg_length' in stats
        assert 'min_length' in stats
        assert 'max_length' in stats
        assert stats['total_chunks'] == len(chunks)


class TestHistoryTracking:
    """Test history and tracking functionality"""
    
    def test_history_manager_initialization(self):
        """Test history manager initialization"""
        manager = HistoryManager()
        assert manager.store is not None
    
    def test_session_management(self):
        """Test session start and end"""
        manager = HistoryManager()
        
        session_id = manager.start_session(user_id="test_user")
        assert session_id is not None
        assert manager.current_session_id == session_id
        
        manager.end_session()
        # Session ended but we can still query it
    
    def test_query_logging(self):
        """Test logging queries"""
        manager = HistoryManager()
        manager.start_session(user_id="test_user")
        
        result = manager.log_query(
            query="What is AI?",
            response="AI is artificial intelligence.",
            sources=[{"text": "AI definition", "page": 1}],
            processing_time=1.23,
            model_used="gpt-3.5",
            embedding_model="all-MiniLM"
        )
        
        assert result is not None
        assert result.query == "What is AI?"
        assert result.response == "AI is artificial intelligence."
        assert result.processing_time == 1.23
    
    def test_query_result_conversion(self):
        """Test QueryResult dict conversion"""
        result = QueryResult(
            query="Test query",
            response="Test response",
            query_id="test_123",
            timestamp=datetime.now().isoformat(),
            session_id="session_123",
            sources=[],
            feedback=FeedbackType.POSITIVE
        )
        
        result_dict = result.to_dict()
        assert result_dict['query'] == "Test query"
        assert result_dict['feedback'] == "positive"
        
        # Test round-trip
        result2 = QueryResult.from_dict(result_dict)
        assert result2.query == result.query
        assert result2.feedback == FeedbackType.POSITIVE
    
    def test_feedback_addition(self):
        """Test adding feedback to queries"""
        manager = HistoryManager()
        manager.start_session()
        
        result = manager.log_query(
            query="Test",
            response="Test response",
            sources=[]
        )
        
        # Add feedback
        manager.add_feedback(
            result.query_id,
            "positive",
            "Great answer!"
        )
        
        # Retrieve and verify
        retrieved = manager.store.get_query_result(result.query_id)
        assert retrieved.feedback == FeedbackType.POSITIVE
        assert retrieved.feedback_text == "Great answer!"
    
    def test_sqlite_history_store(self):
        """Test SQLite history store"""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test.db")
            store = SQLiteHistoryStore(db_path=db_path)
            
            # Start session
            session = store.start_session("session_123", "user_123")
            assert session.session_id == "session_123"
            
            # Save query
            result = QueryResult(
                query="Test query",
                response="Test response",
                query_id="query_123",
                timestamp=datetime.now().isoformat(),
                session_id="session_123"
            )
            
            store.save_query_result(result)
            
            # Retrieve query
            retrieved = store.get_query_result("query_123")
            assert retrieved is not None
            assert retrieved.query == "Test query"
            
            # Get session history
            history = store.get_session_history("session_123")
            assert len(history) == 1


class TestPhase1Config:
    """Test Phase 1 configuration"""
    
    def test_config_initialization(self):
        """Test Phase1Config initialization"""
        config = Phase1Config()
        
        assert config.pdf_parsing is not None
        assert config.chunking is not None
        assert config.history is not None
    
    def test_config_defaults(self):
        """Test default configuration values"""
        config = Phase1Config()
        
        assert config.chunking.strategy == "contextual"
        assert config.chunking.chunk_size == 512
        assert config.history.enable_history == True
        assert config.history.storage_backend == "sqlite"
    
    def test_config_getter(self):
        """Test configuration getter"""
        config = get_phase1_config()
        assert config is not None


# Integration tests
class TestPhase1Integration:
    """Integration tests for Phase 1 components"""
    
    def test_chunking_with_document_metadata(self):
        """Test chunking with document metadata"""
        text = "Section 1\n\nContent for section 1. More content.\n\nSection 2\n\nContent for section 2."
        
        chunker = AdvancedTextChunker(strategy="contextual", chunk_size=100)
        chunks = chunker.chunk(
            text=text,
            source_document="doc.pdf",
            page_number=1,
            section_title="Chapter 1"
        )
        
        assert all(c.source_document == "doc.pdf" for c in chunks)
        assert all(c.page_number == 1 for c in chunks)
        assert all(c.section_title == "Chapter 1" for c in chunks)
    
    def test_history_session_workflow(self):
        """Test complete history session workflow"""
        manager = HistoryManager()
        
        # Start session
        session_id = manager.start_session(user_id="test_user")
        
        # Log multiple queries
        queries = [
            ("What is RAG?", "RAG is Retrieval-Augmented Generation."),
            ("How does it work?", "It retrieves documents then generates answers.")
        ]
        
        result_ids = []
        for query, response in queries:
            result = manager.log_query(
                query=query,
                response=response,
                sources=[],
                processing_time=0.5
            )
            result_ids.append(result.query_id)
        
        # Get session history
        history = manager.get_session_history(session_id)
        assert len(history) == 2
        
        # Get statistics
        stats = manager.get_statistics(session_id)
        assert stats['total_queries'] == 2
        
        # End session
        manager.end_session(session_id)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
