"""
Configuration specific to Phase 1 enhancements.

This module centralizes settings for:
- Advanced PDF parsing
- Enhanced chunking strategies
- History and analytics
"""

from typing import Optional
from pydantic import BaseModel, Field
from dotenv import load_dotenv
import os

load_dotenv()


class PDFParsingConfig(BaseModel):
    """Configuration for advanced PDF parsing"""
    
    parser_engine: str = Field(
        default="pdfplumber",
        description="PDF parser to use: 'pdfplumber' or 'pymupdf'"
    )
    extract_tables: bool = Field(
        default=True,
        description="Whether to extract tables from PDFs"
    )
    extract_images: bool = Field(
        default=False,
        description="Whether to extract images from PDFs"
    )
    preserve_structure: bool = Field(
        default=True,
        description="Whether to preserve document structure (sections, headings)"
    )
    extract_metadata: bool = Field(
        default=True,
        description="Whether to extract PDF metadata (author, title, etc.)"
    )


class AdvancedChunkingConfig(BaseModel):
    """Configuration for advanced chunking strategies"""
    
    strategy: str = Field(
        default="contextual",
        description="Chunking strategy: fixed, sentence, semantic, contextual, or recursive"
    )
    chunk_size: int = Field(
        default=512,
        description="Target chunk size in characters"
    )
    chunk_overlap: int = Field(
        default=50,
        description="Overlap between chunks in characters"
    )
    min_chunk_size: int = Field(
        default=100,
        description="Minimum chunk size in characters"
    )
    preserve_section_headers: bool = Field(
        default=True,
        description="Whether to preserve section headers in chunks"
    )
    add_context_window: bool = Field(
        default=True,
        description="Whether to add context from neighboring chunks"
    )


class HistoryConfig(BaseModel):
    """Configuration for history and analytics"""
    
    enable_history: bool = Field(
        default=True,
        description="Whether to enable query history tracking"
    )
    storage_backend: str = Field(
        default="sqlite",
        description="Backend for history storage: 'sqlite' (local) or 'postgresql' (production)"
    )
    sqlite_path: str = Field(
        default="data/history/queries.db",
        description="Path to SQLite database file (if using sqlite backend)"
    )
    database_url: Optional[str] = Field(
        default=None,
        description="PostgreSQL connection string (if using postgresql backend)"
    )
    enable_feedback: bool = Field(
        default=True,
        description="Whether to collect user feedback on responses"
    )
    auto_calculate_metrics: bool = Field(
        default=True,
        description="Whether to automatically calculate RAG metrics"
    )


class Phase1Config(BaseModel):
    """Complete Phase 1 configuration"""
    
    pdf_parsing: PDFParsingConfig = Field(default_factory=PDFParsingConfig)
    chunking: AdvancedChunkingConfig = Field(default_factory=AdvancedChunkingConfig)
    history: HistoryConfig = Field(default_factory=HistoryConfig)
    
    # Logging
    log_level: str = Field(
        default=os.getenv("LOG_LEVEL", "INFO"),
        description="Logging level: DEBUG, INFO, WARNING, ERROR"
    )
    log_file: Optional[str] = Field(
        default="logs/phase1.log",
        description="Path to log file"
    )
    
    class Config:
        """Pydantic configuration"""
        arbitrary_types_allowed = True


# Default configuration instance
phase1_config = Phase1Config()


def get_phase1_config() -> Phase1Config:
    """Get the Phase 1 configuration"""
    return phase1_config


def update_phase1_config(config: Phase1Config) -> None:
    """Update the Phase 1 configuration"""
    global phase1_config
    phase1_config = config
