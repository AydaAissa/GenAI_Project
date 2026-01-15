"""
Advanced PDF parsing module for extracting content, metadata and structure.

This module extends basic PDF parsing by:
- Extracting metadata (title, author, creation date)
- Preserving document structure (headings, sections)
- Extracting tables and handling special formatting
- Managing page numbers and cross-references
"""

import os
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime
import logging


try:
    import pdfplumber
    HAS_PDFPLUMBER = True
except ImportError:
    HAS_PDFPLUMBER = False

try:
    import fitz  # PyMuPDF
    HAS_PYMUPDF = True
except ImportError:
    HAS_PYMUPDF = False


logger = logging.getLogger(__name__)


@dataclass
class PDFMetadata:
    """Stores PDF metadata information"""
    title: Optional[str] = None
    author: Optional[str] = None
    creator: Optional[str] = None
    producer: Optional[str] = None
    creation_date: Optional[str] = None
    modification_date: Optional[str] = None
    pages: int = 0
    
    def to_dict(self) -> Dict:
        """Convert metadata to dictionary"""
        return {
            'title': self.title,
            'author': self.author,
            'creator': self.creator,
            'producer': self.producer,
            'creation_date': self.creation_date,
            'modification_date': self.modification_date,
            'pages': self.pages
        }


@dataclass
class PDFPage:
    """Represents a single page from PDF with structure"""
    page_number: int
    text: str
    tables: List[List[List[str]]] = None
    metadata: Dict = None
    
    def __post_init__(self):
        if self.tables is None:
            self.tables = []
        if self.metadata is None:
            self.metadata = {}


@dataclass
class PDFDocument:
    """Represents a complete PDF document with structure"""
    file_path: str
    metadata: PDFMetadata
    pages: List[PDFPage]
    sections: List[Dict] = None  # Hierarchical section structure
    
    def __post_init__(self):
        if self.sections is None:
            self.sections = []
    
    @property
    def total_text(self) -> str:
        """Get concatenated text from all pages"""
        return "\n\n".join([page.text for page in self.pages])
    
    @property
    def text_length(self) -> int:
        """Get total text length"""
        return len(self.total_text)


class PDFParser:
    """
    Advanced PDF parser using pdfplumber and PyMuPDF.
    
    Supports:
    - Metadata extraction
    - Text extraction with structure preservation
    - Table extraction
    - Page-level metadata (page number, layout)
    """
    
    def __init__(self, parser: str = "pdfplumber"):
        """
        Initialize PDF parser.
        
        Args:
            parser: Parser engine to use ("pdfplumber" or "pymupdf")
        
        Raises:
            ImportError: If selected parser is not installed
        """
        self.parser = parser
        self._validate_parser()
    
    def _validate_parser(self) -> None:
        """Validate that the selected parser is available"""
        if self.parser == "pdfplumber" and not HAS_PDFPLUMBER:
            raise ImportError(
                "pdfplumber is not installed. "
                "Install with: pip install pdfplumber"
            )
        elif self.parser == "pymupdf" and not HAS_PYMUPDF:
            raise ImportError(
                "PyMuPDF is not installed. "
                "Install with: pip install PyMuPDF"
            )
    
    def parse(self, file_path: str) -> PDFDocument:
        """
        Parse a PDF file and extract all information.
        
        Args:
            file_path: Path to PDF file
        
        Returns:
            PDFDocument with content and metadata
        
        Raises:
            FileNotFoundError: If file doesn't exist
            ValueError: If file is not a valid PDF
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"PDF file not found: {file_path}")
        
        if self.parser == "pdfplumber":
            return self._parse_with_pdfplumber(file_path)
        elif self.parser == "pymupdf":
            return self._parse_with_pymupdf(file_path)
    
    def _parse_with_pdfplumber(self, file_path: str) -> PDFDocument:
        """Parse PDF using pdfplumber"""
        try:
            with pdfplumber.open(file_path) as pdf:
                # Extract metadata
                metadata = self._extract_metadata_pdfplumber(pdf)
                
                # Extract pages
                pages = []
                for page_num, page in enumerate(pdf.pages, start=1):
                    text = page.extract_text() or ""
                    tables = page.extract_tables() or []
                    
                    pdf_page = PDFPage(
                        page_number=page_num,
                        text=text,
                        tables=tables,
                        metadata={
                            'width': page.width,
                            'height': page.height,
                            'page_number': page_num
                        }
                    )
                    pages.append(pdf_page)
                
                logger.info(
                    f"Parsed PDF: {file_path} "
                    f"({len(pages)} pages, {len(metadata.to_dict())} metadata fields)"
                )
                
                return PDFDocument(
                    file_path=file_path,
                    metadata=metadata,
                    pages=pages
                )
        
        except Exception as e:
            logger.error(f"Error parsing PDF with pdfplumber: {e}")
            raise ValueError(f"Failed to parse PDF: {e}")
    
    def _parse_with_pymupdf(self, file_path: str) -> PDFDocument:
        """Parse PDF using PyMuPDF (fitz)"""
        try:
            doc = fitz.open(file_path)
            
            # Extract metadata
            metadata = self._extract_metadata_pymupdf(doc)
            
            # Extract pages
            pages = []
            for page_num in range(len(doc)):
                page = doc[page_num]
                text = page.get_text()
                
                pdf_page = PDFPage(
                    page_number=page_num + 1,
                    text=text,
                    tables=[],  # PyMuPDF doesn't extract tables as easily
                    metadata={
                        'page_number': page_num + 1
                    }
                )
                pages.append(pdf_page)
            
            doc.close()
            
            logger.info(
                f"Parsed PDF: {file_path} "
                f"({len(pages)} pages)"
            )
            
            return PDFDocument(
                file_path=file_path,
                metadata=metadata,
                pages=pages
            )
        
        except Exception as e:
            logger.error(f"Error parsing PDF with PyMuPDF: {e}")
            raise ValueError(f"Failed to parse PDF: {e}")
    
    def _extract_metadata_pdfplumber(self, pdf) -> PDFMetadata:
        """Extract metadata from PDF using pdfplumber"""
        raw_metadata = pdf.metadata or {}
        
        return PDFMetadata(
            title=raw_metadata.get('Title'),
            author=raw_metadata.get('Author'),
            creator=raw_metadata.get('Creator'),
            producer=raw_metadata.get('Producer'),
            creation_date=self._format_date(raw_metadata.get('CreationDate')),
            modification_date=self._format_date(raw_metadata.get('ModDate')),
            pages=len(pdf.pages)
        )
    
    def _extract_metadata_pymupdf(self, doc) -> PDFMetadata:
        """Extract metadata from PDF using PyMuPDF"""
        raw_metadata = doc.metadata or {}
        
        return PDFMetadata(
            title=raw_metadata.get('title'),
            author=raw_metadata.get('author'),
            creator=raw_metadata.get('creator'),
            producer=raw_metadata.get('producer'),
            creation_date=self._format_date(raw_metadata.get('creationDate')),
            modification_date=self._format_date(raw_metadata.get('modDate')),
            pages=len(doc)
        )
    
    @staticmethod
    def _format_date(date_value) -> Optional[str]:
        """Convert date to ISO format if available"""
        if date_value:
            try:
                if isinstance(date_value, str):
                    return date_value
                return str(date_value)
            except:
                return None
        return None
    
    def extract_section_structure(self, pdf_document: PDFDocument) -> None:
        """
        Try to identify document structure (sections, headings).
        
        Updates pdf_document.sections in-place.
        
        Note: This is a basic implementation using text patterns.
        Advanced structure extraction would require more sophisticated NLP.
        """
        sections = []
        current_section = None
        
        for page_num, page in enumerate(pdf_document.pages):
            lines = page.text.split('\n')
            
            for line in lines:
                # Simple heuristic: short lines with all caps might be headings
                stripped = line.strip()
                if (len(stripped) < 100 and 
                    stripped.isupper() and 
                    len(stripped.split()) <= 10):
                    
                    current_section = {
                        'title': stripped,
                        'level': 1,
                        'page': page_num + 1,
                        'content': []
                    }
                    sections.append(current_section)
                elif current_section:
                    current_section['content'].append(stripped)
        
        pdf_document.sections = sections
        logger.info(f"Detected {len(sections)} potential sections")


class PDFEnricher:
    """
    Enriches extracted PDF content with additional metadata and structure.
    
    Adds:
    - Context (page numbers, section titles)
    - Document-level metadata to chunks
    - Reference information
    """
    
    def __init__(self, pdf_document: PDFDocument):
        """
        Initialize enricher.
        
        Args:
            pdf_document: PDFDocument to enrich
        """
        self.pdf_document = pdf_document
    
    def add_page_context(self, chunk_text: str) -> Dict:
        """
        Find which page(s) contain the chunk and add context.
        
        Args:
            chunk_text: Text of the chunk
        
        Returns:
            Dictionary with context metadata
        """
        pages_containing = []
        
        for page in self.pdf_document.pages:
            if chunk_text in page.text:
                pages_containing.append(page.page_number)
        
        return {
            'pages': pages_containing,
            'page_reference': f"pp. {min(pages_containing)}-{max(pages_containing)}" 
                             if pages_containing else "Unknown"
        }
    
    def get_enriched_metadata(self) -> Dict:
        """Get enriched metadata for all chunks"""
        return {
            'source_document': os.path.basename(self.pdf_document.file_path),
            'document_metadata': self.pdf_document.metadata.to_dict(),
            'total_pages': len(self.pdf_document.pages),
            'extraction_timestamp': datetime.now().isoformat()
        }
