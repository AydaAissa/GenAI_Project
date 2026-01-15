"""
Advanced chunking strategies with semantic and contextual awareness.

Provides multiple chunking strategies:
- Semantic chunking: Uses embeddings to find natural boundaries
- Contextual chunking: Preserves document structure and context
- Recursive chunking: Splits hierarchically while respecting structure
"""

from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
import logging
import re
from enum import Enum


logger = logging.getLogger(__name__)


class ChunkingStrategy(str, Enum):
    """Available chunking strategies"""
    FIXED = "fixed"
    SENTENCE = "sentence"
    SEMANTIC = "semantic"
    CONTEXTUAL = "contextual"
    RECURSIVE = "recursive"


@dataclass
class AdvancedChunk:
    """Enhanced chunk with metadata and context"""
    text: str
    chunk_id: str
    metadata: Dict = field(default_factory=dict)
    source_document: Optional[str] = None
    page_number: Optional[int] = None
    section_title: Optional[str] = None
    context_before: Optional[str] = None  # Text from previous chunk
    context_after: Optional[str] = None   # Text from next chunk
    semantic_score: Optional[float] = None
    
    def __repr__(self) -> str:
        return (
            f"AdvancedChunk(id={self.chunk_id}, "
            f"length={len(self.text)}, "
            f"section={self.section_title})"
        )
    
    def get_context_window(self) -> str:
        """Get chunk with surrounding context"""
        parts = []
        if self.context_before:
            parts.append(f"[Previous context: ...{self.context_before[-100:]}]\n")
        parts.append(self.text)
        if self.context_after:
            parts.append(f"\n[Next context: {self.context_after[:100]}...]")
        return "".join(parts)


class SemanticBoundaryDetector:
    """
    Detects natural semantic boundaries for chunking.
    
    Uses heuristics like:
    - Paragraph boundaries
    - Section headers
    - Sentence endings
    - Topic changes
    """
    
    PARAGRAPH_DELIMITERS = ['\n\n', '\r\n\r\n']
    SENTENCE_DELIMITERS = ['. ', '! ', '? ', '.\n', '!\n', '?\n']
    SECTION_PATTERNS = [
        r'^#{1,6}\s+',  # Markdown headers
        r'^\*{3,}$',     # Section dividers
        r'^[-]{3,}$',    # Horizontal lines
    ]
    
    @staticmethod
    def find_paragraph_boundaries(text: str) -> List[int]:
        """Find paragraph boundary positions"""
        boundaries = []
        for delimiter in SemanticBoundaryDetector.PARAGRAPH_DELIMITERS:
            pos = 0
            while pos < len(text):
                idx = text.find(delimiter, pos)
                if idx == -1:
                    break
                boundaries.append(idx)
                pos = idx + len(delimiter)
        return sorted(set(boundaries))
    
    @staticmethod
    def find_section_boundaries(text: str) -> List[int]:
        """Find section/heading boundaries using regex patterns"""
        boundaries = []
        for pattern in SemanticBoundaryDetector.SECTION_PATTERNS:
            for match in re.finditer(pattern, text, re.MULTILINE):
                boundaries.append(match.start())
        return sorted(set(boundaries))
    
    @staticmethod
    def find_sentence_boundaries(text: str) -> List[int]:
        """Find sentence ending positions"""
        boundaries = []
        for delimiter in SemanticBoundaryDetector.SENTENCE_DELIMITERS:
            pos = 0
            while pos < len(text):
                idx = text.find(delimiter, pos)
                if idx == -1:
                    break
                boundaries.append(idx + 1)
                pos = idx + len(delimiter)
        return sorted(set(boundaries))
    
    @staticmethod
    def detect_best_split_point(
        text: str,
        target_size: int,
        look_ahead: int = 100
    ) -> int:
        """
        Find the best split point near target_size respecting boundaries.
        
        Args:
            text: Text to find split point in
            target_size: Desired chunk size
            look_ahead: Characters to look ahead for boundaries
        
        Returns:
            Index of best split point
        """
        if target_size >= len(text):
            return len(text)
        
        # Get boundaries in the look-ahead window
        window_start = max(0, target_size - look_ahead)
        window_end = min(len(text), target_size + look_ahead)
        window = text[window_start:window_end]
        
        # Find best boundary in window
        para_boundaries = SemanticBoundaryDetector.find_paragraph_boundaries(window)
        sent_boundaries = SemanticBoundaryDetector.find_sentence_boundaries(window)
        
        boundaries = para_boundaries + sent_boundaries
        
        if not boundaries:
            return target_size
        
        # Find boundary closest to target_size
        best = min(boundaries, key=lambda x: abs((window_start + x) - target_size))
        return window_start + best


class AdvancedTextChunker:
    """
    Advanced text chunking with multiple strategies.
    
    Supports:
    - Fixed-size chunking (simple baseline)
    - Sentence-aware chunking (respects sentence boundaries)
    - Semantic chunking (finds natural boundaries)
    - Contextual chunking (preserves document structure)
    - Recursive chunking (hierarchical splitting)
    """
    
    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        strategy: str = "contextual",
        min_chunk_size: int = 100
    ):
        """
        Initialize advanced chunker.
        
        Args:
            chunk_size: Target chunk size in characters
            chunk_overlap: Character overlap between chunks
            strategy: Chunking strategy to use
            min_chunk_size: Minimum characters per chunk
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.strategy = ChunkingStrategy(strategy)
        self.min_chunk_size = min_chunk_size
        self._chunk_counter = 0
    
    def chunk(
        self,
        text: str,
        metadata: Optional[Dict] = None,
        source_document: Optional[str] = None,
        page_number: Optional[int] = None,
        section_title: Optional[str] = None
    ) -> List[AdvancedChunk]:
        """
        Chunk text using selected strategy.
        
        Args:
            text: Text to chunk
            metadata: Additional metadata
            source_document: Document filename
            page_number: Page number if applicable
            section_title: Section/heading title
        
        Returns:
            List of AdvancedChunk objects
        """
        if self.strategy == ChunkingStrategy.FIXED:
            return self._chunk_fixed(text, metadata, source_document, page_number, section_title)
        elif self.strategy == ChunkingStrategy.SENTENCE:
            return self._chunk_sentence(text, metadata, source_document, page_number, section_title)
        elif self.strategy == ChunkingStrategy.SEMANTIC:
            return self._chunk_semantic(text, metadata, source_document, page_number, section_title)
        elif self.strategy == ChunkingStrategy.CONTEXTUAL:
            return self._chunk_contextual(text, metadata, source_document, page_number, section_title)
        elif self.strategy == ChunkingStrategy.RECURSIVE:
            return self._chunk_recursive(text, metadata, source_document, page_number, section_title)
        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")
    
    def _chunk_fixed(
        self,
        text: str,
        metadata: Optional[Dict] = None,
        source_document: Optional[str] = None,
        page_number: Optional[int] = None,
        section_title: Optional[str] = None
    ) -> List[AdvancedChunk]:
        """Simple fixed-size chunking"""
        chunks = []
        overlap = self.chunk_overlap
        
        for i in range(0, len(text), self.chunk_size - overlap):
            chunk_text = text[i:i + self.chunk_size]
            
            if len(chunk_text.strip()) < self.min_chunk_size:
                continue
            
            chunk = AdvancedChunk(
                text=chunk_text,
                chunk_id=self._generate_chunk_id(),
                metadata=metadata or {},
                source_document=source_document,
                page_number=page_number,
                section_title=section_title
            )
            chunks.append(chunk)
        
        return chunks
    
    def _chunk_sentence(
        self,
        text: str,
        metadata: Optional[Dict] = None,
        source_document: Optional[str] = None,
        page_number: Optional[int] = None,
        section_title: Optional[str] = None
    ) -> List[AdvancedChunk]:
        """Chunk at sentence boundaries"""
        sentences = re.split(r'(?<=[.!?])\s+', text)
        chunks = []
        current_chunk = ""
        
        for sentence in sentences:
            if len(current_chunk) + len(sentence) <= self.chunk_size:
                current_chunk += " " + sentence
            else:
                if current_chunk.strip():
                    chunk = AdvancedChunk(
                        text=current_chunk.strip(),
                        chunk_id=self._generate_chunk_id(),
                        metadata=metadata or {},
                        source_document=source_document,
                        page_number=page_number,
                        section_title=section_title
                    )
                    chunks.append(chunk)
                current_chunk = sentence
        
        if current_chunk.strip():
            chunk = AdvancedChunk(
                text=current_chunk.strip(),
                chunk_id=self._generate_chunk_id(),
                metadata=metadata or {},
                source_document=source_document,
                page_number=page_number,
                section_title=section_title
            )
            chunks.append(chunk)
        
        return chunks
    
    def _chunk_semantic(
        self,
        text: str,
        metadata: Optional[Dict] = None,
        source_document: Optional[str] = None,
        page_number: Optional[int] = None,
        section_title: Optional[str] = None
    ) -> List[AdvancedChunk]:
        """Chunk using semantic boundaries (paragraphs first, then sentences)"""
        paragraphs = re.split(r'\n\n+', text)
        chunks = []
        current_chunk = ""
        
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            
            if len(current_chunk) + len(para) <= self.chunk_size:
                current_chunk += "\n\n" + para if current_chunk else para
            else:
                if current_chunk.strip():
                    chunk = AdvancedChunk(
                        text=current_chunk.strip(),
                        chunk_id=self._generate_chunk_id(),
                        metadata=metadata or {},
                        source_document=source_document,
                        page_number=page_number,
                        section_title=section_title
                    )
                    chunks.append(chunk)
                current_chunk = para
        
        if current_chunk.strip():
            chunk = AdvancedChunk(
                text=current_chunk.strip(),
                chunk_id=self._generate_chunk_id(),
                metadata=metadata or {},
                source_document=source_document,
                page_number=page_number,
                section_title=section_title
            )
            chunks.append(chunk)
        
        return chunks
    
    def _chunk_contextual(
        self,
        text: str,
        metadata: Optional[Dict] = None,
        source_document: Optional[str] = None,
        page_number: Optional[int] = None,
        section_title: Optional[str] = None
    ) -> List[AdvancedChunk]:
        """Chunk with context awareness (semantic + metadata)"""
        chunks = self._chunk_semantic(text, metadata, source_document, page_number, section_title)
        
        # Add context references between chunks
        for i in range(len(chunks)):
            if i > 0:
                chunks[i].context_before = chunks[i-1].text[:50]
            if i < len(chunks) - 1:
                chunks[i].context_after = chunks[i+1].text[:50]
        
        logger.info(
            f"Created {len(chunks)} contextual chunks "
            f"from {len(text)} characters "
            f"(section: {section_title})"
        )
        
        return chunks
    
    def _chunk_recursive(
        self,
        text: str,
        metadata: Optional[Dict] = None,
        source_document: Optional[str] = None,
        page_number: Optional[int] = None,
        section_title: Optional[str] = None
    ) -> List[AdvancedChunk]:
        """
        Recursive chunking: respects hierarchy of boundaries.
        
        Strategy:
        1. Try to split by paragraphs
        2. If too large, split by sentences
        3. If still too large, split by fixed size
        """
        def recursive_split(text: str, depth: int = 0) -> List[str]:
            if len(text) <= self.chunk_size:
                return [text]
            
            # Try paragraphs first
            parts = re.split(r'\n\n+', text)
            if len(parts) > 1 and depth < 2:
                result = []
                for part in parts:
                    if len(part) <= self.chunk_size:
                        result.append(part)
                    else:
                        result.extend(recursive_split(part, depth + 1))
                return result
            
            # Try sentences
            parts = re.split(r'(?<=[.!?])\s+', text)
            if len(parts) > 1 and depth < 3:
                result = []
                current = ""
                for part in parts:
                    if len(current) + len(part) <= self.chunk_size:
                        current += (" " + part) if current else part
                    else:
                        if current:
                            result.append(current)
                        current = part
                if current:
                    result.append(current)
                return result
            
            # Fall back to fixed size
            return [text[i:i + self.chunk_size] for i in range(0, len(text), self.chunk_size)]
        
        text_chunks = recursive_split(text)
        chunks = []
        
        for chunk_text in text_chunks:
            if len(chunk_text.strip()) >= self.min_chunk_size:
                chunk = AdvancedChunk(
                    text=chunk_text.strip(),
                    chunk_id=self._generate_chunk_id(),
                    metadata=metadata or {},
                    source_document=source_document,
                    page_number=page_number,
                    section_title=section_title
                )
                chunks.append(chunk)
        
        return chunks
    
    def _generate_chunk_id(self) -> str:
        """Generate unique chunk ID"""
        self._chunk_counter += 1
        return f"chunk_{self._chunk_counter:06d}"
    
    def get_chunk_statistics(self, chunks: List[AdvancedChunk]) -> Dict:
        """Get statistics about chunks"""
        if not chunks:
            return {}
        
        lengths = [len(c.text) for c in chunks]
        return {
            'total_chunks': len(chunks),
            'avg_length': sum(lengths) / len(lengths),
            'min_length': min(lengths),
            'max_length': max(lengths),
            'total_characters': sum(lengths),
            'strategy': self.strategy.value
        }
