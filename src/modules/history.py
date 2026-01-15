"""
Query history and interaction logging module.

Provides:
- Persistent storage of queries and responses
- Session management
- Feedback collection
- History search and filtering
- Analytics and statistics
"""

import os
import json
import sqlite3
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, asdict, field
from datetime import datetime
import logging
from enum import Enum
from pathlib import Path


logger = logging.getLogger(__name__)


class FeedbackType(str, Enum):
    """Types of feedback on responses"""
    POSITIVE = "positive"
    NEGATIVE = "negative"
    NEUTRAL = "neutral"
    NEEDS_CORRECTION = "needs_correction"


@dataclass
class QueryResult:
    """Represents a single query-response pair with metadata"""
    query: str
    response: str
    query_id: str
    timestamp: str
    session_id: str
    sources: List[Dict] = field(default_factory=list)  # Retrieved chunks
    processing_time: float = 0.0  # Seconds
    model_used: Optional[str] = None
    embedding_model: Optional[str] = None
    context_retrieved: int = 0  # Number of chunks retrieved
    user_id: Optional[str] = None
    feedback: Optional[FeedbackType] = None
    feedback_text: Optional[str] = None
    feedback_timestamp: Optional[str] = None
    metadata: Dict = field(default_factory=dict)
    
    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        data = asdict(self)
        data['feedback'] = self.feedback.value if self.feedback else None
        return data
    
    @classmethod
    def from_dict(cls, data: Dict) -> 'QueryResult':
        """Create from dictionary"""
        if 'feedback' in data and data['feedback']:
            data['feedback'] = FeedbackType(data['feedback'])
        return cls(**data)


@dataclass
class Session:
    """Represents a user session"""
    session_id: str
    user_id: Optional[str]
    created_at: str
    ended_at: Optional[str] = None
    queries_count: int = 0
    metadata: Dict = field(default_factory=dict)
    
    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return asdict(self)


class HistoryStore:
    """
    Base class for history storage backends.
    
    Implementations:
    - SQLiteHistoryStore
    - JSONHistoryStore (future)
    - MongoDBHistoryStore (future)
    """
    
    def save_query_result(self, result: QueryResult) -> None:
        """Save a query result"""
        raise NotImplementedError
    
    def get_query_result(self, query_id: str) -> Optional[QueryResult]:
        """Retrieve a specific query result"""
        raise NotImplementedError
    
    def get_session_history(self, session_id: str) -> List[QueryResult]:
        """Get all queries in a session"""
        raise NotImplementedError
    
    def search_history(self, filters: Dict) -> List[QueryResult]:
        """Search history with filters"""
        raise NotImplementedError
    
    def add_feedback(self, query_id: str, feedback: FeedbackType, text: Optional[str]) -> None:
        """Add feedback to a query result"""
        raise NotImplementedError
    
    def get_statistics(self, session_id: Optional[str] = None) -> Dict:
        """Get statistics about queries"""
        raise NotImplementedError


class SQLiteHistoryStore(HistoryStore):
    """
    SQLite-based history storage.
    
    Simple, file-based database suitable for local deployment.
    For production, consider PostgreSQL or MongoDB.
    """
    
    def __init__(self, db_path: str = "data/history/queries.db"):
        """
        Initialize SQLite store.
        
        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = db_path
        self._ensure_db_exists()
    
    def _ensure_db_exists(self) -> None:
        """Create database and tables if they don't exist"""
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            # Sessions table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    user_id TEXT,
                    created_at TEXT NOT NULL,
                    ended_at TEXT,
                    queries_count INTEGER DEFAULT 0,
                    metadata TEXT
                )
            ''')
            
            # Query results table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS query_results (
                    query_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    query TEXT NOT NULL,
                    response TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    user_id TEXT,
                    processing_time REAL DEFAULT 0.0,
                    model_used TEXT,
                    embedding_model TEXT,
                    context_retrieved INTEGER DEFAULT 0,
                    sources TEXT,
                    feedback TEXT,
                    feedback_text TEXT,
                    feedback_timestamp TEXT,
                    metadata TEXT,
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id)
                )
            ''')
            
            # Create indices for faster queries
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_session_id ON query_results(session_id)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_timestamp ON query_results(timestamp)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_user_id ON query_results(user_id)')
            
            conn.commit()
            logger.info(f"SQLite history database initialized: {self.db_path}")
    
    def start_session(self, session_id: str, user_id: Optional[str] = None) -> Session:
        """Create a new session"""
        session = Session(
            session_id=session_id,
            user_id=user_id,
            created_at=datetime.now().isoformat()
        )
        
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO sessions (session_id, user_id, created_at, metadata)
                VALUES (?, ?, ?, ?)
            ''', (session.session_id, session.user_id, session.created_at, json.dumps({})))
            conn.commit()
        
        logger.info(f"Session started: {session_id} (user: {user_id})")
        return session
    
    def end_session(self, session_id: str) -> None:
        """End a session"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                'UPDATE sessions SET ended_at = ? WHERE session_id = ?',
                (datetime.now().isoformat(), session_id)
            )
            conn.commit()
        
        logger.info(f"Session ended: {session_id}")
    
    def save_query_result(self, result: QueryResult) -> None:
        """Save a query result"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT INTO query_results (
                    query_id, session_id, query, response, timestamp, user_id,
                    processing_time, model_used, embedding_model, context_retrieved,
                    sources, feedback, feedback_text, feedback_timestamp, metadata
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                result.query_id,
                result.session_id,
                result.query,
                result.response,
                result.timestamp,
                result.user_id,
                result.processing_time,
                result.model_used,
                result.embedding_model,
                result.context_retrieved,
                json.dumps(result.sources),
                result.feedback.value if result.feedback else None,
                result.feedback_text,
                result.feedback_timestamp,
                json.dumps(result.metadata)
            ))
            
            # Update session query count
            cursor.execute(
                'UPDATE sessions SET queries_count = queries_count + 1 WHERE session_id = ?',
                (result.session_id,)
            )
            
            conn.commit()
        
        logger.info(f"Query saved: {result.query_id} (session: {result.session_id})")
    
    def get_query_result(self, query_id: str) -> Optional[QueryResult]:
        """Retrieve a specific query result"""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            
            cursor.execute('SELECT * FROM query_results WHERE query_id = ?', (query_id,))
            row = cursor.fetchone()
        
        if not row:
            return None
        
        return self._row_to_query_result(row)
    
    def get_session_history(self, session_id: str) -> List[QueryResult]:
        """Get all queries in a session"""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            
            cursor.execute(
                'SELECT * FROM query_results WHERE session_id = ? ORDER BY timestamp DESC',
                (session_id,)
            )
            rows = cursor.fetchall()
        
        return [self._row_to_query_result(row) for row in rows]
    
    def search_history(
        self,
        filters: Optional[Dict] = None,
        limit: int = 50,
        offset: int = 0
    ) -> List[QueryResult]:
        """
        Search history with filters.
        
        Args:
            filters: Dictionary with filter criteria:
                - 'session_id': str
                - 'user_id': str
                - 'start_date': ISO string
                - 'end_date': ISO string
                - 'query': str (substring search)
            limit: Maximum results to return
            offset: Pagination offset
        
        Returns:
            List of QueryResult objects
        """
        filters = filters or {}
        query = 'SELECT * FROM query_results WHERE 1=1'
        params = []
        
        if 'session_id' in filters:
            query += ' AND session_id = ?'
            params.append(filters['session_id'])
        
        if 'user_id' in filters:
            query += ' AND user_id = ?'
            params.append(filters['user_id'])
        
        if 'start_date' in filters:
            query += ' AND timestamp >= ?'
            params.append(filters['start_date'])
        
        if 'end_date' in filters:
            query += ' AND timestamp <= ?'
            params.append(filters['end_date'])
        
        if 'query' in filters:
            query += ' AND query LIKE ?'
            params.append(f"%{filters['query']}%")
        
        query += ' ORDER BY timestamp DESC LIMIT ? OFFSET ?'
        params.extend([limit, offset])
        
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute(query, params)
            rows = cursor.fetchall()
        
        return [self._row_to_query_result(row) for row in rows]
    
    def add_feedback(
        self,
        query_id: str,
        feedback: FeedbackType,
        text: Optional[str] = None
    ) -> None:
        """Add feedback to a query result"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('''
                UPDATE query_results
                SET feedback = ?, feedback_text = ?, feedback_timestamp = ?
                WHERE query_id = ?
            ''', (feedback.value, text, datetime.now().isoformat(), query_id))
            conn.commit()
        
        logger.info(f"Feedback added to {query_id}: {feedback.value}")
    
    def get_statistics(self, session_id: Optional[str] = None) -> Dict:
        """Get statistics about queries"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            if session_id:
                cursor.execute(
                    'SELECT COUNT(*) as total_queries FROM query_results WHERE session_id = ?',
                    (session_id,)
                )
            else:
                cursor.execute('SELECT COUNT(*) as total_queries FROM query_results')
            
            total_queries = cursor.fetchone()[0]
            
            if session_id:
                cursor.execute('''
                    SELECT AVG(processing_time) as avg_time,
                           MIN(processing_time) as min_time,
                           MAX(processing_time) as max_time,
                           AVG(context_retrieved) as avg_context
                    FROM query_results WHERE session_id = ?
                ''', (session_id,))
            else:
                cursor.execute('''
                    SELECT AVG(processing_time) as avg_time,
                           MIN(processing_time) as min_time,
                           MAX(processing_time) as max_time,
                           AVG(context_retrieved) as avg_context
                    FROM query_results
                ''')
            
            stats = cursor.fetchone()
            
            # Feedback statistics
            if session_id:
                cursor.execute('''
                    SELECT feedback, COUNT(*) as count
                    FROM query_results WHERE session_id = ? AND feedback IS NOT NULL
                    GROUP BY feedback
                ''', (session_id,))
            else:
                cursor.execute('''
                    SELECT feedback, COUNT(*) as count
                    FROM query_results WHERE feedback IS NOT NULL
                    GROUP BY feedback
                ''')
            
            feedback_counts = {row[0]: row[1] for row in cursor.fetchall()}
        
        return {
            'total_queries': total_queries,
            'avg_processing_time': stats[0] or 0.0,
            'min_processing_time': stats[1] or 0.0,
            'max_processing_time': stats[2] or 0.0,
            'avg_context_retrieved': stats[3] or 0.0,
            'feedback_distribution': feedback_counts
        }
    
    @staticmethod
    def _row_to_query_result(row: sqlite3.Row) -> QueryResult:
        """Convert SQLite row to QueryResult"""
        return QueryResult(
            query=row['query'],
            response=row['response'],
            query_id=row['query_id'],
            timestamp=row['timestamp'],
            session_id=row['session_id'],
            sources=json.loads(row['sources']) if row['sources'] else [],
            processing_time=row['processing_time'],
            model_used=row['model_used'],
            embedding_model=row['embedding_model'],
            context_retrieved=row['context_retrieved'],
            user_id=row['user_id'],
            feedback=FeedbackType(row['feedback']) if row['feedback'] else None,
            feedback_text=row['feedback_text'],
            feedback_timestamp=row['feedback_timestamp'],
            metadata=json.loads(row['metadata']) if row['metadata'] else {}
        )


class HistoryManager:
    """
    High-level interface for managing query history.
    
    Provides:
    - Session management
    - Query logging
    - Feedback collection
    - History search
    - Analytics
    """
    
    def __init__(self, store: Optional[HistoryStore] = None):
        """
        Initialize history manager.
        
        Args:
            store: HistoryStore implementation (defaults to SQLiteHistoryStore)
        """
        self.store = store or SQLiteHistoryStore()
        self.current_session_id: Optional[str] = None
    
    def start_session(self, user_id: Optional[str] = None) -> str:
        """
        Start a new session.
        
        Args:
            user_id: Optional user identifier
        
        Returns:
            Session ID
        """
        import uuid
        session_id = str(uuid.uuid4())
        self.store.start_session(session_id, user_id)
        self.current_session_id = session_id
        return session_id
    
    def end_session(self, session_id: Optional[str] = None) -> None:
        """End current or specified session"""
        session_id = session_id or self.current_session_id
        if session_id:
            self.store.end_session(session_id)
            if session_id == self.current_session_id:
                self.current_session_id = None
    
    def log_query(
        self,
        query: str,
        response: str,
        sources: List[Dict],
        processing_time: float = 0.0,
        model_used: Optional[str] = None,
        embedding_model: Optional[str] = None,
        user_id: Optional[str] = None,
        metadata: Optional[Dict] = None
    ) -> QueryResult:
        """
        Log a query and response.
        
        Args:
            query: User's query
            response: System's response
            sources: List of retrieved source chunks
            processing_time: Time taken to generate response
            model_used: LLM model used
            embedding_model: Embedding model used
            user_id: User ID
            metadata: Additional metadata
        
        Returns:
            QueryResult object
        """
        import uuid
        
        query_id = str(uuid.uuid4())
        result = QueryResult(
            query=query,
            response=response,
            query_id=query_id,
            timestamp=datetime.now().isoformat(),
            session_id=self.current_session_id or "default",
            sources=sources,
            processing_time=processing_time,
            model_used=model_used,
            embedding_model=embedding_model,
            context_retrieved=len(sources),
            user_id=user_id,
            metadata=metadata or {}
        )
        
        self.store.save_query_result(result)
        return result
    
    def get_session_history(self, session_id: Optional[str] = None) -> List[QueryResult]:
        """Get all queries from a session"""
        session_id = session_id or self.current_session_id
        if not session_id:
            return []
        return self.store.get_session_history(session_id)
    
    def search(self, **filters) -> List[QueryResult]:
        """Search history with filters"""
        return self.store.search_history(filters)
    
    def add_feedback(
        self,
        query_id: str,
        feedback: str,
        feedback_text: Optional[str] = None
    ) -> None:
        """Add feedback to a query"""
        fb = FeedbackType(feedback) if isinstance(feedback, str) else feedback
        self.store.add_feedback(query_id, fb, feedback_text)
    
    def get_statistics(self, session_id: Optional[str] = None) -> Dict:
        """Get statistics"""
        session_id = session_id or self.current_session_id
        return self.store.get_statistics(session_id)
