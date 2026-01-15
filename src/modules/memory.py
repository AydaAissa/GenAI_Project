"""
Phase 3: Memory Module (T6)

Gère l'historique conversationnel et différents types de mémoire.

Composants:
- Conversation history (historique)
- Memory types (court terme, long terme, contextuelle)
- Persistence (SQLite)
- Session management
"""

import logging
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime, timedelta
import json
import sqlite3
import uuid
from pathlib import Path

logger = logging.getLogger(__name__)


class MemoryType(str, Enum):
    """Types de mémoire"""
    SHORT_TERM = "short_term"  # Conversation actuelle (15 minutes)
    MEDIUM_TERM = "medium_term"  # Session (24 heures)
    LONG_TERM = "long_term"  # Archive (permanente)
    CONTEXTUAL = "contextual"  # Contexte spécifique


class RoleType(str, Enum):
    """Rôles dans la conversation"""
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


@dataclass
class Message:
    """Message dans la conversation"""
    id: str
    role: RoleType
    content: str
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    metadata: Dict = field(default_factory=dict)
    
    def to_dict(self) -> dict:
        """Convertir en dictionnaire"""
        return {
            "id": self.id,
            "role": self.role.value,
            "content": self.content,
            "timestamp": self.timestamp,
            "metadata": self.metadata
        }


@dataclass
class ConversationTurn:
    """Un tour de conversation (user + assistant)"""
    id: str
    user_message: Message
    assistant_message: Optional[Message] = None
    sources: List[str] = field(default_factory=list)
    thinking_process: Optional[str] = None
    context: Dict = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    memory_type: MemoryType = MemoryType.SHORT_TERM
    
    def to_dict(self) -> dict:
        """Convertir en dictionnaire"""
        return {
            "id": self.id,
            "user": self.user_message.content,
            "assistant": self.assistant_message.content if self.assistant_message else None,
            "sources": self.sources,
            "timestamp": self.timestamp
        }


@dataclass
class ConversationSession:
    """Session de conversation"""
    id: str
    user_id: Optional[str] = None
    title: str = "New Session"
    turns: List[ConversationTurn] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now().isoformat())
    metadata: Dict = field(default_factory=dict)
    
    def add_turn(self, turn: ConversationTurn) -> None:
        """Ajouter un tour"""
        self.turns.append(turn)
        self.updated_at = datetime.now().isoformat()
    
    def get_context(self, max_turns: int = 5) -> List[Dict]:
        """Obtenir le contexte (derniers N tours)"""
        recent_turns = self.turns[-max_turns:] if self.turns else []
        context = []
        
        for turn in recent_turns:
            context.append({
                "role": "user",
                "content": turn.user_message.content
            })
            if turn.assistant_message:
                context.append({
                    "role": "assistant",
                    "content": turn.assistant_message.content
                })
        
        return context


class ShortTermMemory:
    """Mémoire à court terme (conversation actuelle)"""
    
    EXPIRY_MINUTES = 15
    
    def __init__(self):
        """Initialiser"""
        self.messages: List[Message] = []
    
    def add_message(self, message: Message) -> None:
        """Ajouter un message"""
        self.messages.append(message)
        logger.debug(f"Message ajouté à la mémoire CT: {message.id}")
    
    def get_recent(self, limit: int = 10) -> List[Message]:
        """Obtenir les messages récents"""
        return self.messages[-limit:]
    
    def clear_expired(self) -> int:
        """Supprimer les messages expirés"""
        cutoff = datetime.now() - timedelta(minutes=self.EXPIRY_MINUTES)
        original_count = len(self.messages)
        
        self.messages = [
            m for m in self.messages
            if datetime.fromisoformat(m.timestamp) > cutoff
        ]
        
        expired = original_count - len(self.messages)
        if expired > 0:
            logger.info(f"Messages expirés supprimés: {expired}")
        
        return expired
    
    def clear(self) -> None:
        """Vider la mémoire"""
        self.messages.clear()
        logger.info("Mémoire CT vidée")


class LongTermMemory:
    """Mémoire à long terme (persistance SQLite)"""
    
    def __init__(self, db_path: str = "data/memory/conversations.db"):
        """Initialiser avec base de données"""
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()
    
    def _init_db(self) -> None:
        """Initialiser la base de données"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            # Table des sessions
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    user_id TEXT,
                    title TEXT,
                    created_at TEXT,
                    updated_at TEXT,
                    metadata TEXT
                )
            """)
            
            # Table des tours
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS turns (
                    id TEXT PRIMARY KEY,
                    session_id TEXT,
                    user_message TEXT,
                    assistant_message TEXT,
                    sources TEXT,
                    thinking_process TEXT,
                    context TEXT,
                    timestamp TEXT,
                    memory_type TEXT,
                    FOREIGN KEY (session_id) REFERENCES sessions(id)
                )
            """)
            
            conn.commit()
    
    def save_session(self, session: ConversationSession) -> bool:
        """Sauvegarder une session"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                # Sauvegarder la session
                cursor.execute("""
                    INSERT OR REPLACE INTO sessions
                    (id, user_id, title, created_at, updated_at, metadata)
                    VALUES (?, ?, ?, ?, ?, ?)
                """, (
                    session.id, session.user_id, session.title,
                    session.created_at, session.updated_at,
                    json.dumps(session.metadata)
                ))
                
                # Sauvegarder les tours
                for turn in session.turns:
                    cursor.execute("""
                        INSERT OR REPLACE INTO turns
                        (id, session_id, user_message, assistant_message, sources,
                         thinking_process, context, timestamp, memory_type)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        turn.id, session.id,
                        turn.user_message.content,
                        turn.assistant_message.content if turn.assistant_message else None,
                        json.dumps(turn.sources),
                        turn.thinking_process,
                        json.dumps(turn.context),
                        turn.timestamp,
                        turn.memory_type.value
                    ))
                
                conn.commit()
            
            logger.info(f"Session sauvegardée: {session.id}")
            return True
        except Exception as e:
            logger.error(f"Erreur lors de la sauvegarde: {e}")
            return False
    
    def load_session(self, session_id: str) -> Optional[ConversationSession]:
        """Charger une session"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                # Charger la session
                cursor.execute(
                    "SELECT id, user_id, title, created_at, updated_at, metadata "
                    "FROM sessions WHERE id = ?",
                    (session_id,)
                )
                
                row = cursor.fetchone()
                if not row:
                    return None
                
                session = ConversationSession(
                    id=row[0],
                    user_id=row[1],
                    title=row[2],
                    created_at=row[3],
                    updated_at=row[4],
                    metadata=json.loads(row[5]) if row[5] else {}
                )
                
                # Charger les tours
                cursor.execute(
                    "SELECT id, user_message, assistant_message, sources, "
                    "thinking_process, context, timestamp, memory_type "
                    "FROM turns WHERE session_id = ? ORDER BY timestamp",
                    (session_id,)
                )
                
                for row in cursor.fetchall():
                    turn = ConversationTurn(
                        id=row[0],
                        user_message=Message(
                            id=f"msg_{uuid.uuid4().hex[:8]}",
                            role=RoleType.USER,
                            content=row[1]
                        ),
                        assistant_message=Message(
                            id=f"msg_{uuid.uuid4().hex[:8]}",
                            role=RoleType.ASSISTANT,
                            content=row[2]
                        ) if row[2] else None,
                        sources=json.loads(row[3]),
                        thinking_process=row[4],
                        context=json.loads(row[5]),
                        timestamp=row[6],
                        memory_type=MemoryType(row[7])
                    )
                    session.turns.append(turn)
                
                logger.info(f"Session chargée: {session_id}")
                return session
        except Exception as e:
            logger.error(f"Erreur lors du chargement: {e}")
            return None
    
    def list_sessions(self, user_id: Optional[str] = None, limit: int = 10) -> List[Dict]:
        """Lister les sessions"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                if user_id:
                    cursor.execute("""
                        SELECT id, user_id, title, created_at, updated_at
                        FROM sessions WHERE user_id = ?
                        ORDER BY updated_at DESC LIMIT ?
                    """, (user_id, limit))
                else:
                    cursor.execute("""
                        SELECT id, user_id, title, created_at, updated_at
                        FROM sessions ORDER BY updated_at DESC LIMIT ?
                    """, (limit,))
                
                sessions = []
                for row in cursor.fetchall():
                    sessions.append({
                        "id": row[0],
                        "user_id": row[1],
                        "title": row[2],
                        "created_at": row[3],
                        "updated_at": row[4]
                    })
                
                return sessions
        except Exception as e:
            logger.error(f"Erreur lors de la liste: {e}")
            return []


class ContextualMemory:
    """Mémoire contextuelle (intra-session)"""
    
    def __init__(self):
        """Initialiser"""
        self.context: Dict = {}
        self.entities: Dict[str, str] = {}  # nom -> description
        self.topics: List[str] = []
    
    def update_context(self, key: str, value: any) -> None:
        """Mettre à jour le contexte"""
        self.context[key] = value
    
    def add_entity(self, name: str, description: str) -> None:
        """Ajouter une entité"""
        self.entities[name] = description
    
    def get_entity(self, name: str) -> Optional[str]:
        """Récupérer une entité"""
        return self.entities.get(name)
    
    def add_topic(self, topic: str) -> None:
        """Ajouter un topic"""
        if topic not in self.topics:
            self.topics.append(topic)
    
    def get_context(self) -> Dict:
        """Obtenir le contexte complet"""
        return {
            "context": self.context,
            "entities": self.entities,
            "topics": self.topics
        }
    
    def clear(self) -> None:
        """Vider la mémoire contextuelle"""
        self.context.clear()
        self.entities.clear()
        self.topics.clear()


class MemoryManager:
    """Gestionnaire de mémoire complet"""
    
    def __init__(self, db_path: str = "data/memory/conversations.db"):
        """Initialiser le gestionnaire"""
        self.short_term = ShortTermMemory()
        self.long_term = LongTermMemory(db_path)
        self.contextual = ContextualMemory()
        self.current_session: Optional[ConversationSession] = None
        
        logger.info("Gestionnaire de mémoire initialisé")
    
    def create_session(
        self,
        user_id: Optional[str] = None,
        title: str = "New Session"
    ) -> ConversationSession:
        """Créer une nouvelle session"""
        session = ConversationSession(
            id=f"session_{uuid.uuid4().hex[:8]}",
            user_id=user_id,
            title=title
        )
        
        self.current_session = session
        self.contextual.clear()
        
        logger.info(f"Nouvelle session créée: {session.id}")
        
        return session
    
    def add_turn(
        self,
        user_message: str,
        assistant_message: Optional[str] = None,
        sources: Optional[List[str]] = None,
        thinking_process: Optional[str] = None
    ) -> ConversationTurn:
        """Ajouter un tour de conversation"""
        if not self.current_session:
            raise ValueError("Aucune session active")
        
        turn = ConversationTurn(
            id=f"turn_{uuid.uuid4().hex[:8]}",
            user_message=Message(
                id=f"msg_{uuid.uuid4().hex[:8]}",
                role=RoleType.USER,
                content=user_message
            ),
            assistant_message=Message(
                id=f"msg_{uuid.uuid4().hex[:8]}",
                role=RoleType.ASSISTANT,
                content=assistant_message
            ) if assistant_message else None,
            sources=sources or [],
            thinking_process=thinking_process,
            context=self.contextual.get_context()
        )
        
        # Ajouter aux mémoires
        self.short_term.add_message(turn.user_message)
        if turn.assistant_message:
            self.short_term.add_message(turn.assistant_message)
        
        self.current_session.add_turn(turn)
        
        logger.info(f"Tour ajouté: {turn.id}")
        
        return turn
    
    def get_conversation_context(self, max_turns: int = 5) -> List[Dict]:
        """Obtenir le contexte de conversation"""
        if not self.current_session:
            return []
        
        return self.current_session.get_context(max_turns)
    
    def save_session(self) -> bool:
        """Sauvegarder la session actuelle"""
        if not self.current_session:
            return False
        
        return self.long_term.save_session(self.current_session)
    
    def load_session(self, session_id: str) -> bool:
        """Charger une session existante"""
        session = self.long_term.load_session(session_id)
        if session:
            self.current_session = session
            self.contextual.clear()
            return True
        return False
    
    def list_sessions(
        self,
        user_id: Optional[str] = None,
        limit: int = 10
    ) -> List[Dict]:
        """Lister les sessions"""
        return self.long_term.list_sessions(user_id, limit)
    
    def cleanup_short_term(self) -> int:
        """Nettoyer la mémoire CT expirée"""
        return self.short_term.clear_expired()
    
    def get_statistics(self) -> Dict:
        """Obtenir des statistiques de mémoire"""
        return {
            "short_term_messages": len(self.short_term.messages),
            "current_session_turns": len(self.current_session.turns) if self.current_session else 0,
            "contextual_entities": len(self.contextual.entities),
            "contextual_topics": len(self.contextual.topics)
        }
