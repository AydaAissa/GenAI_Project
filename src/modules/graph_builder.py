"""
Phase 2: Graph-Based RAG Module (T1)

Construit un graphe de connaissances à partir des documents pour la recherche
basée sur les relations entre entités.

Composants:
- Entity extraction (extraction d'entités)
- Relationship detection (détection de relations)
- Graph construction (construction du graphe)
- Graph traversal (traversée du graphe)
"""

import json
import logging
from typing import List, Dict, Tuple, Set, Optional
from dataclasses import dataclass, field
from enum import Enum
import re
from datetime import datetime
import uuid

logger = logging.getLogger(__name__)


class EntityType(str, Enum):
    """Types d'entités à extraire"""
    PERSON = "PERSON"
    LOCATION = "LOCATION"
    ORGANIZATION = "ORGANIZATION"
    CONCEPT = "CONCEPT"
    PRODUCT = "PRODUCT"
    EVENT = "EVENT"
    OTHER = "OTHER"


class RelationType(str, Enum):
    """Types de relations entre entités"""
    RELATED_TO = "RELATED_TO"
    PART_OF = "PART_OF"
    CREATED_BY = "CREATED_BY"
    LOCATED_IN = "LOCATED_IN"
    WORKS_FOR = "WORKS_FOR"
    MENTIONS = "MENTIONS"
    COLLABORATES_WITH = "COLLABORATES_WITH"
    CAUSES = "CAUSES"
    SIMILAR_TO = "SIMILAR_TO"
    UNKNOWN = "UNKNOWN"


@dataclass
class Entity:
    """Représente une entité dans le graphe"""
    id: str
    name: str
    type: EntityType
    description: Optional[str] = None
    source_chunks: List[str] = field(default_factory=list)
    properties: Dict = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    
    def to_dict(self) -> dict:
        """Convertir en dictionnaire"""
        return {
            "id": self.id,
            "name": self.name,
            "type": self.type.value,
            "description": self.description,
            "source_chunks": self.source_chunks,
            "properties": self.properties,
            "created_at": self.created_at
        }


@dataclass
class Relationship:
    """Représente une relation entre deux entités"""
    id: str
    source_entity_id: str
    target_entity_id: str
    type: RelationType
    strength: float  # 0.0 à 1.0 (confiance de la relation)
    description: Optional[str] = None
    source_chunks: List[str] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    
    def to_dict(self) -> dict:
        """Convertir en dictionnaire"""
        return {
            "id": self.id,
            "source_entity_id": self.source_entity_id,
            "target_entity_id": self.target_entity_id,
            "type": self.type.value,
            "strength": self.strength,
            "description": self.description,
            "source_chunks": self.source_chunks,
            "created_at": self.created_at
        }


class EntityExtractor:
    """Extraction simple d'entités basée sur patterns"""
    
    # Patterns simples pour différents types
    PATTERNS = {
        EntityType.PERSON: [
            r'\b([A-Z][a-z]+ [A-Z][a-z]+)\b',  # Noms propres
            r'(Mr\.|Mrs\.|Dr\.|Prof\.)\s+([A-Z][a-z]+)',
        ],
        EntityType.LOCATION: [
            r'\b(New York|Paris|London|Tokyo|Berlin|Toronto|[A-Z]{2})\b',
            r'(?:in|from|to|at)\s+([A-Z][a-z]+ (?:City|County|Province|State))',
        ],
        EntityType.ORGANIZATION: [
            r'\b(Inc\.|Ltd\.|Corp\.|Company|University|Institute)\b',
            r'\b([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)?)\s+(Inc|Ltd|Corp|Inc.)\b',
        ],
    }
    
    def extract_entities(self, text: str, chunk_id: str) -> List[Entity]:
        """Extraire les entités d'un texte"""
        entities = []
        seen_names = set()
        
        for entity_type, patterns in self.PATTERNS.items():
            for pattern in patterns:
                matches = re.finditer(pattern, text)
                for match in matches:
                    entity_name = match.group(0).strip()
                    
                    # Éviter les doublons
                    if entity_name.lower() in seen_names:
                        continue
                    
                    seen_names.add(entity_name.lower())
                    
                    entity = Entity(
                        id=f"entity_{uuid.uuid4().hex[:8]}",
                        name=entity_name,
                        type=entity_type,
                        source_chunks=[chunk_id],
                        properties={
                            "frequency": 1,
                            "context": text[max(0, match.start()-50):match.end()+50]
                        }
                    )
                    entities.append(entity)
        
        # Extraire les concepts (mots-clés importants)
        concepts = self._extract_concepts(text, chunk_id)
        entities.extend(concepts)
        
        return entities
    
    def _extract_concepts(self, text: str, chunk_id: str) -> List[Entity]:
        """Extraire les concepts/mots-clés"""
        concepts = []
        
        # Mots-clés simples (mots longs, capitalisés)
        words = text.split()
        for word in words:
            if len(word) > 6 and word[0].isupper() and word not in ["This", "That"]:
                concept = Entity(
                    id=f"concept_{uuid.uuid4().hex[:8]}",
                    name=word.rstrip('.,;:!?'),
                    type=EntityType.CONCEPT,
                    source_chunks=[chunk_id]
                )
                concepts.append(concept)
        
        return concepts


class RelationshipExtractor:
    """Détection simple de relations basée sur patterns"""
    
    def extract_relationships(
        self,
        text: str,
        entities: Dict[str, Entity],
        chunk_id: str
    ) -> List[Relationship]:
        """Extraire les relations entre entités"""
        relationships = []
        entity_names = {e.name.lower(): e.id for e in entities.values()}
        
        # Patterns de relations simples
        relation_patterns = [
            (r'(\w+)\s+works? (?:for|at|with)\s+(\w+)', RelationType.WORKS_FOR),
            (r'(\w+)\s+is\s+(?:part of|in|located in)\s+(\w+)', RelationType.PART_OF),
            (r'(\w+)\s+(?:collaborated|partnered|worked)\s+with\s+(\w+)', RelationType.COLLABORATES_WITH),
            (r'(\w+)\s+mentions?\s+(\w+)', RelationType.MENTIONS),
            (r'(\w+)\s+(?:created|founded|developed)\s+(\w+)', RelationType.CREATED_BY),
        ]
        
        for pattern, rel_type in relation_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                source_name = match.group(1).lower()
                target_name = match.group(2).lower()
                
                source_id = entity_names.get(source_name)
                target_id = entity_names.get(target_name)
                
                if source_id and target_id and source_id != target_id:
                    relationship = Relationship(
                        id=f"rel_{uuid.uuid4().hex[:8]}",
                        source_entity_id=source_id,
                        target_entity_id=target_id,
                        type=rel_type,
                        strength=0.7,  # Confiance modérée
                        source_chunks=[chunk_id]
                    )
                    relationships.append(relationship)
        
        return relationships


class KnowledgeGraph:
    """Graphe de connaissances simplifié"""
    
    def __init__(self):
        """Initialiser le graphe"""
        self.entities: Dict[str, Entity] = {}
        self.relationships: Dict[str, Relationship] = {}
        self.entity_extractor = EntityExtractor()
        self.relationship_extractor = RelationshipExtractor()
        
        logger.info("Graphe de connaissances créé")
    
    def add_entity(self, entity: Entity) -> None:
        """Ajouter une entité au graphe"""
        if entity.id in self.entities:
            # Fusionner avec l'entité existante
            existing = self.entities[entity.id]
            existing.source_chunks.extend(entity.source_chunks)
            existing.properties["frequency"] = existing.properties.get("frequency", 1) + 1
        else:
            self.entities[entity.id] = entity
    
    def add_relationship(self, relationship: Relationship) -> None:
        """Ajouter une relation au graphe"""
        if relationship.id not in self.relationships:
            self.relationships[relationship.id] = relationship
    
    def build_from_chunks(self, chunks: List[Dict]) -> None:
        """Construire le graphe à partir de chunks"""
        logger.info(f"Construction du graphe à partir de {len(chunks)} chunks")
        
        for chunk in chunks:
            chunk_id = chunk.get("id", f"chunk_{uuid.uuid4().hex[:8]}")
            text = chunk.get("text", "")
            
            # Extraire entités
            entities = self.entity_extractor.extract_entities(text, chunk_id)
            for entity in entities:
                self.add_entity(entity)
            
            # Extraire relations
            entities_dict = {e.id: e for e in entities}
            relationships = self.relationship_extractor.extract_relationships(
                text, entities_dict, chunk_id
            )
            for relationship in relationships:
                self.add_relationship(relationship)
        
        logger.info(f"Graphe construit: {len(self.entities)} entités, "
                   f"{len(self.relationships)} relations")
    
    def get_neighbors(
        self,
        entity_id: str,
        depth: int = 1,
        relationship_types: Optional[List[RelationType]] = None
    ) -> Dict:
        """Obtenir les entités voisines (traversée du graphe)"""
        neighbors = {
            "entity": self.entities.get(entity_id),
            "neighbors": []
        }
        
        visited = {entity_id}
        current_level = [entity_id]
        
        for _ in range(depth):
            next_level = set()
            
            for ent_id in current_level:
                # Relations sortantes
                for rel in self.relationships.values():
                    if rel.source_entity_id == ent_id:
                        if relationship_types is None or rel.type in relationship_types:
                            target_id = rel.target_entity_id
                            if target_id not in visited:
                                next_level.add(target_id)
                                visited.add(target_id)
                                neighbors["neighbors"].append({
                                    "entity": self.entities.get(target_id),
                                    "relationship": rel.to_dict(),
                                    "depth": _ + 1
                                })
            
            current_level = list(next_level)
        
        return neighbors
    
    def search_entities(self, query: str) -> List[Entity]:
        """Rechercher des entités par nom (simple match)"""
        query_lower = query.lower()
        results = []
        
        for entity in self.entities.values():
            if query_lower in entity.name.lower():
                results.append(entity)
        
        return sorted(results, key=lambda e: len(e.source_chunks), reverse=True)
    
    def get_subgraph(self, entity_ids: List[str]) -> "KnowledgeGraph":
        """Extraire un sous-graphe"""
        subgraph = KnowledgeGraph()
        
        # Ajouter les entités
        for entity_id in entity_ids:
            if entity_id in self.entities:
                subgraph.add_entity(self.entities[entity_id])
        
        # Ajouter les relations entre ces entités
        entity_set = set(entity_ids)
        for rel in self.relationships.values():
            if rel.source_entity_id in entity_set and rel.target_entity_id in entity_set:
                subgraph.add_relationship(rel)
        
        return subgraph
    
    def to_dict(self) -> dict:
        """Convertir le graphe en dictionnaire"""
        return {
            "entities": {eid: e.to_dict() for eid, e in self.entities.items()},
            "relationships": {rid: r.to_dict() for rid, r in self.relationships.items()}
        }
    
    def get_statistics(self) -> dict:
        """Obtenir les statistiques du graphe"""
        degrees = {}
        for rel in self.relationships.values():
            source_id = rel.source_entity_id
            target_id = rel.target_entity_id
            degrees[source_id] = degrees.get(source_id, 0) + 1
            degrees[target_id] = degrees.get(target_id, 0) + 1
        
        return {
            "total_entities": len(self.entities),
            "total_relationships": len(self.relationships),
            "entity_types_distribution": self._count_by_type(),
            "relationship_types_distribution": self._count_rel_types(),
            "average_degree": sum(degrees.values()) / len(degrees) if degrees else 0,
            "most_connected_entities": sorted(
                degrees.items(),
                key=lambda x: x[1],
                reverse=True
            )[:5]
        }
    
    def _count_by_type(self) -> dict:
        """Compter les entités par type"""
        counts = {}
        for entity in self.entities.values():
            counts[entity.type.value] = counts.get(entity.type.value, 0) + 1
        return counts
    
    def _count_rel_types(self) -> dict:
        """Compter les relations par type"""
        counts = {}
        for rel in self.relationships.values():
            counts[rel.type.value] = counts.get(rel.type.value, 0) + 1
        return counts


class GraphRAGRetriever:
    """Récupération d'informations basée sur le graphe"""
    
    def __init__(self, graph: KnowledgeGraph):
        """Initialiser le retrieveur"""
        self.graph = graph
    
    def retrieve_by_entity(
        self,
        query: str,
        depth: int = 2,
        limit: int = 10
    ) -> List[Dict]:
        """Récupérer les chunks liés à une entité"""
        # Trouver l'entité la plus pertinente
        entities = self.graph.search_entities(query)
        if not entities:
            return []
        
        results = []
        for entity in entities[:3]:  # Top 3 entités
            neighbors = self.graph.get_neighbors(entity.id, depth=depth)
            
            # Collecter tous les chunks
            chunks = set(entity.source_chunks)
            for neighbor_info in neighbors.get("neighbors", []):
                neighbor_entity = neighbor_info.get("entity")
                if neighbor_entity:
                    chunks.update(neighbor_entity.source_chunks)
            
            results.append({
                "entity": entity.to_dict(),
                "related_chunks": list(chunks),
                "neighbor_count": len(neighbors.get("neighbors", [])),
                "relevance_score": 0.8 - (0.1 * (len(entities) - entities.index(entity)))
            })
        
        return results[:limit]
    
    def retrieve_by_relationship(
        self,
        entity1_query: str,
        entity2_query: str
    ) -> List[Dict]:
        """Trouver les chemins entre deux entités"""
        entities1 = self.graph.search_entities(entity1_query)
        entities2 = self.graph.search_entities(entity2_query)
        
        if not entities1 or not entities2:
            return []
        
        paths = []
        for e1 in entities1[:2]:
            for e2 in entities2[:2]:
                path = self._find_path(e1.id, e2.id)
                if path:
                    paths.append(path)
        
        return paths
    
    def _find_path(self, source_id: str, target_id: str) -> Optional[Dict]:
        """Trouver un chemin court entre deux entités (BFS)"""
        from collections import deque
        
        queue = deque([(source_id, [source_id])])
        visited = {source_id}
        
        while queue:
            current_id, path = queue.popleft()
            
            if current_id == target_id:
                return {
                    "path": path,
                    "path_length": len(path) - 1,
                    "entities": [self.graph.entities[eid].to_dict() for eid in path]
                }
            
            # Parcourir les voisins
            for rel in self.graph.relationships.values():
                if rel.source_entity_id == current_id:
                    next_id = rel.target_entity_id
                    if next_id not in visited:
                        visited.add(next_id)
                        queue.append((next_id, path + [next_id]))
        
        return None
