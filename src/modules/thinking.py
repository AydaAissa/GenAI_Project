"""
Phase 3: Thinking Module (T5)

Ajoute une étape de réflexion avant la génération de réponse.

Composants:
- Query analysis (analyse de la requête)
- Question decomposition (décomposition)
- Chain-of-Thought reasoning (raisonnement)
- Coherence checking (vérification)
"""

import logging
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum
import json
from datetime import datetime
import uuid
import re

logger = logging.getLogger(__name__)


class QueryType(str, Enum):
    """Types de requêtes"""
    FACTUAL = "factual"  # "What is...?"
    COMPARATIVE = "comparative"  # "Compare X and Y"
    CAUSAL = "causal"  # "Why...?"
    PROCEDURAL = "procedural"  # "How to...?"
    DEFINITION = "definition"  # "Define..."
    OPEN_ENDED = "open_ended"  # Question ouverte
    SIMPLE = "simple"  # Requête simple


class ComplexityLevel(str, Enum):
    """Niveaux de complexité"""
    SIMPLE = "simple"  # 1-3 mots
    MODERATE = "moderate"  # 4-10 mots
    COMPLEX = "complex"  # 11+ mots


@dataclass
class QueryAnalysis:
    """Analyse détaillée d'une requête"""
    query: str
    query_type: QueryType
    complexity: ComplexityLevel
    keywords: List[str] = field(default_factory=list)
    entities: List[str] = field(default_factory=list)
    questions_count: int = 0
    requires_comparison: bool = False
    requires_explanation: bool = False
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())


@dataclass
class SubQuestion:
    """Sous-question générée"""
    id: str
    text: str
    parent_query: str
    importance: float  # 0.0 à 1.0
    reasoning: str = ""
    answer: Optional[str] = None
    sources: List[str] = field(default_factory=list)


@dataclass
class ThinkingStep:
    """Étape du raisonnement"""
    id: str
    step_number: int
    description: str
    logic: str
    conclusion: str
    confidence: float  # 0.0 à 1.0
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


@dataclass
class ThinkingProcess:
    """Processus de réflexion complet"""
    id: str
    query: str
    analysis: QueryAnalysis
    sub_questions: List[SubQuestion] = field(default_factory=list)
    thinking_steps: List[ThinkingStep] = field(default_factory=list)
    coherence_score: float = 1.0
    contradictions: List[str] = field(default_factory=list)
    final_answer_framework: str = ""
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    
    def to_dict(self) -> dict:
        """Convertir en dictionnaire"""
        return {
            "id": self.id,
            "query": self.query,
            "analysis": {
                "type": self.analysis.query_type.value,
                "complexity": self.analysis.complexity.value,
                "keywords": self.analysis.keywords,
                "entities": self.analysis.entities
            },
            "sub_questions": [
                {
                    "text": sq.text,
                    "importance": sq.importance,
                    "answer": sq.answer
                }
                for sq in self.sub_questions
            ],
            "thinking_steps": len(self.thinking_steps),
            "coherence_score": round(self.coherence_score, 3),
            "contradictions": self.contradictions,
            "final_framework": self.final_answer_framework
        }


class QueryAnalyzer:
    """Analyse les requêtes de l'utilisateur"""
    
    # Keywords pour déterminer le type
    TYPE_PATTERNS = {
        QueryType.FACTUAL: [r"^what\s", r"^is\s", r"^can\s"],
        QueryType.COMPARATIVE: [r"compare", r"difference\s", r"vs\.?", r"versus"],
        QueryType.CAUSAL: [r"^why\s", r"cause\s", r"reason\s"],
        QueryType.PROCEDURAL: [r"how\s(?:to|do)", r"steps?\s", r"process\s"],
        QueryType.DEFINITION: [r"define\s", r"what\s(?:is|are)\s"],
        QueryType.OPEN_ENDED: [r"tell\s", r"explain\s", r"discuss\s"],
    }
    
    COMPLEXITY_KEYWORDS = {
        "complex": ["although", "however", "meanwhile", "furthermore", "conversely"],
        "comparison": ["compare", "contrast", "difference", "similar", "versus"],
        "causality": ["because", "cause", "effect", "reason", "result"],
        "multiple": ["and", "or", "both", "multiple", "several"],
    }
    
    def analyze(self, query: str) -> QueryAnalysis:
        """Analyser une requête"""
        # Déterminer le type
        query_type = self._detect_query_type(query)
        
        # Complexité
        complexity = self._assess_complexity(query)
        
        # Mots-clés
        keywords = self._extract_keywords(query)
        
        # Entités
        entities = self._extract_entities(query)
        
        # Questions
        questions_count = query.count("?")
        
        # Flags
        requires_comparison = "compare" in query.lower() or "difference" in query.lower()
        requires_explanation = "why" in query.lower() or "explain" in query.lower()
        
        analysis = QueryAnalysis(
            query=query,
            query_type=query_type,
            complexity=complexity,
            keywords=keywords,
            entities=entities,
            questions_count=questions_count,
            requires_comparison=requires_comparison,
            requires_explanation=requires_explanation
        )
        
        logger.info(f"Requête analysée: type={query_type.value}, "
                   f"complexité={complexity.value}")
        
        return analysis
    
    def _detect_query_type(self, query: str) -> QueryType:
        """Déterminer le type de requête"""
        query_lower = query.lower()
        
        for pattern_type, patterns in self.TYPE_PATTERNS.items():
            for pattern in patterns:
                if re.search(pattern, query_lower):
                    return pattern_type
        
        return QueryType.OPEN_ENDED
    
    def _assess_complexity(self, query: str) -> ComplexityLevel:
        """Évaluer la complexité"""
        words = query.split()
        
        if len(words) <= 3:
            return ComplexityLevel.SIMPLE
        elif len(words) <= 10:
            return ComplexityLevel.MODERATE
        else:
            return ComplexityLevel.COMPLEX
    
    def _extract_keywords(self, query: str) -> List[str]:
        """Extraire les mots-clés"""
        # Mots vides
        stopwords = {"what", "is", "are", "a", "an", "the", "and", "or", "to", "in"}
        
        words = [w.lower() for w in re.findall(r"\b\w+\b", query)]
        keywords = [w for w in words if w not in stopwords and len(w) > 3]
        
        return list(set(keywords))[:5]  # Top 5 uniques
    
    def _extract_entities(self, query: str) -> List[str]:
        """Extraire les entités (mots capitalisés)"""
        # Mots capitalisés
        entities = re.findall(r"\b[A-Z][a-z]+(?:\s[A-Z][a-z]+)*\b", query)
        return list(set(entities))


class QuestionDecomposer:
    """Décompose les requêtes complexes en sous-questions"""
    
    def decompose(
        self,
        analysis: QueryAnalysis
    ) -> List[SubQuestion]:
        """Décomposer une requête complexe"""
        sub_questions = []
        
        query_lower = analysis.query.lower()
        
        # Cas 1: Comparative
        if analysis.requires_comparison:
            if "difference" in query_lower or "vs" in query_lower:
                parts = re.split(r"\s(?:and|vs\.?|versus)\s", analysis.query, flags=re.IGNORECASE)
                if len(parts) >= 2:
                    sub_questions.append(SubQuestion(
                        id=f"subq_{uuid.uuid4().hex[:8]}",
                        text=f"What is {parts[0].strip()}?",
                        parent_query=analysis.query,
                        importance=0.8,
                        reasoning="Need to understand first concept"
                    ))
                    sub_questions.append(SubQuestion(
                        id=f"subq_{uuid.uuid4().hex[:8]}",
                        text=f"What is {parts[1].strip()}?",
                        parent_query=analysis.query,
                        importance=0.8,
                        reasoning="Need to understand second concept"
                    ))
                    sub_questions.append(SubQuestion(
                        id=f"subq_{uuid.uuid4().hex[:8]}",
                        text=f"What are the key differences?",
                        parent_query=analysis.query,
                        importance=0.9,
                        reasoning="Compare the two concepts"
                    ))
        
        # Cas 2: Procédural (étapes)
        elif analysis.query_type == QueryType.PROCEDURAL:
            sub_questions.append(SubQuestion(
                id=f"subq_{uuid.uuid4().hex[:8]}",
                text=f"What are the prerequisites?",
                parent_query=analysis.query,
                importance=0.7
            ))
            sub_questions.append(SubQuestion(
                id=f"subq_{uuid.uuid4().hex[:8]}",
                text=f"What are the main steps?",
                parent_query=analysis.query,
                importance=0.9
            ))
            sub_questions.append(SubQuestion(
                id=f"subq_{uuid.uuid4().hex[:8]}",
                text=f"What are common mistakes?",
                parent_query=analysis.query,
                importance=0.6
            ))
        
        # Cas 3: Causal
        elif analysis.query_type == QueryType.CAUSAL:
            sub_questions.append(SubQuestion(
                id=f"subq_{uuid.uuid4().hex[:8]}",
                text=f"What is the context?",
                parent_query=analysis.query,
                importance=0.7
            ))
            sub_questions.append(SubQuestion(
                id=f"subq_{uuid.uuid4().hex[:8]}",
                text=f"What are the direct causes?",
                parent_query=analysis.query,
                importance=0.9
            ))
            sub_questions.append(SubQuestion(
                id=f"subq_{uuid.uuid4().hex[:8]}",
                text=f"What are the consequences?",
                parent_query=analysis.query,
                importance=0.8
            ))
        
        logger.info(f"Requête décomposée en {len(sub_questions)} sous-questions")
        
        return sub_questions


class ChainOfThoughtReasoner:
    """Raisonnement par étapes (Chain-of-Thought)"""
    
    def reason(
        self,
        query: str,
        analysis: QueryAnalysis,
        sub_questions: List[SubQuestion],
        sources: Optional[List[Dict]] = None
    ) -> List[ThinkingStep]:
        """Générer les étapes de raisonnement"""
        thinking_steps = []
        step_num = 1
        
        # Étape 1: Compréhension
        step = ThinkingStep(
            id=f"step_{uuid.uuid4().hex[:8]}",
            step_number=step_num,
            description="Understand the question",
            logic=f"Analyzed query type as {analysis.query_type.value} "
                  f"with {analysis.complexity.value} complexity",
            conclusion=f"Query has {len(analysis.keywords)} key keywords: "
                       f"{', '.join(analysis.keywords[:3])}",
            confidence=0.95
        )
        thinking_steps.append(step)
        step_num += 1
        
        # Étape 2: Décomposition
        if sub_questions:
            step = ThinkingStep(
                id=f"step_{uuid.uuid4().hex[:8]}",
                step_number=step_num,
                description="Decompose into sub-questions",
                logic=f"Complex query requires {len(sub_questions)} sub-questions",
                conclusion="Will address each sub-question systematically",
                confidence=0.9
            )
            thinking_steps.append(step)
            step_num += 1
        
        # Étape 3: Récupération de contexte
        if sources:
            step = ThinkingStep(
                id=f"step_{uuid.uuid4().hex[:8]}",
                step_number=step_num,
                description="Gather relevant information",
                logic=f"Retrieved {len(sources)} relevant sources",
                conclusion="Information covers all key aspects",
                confidence=0.85
            )
            thinking_steps.append(step)
            step_num += 1
        
        # Étape 4: Synthèse
        step = ThinkingStep(
            id=f"step_{uuid.uuid4().hex[:8]}",
            step_number=step_num,
            description="Synthesize answer",
            logic="Combine information to form comprehensive answer",
            conclusion="Ready to generate final response",
            confidence=0.9
        )
        thinking_steps.append(step)
        
        logger.info(f"Raisonnement généré: {len(thinking_steps)} étapes")
        
        return thinking_steps


class CoherenceChecker:
    """Vérification de cohérence du raisonnement"""
    
    def check(
        self,
        thinking_process: "ThinkingProcess"
    ) -> Tuple[float, List[str]]:
        """
        Vérifier la cohérence
        
        Returns:
            (score: 0-1, contradictions: list)
        """
        contradictions = []
        
        # Vérifier les contradictions entre étapes
        if len(thinking_process.thinking_steps) > 1:
            for i in range(len(thinking_process.thinking_steps) - 1):
                step1 = thinking_process.thinking_steps[i]
                step2 = thinking_process.thinking_steps[i + 1]
                
                # Vérifier si les conclusions se contredisent
                if self._are_contradictory(step1.conclusion, step2.conclusion):
                    contradictions.append(
                        f"Steps {step1.step_number} and {step2.step_number} may contradict"
                    )
        
        # Vérifier la confiance générale
        avg_confidence = sum(s.confidence for s in thinking_process.thinking_steps) / \
                        len(thinking_process.thinking_steps) if thinking_process.thinking_steps else 0
        
        # Score de cohérence
        coherence_score = avg_confidence
        if contradictions:
            coherence_score *= 0.8  # Pénalité pour contradictions
        
        logger.info(f"Cohérence vérifiée: score={coherence_score:.2f}, "
                   f"contradictions={len(contradictions)}")
        
        return coherence_score, contradictions
    
    @staticmethod
    def _are_contradictory(text1: str, text2: str) -> bool:
        """Détecter les contradictions simples"""
        # Très simplifié: chercher des négations opposées
        negations = ["not", "no", "none", "never"]
        
        text1_lower = text1.lower()
        text2_lower = text2.lower()
        
        text1_negated = any(neg in text1_lower for neg in negations)
        text2_negated = any(neg in text2_lower for neg in negations)
        
        # Simplification: si l'un dit "oui" et l'autre "non"
        return text1_negated != text2_negated


class ThinkingEngine:
    """Moteur de réflexion complet"""
    
    def __init__(self):
        """Initialiser le moteur"""
        self.analyzer = QueryAnalyzer()
        self.decomposer = QuestionDecomposer()
        self.reasoner = ChainOfThoughtReasoner()
        self.checker = CoherenceChecker()
        
        logger.info("Moteur de réflexion initialisé")
    
    def think(
        self,
        query: str,
        sources: Optional[List[Dict]] = None
    ) -> ThinkingProcess:
        """
        Processus de réflexion complet
        
        Args:
            query: La requête utilisateur
            sources: Sources récupérées (optionnel)
        
        Returns:
            ThinkingProcess complet
        """
        logger.info(f"Début du processus de réflexion pour: {query}")
        
        # Étape 1: Analyse
        analysis = self.analyzer.analyze(query)
        
        # Étape 2: Décomposition
        sub_questions = self.decomposer.decompose(analysis)
        
        # Étape 3: Raisonnement
        thinking_steps = self.reasoner.reason(
            query, analysis, sub_questions, sources
        )
        
        # Étape 4: Vérification
        coherence_score, contradictions = self.checker.check(
            ThinkingProcess(
                id=f"thinking_{uuid.uuid4().hex[:8]}",
                query=query,
                analysis=analysis,
                sub_questions=sub_questions,
                thinking_steps=thinking_steps
            )
        )
        
        # Créer le processus complet
        thinking_process = ThinkingProcess(
            id=f"thinking_{uuid.uuid4().hex[:8]}",
            query=query,
            analysis=analysis,
            sub_questions=sub_questions,
            thinking_steps=thinking_steps,
            coherence_score=coherence_score,
            contradictions=contradictions,
            final_answer_framework=self._generate_framework(analysis, sub_questions)
        )
        
        logger.info(f"Réflexion terminée: {len(thinking_steps)} étapes, "
                   f"cohérence={coherence_score:.2f}")
        
        return thinking_process
    
    @staticmethod
    def _generate_framework(analysis: QueryAnalysis, sub_questions: List[SubQuestion]) -> str:
        """Générer le framework de réponse"""
        if analysis.query_type == QueryType.COMPARATIVE:
            return "1. Define concept A\n2. Define concept B\n3. Compare key aspects"
        elif analysis.query_type == QueryType.PROCEDURAL:
            return "1. Prerequisites\n2. Step-by-step process\n3. Tips and common mistakes"
        elif analysis.query_type == QueryType.CAUSAL:
            return "1. Context\n2. Direct causes\n3. Secondary effects\n4. Overall impact"
        else:
            return "1. Definition\n2. Key aspects\n3. Examples"
