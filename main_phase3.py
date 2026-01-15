"""
Phase 3: Application complète

Démontre Thinking + Memory avec exemples interactifs.
"""

import logging
import sys
import json
from typing import Optional
from datetime import datetime

from src.modules.thinking import ThinkingEngine, ThinkingStrategy
from src.modules.memory import MemoryManager
from src.modules.phase3_config import (
    Phase3ConfigPresets, get_phase3_config, set_phase3_config
)


# Configuration du logging
def setup_logging(log_level: str = "INFO"):
    """Configurer le logging"""
    logging.basicConfig(
        level=getattr(logging, log_level),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('logs/phase3.log', mode='a', encoding='utf-8'),
            logging.StreamHandler()
        ]
    )


class Phase3Application:
    """Application Phase 3 complète"""
    
    def __init__(self, profile: str = "development"):
        """
        Initialiser l'application
        
        Args:
            profile: development, production, fast, deep, conversational
        """
        # Charger config
        config = Phase3ConfigPresets.development()
        if profile == "production":
            config = Phase3ConfigPresets.production()
        elif profile == "fast":
            config = Phase3ConfigPresets.fast()
        elif profile == "deep":
            config = Phase3ConfigPresets.deep()
        elif profile == "conversational":
            config = Phase3ConfigPresets.conversational()
        
        set_phase3_config(config)
        setup_logging(config.log_level)
        
        # Initialiser composants
        self.thinking_engine = ThinkingEngine()
        self.memory_manager = MemoryManager()
        self.config = config
        
        print(f"\n✓ Phase 3 Application initialisée ({profile})")
        print(f"  - Thinking strategy: {config.thinking.thinking_strategy.value}")
        print(f"  - Memory persistence: {config.memory.persistence_mode.value}")
    
    def demo_mode(self):
        """Mode démo avec exemples pré-définis"""
        print("\n" + "="*70)
        print("PHASE 3 DEMO - Thinking + Memory")
        print("="*70)
        
        # Créer une session
        session = self.memory_manager.create_session(
            user_id="demo_user",
            title="Phase 3 Demonstration"
        )
        print(f"\n📋 Session créée: {session.id}")
        
        # Exemples de requêtes
        examples = [
            {
                "query": "What is artificial intelligence?",
                "description": "Factual question"
            },
            {
                "query": "Compare machine learning and deep learning",
                "description": "Comparative question"
            },
            {
                "query": "How to train a neural network?",
                "description": "Procedural question"
            },
            {
                "query": "Why is data science important?",
                "description": "Causal question"
            }
        ]
        
        for i, example in enumerate(examples, 1):
            print(f"\n{'─'*70}")
            print(f"Example {i}: {example['description']}")
            print(f"{'─'*70}")
            
            query = example['query']
            print(f"\n👤 User: {query}\n")
            
            # Thinking process
            print("🧠 Thinking Process:")
            thinking = self.thinking_engine.think(query)
            
            print(f"  • Query Type: {thinking.analysis.query_type.value}")
            print(f"  • Complexity: {thinking.analysis.complexity.value}")
            print(f"  • Keywords: {', '.join(thinking.analysis.keywords[:3])}")
            print(f"  • Reasoning Steps: {len(thinking.thinking_steps)}")
            print(f"  • Sub-questions: {len(thinking.sub_questions)}")
            print(f"  • Coherence Score: {thinking.coherence_score:.2f}")
            
            # Display reasoning steps
            print(f"\n  Reasoning Steps:")
            for step in thinking.thinking_steps[:3]:  # Afficher les 3 premières
                print(f"    Step {step.step_number}: {step.description}")
                print(f"      → {step.conclusion[:60]}...")
            
            # Save to memory
            assistant_response = f"Based on the analysis, here's what I found about '{query.split()[3:5]}'..."
            
            turn = self.memory_manager.add_turn(
                user_message=query,
                assistant_message=assistant_response,
                thinking_process=json.dumps(thinking.to_dict())
            )
            
            print(f"\n💾 Saved to memory: {turn.id}")
            print(f"🤖 Assistant: {assistant_response}\n")
        
        # Statistics
        print(f"\n{'─'*70}")
        print("Session Statistics:")
        print(f"{'─'*70}")
        
        stats = self.memory_manager.get_statistics()
        print(f"  • Messages in Short-Term Memory: {stats['short_term_messages']}")
        print(f"  • Conversation Turns: {stats['current_session_turns']}")
        print(f"  • Entities Tracked: {stats['contextual_entities']}")
        print(f"  • Topics Tracked: {stats['contextual_topics']}")
        
        # Show conversation context
        context = self.memory_manager.get_conversation_context(max_turns=2)
        print(f"\n  Last 2 turns context:")
        for i, msg in enumerate(context[-4:], 1):
            role = "👤" if msg['role'] == 'user' else "🤖"
            print(f"    {i}. {role} {msg['content'][:50]}...")
        
        # Save session
        self.memory_manager.save_session()
        print(f"\n✓ Session sauvegardée à la base de données")
    
    def interactive_mode(self):
        """Mode interactif"""
        print("\n" + "="*70)
        print("PHASE 3 INTERACTIVE MODE")
        print("="*70)
        
        session = self.memory_manager.create_session(
            title="Interactive Session"
        )
        
        print(f"\nSession créée: {session.id}")
        print("\nCommandes disponibles:")
        print("  • Type your question and press Enter")
        print("  • Type 'context' to see conversation context")
        print("  • Type 'stats' to see memory statistics")
        print("  • Type 'save' to save the session")
        print("  • Type 'exit' to quit\n")
        
        while True:
            try:
                user_input = input("\n👤 You: ").strip()
                
                if not user_input:
                    continue
                
                if user_input.lower() == 'exit':
                    print("\nSaving session...")
                    self.memory_manager.save_session()
                    print("✓ Session saved. Goodbye!")
                    break
                
                elif user_input.lower() == 'context':
                    context = self.memory_manager.get_conversation_context()
                    print("\n📝 Conversation Context:")
                    for msg in context[-4:]:
                        role = "User" if msg['role'] == 'user' else "Assistant"
                        print(f"  {role}: {msg['content'][:60]}...")
                
                elif user_input.lower() == 'stats':
                    stats = self.memory_manager.get_statistics()
                    print("\n📊 Memory Statistics:")
                    print(f"  • Short-term messages: {stats['short_term_messages']}")
                    print(f"  • Conversation turns: {stats['current_session_turns']}")
                    print(f"  • Entities: {stats['contextual_entities']}")
                    print(f"  • Topics: {stats['contextual_topics']}")
                
                elif user_input.lower() == 'save':
                    self.memory_manager.save_session()
                    print("✓ Session saved")
                
                else:
                    # Process query with thinking
                    print("\n🧠 Thinking...\n")
                    thinking = self.thinking_engine.think(user_input)
                    
                    # Generate response (simplified)
                    response = self._generate_response(thinking)
                    
                    # Save to memory
                    self.memory_manager.add_turn(
                        user_message=user_input,
                        assistant_message=response,
                        thinking_process=json.dumps(thinking.to_dict())
                    )
                    
                    print(f"🤖 Assistant: {response}")
                    print(f"\n   [Query Type: {thinking.analysis.query_type.value}, "
                          f"Coherence: {thinking.coherence_score:.2f}]")
            
            except KeyboardInterrupt:
                print("\n\nExiting...")
                break
            except Exception as e:
                print(f"Error: {e}")
    
    @staticmethod
    def _generate_response(thinking) -> str:
        """Générer une réponse basique"""
        if thinking.analysis.requires_comparison:
            return f"Based on my analysis, here are the key differences between the concepts you mentioned. " \
                   f"I identified {len(thinking.sub_questions)} aspects to compare."
        elif thinking.analysis.query_type.value == "procedural":
            return f"Here are the steps to follow: First, I recommend checking the prerequisites. " \
                   f"Then, follow the {len(thinking.thinking_steps)} main steps I've outlined."
        elif thinking.analysis.query_type.value == "causal":
            return f"The main reasons are: Based on the context and analysis, " \
                   f"there are {len(thinking.thinking_steps)} key factors to consider."
        else:
            return f"Based on my understanding, {', '.join(thinking.analysis.keywords[:2])} " \
                   f"are important aspects to consider. I've thought through this with " \
                   f"{len(thinking.thinking_steps)} reasoning steps."
    
    def test_thinking_strategies(self):
        """Tester les différentes stratégies"""
        print("\n" + "="*70)
        print("TESTING THINKING STRATEGIES")
        print("="*70)
        
        query = "Compare Python and Java for web development"
        
        strategies = [
            ("Simple", Phase3ConfigPresets.fast()),
            ("Standard", Phase3ConfigPresets.development()),
            ("Deep", Phase3ConfigPresets.deep())
        ]
        
        for name, config in strategies:
            print(f"\n📊 Strategy: {name}")
            print(f"   Thinking Strategy: {config.thinking.thinking_strategy.value}")
            
            # Thinking with this strategy
            thinking = self.thinking_engine.think(query)
            
            print(f"   • Sub-questions: {len(thinking.sub_questions)}")
            print(f"   • Reasoning steps: {len(thinking.thinking_steps)}")
            print(f"   • Coherence score: {thinking.coherence_score:.2f}")


def main():
    """Fonction principale"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Phase 3 Application")
    parser.add_argument("--mode", choices=["demo", "interactive", "test"], 
                       default="demo", help="Mode d'exécution")
    parser.add_argument("--profile", choices=["development", "production", "fast", "deep", "conversational"],
                       default="development", help="Profil de configuration")
    
    args = parser.parse_args()
    
    # Create application
    app = Phase3Application(profile=args.profile)
    
    # Run mode
    if args.mode == "demo":
        app.demo_mode()
    elif args.mode == "interactive":
        app.interactive_mode()
    elif args.mode == "test":
        app.test_thinking_strategies()
    
    print("\n" + "="*70)
    print("✓ Phase 3 Application - End")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
