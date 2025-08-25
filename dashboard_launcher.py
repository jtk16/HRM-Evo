"""
LeanRAG Dashboard Launcher
Launch the interactive dashboard for exploring LeanRAG agent's thoughts
"""

import sys
import argparse
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.dashboard.leanrag_explorer import LeanRAGExplorer
from src.dashboard.thought_visualizer import ThoughtVisualizer, launch_combined_dashboard


def main():
    parser = argparse.ArgumentParser(description="Launch LeanRAG exploration dashboard")
    parser.add_argument(
        "--model", 
        type=str, 
        help="Path to trained model file (.pt)"
    )
    parser.add_argument(
        "--mode", 
        choices=["explore", "thoughts", "combined"], 
        default="combined",
        help="Dashboard mode"
    )
    parser.add_argument(
        "--steps", 
        type=int, 
        default=50,
        help="Number of exploration steps to collect"
    )
    
    args = parser.parse_args()
    
    try:
        if args.mode == "combined":
            launch_combined_dashboard(args.model)
        
        elif args.mode == "explore":
            explorer = LeanRAGExplorer(args.model)
            explorer.collect_exploration_sequence(args.steps)
            explorer.launch_dashboard()
        
        elif args.mode == "thoughts":
            # First collect data
            explorer = LeanRAGExplorer(args.model)
            explorer.collect_exploration_sequence(args.steps)
            
            # Launch thought visualizer
            thought_viz = ThoughtVisualizer(explorer.agent, explorer.exploration_history)
            thought_viz.launch_thought_viewer()
    
    except Exception as e:
        print(f"Error launching dashboard: {e}")
        print("Make sure you have matplotlib, seaborn, and scikit-learn installed:")
        print("pip install matplotlib seaborn scikit-learn")
        sys.exit(1)


if __name__ == "__main__":
    main()