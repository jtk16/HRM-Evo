"""
Test script for the LeanRAG dashboard
Quick test to verify dashboard functionality
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

try:
    from src.dashboard.leanrag_explorer import LeanRAGExplorer
    print("[OK] LeanRAG Explorer import successful")
    
    from src.dashboard.thought_visualizer import ThoughtVisualizer
    print("[OK] Thought Visualizer import successful")
    
    # Test basic initialization
    explorer = LeanRAGExplorer()
    print("[OK] Dashboard initialization successful")
    
    # Test data collection (small sample)
    print("[INFO] Collecting sample exploration data...")
    explorer.collect_exploration_sequence(5)  # Small test
    print("[OK] Data collection successful")
    
    print("\n[SUCCESS] All dashboard components ready!")
    print("Launch with: python dashboard_launcher.py --mode combined")
    
except ImportError as e:
    print(f"[ERROR] Import error: {e}")
    print("Install missing dependencies with: pip install -r requirements.txt")
except Exception as e:
    print(f"[ERROR] Error: {e}")
    print("Check that all components are properly installed")