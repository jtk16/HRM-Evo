"""
Test improved dashboard visuals with a trained model
"""

import sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for testing

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

try:
    from src.dashboard.leanrag_explorer import LeanRAGExplorer
    
    # Test with trained model
    model_path = "models/hrm_leanrag_ultra_seed1234.pt"
    if Path(model_path).exists():
        print(f"[INFO] Testing dashboard with trained model: {model_path}")
        explorer = LeanRAGExplorer(model_path)
    else:
        print("[INFO] No trained model found, using fresh agent")
        explorer = LeanRAGExplorer()
    
    # Collect exploration sequence
    print("[INFO] Collecting exploration sequence...")
    explorer.collect_exploration_sequence(20)
    
    # Test the enhanced visualization components
    print("[INFO] Testing enhanced visualization components...")
    
    # Test single step analysis
    step_info = explorer.exploration_history[5]
    print(f"Sample step info keys: {list(step_info.keys())}")
    
    if 'decoder' in step_info:
        print("[OK] Decoder information available")
        
    if 'action_selection' in step_info:
        action = step_info['action_selection']['chosen_action']
        print(f"[OK] Action selection available: {action}")
        
    if 'high_level_update' in step_info:
        subgraph_size = step_info['high_level_update']['subgraph_size']
        print(f"[OK] Subgraph information available: {subgraph_size} nodes")
    
    print("\n[SUCCESS] Enhanced dashboard components ready!")
    print("Launch with: python dashboard_launcher.py --model models/hrm_leanrag_ultra_seed1234.pt")
    
except Exception as e:
    print(f"[ERROR] Dashboard test failed: {e}")
    import traceback
    traceback.print_exc()