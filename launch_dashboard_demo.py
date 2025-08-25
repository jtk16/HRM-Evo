"""
Demo script for launching the enhanced LeanRAG dashboard
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

def main():
    print("🧠 LeanRAG Enhanced Dashboard Demo")
    print("=" * 50)
    
    try:
        from src.dashboard.leanrag_explorer import LeanRAGExplorer
        
        # Check for trained model
        model_path = "models/hrm_leanrag_ultra_seed1234.pt"
        
        if Path(model_path).exists():
            print(f"📁 Found trained model: {model_path}")
            explorer = LeanRAGExplorer(model_path)
        else:
            print("🔄 No trained model found, creating fresh agent...")
            print("💡 Run 'python main.py --mode ultra' first to train a model")
            explorer = LeanRAGExplorer()
        
        print("\n🔍 Enhanced Dashboard Features:")
        print("• RGB overlay visualization in top-right decoder panel")
        print("• Red channel: Predicted distribution")
        print("• Blue channel: True distribution")  
        print("• Green channel: Agreement areas")
        print("• Yellow dot: Agent position")
        print("• Action indicators and performance metrics")
        print("• Improved layout with better proportions")
        
        # Collect exploration data
        print(f"\n📊 Collecting exploration sequence...")
        explorer.collect_exploration_sequence(30)
        
        print(f"\n🚀 Launching enhanced dashboard...")
        print("Controls:")
        print("• Use slider to navigate frames")
        print("• Click 'Play' for auto-playback")
        print("• Click 'Save Seq' to export data")
        
        # Launch dashboard
        explorer.launch_dashboard(figsize=(18, 12))
        
    except ImportError as e:
        print(f"❌ Missing dependencies: {e}")
        print("Install with: pip install -r requirements.txt")
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()