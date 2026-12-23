"""Run the complete training workflow: dataset, models, evaluation and charts."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
subprocess.run([sys.executable, str(ROOT / "src" / "data_generation.py")], check=True)
subprocess.run([sys.executable, str(ROOT / "src" / "train_model.py")], check=True)
subprocess.run([sys.executable, str(ROOT / "src" / "visualize.py")], check=True)
print("\nProject preparation completed. Start the interface with: streamlit run app.py")
