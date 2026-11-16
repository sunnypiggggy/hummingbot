"""Run the explicitly frozen expanded SAC seed3 evaluation matrix."""
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1]
if str(root) not in sys.path:
    sys.path.insert(0, str(root))

from sac_runtime.expanded_evaluation import main

if __name__ == "__main__":
    main()
