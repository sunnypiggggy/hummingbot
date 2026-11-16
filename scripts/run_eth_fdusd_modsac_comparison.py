"""Independent ETHFDUSD ModSAC/SAC experiment entry point; never trades."""
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from sac_runtime.modsac_experiment import main

if __name__=="__main__":main()
