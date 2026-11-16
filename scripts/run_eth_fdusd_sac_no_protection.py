"""Actual fresh evaluation, historical fiveSAC seeds, no hard10% protection."""
from pathlib import Path
import sys

root=Path(__file__).resolve().parents[1]
if str(root) not in sys.path:
    sys.path.insert(0,str(root))

from sac_runtime.rerun_no_protection import main

if __name__=="__main__":
    main()
