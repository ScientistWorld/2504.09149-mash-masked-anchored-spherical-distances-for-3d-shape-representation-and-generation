"""Run the current bundled final audit (legacy entry point).

No wall-clock deadline or partial queue selection is used. See final_audit.py.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.hardening.final_audit import main
if __name__=='__main__': main()
