"""Compatibility entry point for the all-attempt rank calculator.

The old reconstruction-only spread pool excluded shortcuts and copied input.
It is no longer used. Pass score paths as for scripts/rank.py.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.rank import main
if __name__=='__main__': main()
