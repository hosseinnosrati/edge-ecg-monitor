"""Download the three PhysioNet databases used in the paper into ./data.

  mitdb    MIT-BIH Arrhythmia Database                  -> data/mitdb/mit-bih-arrhythmia-database-1.0.0
  incartdb St Petersburg INCART 12-lead Arrhythmia DB   -> data/incartdb
  svdb     MIT-BIH Supraventricular Arrhythmia Database -> data/svdb

Usage: python scripts/download_data.py [mitdb] [incartdb] [svdb]   (default: all three)
"""
import os, sys, wfdb
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TARGETS = {"mitdb": "data/mitdb/mit-bih-arrhythmia-database-1.0.0", "incartdb": "data/incartdb", "svdb": "data/svdb"}
for name in (sys.argv[1:] or list(TARGETS)):
    dest = os.path.join(ROOT, TARGETS[name]); os.makedirs(dest, exist_ok=True)
    print(f"downloading {name} -> {dest}", flush=True)
    wfdb.dl_database(name, dest)
