"""Run the frozen launcher entry with isolated build caches."""
import os
from pathlib import Path
import runpy
here=Path(__file__).resolve().parent
os.environ["TORCH_EXTENSIONS_DIR"]=str(Path(os.environ["SIMTOOLREAL_RUN_DIR"])/"runtime_cache/torch_extensions")
runpy.run_path(str(here/"entry.py"),run_name="__main__")
