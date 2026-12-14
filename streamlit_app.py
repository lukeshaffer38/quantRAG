"""Entry point for Streamlit Community Cloud (its default main file name).

The real app lives in rag-quant/app.py. This wrapper puts rag-quant/ on the import path
and runs it, so deploying with the default main file `streamlit_app.py` works.
"""
import runpy
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent / "rag-quant"
sys.path.insert(0, str(APP_DIR))
runpy.run_path(str(APP_DIR / "app.py"), run_name="__main__")
