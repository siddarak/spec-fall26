"""Print the tables in the final paper from the stored primary replies."""
from pathlib import Path
import runpy

if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).resolve().parent / "research/EXP-010-author-reviewed-results.py"), run_name="__main__")
