"""LIAR data ingestion. Owner: Anushka."""
from pathlib import Path
import pandas as pd

def load_liar_split(split: str, data_dir: Path) -> pd.DataFrame:
    """Load one official split after confirming the original TSV schema."""
    raise NotImplementedError("Implement after inspecting the original LIAR TSV schema.")
