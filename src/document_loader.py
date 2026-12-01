"""Load UTF-8 knowledge documents from a local directory."""
from pathlib import Path
from typing import Dict, List

SUPPORTED_SUFFIXES = {".txt", ".md"}

def load_documents(directory: str | Path) -> List[Dict[str, str]]:
    path = Path(directory)
    if not path.exists():
        raise FileNotFoundError(f"Knowledge directory does not exist: {path}")
    docs = []
    for file_path in sorted(path.rglob("*")):
        if file_path.is_file() and file_path.suffix.lower() in SUPPORTED_SUFFIXES:
            text = file_path.read_text(encoding="utf-8").strip()
            if text:
                docs.append({
                    "source": file_path.name,
                    "path": str(file_path),
                    "text": text,
                })
    if not docs:
        raise ValueError(f"No non-empty .txt or .md documents found in {path}")
    return docs
