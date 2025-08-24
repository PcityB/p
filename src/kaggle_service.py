
import os
import hashlib
from pathlib import Path
from typing import Dict, Any, List

class KaggleService:
    def __init__(self, base_dir: str = 'data'):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def authenticate(self):
        import kaggle
        api = kaggle.KaggleApi()
        api.authenticate()
        return api

    def dataset_search(self, query: str, max_results: int = 10) -> List[Dict[str, Any]]:
        api = self.authenticate()
        results = api.dataset_list(search=query)[:max_results]
        out = []
        for d in results:
            out.append({'ref': d.ref, 'title': d.title, 'size': d.size, 'lastUpdated': d.lastUpdated})
        return out

    def download_dataset(self, kaggle_ref: str, target_subdir: str) -> Dict[str, Any]:
        api = self.authenticate()
        out_dir = self.base_dir / target_subdir
        out_dir.mkdir(parents=True, exist_ok=True)
        api.dataset_download_files(kaggle_ref, path=str(out_dir), quiet=False, unzip=True)
        # Compute hash of contents
        h = hashlib.sha256()
        for p in sorted(out_dir.rglob('*')):
            if p.is_file():
                h.update(p.read_bytes())
        return {'path': str(out_dir), 'content_hash': h.hexdigest()}
