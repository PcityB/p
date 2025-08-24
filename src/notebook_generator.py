
from pathlib import Path
from typing import Dict
import json
import nbformat as nbf

class NotebookGenerator:
    def generate(self, run_id: int, run_dir: str) -> Dict[str, str]:
        rd = Path(run_dir)
        nb = nbf.v4.new_notebook()
        nb.cells = [
            nbf.v4.new_markdown_cell(f"# Intraday Pattern Miner
Run ID: {run_id}"),
            nbf.v4.new_code_cell("import pandas as pd
import json
"),
            nbf.v4.new_markdown_cell("## Prototypes"),
            nbf.v4.new_code_cell("protos = json.load(open('prototypes.json'))
list(protos.keys())"),
            nbf.v4.new_markdown_cell("## Matches"),
            nbf.v4.new_code_cell("import pandas as pd
matches = pd.read_csv('matches.csv')
print(matches.shape)
matches.head()"),
            nbf.v4.new_markdown_cell("## Predictions"),
            nbf.v4.new_code_cell("preds = pd.read_csv('predictions.csv')
preds['result'].mean() if len(preds)>0 else None")
        ]
        ipynb_path = rd/'analysis.ipynb'
        nbf.write(nb, str(ipynb_path))

        # Export HTML if nbconvert available
        html_path = None
        try:
            import nbconvert
            from nbconvert import HTMLExporter
            html_exporter = HTMLExporter()
            body, _ = html_exporter.from_notebook_node(nb)
            html_path = rd/'analysis.html'
            html_path.write_text(body)
        except Exception:
            pass
        return {'ipynb': str(ipynb_path), 'html': str(html_path) if html_path else ''}
