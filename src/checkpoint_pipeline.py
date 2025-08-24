
import os
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Dict, Any

import pandas as pd
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from app.database_models import Base, Run, RunStatus, RunParameter, RunCheckpoint, CheckpointStatus, RunLog, Dataset, Instrument, Pattern, Prediction, Artifact, Performance
from src.kaggle_service import KaggleService
from src.template_grid_algorithm import TemplateGridPatternMiner
from src.notebook_generator import NotebookGenerator

class PatternMiningPipeline:
    def __init__(self, database_url: str, runs_root: str = 'data/runs'):
        self.engine = create_engine(database_url, future=True)
        self.Session = sessionmaker(bind=self.engine, future=True)
        self.runs_root = Path(runs_root)
        self.runs_root.mkdir(parents=True, exist_ok=True)

    def _log(self, db, run_id: int, level: str, message: str, ctx: Dict[str, Any] = None):
        db.add(RunLog(run_id=run_id, level=level, message=message, context_json=ctx or {}))
        db.commit()

    def _checkpoint(self, db, run_id: int, stage: str, status: str, metrics: Dict[str, Any] = None, artifacts: Dict[str, Any] = None):
        cp = RunCheckpoint(run_id=run_id, stage=stage, status=CheckpointStatus(status),
                           started_at=datetime.utcnow() if status==CheckpointStatus.STARTED.value else None,
                           finished_at=datetime.utcnow() if status==CheckpointStatus.COMPLETED.value else None,
                           metrics_json=metrics or {}, artifact_index_json=artifacts or {})
        db.add(cp)
        db.commit()

    def _run_dir(self, run_id: int) -> Path:
        d = self.runs_root / str(run_id)
        d.mkdir(parents=True, exist_ok=True)
        return d

    def run(self, run_id: int):
        with self.Session() as db:
            run = db.get(Run, run_id)
            if not run:
                return
            run.status = RunStatus.RUNNING
            db.commit()
            rp = db.execute(select(RunParameter).where(RunParameter.run_id==run_id)).scalar_one()
            params = rp.params_json
            # Stage 1: dataset_fetched
            self._checkpoint(db, run_id, 'dataset_fetched', 'started')
            ds = db.get(Dataset, run.dataset_id)
            svc = KaggleService(base_dir='data')
            meta = svc.download_dataset(ds.kaggle_ref, target_subdir=f'dataset_{ds.id}')
            self._checkpoint(db, run_id, 'dataset_fetched', 'completed', {'path': meta['path']}, {})
            self._log(db, run_id, 'INFO', f"Dataset fetched at {meta['path']}")

            # Stage 2: preprocessed
            self._checkpoint(db, run_id, 'preprocessed', 'started')
            df = None
            for p in Path(meta['path']).rglob('*.csv'):
                df = pd.read_csv(p)
                break
            if df is None:
                raise RuntimeError('No CSV found in dataset')
            # normalize columns
            rename = {c.lower(): c.lower() for c in df.columns}
            df = df.rename(columns=rename)
            if 'timestamp' not in df.columns:
                if 'date' in df.columns:
                    df['timestamp'] = pd.to_datetime(df['date'])
                elif 'time' in df.columns:
                    df['timestamp'] = pd.to_datetime(df['time'])
                else:
                    df['timestamp'] = pd.date_range(start='2000-01-01', periods=len(df), freq='T')
            if 'close' not in df.columns:
                # if bid/ask present, take mean
                if 'bid' in df.columns and 'ask' in df.columns:
                    df['close'] = (df['bid'] + df['ask'])/2
                elif 'price' in df.columns:
                    df['close'] = df['price']
                else:
                    raise RuntimeError('No close/bid/ask/price column')
            df = df[['timestamp','close']].dropna().reset_index(drop=True)
            run_dir = self._run_dir(run_id)
            df.to_csv(run_dir/'preprocessed.csv', index=False)
            self._checkpoint(db, run_id, 'preprocessed', 'completed', {'rows': len(df)}, {'preprocessed': str(run_dir/'preprocessed.csv')})

            # Stage 3: pattern_creation_done
            self._checkpoint(db, run_id, 'pattern_creation_done', 'started')
            miner = TemplateGridPatternMiner(grid_dimensions=[tuple(g) for g in params.get('grid_dimensions', [(10,10),(15,10),(20,15),(25,15)])], similarity_threshold=float(params.get('similarity_threshold', 60.0)))
            prototypes = miner.discover_prototypes(df, timeframe=run.timeframe, max_per_grid=50)
            with open(run_dir/'prototypes.json','w') as f:
                json.dump(prototypes, f)
            # persist basic pattern rows
            for grid_key, plist in prototypes.items():
                for p in plist:
                    db.add(Pattern(run_id=run_id, grid_dim=grid_key, pic_code=','.join(map(str,p['pic_code'])), similarity_threshold=miner.similarity_threshold, pips_range=p['pips_range'], occurrences=p['occurrences']))
            db.commit()
            self._checkpoint(db, run_id, 'pattern_creation_done', 'completed', {'grids': len(prototypes)}, {'prototypes': str(run_dir/'prototypes.json')})

            # Stage 4: pattern_matching_done
            self._checkpoint(db, run_id, 'pattern_matching_done', 'started')
            matches = miner.match(df, prototypes)
            pd.DataFrame(matches).to_csv(run_dir/'matches.csv', index=False)
            self._checkpoint(db, run_id, 'pattern_matching_done', 'completed', {'matches': len(matches)}, {'matches': str(run_dir/'matches.csv')})

            # Stage 5: validation_done
            self._checkpoint(db, run_id, 'validation_done', 'started')
            evals = miner.evaluate_predictions(df, matches, run.timeframe)
            eval_df = pd.DataFrame(evals)
            eval_df.to_csv(run_dir/'predictions.csv', index=False)
            # Simple aggregate accuracy by predicate
            if not eval_df.empty:
                acc = eval_df.groupby(['grid', eval_df['predicate'].apply(lambda x: f"{x['type']}_{x['horizon']}")])['result'].mean().reset_index()
                acc.to_csv(run_dir/'accuracy.csv', index=False)
            self._checkpoint(db, run_id, 'validation_done', 'completed', {'predictions': len(evals)}, {'predictions': str(run_dir/'predictions.csv')})

            # Stage 6: strategy_sim_done (placeholder simple PnL calc)
            self._checkpoint(db, run_id, 'strategy_sim_done', 'started')
            # For brevity: compute naive net_profit = (#true - #false) * unit
            true_ct = int(eval_df['result'].sum()) if not eval_df.empty else 0
            false_ct = int((~eval_df['result']).sum()) if not eval_df.empty else 0
            net_profit = (true_ct - false_ct) * 1.0
            perf = Performance(run_id=run_id, sharpe=0.0, sortino=0.0, t_stat=0.0, win_rate=(true_ct/(true_ct+false_ct)) if (true_ct+false_ct)>0 else 0.0, exposure=0.0, net_profit=net_profit)
            db.add(perf)
            db.commit()
            self._checkpoint(db, run_id, 'strategy_sim_done', 'completed', {'net_profit_units': net_profit}, {})

            # Stage 7: notebook_generated
            self._checkpoint(db, run_id, 'notebook_generated', 'started')
            nb = NotebookGenerator()
            nb_paths = nb.generate(run_id=run_id, run_dir=str(run_dir))
            self._checkpoint(db, run_id, 'notebook_generated', 'completed', {}, {'ipynb': nb_paths.get('ipynb'), 'html': nb_paths.get('html')})

            # Stage 8: artifacts_uploaded (local filesystem)
            self._checkpoint(db, run_id, 'artifacts_uploaded', 'started')
            # register artifacts
            arts = [
                ('preprocessed', str(run_dir/'preprocessed.csv')),
                ('prototypes', str(run_dir/'prototypes.json')),
                ('matches', str(run_dir/'matches.csv')),
                ('predictions', str(run_dir/'predictions.csv')),
                ('notebook', nb_paths.get('ipynb')),
                ('notebook_html', nb_paths.get('html'))
            ]
            for t, uri in arts:
                if uri and Path(uri).exists():
                    size = Path(uri).stat().st_size
                    db.add(Artifact(run_id=run_id, artifact_type=t, uri=uri, size_bytes=size))
            db.commit()
            self._checkpoint(db, run_id, 'artifacts_uploaded', 'completed')

            run.status = RunStatus.COMPLETED
            db.commit()
