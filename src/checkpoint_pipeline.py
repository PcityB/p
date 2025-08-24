from __future__ import annotations
import os
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List

import pandas as pd
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from app.database_models import (
    Base, Run, RunStatus, RunParameter, RunCheckpoint, CheckpointStatus,
    RunLog, Dataset, Pattern, Artifact, Performance
)
from src.kaggle_service import KaggleService
from src.template_grid_algorithm import TemplateGridPatternMiner, GAConfig
from src.walkforward import resample_to_timeframe, walkforward_partitions, slice_df_by_window

class PatternMiningPipeline:
    def __init__(self, database_url: str, runs_root: str = 'data/runs'):
        self.engine = create_engine(database_url, future=True)
        self.Session = sessionmaker(bind=self.engine, future=True)
        self.runs_root = Path(runs_root)
        self.runs_root.mkdir(parents=True, exist_ok=True)

    def _log(self, db, run_id: int, level: str, message: str, ctx: Dict[str, Any] = None):
        db.add(RunLog(run_id=run_id, level=level, message=message, context_json=ctx or {}))
        db.commit()

    def _checkpoint(self, db, run_id: int, stage: str, status: str,
                    metrics: Dict[str, Any] = None, artifacts: Dict[str, Any] = None):
        cp = RunCheckpoint(
            run_id=run_id, stage=stage, status=CheckpointStatus(status),
            started_at=datetime.utcnow() if status == CheckpointStatus.STARTED.value else None,
            finished_at=datetime.utcnow() if status == CheckpointStatus.COMPLETED.value else None,
            metrics_json=metrics or {}, artifact_index_json=artifacts or {}
        )
        db.add(cp); db.commit()

    def _run_dir(self, run_id: int) -> Path:
        d = self.runs_root / str(run_id)
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _read_first_csv(self, base_path: str) -> pd.DataFrame:
        for p in Path(base_path).rglob('*.csv'):
            df = pd.read_csv(p)
            return df
        raise RuntimeError('No CSV found in dataset')

    def run(self, run_id: int):
        with self.Session() as db:
            run = db.get(Run, run_id)
            if not run:
                return
            run.status = RunStatus.RUNNING; db.commit()
            rp = db.execute(select(RunParameter).where(RunParameter.run_id == run_id)).scalar_one_or_none()
            params = (rp.params_json if rp else {}) or {}

            # Dataset fetch
            self._checkpoint(db, run_id, 'dataset_fetched', 'started')
            ds = db.get(Dataset, run.dataset_id)
            svc = KaggleService(base_dir='data')
            meta = svc.download_dataset(ds.kaggle_ref, target_subdir=f'dataset_{ds.id}')
            self._checkpoint(db, run_id, 'dataset_fetched', 'completed', {'path': meta['path']})

            # Preprocess base
            self._checkpoint(db, run_id, 'preprocessed', 'started')
            raw = self._read_first_csv(meta['path'])
            raw.columns = [c.lower() for c in raw.columns]
            if 'timestamp' not in raw.columns:
                if 'date' in raw.columns:
                    raw['timestamp'] = pd.to_datetime(raw['date'])
                elif 'time' in raw.columns:
                    raw['timestamp'] = pd.to_datetime(raw['time'])
                else:
                    raw['timestamp'] = pd.date_range(start='2000-01-01', periods=len(raw), freq='T')
            if 'close' not in raw.columns:
                if 'bid' in raw.columns and 'ask' in raw.columns:
                    raw['close'] = (raw['bid'] + raw['ask'])/2
                elif 'price' in raw.columns:
                    raw['close'] = raw['price']
                else:
                    raise RuntimeError('No close/bid/ask/price column')
            raw = raw[['timestamp', 'close']].dropna().reset_index(drop=True)
            run_dir = self._run_dir(run_id)
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir/'preprocessed_base.csv').write_text(raw.to_csv(index=False))
            self._checkpoint(db, run_id, 'preprocessed', 'completed', {'rows': len(raw)},
                             {'preprocessed_base': str(run_dir/'preprocessed_base.csv')})

            # Timeframes to process
            timeframes: List[str] = params.get('timeframes') or [run.timeframe]
            discovery_method: str = params.get('discovery_method', 'ga')
            sim_threshold: float = float(params.get('similarity_threshold', 60.0))
            grid_dims = params.get('grid_dimensions', [(10,10),(15,10),(20,15),(25,15)])
            ga_cfg = params.get('ga_config', {})
            ga = GAConfig(**ga_cfg) if discovery_method == 'ga' else None

            # Walk-forward configuration
            wf_cfg = params.get('walkforward', {}) or {}
            train_years = int(wf_cfg.get('train_years', 2))
            test_months = int(wf_cfg.get('test_months', 6))
            step_months = int(wf_cfg.get('step_months', 6))

            overall_folds = 0
            overall_true = 0
            overall_total = 0

            for tf in timeframes:
                tf_dir = run_dir / f"timeframe={tf}"
                tf_dir.mkdir(parents=True, exist_ok=True)
                df_tf = resample_to_timeframe(raw, tf)
                folds = walkforward_partitions(df_tf, train_years=train_years, test_months=test_months, step_months=step_months)
                (tf_dir/'folds.json').write_text(json.dumps([{
                    'train_start': str(f['train_start']), 'train_end': str(f['train_end']),
                    'test_start': str(f['test_start']), 'test_end': str(f['test_end'])
                } for f in folds], indent=2))

                miner = TemplateGridPatternMiner(grid_dimensions=[tuple(g) for g in grid_dims],
                                                 similarity_threshold=sim_threshold)

                for fold_idx, fold in enumerate(folds, start=1):
                    fold_dir = tf_dir / f"fold={fold_idx:02d}"
                    fold_dir.mkdir(parents=True, exist_ok=True)
                    train_df = slice_df_by_window(df_tf, fold['train_start'], fold['train_end'])
                    test_df = slice_df_by_window(df_tf, fold['test_start'], fold['test_end'])

                    self._checkpoint(db, run_id, 'pattern_creation_done', 'started',
                                     {'timeframe': tf, 'fold': fold_idx})
                    if discovery_method == 'ga':
                        protos = miner.discover_prototypes(train_df, tf, method='ga', max_per_grid=int(params.get('max_prototypes_per_grid', 250)), ga=ga)
                    else:
                        protos = miner.discover_prototypes(train_df, tf, method='scan', max_per_grid=int(params.get('max_prototypes_per_grid', 250)))
                    (fold_dir/'prototypes.json').write_text(json.dumps(protos))

                    for grid_key, plist in protos.items():
                        for p in plist:
                            db.add(Pattern(run_id=run_id, grid_dim=grid_key,
                                           pic_code=','.join(map(str, p['pic_code'])),
                                           similarity_threshold=miner.similarity_threshold,
                                           pips_range=float(p['pips_range']), occurrences=int(p['occurrences'])))
                    db.commit()
                    self._checkpoint(db, run_id, 'pattern_creation_done', 'completed',
                                     {'grids': len(protos), 'timeframe': tf, 'fold': fold_idx},
                                     {'prototypes': str(fold_dir/'prototypes.json')})

                    self._checkpoint(db, run_id, 'pattern_matching_done', 'started',
                                     {'timeframe': tf, 'fold': fold_idx})
                    matches = miner.match(test_df, protos)
                    pd.DataFrame(matches).to_csv(fold_dir/'matches.csv', index=False)
                    self._checkpoint(db, run_id, 'pattern_matching_done', 'completed',
                                     {'matches': len(matches), 'timeframe': tf, 'fold': fold_idx},
                                     {'matches': str(fold_dir/'matches.csv')})

                    self._checkpoint(db, run_id, 'validation_done', 'started',
                                     {'timeframe': tf, 'fold': fold_idx})
                    evals = miner.evaluate_predictions(test_df, matches, tf)
                    eval_df = pd.DataFrame(evals)
                    eval_df.to_csv(fold_dir/'predictions.csv', index=False)
                    fold_true = int(eval_df['result'].sum()) if not eval_df.empty else 0
                    fold_total = int(len(eval_df))
                    overall_true += fold_true
                    overall_total += fold_total
                    overall_folds += 1
                    self._checkpoint(db, run_id, 'validation_done', 'completed',
                                     {'predictions': fold_total, 'acc': (fold_true/fold_total) if fold_total else None,
                                      'timeframe': tf, 'fold': fold_idx},
                                     {'predictions': str(fold_dir/'predictions.csv')})

            net_profit_units = float(overall_true - (overall_total - overall_true))
            acc = (overall_true / overall_total) if overall_total else 0.0
            perf = Performance(run_id=run_id, sharpe=0.0, sortino=0.0, t_stat=0.0,
                               win_rate=acc, exposure=0.0, net_profit=net_profit_units)
            db.add(perf); db.commit()

            for p in ['preprocessed_base.csv']:
                db.add(Artifact(run_id=run_id, artifact_type=p, uri=str(run_dir/p), size_bytes=(run_dir/p).stat().st_size))
            db.commit()

            self._log(db, run_id, 'INFO', f"Walk-forward folds: {overall_folds}, total preds: {overall_total}, accuracy: {acc:.4f}")
            run.status = RunStatus.COMPLETED; db.commit()
