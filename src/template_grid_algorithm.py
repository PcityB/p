
from typing import List, Dict, Any, Tuple
import numpy as np
import pandas as pd

Predicate = Dict[str, Any]

TIMEFRAME_PIP_THRESHOLDS = {
    '1min': [(1, -2, 2), (5, -5, 5), (10, -10, 10), (20, -15, 15), (50, -30, 30)],
    '20min': [(1, -5, 5), (5, -12, 12), (10, -25, 25), (20, -35, 35), (50, -50, 50)],
    '60min': [(1, -10, 10), (5, -20, 20), (10, -35, 35), (20, -45, 45), (50, -80, 80)],
}

class TemplateGridPatternMiner:
    def __init__(self, grid_dimensions: List[Tuple[int,int]] = None, similarity_threshold: float = 60.0,
                 tt_diff: int = 20, b_val: int = 4, tb_diff: int = 8):
        self.grid_dimensions = grid_dimensions or [(10,10),(15,10),(20,15),(25,15)]
        self.similarity_threshold = similarity_threshold
        self.tt_diff = tt_diff
        self.b_val = b_val
        self.tb_diff = tb_diff

    @staticmethod
    def _price_to_pos(price: float, L: float, H: float, M: int) -> int:
        if H == L:
            return 0
        pos = int(np.clip(np.floor(M * (price - L) / (H - L)), 0, M-1))
        return pos

    def _compute_pic(self, segment: pd.Series, M: int, N: int) -> List[int]:
        L, H = float(segment.min()), float(segment.max())
        # last N points equally spaced by index order
        values = segment.values
        if len(values) < N:
            # pad by repeating last value
            values = np.pad(values, (0, N-len(values)), 'edge')
        values = values[-N:]
        return [self._price_to_pos(v, L, H, M) for v in values]

    def _grid_weights(self, pic: List[int], M: int, N: int) -> np.ndarray:
        # weights zero-sum per column as per D definition
        W = np.zeros((M, N), dtype=float)
        for c, p in enumerate(pic):
            D = (2*M)/(((M-p)*(M-p+1))+((p-1)*p) if ((M-p)*(M-p+1)+(p-1)*p)!=0 else 1)
            for j in range(M):
                W[j, c] = 1 - abs(p - j) * D
            # normalize to sum 0
            W[:, c] = W[:, c] - W[:, c].mean()
        return W

    def _similarity(self, pic_proto: List[int], pic_candidate: List[int], M: int, N: int) -> float:
        W = self._grid_weights(pic_proto, M, N)
        sim_sum = 0.0
        for c, r in enumerate(pic_candidate[:N]):
            sim_sum += W[r, c]
        return 100.0 * sim_sum / N

    def _is_diverse(self, new_pic: List[int], existing_pics: List[List[int]]) -> bool:
        for pic in existing_pics:
            diffs = [abs(a-b) for a,b in zip(new_pic, pic)]
            if sum(diffs) < self.tt_diff:
                return False
            big = sum(1 for d in diffs if d >= self.b_val)
            if big < self.tb_diff:
                return False
        return True

    def discover_prototypes(self, df: pd.DataFrame, timeframe: str, max_per_grid: int = 1000) -> Dict[str, List[Dict[str, Any]]]:
        # expects df with columns: timestamp, close
        prototypes: Dict[str, List[Dict[str, Any]]] = {}
        ts_len = len(df)
        for (M, N) in self.grid_dimensions:
            key = f'{M}x{N}'
            seg_len = N
            end_idx = ts_len // 3 if ts_len>=3 else ts_len
            found: List[Dict[str, Any]] = []
            unique_pics: List[List[int]] = []
            i = seg_len
            while i <= end_idx and len(found) < max_per_grid:
                segment = df['close'].iloc[i-seg_len:i]
                pic = self._compute_pic(segment, M, N)
                if not unique_pics or self._is_diverse(pic, unique_pics):
                    # count occurrences in full data using sliding window similarity
                    occ = 0
                    for j in range(seg_len, ts_len+1):
                        seg2 = df['close'].iloc[j-seg_len:j]
                        pic2 = self._compute_pic(seg2, M, N)
                        sim = self._similarity(pic, pic2, M, N)
                        if sim >= self.similarity_threshold:
                            occ += 1
                    found.append({'pic_code': pic, 'occurrences': occ, 'pips_range': float(segment.max()-segment.min())})
                    unique_pics.append(pic)
                i += N//2 if N>2 else 1
            prototypes[key] = found
        return prototypes

    def match(self, df: pd.DataFrame, prototypes: Dict[str, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
        matches: List[Dict[str, Any]] = []
        ts_len = len(df)
        for key, plist in prototypes.items():
            M, N = map(int, key.split('x'))
            for j in range(N, ts_len+1):
                seg = df['close'].iloc[j-N:j]
                pic = self._compute_pic(seg, M, N)
                best = None
                best_sim = -1e9
                for p in plist:
                    sim = self._similarity(p['pic_code'], pic, M, N)
                    if sim > best_sim:
                        best_sim = sim
                        best = p
                if best and best_sim >= self.similarity_threshold:
                    matches.append({'grid': key, 'timestamp': str(df['timestamp'].iloc[j-1]), 'similarity': best_sim, 'pic': pic, 'proto': best})
        return matches

    def predicates(self, timeframe: str) -> List[Predicate]:
        # returns list of dicts with horizon periods and up/down thresholds
        thr = TIMEFRAME_PIP_THRESHOLDS.get(timeframe, TIMEFRAME_PIP_THRESHOLDS['1min'])
        preds = []
        for (h, lo, hi) in thr:
            preds.append({'horizon': h, 'type': 'down', 'pips': abs(lo)})
            preds.append({'horizon': h, 'type': 'up', 'pips': abs(hi)})
        return preds

    def evaluate_predictions(self, df: pd.DataFrame, matches: List[Dict[str, Any]], timeframe: str, pip_value: float = 0.0001) -> List[Dict[str, Any]]:
        preds = self.predicates(timeframe)
        out = []
        close = df['close'].values
        n = len(df)
        for m in matches:
            idx = df.index.get_loc(df[df['timestamp']==m['timestamp']].index[0]) if 'timestamp' in df.columns else 0
            for pr in preds:
                horizon = pr['horizon']
                if idx+1 >= n:
                    continue
                end = min(n, idx+1+horizon)
                window = close[idx+1:end]
                if len(window)==0:
                    continue
                delta_pips_up = (window.max() - close[idx]) / pip_value
                delta_pips_dn = (close[idx] - window.min()) / pip_value
                if pr['type']=='up':
                    ok = delta_pips_up >= pr['pips']
                else:
                    ok = delta_pips_dn >= pr['pips']
                out.append({'grid': m['grid'], 'timestamp': m['timestamp'], 'predicate': pr, 'result': ok})
        return out
