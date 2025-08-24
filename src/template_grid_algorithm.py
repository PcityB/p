from __future__ import annotations
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
import pandas as pd
import random
from dataclasses import dataclass, field

Predicate = Dict[str, Any]

TIMEFRAME_PIP_THRESHOLDS = {
    '1min': [(1, -2, 2), (5, -5, 5), (10, -10, 10), (20, -15, 15), (50, -30, 30)],
    '20min': [(1, -5, 5), (5, -12, 12), (10, -25, 25), (20, -35, 35), (50, -50, 50)],
    '60min': [(1, -10, 10), (5, -20, 20), (10, -35, 35), (20, -45, 45), (50, -80, 80)],
}

@dataclass
class GAConfig:
    population_size: int = 300
    generations: int = 300
    tournament_k: int = 3
    crossover_rate: float = 0.9
    mutation_rate: float = 0.1
    elitism: int = 10
    max_prototypes: int = 250
    random_seed: Optional[int] = None

@dataclass
class DiversityRules:
    tt_diff: int = 20  # Threshold for total differences (Rule #1)
    b_val: int = 4     # Big value threshold
    tb_diff: int = 8   # Threshold count of big differences (Rule #2)

@dataclass
class Prototype:
    grid: str
    pic_code: List[int]
    occurrences: int
    avg_pips_range: float
    stats: Dict[str, Any] = field(default_factory=dict)

class TemplateGridPatternMiner:
    def __init__(self,
                 grid_dimensions: List[Tuple[int, int]] | None = None,
                 similarity_threshold: float = 60.0,
                 diversity: DiversityRules | None = None):
        self.grid_dimensions = grid_dimensions or [(10,10),(15,10),(20,15),(25,15)]
        self.similarity_threshold = float(similarity_threshold)
        self.diversity = diversity or DiversityRules()

    # ---------- PIC and similarity ----------
    @staticmethod
    def _price_to_pos(price: float, L: float, H: float, M: int) -> int:
        if H == L:
            return 0
        pos = int(np.clip(np.floor(M * (price - L) / (H - L)), 0, M-1))
        return pos

    def _compute_pic(self, segment: np.ndarray, M: int, N: int) -> List[int]:
        L, H = float(np.min(segment)), float(np.max(segment))
        if len(segment) < N:
            segment = np.pad(segment, (0, N-len(segment)), mode='edge')
        segment = segment[-N:]
        return [self._price_to_pos(v, L, H, M) for v in segment]

    def _grid_weights(self, pic: List[int], M: int, N: int) -> np.ndarray:
        W = np.zeros((M, N), dtype=float)
        for c, p in enumerate(pic):
            denom = ((M-p)*(M-p+1)+(p-1)*p)
            D = (2*M)/(denom if denom != 0 else 1)
            col = np.array([1 - abs(p - j) * D for j in range(M)], dtype=float)
            col -= col.mean()  # zero-sum per column
            W[:, c] = col
        return W

    def _similarity(self, pic_proto: List[int], pic_candidate: List[int], M: int, N: int) -> float:
        W = self._grid_weights(pic_proto, M, N)
        sim_sum = sum(W[r, c] for c, r in enumerate(pic_candidate[:N]))
        return 100.0 * sim_sum / N

    # ---------- Diversity rules ----------
    def _passes_diversity(self, candidate: List[int], existing: List[List[int]]) -> bool:
        for pic in existing:
            diffs = [abs(a - b) for a, b in zip(candidate, pic)]
            if sum(diffs) < self.diversity.tt_diff:
                return False
            big = sum(1 for d in diffs if d >= self.diversity.b_val)
            if big < self.diversity.tb_diff:
                return False
        return True

    # ---------- Occurrence scan ----------
    def _scan_occurrences(self, close: np.ndarray, pic: List[int], M: int, N: int) -> Tuple[int, float]:
        occ = 0
        pips_ranges = []
        for j in range(N, len(close) + 1):
            seg = close[j-N:j]
            candidate = self._compute_pic(seg, M, N)
            sim = self._similarity(pic, candidate, M, N)
            if sim >= self.similarity_threshold:
                occ += 1
                pips_ranges.append(float(np.max(seg) - np.min(seg)))
        avg_range = float(np.mean(pips_ranges)) if pips_ranges else 0.0
        return occ, avg_range

    # ---------- SCAN discovery ----------
    def discover_prototypes_scan(self, df: pd.DataFrame, timeframe: str,
                                 max_per_grid: int = 1000) -> Dict[str, List[Dict[str, Any]]]:
        results: Dict[str, List[Dict[str, Any]]] = {}
        close = df['close'].to_numpy(dtype=float)
        total_len = len(close)
        for (M, N) in self.grid_dimensions:
            key = f"{M}x{N}"
            found: List[Dict[str, Any]] = []
            seen: List[List[int]] = []
            end_idx = total_len // 3 if total_len >= 3 else total_len
            i = N
            while i <= end_idx and len(found) < max_per_grid:
                seg = close[i-N:i]
                pic = self._compute_pic(seg, M, N)
                if not seen or self._passes_diversity(pic, seen):
                    occ, avg_range = self._scan_occurrences(close, pic, M, N)
                    found.append({
                        'pic_code': pic,
                        'occurrences': occ,
                        'pips_range': avg_range
                    })
                    seen.append(pic)
                i += max(1, N // 2)
            results[key] = found
        return results

    # ---------- GA discovery ----------
    def _ga_init_population(self, M: int, N: int, pop_size: int) -> List[List[int]]:
        return [[random.randint(0, M-1) for _ in range(N)] for _ in range(pop_size)]

    def _ga_tournament(self, fitness: List[float], k: int) -> int:
        idxs = random.sample(range(len(fitness)), k)
        best = max(idxs, key=lambda i: fitness[i])
        return best

    def _ga_crossover(self, a: List[int], b: List[int], rate: float) -> Tuple[List[int], List[int]]:
        if random.random() > rate or len(a) < 2:
            return a[:], b[:]
        cut = random.randint(1, len(a)-1)
        return a[:cut] + b[cut:], b[:cut] + a[cut:]

    def _ga_mutate(self, c: List[int], M: int, rate: float) -> List[int]:
        out = c[:]
        for i in range(len(out)):
            if random.random() < rate:
                out[i] = random.randint(0, M-1)
        return out

    def discover_prototypes_ga(self,
                               df: pd.DataFrame,
                               timeframe: str,
                               max_per_grid: int = 250,
                               ga: GAConfig | None = None) -> Dict[str, List[Dict[str, Any]]]:
        cfg = ga or GAConfig()
        if cfg.random_seed is not None:
            random.seed(cfg.random_seed)
            np.random.seed(cfg.random_seed)

        results: Dict[str, List[Dict[str, Any]]] = {}
        close = df['close'].to_numpy(dtype=float)

        for (M, N) in self.grid_dimensions:
            key = f"{M}x{N}"
            pop = self._ga_init_population(M, N, cfg.population_size)
            elite_pics: List[List[int]] = []
            elite_records: List[Prototype] = []

            def fitness_of(pic: List[int]) -> float:
                if elite_pics and not self._passes_diversity(pic, elite_pics):
                    return -1e9
                occ, avg_range = self._scan_occurrences(close, pic, M, N)
                return occ + 0.1 * avg_range

            fitness = [fitness_of(ind) for ind in pop]

            for _ in range(cfg.generations):
                elite_idx = np.argsort(fitness)[-cfg.elitism:][::-1]
                elites = [pop[i][:] for i in elite_idx]

                for e in elites:
                    if elite_pics and not self._passes_diversity(e, elite_pics):
                        continue
                    occ, avg_range = self._scan_occurrences(close, e, M, N)
                    elite_pics.append(e[:])
                    elite_records.append(Prototype(key, e[:], occ, avg_range))
                    if len(elite_records) >= min(max_per_grid, cfg.max_prototypes):
                        break
                if len(elite_records) >= min(max_per_grid, cfg.max_prototypes):
                    break

                new_pop: List[List[int]] = []
                new_pop.extend(elites)
                while len(new_pop) < cfg.population_size:
                    p1 = pop[self._ga_tournament(fitness, cfg.tournament_k)]
                    p2 = pop[self._ga_tournament(fitness, cfg.tournament_k)]
                    c1, c2 = self._ga_crossover(p1, p2, cfg.crossover_rate)
                    c1 = self._ga_mutate(c1, M, cfg.mutation_rate)
                    c2 = self._ga_mutate(c2, M, cfg.mutation_rate)
                    new_pop.append(c1)
                    if len(new_pop) < cfg.population_size:
                        new_pop.append(c2)
                pop = new_pop
                fitness = [fitness_of(ind) for ind in pop]

            unique: List[Dict[str, Any]] = []
            chosen: List[List[int]] = []
            for rec in sorted(elite_records, key=lambda r: (r.occurrences, r.avg_pips_range), reverse=True):
                if not chosen or self._passes_diversity(rec.pic_code, chosen):
                    unique.append({
                        'pic_code': rec.pic_code,
                        'occurrences': rec.occurrences,
                        'pips_range': rec.avg_pips_range
                    })
                    chosen.append(rec.pic_code)
                    if len(unique) >= max_per_grid:
                        break
            results[key] = unique
        return results

    def discover_prototypes(self,
                            df: pd.DataFrame,
                            timeframe: str,
                            method: str = 'ga',
                            max_per_grid: int = 250,
                            ga: GAConfig | None = None) -> Dict[str, List[Dict[str, Any]]]:
        if method == 'scan':
            return self.discover_prototypes_scan(df, timeframe, max_per_grid=max_per_grid)
        return self.discover_prototypes_ga(df, timeframe, max_per_grid=max_per_grid, ga=ga)

    # ---------- Matching ----------
    def match(self,
              df: pd.DataFrame,
              prototypes: Dict[str, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
        matches: List[Dict[str, Any]] = []
        ts = df['timestamp'].astype(str).tolist()
        close = df['close'].to_numpy(dtype=float)
        for key, plist in prototypes.items():
            M, N = map(int, key.split('x'))
            if N > len(close):
                continue
            for j in range(N, len(close)+1):
                seg = close[j-N:j]
                cand = self._compute_pic(seg, M, N)
                best, best_sim = None, -1e9
                for p in plist:
                    sim = self._similarity(p['pic_code'], cand, M, N)
                    if sim > best_sim:
                        best_sim, best = sim, p
                if best and best_sim >= self.similarity_threshold:
                    matches.append({
                        'grid': key,
                        'timestamp': ts[j-1],
                        'similarity': float(best_sim),
                        'pic': cand,
                        'proto': best
                    })
        return matches

    # ---------- Predicates and evaluation ----------
    def predicates(self, timeframe: str) -> List[Predicate]:
        thr = TIMEFRAME_PIP_THRESHOLDS.get(timeframe, TIMEFRAME_PIP_THRESHOLDS['1min'])
        out: List[Predicate] = []
        for (h, lo, hi) in thr:
            out.append({'horizon': h, 'type': 'down', 'pips': abs(lo)})
            out.append({'horizon': h, 'type': 'up', 'pips': abs(hi)})
        return out

    def evaluate_predictions(self,
                             df: pd.DataFrame,
                             matches: List[Dict[str, Any]],
                             timeframe: str,
                             pip_value: float = 0.0001) -> List[Dict[str, Any]]:
        preds = self.predicates(timeframe)
        out = []
        ts = df['timestamp'].astype(str).tolist()
        close = df['close'].to_numpy(dtype=float)
        index_by_ts = {t: i for i, t in enumerate(ts)}
        n = len(close)
        for m in matches:
            idx = index_by_ts.get(m['timestamp'])
            if idx is None or idx+1 >= n:
                continue
            for pr in preds:
                end = min(n, idx+1+pr['horizon'])
                window = close[idx+1:end]
                if window.size == 0:
                    continue
                up_pips = (window.max() - close[idx]) / pip_value
                dn_pips = (close[idx] - window.min()) / pip_value
                ok = up_pips >= pr['pips'] if pr['type'] == 'up' else dn_pips >= pr['pips']
                out.append({
                    'grid': m['grid'],
                    'timestamp': m['timestamp'],
                    'predicate': pr,
                    'result': bool(ok)
                })
        return out
