"""Diagnostics of automatic R3 pressure gains, before display mapping."""
import numpy as np


# Same numeric floor as receiver.cu. Account for CUDA float pow/log round trips.
MIN_GAIN_DB = -120.
RAIL_ATOL_DB = 5.e-5


class GainTrace:
    """Keep only the two native row vectors per ping. Never compare across resets."""

    def __init__(self, max_gain_db):
        self.cap = float(np.float32(max_gain_db))
        if not MIN_GAIN_DB <= self.cap <= 120:
            raise ValueError("Invalid AGC cap")
        self._ids = []
        self._db = []
        self._ping = []

    def append(self, raw_id, state):
        gains = np.asarray([state.noisy_gain, state.free_gain], dtype=np.float64)
        if (gains.ndim != 2 or not gains.size or not np.all(np.isfinite(gains) & (gains > 0))
                or (self._db and self._db[-1].shape != gains.shape)):
            raise ValueError("Expected positive, finite AGC gains on a fixed grid")
        if self._ids and raw_id <= self._ids[-1]:
            raise ValueError("Expected increasing raw IDs")
        if state.next_ping != 1 and (not self._ids or raw_id != self._ids[-1]+1
                                    or state.next_ping != self._ping[-1]+1):
            raise ValueError("Missing AGC reset or discontinuous native ping")
        db = 20*np.log10(gains)
        if db.min() < MIN_GAIN_DB-RAIL_ATOL_DB or db.max() > self.cap+RAIL_ATOL_DB:
            raise ValueError("Unexpected gain outside automatic limits")
        self._ids.append(int(raw_id))
        self._ping.append(int(state.next_ping))
        self._db.append(db)

    def _stats(self, db, delta):
        levels = np.percentile(db, [0, 5, 50, 95, 100]).tolist()
        return dict(zip(("min_db", "p5_db", "p50_db", "p95_db", "max_db"), levels),
                    n=db.size, lower_fraction=float(np.mean(db <= MIN_GAIN_DB+RAIL_ATOL_DB)),
                    upper_fraction=float(np.mean(db >= self.cap-RAIL_ATOL_DB)),
                    delta_n=delta.size,
                    max_abs_delta_db=float(delta.max()) if delta.size else None,
                    mean_abs_delta_db=float(delta.mean()) if delta.size else None)

    def report(self):
        if not self._db:
            raise ValueError("Empty AGC trace")
        db = np.stack(self._db)
        adjacent = np.array(self._ping) > 1
        delta = abs(np.diff(db, axis=0))
        rows = [dict(raw_id=i, next_ping=p) for i, p in zip(self._ids, self._ping)]
        total = {}
        for j, name in enumerate(("noisy", "free")):
            total[name] = self._stats(db[:, j], delta[adjacent[1:], j])
            for k, row in enumerate(rows):
                change = delta[k-1, j] if adjacent[k] else np.empty(0)
                row[name] = self._stats(db[k, j], change)
        return dict(lower_db=MIN_GAIN_DB, upper_db=self.cap, rail_atol_db=RAIL_ATOL_DB,
                    summary=total, pings=rows)
