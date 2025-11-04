"""SQLite database for tracking training runs and results.

Stores:
- Training run parameters (hyperparams, model config)
- Fitness scores over time
- Best permutations and their scores
- Parameter impact on fitness
"""
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class TrainingRun:
    """Training run parameters and results."""
    run_id: Optional[int] = None
    # parameters
    deck_size: int = 52
    noise_dim: int = 16
    hidden_size: int = 128
    num_layers: int = 3
    batch_size: int = 32
    learning_rate: float = 1e-3
    epochs: int = 10
    iterations_per_epoch: int = 100
    loss_type: str = "mse_norm"
    # results
    best_fitness: float = 0.0
    best_epoch: int = 0
    train_time: float = 0.0
    created_at: str = ""

    def to_dict(self) -> Dict:
        return {k: getattr(self, k) for k in self.__annotations__}


class TrainingDB:
    """SQLite database for tracking training runs."""

    def __init__(self, db_path: str = "training.db"):
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        """Create tables if they don't exist."""
        with sqlite3.connect(self.db_path) as conn:
            c = conn.cursor()
            # training runs table
            c.execute("""
            CREATE TABLE IF NOT EXISTS training_runs (
                run_id INTEGER PRIMARY KEY AUTOINCREMENT,
                deck_size INTEGER,
                noise_dim INTEGER,
                hidden_size INTEGER,
                num_layers INTEGER,
                batch_size INTEGER,
                learning_rate REAL,
                epochs INTEGER,
                iterations_per_epoch INTEGER,
                loss_type TEXT,
                best_fitness REAL,
                best_epoch INTEGER,
                train_time REAL,
                created_at TEXT
            )
            """)
            # fitness history table
            c.execute("""
            CREATE TABLE IF NOT EXISTS fitness_history (
                run_id INTEGER,
                epoch INTEGER,
                iteration INTEGER,
                train_fitness REAL,
                val_fitness REAL,
                loss REAL,
                FOREIGN KEY(run_id) REFERENCES training_runs(run_id)
            )
            """)
            # best permutations table
            c.execute("""
            CREATE TABLE IF NOT EXISTS best_permutations (
                run_id INTEGER,
                epoch INTEGER,
                permutation TEXT,
                fitness REAL,
                FOREIGN KEY(run_id) REFERENCES training_runs(run_id)
            )
            """)
            conn.commit()

    def create_run(self, run: TrainingRun) -> int:
        """Insert a new training run and return its ID."""
        run.created_at = datetime.now().isoformat()
        with sqlite3.connect(self.db_path) as conn:
            c = conn.cursor()
            fields = run.to_dict()
            del fields["run_id"]  # auto-increment
            columns = ", ".join(fields.keys())
            placeholders = ", ".join("?" * len(fields))
            query = f"INSERT INTO training_runs ({columns}) VALUES ({placeholders})"
            c.execute(query, list(fields.values()))
            run_id = c.lastrowid
            conn.commit()
            return run_id

    def log_fitness(self, run_id: int, epoch: int, iteration: int,
                   train_fitness: float, val_fitness: float, loss: float):
        """Log fitness metrics for a training iteration."""
        with sqlite3.connect(self.db_path) as conn:
            c = conn.cursor()
            c.execute("""
            INSERT INTO fitness_history
            (run_id, epoch, iteration, train_fitness, val_fitness, loss)
            VALUES (?, ?, ?, ?, ?, ?)
            """, (run_id, epoch, iteration, train_fitness, val_fitness, loss))
            conn.commit()

    def log_best_permutation(self, run_id: int, epoch: int,
                           permutation: List[int], fitness: float):
        """Log a best permutation found during training."""
        with sqlite3.connect(self.db_path) as conn:
            c = conn.cursor()
            c.execute("""
            INSERT INTO best_permutations (run_id, epoch, permutation, fitness)
            VALUES (?, ?, ?, ?)
            """, (run_id, epoch, ",".join(map(str, permutation)), fitness))
            conn.commit()

    def update_run(self, run_id: int, best_fitness: float,
                  best_epoch: int, train_time: float):
        """Update final results for a training run."""
        with sqlite3.connect(self.db_path) as conn:
            c = conn.cursor()
            c.execute("""
            UPDATE training_runs
            SET best_fitness = ?, best_epoch = ?, train_time = ?
            WHERE run_id = ?
            """, (best_fitness, best_epoch, train_time, run_id))
            conn.commit()

    def get_best_runs(self, n: int = 5) -> List[TrainingRun]:
        """Get the N best training runs by validation fitness."""
        with sqlite3.connect(self.db_path) as conn:
            c = conn.cursor()
            rows = c.execute("""
            SELECT * FROM training_runs
            ORDER BY best_fitness DESC
            LIMIT ?
            """, (n,)).fetchall()
            runs = []
            for row in rows:
                run = TrainingRun()
                for i, col in enumerate(c.description):
                    setattr(run, col[0], row[i])
                runs.append(run)
            return runs

    def get_run_history(self, run_id: int) -> List[Tuple[int, int, float, float, float]]:
        """Get fitness history for a run."""
        with sqlite3.connect(self.db_path) as conn:
            c = conn.cursor()
            return c.execute("""
            SELECT epoch, iteration, train_fitness, val_fitness, loss
            FROM fitness_history
            WHERE run_id = ?
            ORDER BY epoch, iteration
            """, (run_id,)).fetchall()

    def get_best_permutation(self, run_id: int) -> Tuple[List[int], float]:
        """Get the best permutation found in a run."""
        with sqlite3.connect(self.db_path) as conn:
            c = conn.cursor()
            row = c.execute("""
            SELECT permutation, fitness
            FROM best_permutations
            WHERE run_id = ?
            ORDER BY fitness DESC
            LIMIT 1
            """, (run_id,)).fetchone()
            if row:
                return [int(x) for x in row[0].split(",")], row[1]
            return [], 0.0