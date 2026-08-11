"""Écriture des mesures d'impédance dans un CSV horodaté (data/).

Couche purement I/O : ne décide de rien, ne connaît pas le protocole
d'expérience (c'est session.py qui décide quoi logger et quand).

Chaque écriture ouvre le fichier en mode append puis le referme
immédiatement (pas de handle persistant) : aucune ligne n'est perdue même
en cas d'arrêt brutal (coupure de courant, Ctrl+C, crash), et un verrou
(threading.Lock) protège les écritures concurrentes si plusieurs threads
logguent en même temps (mesure + éventuels événements depuis d'autres
threads).
"""

import csv
import threading
from datetime import datetime
from pathlib import Path

DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"

FIELDNAMES = [
    "timestamp",
    "pot_id",
    "condition",
    "freq_hz",
    "audio_on",
    "z_magnitude",
    "z_phase",
    "temperature",
    "notes",
]


class Logger:
    """Écrit les mesures dans data/chou_YYYYMMDD.csv (append thread-safe)."""

    def __init__(self, data_dir=DEFAULT_DATA_DIR, date=None):
        """data_dir : dossier de sortie. date : pour forcer le nom de fichier
        (tests), sinon la date du jour au premier appel."""
        self._lock = threading.Lock()
        date_str = (date or datetime.now()).strftime("%Y%m%d")
        self.csv_path = Path(data_dir) / f"chou_{date_str}.csv"
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_header()

    def _ensure_header(self):
        with self._lock:
            is_new = not self.csv_path.exists() or self.csv_path.stat().st_size == 0
            if is_new:
                with open(self.csv_path, "w", newline="") as f:
                    csv.DictWriter(f, fieldnames=FIELDNAMES).writeheader()

    def log(self, pot_id, condition, freq_hz, audio_on, z_magnitude, z_phase, temperature=None, notes=""):
        """Ajoute une ligne horodatée. Thread-safe.

        freq_hz/condition/audio_on décrivent l'assignation statique du pot
        (depuis config.yaml), pas un suivi temps réel de l'audio en cours.
        temperature est optionnel (laisser None si non mesurée).
        """
        row = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "pot_id": pot_id,
            "condition": condition,
            "freq_hz": freq_hz if freq_hz is not None else "",
            "audio_on": audio_on,
            "z_magnitude": z_magnitude,
            "z_phase": z_phase,
            "temperature": temperature if temperature is not None else "",
            "notes": notes,
        }
        with self._lock:
            with open(self.csv_path, "a", newline="") as f:
                csv.DictWriter(f, fieldnames=FIELDNAMES).writerow(row)


if __name__ == "__main__":
    logger = Logger()
    print(f"Écriture d'une ligne de test dans {logger.csv_path}")
    logger.log(
        pot_id="pot_A",
        condition="h3o2",
        freq_hz=528.0,
        audio_on=True,
        z_magnitude=1234.5,
        z_phase=0.12,
        notes="ligne de test",
    )
    print("OK")
