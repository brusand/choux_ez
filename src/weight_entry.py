"""Saisie manuelle du poids des pots (proxy évapotranspiration).

Le poids n'est pas capté par un capteur automatique : c'est une pesée
manuelle en début et fin de session, donc un point d'entrée console séparé
du flux de mesure automatique d'impédance (logger.py), pour ne pas mélanger
les deux sources dans le même CSV.
"""

import csv
from datetime import datetime
from pathlib import Path

DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"
POT_IDS = ["pot_A", "pot_B", "pot_C"]
FIELDNAMES = ["timestamp", "pot_id", "weight_g", "phase"]


def prompt_weights(phase, pot_ids=POT_IDS):
    """Demande en console le poids (g) de chaque pot, retourne {pot_id: weight_g}.

    phase : 'start' ou 'end', utilisé seulement pour l'affichage ici (le
    marquage effectif dans le CSV se fait dans log_weights()).
    Redemande la saisie tant que la valeur n'est pas un nombre valide.
    """
    print(f"--- Pesée des pots ({phase}) ---")
    weights = {}
    for pot_id in pot_ids:
        while True:
            raw = input(f"Poids de {pot_id} (g) : ").strip()
            try:
                weights[pot_id] = float(raw)
                break
            except ValueError:
                print("  Entrée invalide, saisir un nombre (ex: 512.3)")
    return weights


def log_weights(weights, phase, data_dir=DEFAULT_DATA_DIR, date=None):
    """Écrit les poids relevés dans data/weights_YYYYMMDD.csv (append).

    weights : dict {pot_id: weight_g} (typiquement le retour de prompt_weights).
    phase : 'start' ou 'end'.
    """
    if phase not in ("start", "end"):
        raise ValueError("phase doit être 'start' ou 'end'")

    date_str = (date or datetime.now()).strftime("%Y%m%d")
    csv_path = Path(data_dir) / f"weights_{date_str}.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    is_new = not csv_path.exists() or csv_path.stat().st_size == 0
    timestamp = datetime.now().isoformat(timespec="seconds")

    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if is_new:
            writer.writeheader()
        for pot_id, weight_g in weights.items():
            writer.writerow({"timestamp": timestamp, "pot_id": pot_id, "weight_g": weight_g, "phase": phase})

    return csv_path


if __name__ == "__main__":
    weights = prompt_weights("start")
    path = log_weights(weights, "start")
    print(f"Enregistré dans {path}")
