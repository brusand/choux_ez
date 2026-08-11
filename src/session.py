"""Orchestration d'une session de mesure/diffusion (chef d'orchestre).

C'est la seule couche qui connaît le protocole expérimental. Flux :

1. Charger config.yaml.
2. Vérifier que l'AD5933 est déjà calibré (config ad5933.gain_factor /
   phase_offset_rad renseignés) : impossible de calibrer ici puisque les
   pots, pas une résistance de référence, sont branchés pendant une vraie
   session (voir ad5933.py -> calibrate()). La calibration est une étape
   manuelle séparée, faite une fois avant, avec `python3 src/ad5933.py`.
3. Initialiser Mux (broches GPIO depuis config.mux_pins), AD5933, Logger.
4. Peser les pots en début de session (weight_entry).
5. Démarrer un thread qui alterne H3O2/H2O par blocs de
   config.audio_cycle_seconds, jamais simultané (voir audio_gen.py). Le
   pot C ne reçoit jamais de son.
6. Toutes les config.measure_interval_seconds, pour chaque pot [A, B, C] :
   mux.select_pot() -> ad5933.measure_impedance() à la fréquence de MESURE
   fixe (ad5933.start_freq, distincte des fréquences audio protéodie) ->
   logger.log(). Répété pendant config.session_minutes.
7. Fin (normale ou Ctrl+C) : coupe l'audio, pèse les pots en fin de
   session, affiche un résumé des moyennes |Z| par pot.

Pas de fichier à fermer explicitement : Logger et weight_entry ouvrent et
referment leur CSV à chaque écriture (voir logger.py), donc aucune donnée
n'est perdue même en cas d'arrêt brutal.
"""

import threading
import time
from pathlib import Path

import yaml

import audio_gen
import weight_entry
from ad5933 import AD5933
from logger import Logger
from mux_cd4052 import Mux

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"


def _load_config(config_path=DEFAULT_CONFIG_PATH):
    with open(config_path) as f:
        return yaml.safe_load(f)


def _build_ad5933(config):
    """Construit l'AD5933 avec une calibration déjà connue (config.yaml).

    N'appelle jamais calibrate() ici : pendant une session, les pots sont
    branchés, pas une résistance de référence.
    """
    ad5933_cfg = config["ad5933"]
    required = ("start_freq", "gain_factor", "phase_offset_rad")
    missing = [field for field in required if ad5933_cfg.get(field) is None]
    if missing:
        raise ValueError(
            f"config.yaml: ad5933.{missing} non renseigné(s). "
            "Calibrer d'abord avec `python3 src/ad5933.py` (résistance de "
            "référence connue à la place d'un pot) et copier gain_factor / "
            "phase_offset_rad affichés dans config.yaml, ainsi que start_freq "
            "(fréquence de mesure d'impédance)."
        )

    device = AD5933(i2c_addr=ad5933_cfg["i2c_addr"])
    device.gain_factor = ad5933_cfg["gain_factor"]
    device.phase_offset_rad = ad5933_cfg["phase_offset_rad"]
    return device


def _build_mux(config):
    pins = config["mux_pins"]
    return Mux(pins["a0"], pins["a1"], pins["inh"])


def _condition_freq(condition, audio_frequencies):
    """Fréquence audio associée à la condition d'un pot, None si silence."""
    if condition == "silence":
        return None
    return audio_frequencies[condition]


def _audio_loop(freq_h3o2, freq_h2o, cycle_s, stop_event):
    """Alterne H3O2/H2O par blocs de cycle_s secondes jusqu'à stop_event.

    play_tone() est bloquant et mono (un seul flux audio, cf. audio_gen.py) :
    les deux conditions se partagent le même flux, jamais simultanément.
    """
    frequencies = (freq_h3o2, freq_h2o)
    i = 0
    while not stop_event.is_set():
        audio_gen.play_tone(frequencies[i % 2], cycle_s)
        i += 1


def run_session(config_path=DEFAULT_CONFIG_PATH):
    """Exécute une session complète (config.session_minutes minutes)."""
    config = _load_config(config_path)
    audio_frequencies = audio_gen.load_condition_frequencies(config_path)

    mux = _build_mux(config)
    ad5933 = _build_ad5933(config)
    logger = Logger()

    measurements = {pot["id"]: [] for pot in config["pots"]}

    print("Pesée de début de session.")
    start_weights = weight_entry.prompt_weights("start")
    weight_entry.log_weights(start_weights, "start")

    audio_stop_event = threading.Event()
    audio_thread = threading.Thread(
        target=_audio_loop,
        args=(audio_frequencies["h3o2"], audio_frequencies["h2o"], config["audio_cycle_seconds"], audio_stop_event),
        daemon=True,
    )
    audio_thread.start()

    measure_interval_s = config["measure_interval_seconds"]
    session_seconds = config["session_minutes"] * 60
    num_cycles = round(session_seconds / measure_interval_s)
    measurement_freq_hz = config["ad5933"]["start_freq"]

    try:
        for cycle in range(num_cycles):
            cycle_start = time.monotonic()

            for pot in config["pots"]:
                channel = config["mux_channels"][pot["id"]]
                mux.select_pot(channel)
                magnitude, phase = ad5933.measure_impedance(measurement_freq_hz)
                mux.disable()

                logger.log(
                    pot_id=pot["id"],
                    condition=pot["condition"],
                    freq_hz=_condition_freq(pot["condition"], audio_frequencies),
                    audio_on=pot["audio_on"],
                    z_magnitude=magnitude,
                    z_phase=phase,
                )
                measurements[pot["id"]].append(magnitude)

            elapsed = time.monotonic() - cycle_start
            time.sleep(max(0.0, measure_interval_s - elapsed))

    except KeyboardInterrupt:
        print("\nInterruption (Ctrl+C) : arrêt propre en cours...")

    finally:
        audio_stop_event.set()
        audio_gen.stop()
        audio_thread.join(timeout=5)

        try:
            print("Pesée de fin de session.")
            end_weights = weight_entry.prompt_weights("end")
            weight_entry.log_weights(end_weights, "end")
        except KeyboardInterrupt:
            print("Pesée de fin ignorée (interrompue).")

        mux.close()
        ad5933.close()

        print("\n--- Résumé de session (moyenne |Z| par pot) ---")
        for pot_id, values in measurements.items():
            if values:
                print(f"  {pot_id} : |Z| moyen = {sum(values) / len(values):.2f} ohms ({len(values)} mesures)")
            else:
                print(f"  {pot_id} : aucune mesure enregistrée")


if __name__ == "__main__":
    run_session()
