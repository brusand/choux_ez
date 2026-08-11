"""Génération de tons sinusoïdaux purs sur la sortie audio du Raspberry Pi,
pour piloter un exciter (via ampli) collé sous un pot de plante.

## Continuité et absence de clics

Le son est généré en continu via un flux `sounddevice.OutputStream` piloté
par callback, avec un accumulateur de phase maintenu d'un bloc audio au
suivant (`phase = (phase + increment*n) % 2π`). Ça évite les discontinuités
de phase qu'on aurait en concaténant des buffers générés indépendamment
bloc par bloc (chaque bloc recommençant à phase 0 produirait un clic audible
à chaque jonction). L'arrêt (fin de durée ou stop() appelé depuis un autre
thread) déclenche un fondu en cosinus surélevé (raised cosine, dérivée nulle
aux deux bords) sur fade_ms plutôt qu'une coupure nette, pour la même raison.

## Précision de fréquence réelle (important pour comparer H3O2 vs H2O)

Le calcul logiciel de la sinusoïde est essentiellement exact : avec un
accumulateur de phase en float64 remis modulo 2π à chaque bloc (pas
d'accumulation d'erreur sur toute la session), l'erreur numérique reste de
l'ordre de la précision flottante (~1e-15 relatif), donc négligeable même
sur 20 minutes.

La vraie limite de précision n'est PAS le calcul, mais l'horloge réelle du
convertisseur audio (DAC) du Raspberry Pi. sounddevice/PortAudio programment
la carte son pour un taux d'échantillonnage nominal (ex. 44100 Hz), mais
l'oscillateur physique qui cadence réellement cette conversion a une
tolérance propre (typiquement de l'ordre de quelques dizaines à quelques
centaines de ppm sur du matériel audio grand public). Toute fréquence jouée
est donc mise à l'échelle par ce même facteur d'erreur :
    f_réelle ≈ f_demandée × (fs_réelle / fs_nominale)
Exemple : à 100 ppm d'erreur d'horloge, une fréquence de 500 Hz dérive
d'environ 0.05 Hz en absolu. Si H3O2 et H2O sont proches (quelques Hz
d'écart), calculer ce budget d'erreur avec les vraies valeurs de
config.yaml dès qu'elles seront renseignées, et le comparer à l'écart entre
les deux conditions.

Point spécifique au Raspberry Pi : la sortie jack 3.5mm intégrée est un DAC
à base de PWM, connu pour un bruit de fond et une résolution effective
médiocres. Pour un usage où la précision de fréquence est critique, préférer
une carte son USB ou un HAT audio (ex. HiFiBerry) avec une horloge dédiée
de meilleure qualité.

check_frequency_accuracy() ci-dessous valide uniquement le calcul logiciel
(reproductible par construction, puisque c'est une fonction pure des
paramètres d'entrée) : la sinusoïde générée EN MÉMOIRE tombe bien sur la
fréquence demandée. Ça ne mesure PAS l'horloge réelle de la carte son. Pour
une validation matérielle, il faut enregistrer le signal électrique en
sortie d'ampli (fréquencemètre, oscilloscope, ou carte d'acquisition
calibrée) et comparer sur la durée d'une session complète (dérive
thermique possible sur 20 min).

## Une seule fréquence à la fois

play_tone() ne joue qu'un ton à la fois (un seul flux audio mono, verrouillé
par _is_playing) : H3O2 et H2O ne sont jamais joués simultanément, toujours
l'un après l'autre. C'est une décision du protocole, pas juste une
limitation technique — pas besoin de sortie stéréo ni de flux multiples.
"""

import math
import threading
from pathlib import Path

import numpy as np
import sounddevice as sd
import yaml

SAMPLE_RATE = 44100
DEFAULT_FADE_MS = 50

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"

_lock = threading.Lock()
_stop_event = threading.Event()
_is_playing = False


def _validate_params(freq_hz, amplitude, sample_rate):
    if not 0 < freq_hz < sample_rate / 2:
        raise ValueError(f"freq_hz doit être dans (0, {sample_rate / 2}) Hz (Nyquist à {sample_rate} Hz)")
    if not 0 < amplitude <= 1.0:
        raise ValueError("amplitude doit être dans (0, 1]")


def play_tone(freq_hz, duration_s, amplitude=0.5, sample_rate=SAMPLE_RATE, fade_ms=DEFAULT_FADE_MS):
    """Joue une sinusoïde pure à freq_hz pendant duration_s secondes (bloquant).

    Le son est continu (pas de coupure entre blocs audio). Peut être
    interrompu avant la fin en appelant stop() depuis un autre thread :
    un fondu de fade_ms est alors appliqué avant l'arrêt réel, donc la
    fonction retourne un peu après l'appel à stop() (pas instantanément).

    Pour un son continu sur toute une session de 20 min pendant que le
    thread principal fait autre chose (mux, mesures AD5933), lancer cette
    fonction dans un thread dédié :
        t = threading.Thread(target=play_tone, args=(freq_hz, 1200), daemon=True)
        t.start()
        ...
        stop()  # à la fin de la session
        t.join()

    La durée réelle peut dépasser légèrement duration_s (jusqu'à fade_ms)
    le temps de terminer le fondu de sortie.
    """
    global _is_playing

    _validate_params(freq_hz, amplitude, sample_rate)

    with _lock:
        if _is_playing:
            raise RuntimeError("Un ton est déjà en cours de lecture : appeler stop() avant d'en démarrer un autre")
        _is_playing = True

    _stop_event.clear()

    phase = 0.0
    phase_increment = 2 * math.pi * freq_hz / sample_rate
    fade_samples = max(1, round(fade_ms * sample_rate / 1000))
    total_samples = round(duration_s * sample_rate)
    played = 0
    fade_active = False
    fade_position = 0
    finished = threading.Event()

    def callback(outdata, frames, time_info, status):
        nonlocal phase, played, fade_active, fade_position

        n = frames
        indices = np.arange(n)
        block = amplitude * np.sin(phase + phase_increment * indices)
        phase = (phase + phase_increment * n) % (2 * math.pi)
        played += n

        if not fade_active:
            samples_left = total_samples - played
            if _stop_event.is_set() or samples_left <= fade_samples:
                fade_active = True

        if fade_active:
            positions = np.minimum(fade_position + indices, fade_samples)
            gains = 0.5 * (1 + np.cos(math.pi * positions / fade_samples))  # 1 -> 0, dérivée nulle aux bords
            block = block * gains
            fade_position += n
            outdata[:, 0] = block.astype(np.float32)
            if fade_position >= fade_samples:
                finished.set()
                raise sd.CallbackStop()
            return

        outdata[:, 0] = block.astype(np.float32)

    try:
        with sd.OutputStream(channels=1, samplerate=sample_rate, dtype="float32", callback=callback):
            finished.wait()
    finally:
        with _lock:
            _is_playing = False


def stop():
    """Demande l'arrêt du ton en cours : déclenche le fondu de sortie puis coupe.

    Sans effet si aucun ton n'est en cours de lecture.
    """
    _stop_event.set()


def load_condition_frequencies(config_path=DEFAULT_CONFIG_PATH):
    """Charge freq_h3o2_hz et freq_h2o_hz depuis config.yaml.

    Lève ValueError si l'un des deux champs n'a pas encore été renseigné
    (valeur null), pour éviter de démarrer une session avec une fréquence
    manquante.
    """
    with open(config_path) as f:
        config = yaml.safe_load(f)

    frequencies = {"h3o2": config.get("freq_h3o2_hz"), "h2o": config.get("freq_h2o_hz")}
    missing = [name for name, freq in frequencies.items() if freq is None]
    if missing:
        raise ValueError(f"config.yaml : fréquence(s) non renseignée(s) pour {missing} (freq_h3o2_hz / freq_h2o_hz)")
    return frequencies


def play_condition(condition, duration_s, amplitude=0.5, config_path=DEFAULT_CONFIG_PATH):
    """Joue la fréquence associée à `condition` ('h3o2' ou 'h2o'), lue depuis config.yaml."""
    frequencies = load_condition_frequencies(config_path)
    if condition not in frequencies:
        raise ValueError(f"condition doit être 'h3o2' ou 'h2o', reçu {condition!r}")
    play_tone(frequencies[condition], duration_s, amplitude)


def check_frequency_accuracy(freq_hz, sample_rate=SAMPLE_RATE, duration_s=2.0):
    """Valide par FFT que la sinusoïde générée EN MÉMOIRE pour freq_hz tombe
    bien sur le pic spectral attendu (interpolation parabolique autour du pic
    pour une résolution meilleure que la largeur de bin FFT = sample_rate/N).

    Ne valide QUE le calcul logiciel, pas l'horloge réelle de la carte son
    (voir la section "Précision de fréquence réelle" en tête de ce fichier).
    """
    n = int(duration_s * sample_rate)
    t = np.arange(n) / sample_rate
    signal = np.sin(2 * math.pi * freq_hz * t)

    window = np.hanning(n)
    spectrum = np.abs(np.fft.rfft(signal * window))
    freqs = np.fft.rfftfreq(n, d=1 / sample_rate)
    bin_width = sample_rate / n

    k = int(np.argmax(spectrum))
    if 0 < k < len(spectrum) - 1:
        y0, y1, y2 = spectrum[k - 1], spectrum[k], spectrum[k + 1]
        denom = y0 - 2 * y1 + y2
        delta = 0.5 * (y0 - y2) / denom if denom != 0 else 0.0
    else:
        delta = 0.0

    measured_freq_hz = freqs[k] + delta * bin_width
    return {
        "measured_freq_hz": measured_freq_hz,
        "error_hz": measured_freq_hz - freq_hz,
        "fft_bin_width_hz": bin_width,
    }


if __name__ == "__main__":
    print("Vérification logicielle de la fréquence (440 Hz)...")
    result = check_frequency_accuracy(440.0)
    print(
        f"  fréquence mesurée : {result['measured_freq_hz']:.4f} Hz "
        f"(erreur {result['error_hz']:.4f} Hz, résolution FFT {result['fft_bin_width_hz']:.4f} Hz)"
    )

    print("Lecture de test : 440 Hz pendant 5 s...")
    play_tone(440.0, 5.0)
    print("Terminé.")
