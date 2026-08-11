"""Contrôle du multiplexeur analogique CD4052 (double 4:1) via GPIO.

Le CD4052 route l'AD5933 vers l'un des 3 pots (A/B/C) tour à tour, en
utilisant les deux sections différentielles de la puce en parallèle
(mêmes lignes de sélection A/B) : une section pour le signal d'excitation
de l'AD5933 (VOUT), l'autre pour le retour de mesure (VIN), afin que les
deux fils d'un même pot commutent toujours ensemble.

## Câblage attendu (numéros de broches du boîtier CD4052, confirmés sur
deux datasheets indépendantes ; les fabricants ne s'accordent pas tous sur
le nom "X" ou "Y" des deux sections, mais les numéros de broches ci-dessous
sont constants)

| CD4052 (broche n°) | Fonction                          | Vers                          |
|---------------------|-----------------------------------|-------------------------------|
| 9  (B)              | Ligne de sélection, bit de poids fort | GPIO Pi (pin_a1)          |
| 10 (A)              | Ligne de sélection, bit de poids faible | GPIO Pi (pin_a0)         |
| 6  (INH)             | Inhibition (1 = tous canaux coupés) | GPIO Pi (pin_inh)        |
| 16 (VDD)            | Alimentation positive             | 3.3V Pi (pas 5V : logique GPIO 3.3V) |
| 8  (VSS)            | Masse logique                     | GND Pi                        |
| 7  (VEE)            | Alimentation négative             | GND (signal 0-3.3V, pas besoin de tension négative) |
| Section 1 : 12/14/15/11 (canaux 0/1/2/3), 13 (commun) | Chemin excitation (VOUT AD5933) | commun -> AD5933 VOUT ; canaux 0/1/2 -> électrode "+" des pots A/B/C |
| Section 2 : 1/5/2/4 (canaux 0/1/2/3), 3 (commun)      | Chemin mesure (VIN AD5933)      | commun -> AD5933 VIN ; canaux 0/1/2 -> électrode "-" des pots A/B/C |

Le canal 3 de chaque section n'est pas utilisé (seulement 3 pots).

Table de vérité de sélection (standard famille 4051/4052/4053) :
    B(pin9) A(pin10) -> canal
      0       0      ->   0   (pot A)
      0       1      ->   1   (pot B)
      1       0      ->   2   (pot C)
      1       1      ->   3   (inutilisé)

INH (pin 6) à l'état bas = multiplexeur actif ; à l'état haut = tous les
canaux ouverts (aucun pot connecté), utilisé par disable().
"""

import time

from gpiozero import OutputDevice

DEFAULT_SETTLE_TIME_S = 0.2

POT_CHANNELS = {"A": 0, "B": 1, "C": 2}


class Mux:
    """Pilote les lignes de sélection A/B et INH d'un CD4052."""

    def __init__(self, pin_a0, pin_a1, pin_inh, settle_time_s=DEFAULT_SETTLE_TIME_S):
        """pin_a0/pin_a1/pin_inh : numéros de GPIO Pi (BCM) câblés respectivement
        sur les broches A (10), B (9) et INH (6) du CD4052.

        settle_time_s : temporisation appliquée après chaque commutation de
        canal dans select_pot(), pour laisser l'impédance vue par l'AD5933
        se stabiliser avant la mesure (défaut 200 ms).
        """
        self.settle_time_s = settle_time_s
        self._a0 = OutputDevice(pin_a0)
        self._a1 = OutputDevice(pin_a1)
        self._inh = OutputDevice(pin_inh)
        self.disable()

    def select_pot(self, channel):
        """Sélectionne le canal 0/1/2 (pot A/B/C) et attend settle_time_s.

        Positionne A/B puis lève l'inhibition (INH bas = actif). L'ordre
        (adresse d'abord, puis activation) évite de connecter brièvement
        un pot au mauvais canal pendant la commutation.
        """
        if channel not in (0, 1, 2):
            raise ValueError("channel doit être 0 (pot A), 1 (pot B) ou 2 (pot C)")

        self._inh.on()  # coupe la sortie pendant qu'on change l'adresse
        self._a0.value = channel & 0x01
        self._a1.value = (channel >> 1) & 0x01
        self._inh.off()  # réactive sur le nouveau canal
        time.sleep(self.settle_time_s)

    def disable(self):
        """Met INH à l'état haut : aucun pot n'est connecté à l'AD5933."""
        self._inh.on()

    def close(self):
        """Libère les GPIO."""
        self.disable()
        self._a0.close()
        self._a1.close()
        self._inh.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


if __name__ == "__main__":
    # Cycle sur les 3 pots pour vérifier le câblage (à l'oreille d'un
    # multimètre en continuité, ou à l'oscilloscope sur les communs X/Y).
    PIN_A0 = 17
    PIN_A1 = 27
    PIN_INH = 22

    with Mux(PIN_A0, PIN_A1, PIN_INH, settle_time_s=0.5) as mux:
        try:
            while True:
                for name, channel in POT_CHANNELS.items():
                    print(f"Sélection pot {name} (canal {channel})...")
                    mux.select_pot(channel)
                    print("  -> stabilisé, prêt pour mesure")
        except KeyboardInterrupt:
            print("Arrêt, désactivation du mux.")
