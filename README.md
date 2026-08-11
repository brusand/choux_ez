# chou_ez

## Objectif

Tester si une fréquence sonore spécifique (protéodie), transmise dans le sol,
modifie l'activité racinaire de plants de brocoli, mesurée par bio-impédance
(AD5933) sur trois pots en parallèle.

## Protocole expérimental (résumé)

- **3 pots** (A, B, C), chacun assigné à une condition :
  - `h3o2` : fréquence protéodie testée
  - `h2o` : fréquence de contrôle (même volume/durée, fréquence différente)
  - `silence` : aucun son (contrôle négatif)
- Chaque pot est mesuré via le même capteur AD5933, sélectionné par le
  multiplexeur analogique CD4052 (un seul capteur, pas de biais de
  calibration inter-capteurs).
- **Sessions** : `sessions_per_day` sessions par jour, `session_minutes`
  minutes chacune. Pendant une session : mesure d'impédance, diffusion audio
  selon la condition du pot, nouvelle mesure d'impédance.
- Le **poids** de chaque pot est relevé manuellement (évapotranspiration,
  contrôle de l'arrosage) via `weight_entry.py`.
- Toutes les mesures sont horodatées et écrites en CSV dans `data/`.
- L'analyse (`analysis/analyze.py`) compare a posteriori les conditions
  A/B/C sur l'évolution de l'impédance et du poids.

## Structure

```
chou_ez/
├── config.yaml            # constantes (fréquences, timing, pins I2C, canaux CD4052)
├── requirements.txt
├── src/
│   ├── ad5933.py           # driver AD5933 (I2C)
│   ├── mux_cd4052.py       # contrôle multiplexeur CD4052
│   ├── audio_gen.py        # génération des fréquences protéodie
│   ├── session.py          # orchestration d'une session
│   ├── logger.py           # écriture CSV horodatée
│   └── weight_entry.py     # saisie manuelle du poids des pots
├── data/                   # CSV de sortie
└── analysis/
    └── analyze.py          # comparaison A/B/C + graphiques
```

## À compléter avant la première session

Dans `config.yaml` :
- `freq_h3o2_hz`, `freq_h2o_hz`
- `ad5933.start_freq`, `ad5933.freq_increment`, `ad5933.num_increments`
