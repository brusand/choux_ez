"""Analyse comparative des 3 conditions (h3o2 / h2o / silence) à partir des
CSV produits par logger.py (chou_YYYYMMDD.csv) et weight_entry.py
(weights_YYYYMMDD.csv).

Découplé de la collecte de données : lit les CSV de data/ a posteriori,
sans jamais toucher au code qui tourne sur le Pi pendant une session.

## AVERTISSEMENTS MÉTHODOLOGIQUES (à lire avant d'interpréter quoi que ce soit)

1. **Pseudo-réplication.** Le protocole actuel (config.yaml) assigne UN SEUL
   pot par condition (pot_A=h3o2, pot_B=h2o, pot_C=silence). Ce script compte
   automatiquement le nombre de pots distincts par condition trouvés dans les
   données et l'affiche dans le rapport (`n_replicates`) -- mais avec 1 seul
   pot par condition, même beaucoup de sessions ne changent rien au fond :
   comparer A/B/C compare 3 PLANTES INDIVIDUELLES, pas deux groupes
   indépendants. Un test significatif ne peut pas distinguer "effet du son"
   de "différence propre à ce pot précis" (sol, masse racinaire...). Les
   tests sont quand même calculés et affichés (demandé), mais le rapport le
   répète à chaque section pour ne jamais laisser un chiffre parler seul.
2. **Sessions reconstruites, pas mesurées.** Les CSV de logger.py n'ont pas
   de colonne session_id. Une "session" est ici déduite d'un écart temporel
   entre deux mesures consécutives d'un même pot (> SESSION_GAP_MINUTES =>
   nouvelle session). C'est une heuristique, pas une vérité terrain.
3. **Perte de poids "par jour" = proxy grossier.** Calculée comme (première
   pesée 'start' du jour) - (dernière pesée 'end' du jour) par pot. Si un
   arrosage a eu lieu entre deux sessions du même jour, cette valeur mélange
   évapotranspiration et eau ajoutée -- ce n'est pas séparable avec les
   données actuelles.
4. **n petit partout.** Toutes les figures affichent les points individuels
   (pas seulement des moyennes), pour ne jamais masquer la dispersion.

## Sorties

- analysis/output/impedance_over_time.png
- analysis/output/delta_impedance_by_condition.png
- analysis/output/weight_loss_by_condition.png
- analysis/output/impedance_vs_weight.png (si des poids sont disponibles)
- analysis/output/rapport.txt (résumé texte, aussi affiché en console)
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # écrit des PNG, pas d'affichage interactif requis (utile en headless sur le Pi)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy import stats

DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "output"
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"

# Écart temporel (minutes) au-delà duquel deux mesures consécutives d'un même
# pot sont considérées comme appartenant à deux sessions différentes. Doit
# être nettement plus grand que measure_interval_seconds (30s) et nettement
# plus petit que l'écart entre deux sessions (config.session_minutes=20 min
# + le temps entre sessions dans la journée).
SESSION_GAP_MINUTES = 5

CONDITION_ORDER = ["h3o2", "h2o", "silence"]
# Couleurs catégorielles à ordre fixe, validées CVD (skill dataviz, palette
# de référence, slots 1-3 : seuls les 3 premiers slots passent la validation
# "all-pairs" en mode clair et sombre).
CONDITION_COLORS = {"h3o2": "#2a78d6", "h2o": "#eb6834", "silence": "#1baf7a"}

STYLE = {
    "surface": "#fcfcfb",
    "primary_ink": "#0b0b0b",
    "secondary_ink": "#52514e",
    "muted_ink": "#898781",
    "gridline": "#e1e0d9",
    "baseline": "#c3c2b7",
}


# ----------------------------------------------------------------------
# Chargement des données
# ----------------------------------------------------------------------

def load_impedance_data(data_dir=DEFAULT_DATA_DIR):
    """Charge et concatène tous les data/chou_*.csv. DataFrame vide si aucun."""
    files = sorted(Path(data_dir).glob("chou_*.csv"))
    columns = ["timestamp", "pot_id", "condition", "freq_hz", "audio_on",
               "z_magnitude", "z_phase", "temperature", "notes"]
    if not files:
        print(f"[avertissement] aucun fichier chou_*.csv trouvé dans {data_dir}")
        return pd.DataFrame(columns=columns)

    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    for col in ("freq_hz", "z_magnitude", "z_phase", "temperature"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    before = len(df)
    df = df.dropna(subset=["timestamp", "pot_id", "condition", "z_magnitude"])
    dropped = before - len(df)
    if dropped:
        print(f"[avertissement] {dropped} ligne(s) d'impédance ignorée(s) (timestamp/pot_id/z_magnitude manquant)")

    return df.sort_values(["pot_id", "timestamp"]).reset_index(drop=True)


def load_weight_data(data_dir=DEFAULT_DATA_DIR):
    """Charge et concatène tous les data/weights_*.csv. DataFrame vide si aucun."""
    files = sorted(Path(data_dir).glob("weights_*.csv"))
    columns = ["timestamp", "pot_id", "weight_g", "phase"]
    if not files:
        print(f"[avertissement] aucun fichier weights_*.csv trouvé dans {data_dir}")
        return pd.DataFrame(columns=columns)

    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["weight_g"] = pd.to_numeric(df["weight_g"], errors="coerce")

    before = len(df)
    df = df.dropna(subset=["timestamp", "pot_id", "weight_g", "phase"])
    dropped = before - len(df)
    if dropped:
        print(f"[avertissement] {dropped} ligne(s) de poids ignorée(s) (champ manquant)")

    return df.sort_values(["pot_id", "timestamp"]).reset_index(drop=True)


def load_pot_conditions(config_path=DEFAULT_CONFIG_PATH):
    """Lit l'assignation pot_id -> condition depuis config.yaml.

    Nécessaire pour les poids (weights_*.csv n'a pas de colonne condition,
    voir weight_entry.py) et pour compter les réplicats par condition.
    """
    with open(config_path) as f:
        config = yaml.safe_load(f)
    return {pot["id"]: pot["condition"] for pot in config["pots"]}


# ----------------------------------------------------------------------
# Reconstruction des sessions et calcul des deltas
# ----------------------------------------------------------------------

def assign_session_ids(df, gap_minutes=SESSION_GAP_MINUTES):
    """Ajoute une colonne session_id, déduite des écarts temporels (voir
    l'avertissement méthodologique en tête de ce fichier : ce n'est pas un
    identifiant mesuré, c'est une heuristique)."""
    df = df.sort_values(["pot_id", "timestamp"]).reset_index(drop=True)
    gap_min = df.groupby("pot_id")["timestamp"].diff().dt.total_seconds() / 60
    new_session = gap_min.isna() | (gap_min > gap_minutes)
    session_num = new_session.groupby(df["pot_id"]).cumsum().astype(int)
    df["session_id"] = df["pot_id"] + "_S" + session_num.astype(str)
    return df


def compute_session_deltas(df):
    """Delta d'impédance (fin - début) par pot et par session.

    Une session avec une seule mesure n'a pas de delta calculable (ignorée).
    """
    rows = []
    for (pot_id, session_id), group in df.groupby(["pot_id", "session_id"]):
        group = group.sort_values("timestamp")
        if len(group) < 2:
            continue
        z_start, z_end = group["z_magnitude"].iloc[0], group["z_magnitude"].iloc[-1]
        rows.append({
            "pot_id": pot_id,
            "condition": group["condition"].iloc[0],
            "session_id": session_id,
            "date": group["timestamp"].iloc[0].date(),
            "z_start": z_start,
            "z_end": z_end,
            "delta_ohms": z_end - z_start,
            "delta_pct": (z_end - z_start) / z_start * 100 if z_start else np.nan,
            "n_points": len(group),
        })
    return pd.DataFrame(rows)


def compute_daily_weight_change(weights_df):
    """Perte de poids par pot et par jour = première pesée 'start' moins
    dernière pesée 'end' de la journée (voir avertissement méthodologique
    en tête de fichier : suppose qu'aucun arrosage n'a eu lieu entre les deux)."""
    weights_df = weights_df.copy()
    weights_df["date"] = weights_df["timestamp"].dt.date
    rows = []
    for (pot_id, date), group in weights_df.groupby(["pot_id", "date"]):
        starts = group[group["phase"] == "start"].sort_values("timestamp")
        ends = group[group["phase"] == "end"].sort_values("timestamp")
        if starts.empty or ends.empty:
            continue
        w_start, w_end = starts["weight_g"].iloc[0], ends["weight_g"].iloc[-1]
        rows.append({
            "pot_id": pot_id,
            "date": date,
            "weight_start_g": w_start,
            "weight_end_g": w_end,
            "weight_loss_g": w_start - w_end,
        })
    return pd.DataFrame(rows)


def build_daily_impedance_weight_table(session_deltas, daily_weights, pot_conditions):
    """Associe, par pot et par jour, le delta d'impédance moyen et la perte
    de poids -- nécessaire car les deltas d'impédance sont par SESSION et les
    poids par JOUR (granularités différentes, agrégées ici au jour)."""
    if session_deltas.empty or daily_weights.empty:
        return pd.DataFrame()
    daily_impedance = session_deltas.groupby(["pot_id", "date"], as_index=False)["delta_ohms"].mean()
    merged = daily_impedance.merge(daily_weights, on=["pot_id", "date"], how="inner")
    merged["condition"] = merged["pot_id"].map(pot_conditions)
    return merged


# ----------------------------------------------------------------------
# Statistiques
# ----------------------------------------------------------------------

def pairwise_mannwhitney(values_by_condition):
    """Test de Mann-Whitney (U, bilatéral) pour chaque paire de conditions.

    Pourquoi ce test : non paramétrique (ne suppose pas une distribution
    normale, impossible à vérifier avec un si petit n), compare les
    distributions via les rangs plutôt que directement les moyennes -- plus
    robuste aux valeurs extrêmes qu'un test de Student avec n aussi faible.

    Rappel (voir tête de fichier) : les échantillons comparés ici sont des
    sessions répétées sur un seul pot par condition. Un p faible ne prouve
    pas un effet causal du son.
    """
    rows = []
    for i in range(len(CONDITION_ORDER)):
        for j in range(i + 1, len(CONDITION_ORDER)):
            a, b = CONDITION_ORDER[i], CONDITION_ORDER[j]
            xa = np.asarray(values_by_condition.get(a, []), dtype=float)
            xb = np.asarray(values_by_condition.get(b, []), dtype=float)
            xa, xb = xa[~np.isnan(xa)], xb[~np.isnan(xb)]
            if len(xa) == 0 or len(xb) == 0:
                rows.append({"a": a, "b": b, "n_a": len(xa), "n_b": len(xb), "u_stat": np.nan, "p_value": np.nan})
                continue
            u_stat, p_value = stats.mannwhitneyu(xa, xb, alternative="two-sided")
            rows.append({"a": a, "b": b, "n_a": len(xa), "n_b": len(xb), "u_stat": u_stat, "p_value": p_value})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# Graphiques (couleurs/ordre catégoriel fixe, dispersion toujours visible)
# ----------------------------------------------------------------------

def _apply_chart_style(ax):
    ax.set_facecolor(STYLE["surface"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(STYLE["baseline"])
    ax.spines["bottom"].set_color(STYLE["baseline"])
    ax.tick_params(colors=STYLE["secondary_ink"])
    ax.grid(True, axis="y", color=STYLE["gridline"], linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)


def _save(fig, output_path):
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, facecolor=STYLE["surface"])
    plt.close(fig)
    print(f"  figure écrite : {output_path}")


def _break_between_sessions(pot_df):
    """Insère une valeur NaN entre deux sessions pour ne pas relier par une
    ligne continue deux sessions séparées de plusieurs heures/jours."""
    pot_df = pot_df.reset_index(drop=True)
    rows = [pot_df.iloc[0]]
    for i in range(1, len(pot_df)):
        prev, current = pot_df.iloc[i - 1], pot_df.iloc[i]
        if current["session_id"] != prev["session_id"]:
            gap_row = current.copy()
            gap_row["z_magnitude"] = np.nan
            gap_row["timestamp"] = prev["timestamp"] + (current["timestamp"] - prev["timestamp"]) / 2
            rows.append(gap_row)
        rows.append(current)
    return pd.DataFrame(rows).reset_index(drop=True)


def plot_impedance_over_time(df, output_dir):
    fig, ax = plt.subplots(figsize=(10, 5))
    _apply_chart_style(ax)
    for pot_id in sorted(df["pot_id"].unique()):
        pot_df = df[df["pot_id"] == pot_id]
        condition = pot_df["condition"].iloc[0]
        color = CONDITION_COLORS.get(condition, STYLE["muted_ink"])
        plot_df = _break_between_sessions(pot_df)
        ax.plot(plot_df["timestamp"], plot_df["z_magnitude"], color=color, linewidth=2,
                label=f"{pot_id} ({condition})")
    ax.set_ylabel("|Z| (ohms)", color=STYLE["secondary_ink"])
    ax.set_title("Impédance dans le temps par pot", color=STYLE["primary_ink"])
    ax.legend(frameon=False)
    fig.autofmt_xdate()
    _save(fig, output_dir / "impedance_over_time.png")


def plot_condition_strip(values_by_condition, ylabel, title, output_path, seed=0):
    """Nuage de points par condition (jamais juste des moyennes) : chaque
    point est une session (ou un jour) individuel, plus la médiane -- pour
    que la dispersion reste visible même avec un n minuscule."""
    rng = np.random.default_rng(seed)
    fig, ax = plt.subplots(figsize=(6, 5))
    _apply_chart_style(ax)
    ax.axhline(0, color=STYLE["baseline"], linewidth=1, zorder=1)

    for i, condition in enumerate(CONDITION_ORDER):
        values = np.asarray(values_by_condition.get(condition, []), dtype=float)
        values = values[~np.isnan(values)]
        color = CONDITION_COLORS[condition]
        if len(values) == 0:
            ax.annotate("n=0", (i, 0), textcoords="offset points", xytext=(0, 0),
                        ha="center", fontsize=8, color=STYLE["muted_ink"])
            continue
        jitter = rng.uniform(-0.08, 0.08, size=len(values))
        ax.scatter(np.full(len(values), i) + jitter, values, color=color, s=60,
                   edgecolor=STYLE["surface"], linewidth=0.5, zorder=3)
        median = np.median(values)
        ax.hlines(median, i - 0.18, i + 0.18, color=STYLE["primary_ink"], linewidth=2, zorder=4)

    ax.set_xticks(range(len(CONDITION_ORDER)))
    ax.set_xticklabels(CONDITION_ORDER)
    ns = [len(np.asarray(values_by_condition.get(c, []), dtype=float)[
        ~np.isnan(np.asarray(values_by_condition.get(c, []), dtype=float))]) for c in CONDITION_ORDER]
    for i, n in enumerate(ns):
        ax.annotate(f"n={n}", (i, 1.0), xycoords=("data", "axes fraction"),
                    textcoords="offset points", xytext=(0, 4), ha="center", fontsize=8,
                    color=STYLE["muted_ink"])
    ax.set_ylabel(ylabel, color=STYLE["secondary_ink"])
    ax.set_title(f"{title}\n(points = valeurs individuelles, trait = médiane)",
                 color=STYLE["primary_ink"], pad=24)
    _save(fig, output_path)


def plot_cross_correlation(merged_df, output_path, corr_result):
    fig, ax = plt.subplots(figsize=(6, 5.5))
    _apply_chart_style(ax)
    for condition in CONDITION_ORDER:
        sub = merged_df[merged_df["condition"] == condition]
        if sub.empty:
            continue
        ax.scatter(sub["weight_loss_g"], sub["delta_ohms"], color=CONDITION_COLORS[condition],
                   s=70, edgecolor=STYLE["surface"], linewidth=0.5, label=condition, zorder=3)
    ax.set_xlabel("Perte de poids journalière (g)", color=STYLE["secondary_ink"])
    ax.set_ylabel("Delta |Z| moyen journalier (ohms)", color=STYLE["secondary_ink"])
    ax.set_title("Delta impédance vs perte de poids (par pot, par jour)", color=STYLE["primary_ink"])
    if corr_result is not None:
        r, p, n = corr_result
        ax.text(0.02, 0.98, f"Spearman r={r:.2f}, p={p:.3f}, n={n}\n(exploratoire, n très petit)",
                transform=ax.transAxes, va="top", fontsize=9, color=STYLE["secondary_ink"])
    ax.legend(frameon=False)
    _save(fig, output_path)


# ----------------------------------------------------------------------
# Rapport texte
# ----------------------------------------------------------------------

def build_report(n_replicates, session_deltas, mw_impedance, daily_weights, mw_weight, corr_result):
    lines = []
    lines.append("=" * 70)
    lines.append("RAPPORT D'ANALYSE -- chou_ez")
    lines.append("=" * 70)
    lines.append("")
    lines.append("AVERTISSEMENT METHODOLOGIQUE (a lire avant toute conclusion)")
    lines.append("-" * 70)
    lines.append(f"Réplicats biologiques détectés par condition (pots distincts) : {n_replicates}")
    if all(n <= 1 for n in n_replicates.values()):
        lines.append(
            "-> 1 seul pot par condition : les comparaisons ci-dessous opposent 3 "
            "PLANTES INDIVIDUELLES, pas deux groupes indépendants. Un test "
            "significatif ne peut pas distinguer un effet du son d'une "
            "différence propre à ce pot précis. EXPLORATOIRE, PAS CONCLUANT."
        )
    lines.append(
        f"Les sessions sont reconstruites par écart temporel (> {SESSION_GAP_MINUTES} min), "
        "pas mesurées explicitement."
    )
    lines.append("")

    lines.append("VARIATION D'IMPEDANCE PAR SESSION, PAR CONDITION")
    lines.append("-" * 70)
    if session_deltas.empty:
        lines.append("Aucune session avec au moins 2 mesures : pas de delta calculable.")
    else:
        for condition in CONDITION_ORDER:
            values = session_deltas.loc[session_deltas["condition"] == condition, "delta_ohms"]
            if values.empty:
                lines.append(f"  {condition}: aucune donnée")
                continue
            lines.append(
                f"  {condition}: n={len(values)} sessions, médiane={values.median():+.2f} ohms, "
                f"moyenne={values.mean():+.2f} ohms, écart-type={values.std():.2f}, "
                f"min={values.min():+.2f}, max={values.max():+.2f}"
            )
        lines.append("")
        lines.append("Mann-Whitney par paire (bilatéral, n = nb de sessions -- voir avertissement ci-dessus) :")
        for _, row in mw_impedance.iterrows():
            lines.append(
                f"  {row['a']} vs {row['b']}: n_{row['a']}={row['n_a']}, n_{row['b']}={row['n_b']}, "
                f"U={row['u_stat']}, p={row['p_value']:.4f}" if pd.notna(row["p_value"]) else
                f"  {row['a']} vs {row['b']}: n insuffisant pour le test"
            )
    lines.append("")

    lines.append("PERTE DE POIDS PAR JOUR, PAR CONDITION (proxy évapotranspiration)")
    lines.append("-" * 70)
    if daily_weights.empty:
        lines.append("Aucune donnée de poids disponible (weights_*.csv absent ou incomplet).")
    else:
        for condition in CONDITION_ORDER:
            values = daily_weights.loc[daily_weights["condition"] == condition, "weight_loss_g"]
            if values.empty:
                lines.append(f"  {condition}: aucune donnée")
                continue
            lines.append(
                f"  {condition}: n={len(values)} jours, médiane={values.median():+.2f} g, "
                f"moyenne={values.mean():+.2f} g, écart-type={values.std():.2f}, "
                f"min={values.min():+.2f}, max={values.max():+.2f}"
            )
        if not mw_weight.empty:
            lines.append("")
            lines.append("Mann-Whitney par paire (bilatéral) :")
            for _, row in mw_weight.iterrows():
                lines.append(
                    f"  {row['a']} vs {row['b']}: n_{row['a']}={row['n_a']}, n_{row['b']}={row['n_b']}, "
                    f"U={row['u_stat']}, p={row['p_value']:.4f}" if pd.notna(row["p_value"]) else
                    f"  {row['a']} vs {row['b']}: n insuffisant pour le test"
                )
    lines.append("")

    lines.append("CORRELATION DELTA IMPEDANCE <-> PERTE DE POIDS")
    lines.append("-" * 70)
    if corr_result is None:
        lines.append("Pas assez de jours avec impédance ET poids disponibles pour corréler.")
    else:
        r, p, n = corr_result
        lines.append(
            f"Spearman (non paramétrique) : r={r:.3f}, p={p:.4f}, n={n} points (pot x jour). "
            "Attendu : les deux signaux d'activité hydrique devraient corréler -- "
            "n trop petit ici pour trancher, résultat purement exploratoire."
        )
    lines.append("")
    lines.append("=" * 70)
    return "\n".join(lines)


# ----------------------------------------------------------------------
# Orchestration
# ----------------------------------------------------------------------

def main(data_dir=DEFAULT_DATA_DIR, output_dir=DEFAULT_OUTPUT_DIR, config_path=DEFAULT_CONFIG_PATH):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    impedance_df = load_impedance_data(data_dir)
    weights_df = load_weight_data(data_dir)

    if impedance_df.empty:
        print("Aucune donnée d'impédance exploitable : arrêt.")
        return

    pot_conditions = load_pot_conditions(config_path)
    n_replicates = {
        c: impedance_df.loc[impedance_df["condition"] == c, "pot_id"].nunique()
        for c in CONDITION_ORDER
    }

    impedance_df = assign_session_ids(impedance_df)
    session_deltas = compute_session_deltas(impedance_df)
    delta_by_condition = {
        c: session_deltas.loc[session_deltas["condition"] == c, "delta_ohms"].to_numpy()
        for c in CONDITION_ORDER
    }
    mw_impedance = pairwise_mannwhitney(delta_by_condition)

    daily_weights = pd.DataFrame()
    mw_weight = pd.DataFrame()
    merged = pd.DataFrame()
    corr_result = None

    if not weights_df.empty:
        daily_weights = compute_daily_weight_change(weights_df)
        daily_weights["condition"] = daily_weights["pot_id"].map(pot_conditions)
        weight_by_condition = {
            c: daily_weights.loc[daily_weights["condition"] == c, "weight_loss_g"].to_numpy()
            for c in CONDITION_ORDER
        }
        mw_weight = pairwise_mannwhitney(weight_by_condition)

        merged = build_daily_impedance_weight_table(session_deltas, daily_weights, pot_conditions)
        if len(merged) >= 2:
            r, p = stats.spearmanr(merged["weight_loss_g"], merged["delta_ohms"])
            corr_result = (r, p, len(merged))

    print("\nGénération des figures...")
    plot_impedance_over_time(impedance_df, output_dir)
    plot_condition_strip(delta_by_condition, "Delta |Z| par session (ohms)",
                          "Variation d'impédance par session, par condition",
                          output_dir / "delta_impedance_by_condition.png")
    if not daily_weights.empty:
        plot_condition_strip(weight_by_condition, "Perte de poids par jour (g)",
                              "Perte de poids journalière par condition",
                              output_dir / "weight_loss_by_condition.png")
    if not merged.empty:
        plot_cross_correlation(merged, output_dir / "impedance_vs_weight.png", corr_result)

    report = build_report(n_replicates, session_deltas, mw_impedance, daily_weights, mw_weight, corr_result)
    (output_dir / "rapport.txt").write_text(report)
    print("\n" + report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyse comparative chou_ez (h3o2/h2o/silence)")
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH)
    args = parser.parse_args()
    main(data_dir=args.data_dir, output_dir=args.output_dir, config_path=args.config)
