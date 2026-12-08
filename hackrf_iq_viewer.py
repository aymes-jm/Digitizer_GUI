#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Visualisation d'une acquisition IQ HackRF One.

Le fichier d'entrée est celui produit par les scripts d'acquisition :
échantillons IQ entrelacés, ``int16_le`` ou ``float32_le``, sans en-tête.

Affichage
---------
* **Spectre moyenné global** : FFT de ``--nfft`` points (1024 par défaut),
  moyennée sur ``--averages`` segments (128 par défaut) répartis sur toute
  la durée de l'acquisition.
* **Spectre courant** : spectre à l'instant sélectionné par le curseur.
  Par défaut il s'agit d'une seule trame de 1024 points ; ``--current-averages``
  permet de moyenner plusieurs trames consécutives autour du curseur.
* Un **slider** parcourt toute la durée ; le spectre courant est recalculé
  à chaque déplacement. Les flèches gauche/droite déplacent aussi le curseur.

Le viewer accepte indifféremment le fichier IQ ou son descripteur JSON :

* si on passe le ``.iq``, le JSON voisin (``<capture>.json`` ou
  ``<capture>.iq.json``) est lu automatiquement ;
* si on passe le ``.json``, son contenu est utilisé pour retrouver le fichier
  IQ (clé ``iq_file``, sinon déduction en retirant ``.json``) et pour
  connaître Fs et la fréquence centrale.

Les valeurs de ``--fs`` et ``--freq`` restent prioritaires si elles sont
fournies.

Dépendances : numpy, matplotlib (voir requirements.txt).

Exemples
--------
    .venv/bin/python hackrf_iq_viewer.py capture.iq
    .venv/bin/python hackrf_iq_viewer.py capture.iq.json
    .venv/bin/python hackrf_iq_viewer.py capture.iq --fs 10e6 --freq 100e6
    .venv/bin/python hackrf_iq_viewer.py capture.iq --nfft 2048 --averages 256
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

import iq_format

# Plancher numérique pour éviter log10(0).
DB_FLOOR = 1e-20

# Pleine échelle des échantillons int16.
INT16_SCALE = 32768.0


# ---------------------------------------------------------------------------
# Fichier IQ et métadonnées
# ---------------------------------------------------------------------------
def read_descriptor(path: Path) -> dict:
    """Lit un descripteur JSON et vérifie qu'il contient un objet."""
    try:
        with path.open("r", encoding="utf-8") as stream:
            data = json.load(stream)
    except (OSError, ValueError) as exc:
        raise ValueError(
            f"métadonnées illisibles dans « {path} » : {exc}"
        ) from exc
    if not isinstance(data, dict):
        raise ValueError(f"« {path} » ne contient pas un objet JSON.")
    return data


def find_metadata(iq_path: Path) -> dict:
    """Cherche le JSON de métadonnées associé au fichier IQ."""
    candidates = (
        iq_path.with_name(iq_path.name + ".json"),
        iq_path.with_suffix(".json"),
    )
    for candidate in candidates:
        if candidate.is_file():
            try:
                return read_descriptor(candidate)
            except ValueError as exc:
                print(
                    f"Attention : {exc}, métadonnées ignorées.",
                    file=sys.stderr,
                )
    return {}


def _descriptor_iq_path(descriptor_path: Path, metadata: dict) -> Path:
    """Détermine le fichier IQ désigné par un descripteur JSON.

    Utilise la clé ``iq_file`` si elle est présente, sinon déduit le nom en
    retirant l'extension ``.json`` (``capture.iq.json`` -> ``capture.iq``).
    """
    reference = metadata.get("iq_file") or metadata.get("signal_file")
    if reference:
        candidate = Path(str(reference)).expanduser()
        if not candidate.is_absolute():
            candidate = descriptor_path.parent / candidate
        candidate = candidate.resolve()
        if candidate.is_file():
            return candidate
        raise ValueError(
            f"le fichier IQ « {candidate} » référencé par "
            f"« {descriptor_path} » est introuvable."
        )

    candidates = []
    if descriptor_path.name.lower().endswith(".json"):
        candidates.append(
            descriptor_path.with_name(descriptor_path.name[:-5])
        )
    candidates.append(descriptor_path.with_suffix(".iq"))
    candidates.append(descriptor_path.with_suffix(""))

    seen = set()
    for candidate in candidates:
        key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        if candidate.is_file():
            return candidate.resolve()

    raise ValueError(
        f"impossible de trouver le fichier IQ associé à "
        f"« {descriptor_path} » : ajoutez la clé « iq_file » dans le JSON "
        f"ou passez directement le fichier .iq."
    )


def resolve_input(path: Path) -> tuple[Path, dict]:
    """Renvoie (fichier IQ, métadonnées) pour un .iq ou un descripteur .json."""
    path = path.expanduser()
    if path.suffix.lower() == ".json":
        metadata = read_descriptor(path)
        return _descriptor_iq_path(path, metadata), metadata
    return path, find_metadata(path)


def open_iq(path: Path, sample_format: str = iq_format.FORMAT_INT16) -> np.memmap:
    """Ouvre le fichier IQ en mémoire virtuelle (pas de copie en RAM)."""
    fmt = iq_format.normalize_format(sample_format)
    item_size = iq_format.bytes_per_value(fmt)
    complex_size = iq_format.bytes_per_complex_sample(fmt)
    size = path.stat().st_size
    if size < complex_size:
        raise ValueError(f"fichier trop petit : {path}")

    n_values = size // item_size
    n_values -= n_values & 1        # nombre pair de valeurs I/Q
    if size % complex_size:
        print(
            f"Attention : taille du fichier non multiple de "
            f"{complex_size} octets ; la fin incomplète est ignorée.",
            file=sys.stderr,
        )
    return np.memmap(
        path, dtype=iq_format.dtype(fmt), mode="r", shape=(n_values,)
    )


# ---------------------------------------------------------------------------
# Calcul des spectres
# ---------------------------------------------------------------------------
def frequency_axis_mhz(fs_hz: float, nfft: int,
                       center_hz: float) -> np.ndarray:
    """Axe des fréquences en MHz, centré sur la fréquence RF demandée."""
    offsets = np.fft.fftshift(np.fft.fftfreq(nfft, d=1.0 / fs_hz))
    return (center_hz + offsets) / 1e6


def _frame_power(samples: np.ndarray, start: int, nfft: int,
                 window: np.ndarray, gain_sq: float) -> np.ndarray:
    """Densité de puissance d'une trame IQ de nfft échantillons complexes."""
    block = samples[2 * start:2 * (start + nfft)]
    iq = (block[0::2].astype(np.float64)
          + 1j * block[1::2].astype(np.float64))
    if samples.dtype.kind != "f":
        iq *= 1.0 / INT16_SCALE
    spectrum = np.fft.fftshift(np.fft.fft(iq * window))
    return (spectrum.real ** 2 + spectrum.imag ** 2) / gain_sq


def _to_db(power: np.ndarray) -> np.ndarray:
    return 10.0 * np.log10(power + DB_FLOOR)


def average_spectrum(samples: np.ndarray, nfft: int,
                     n_averages: int) -> tuple[np.ndarray, int]:
    """Spectre moyenné sur le fichier entier.

    Sélectionne ``n_averages`` trames de ``nfft`` points réparties de façon
    régulière sur la durée totale, puis moyenne leur densité de puissance.

    Renvoie (spectre_dB, nombre_de_moyennes_effectives).
    """
    n_complex = samples.size // 2
    if n_complex < nfft:
        raise ValueError(
            f"le fichier ne contient que {n_complex} échantillons IQ, "
            f"moins qu'une trame de {nfft} points."
        )

    total_frames = n_complex // nfft
    n_avg = max(1, min(n_averages, total_frames))

    # Répartit les trames sur toute la durée, sans chevauchement.
    step = n_complex // n_avg
    starts = np.arange(n_avg, dtype=np.int64) * step

    window = np.hanning(nfft)
    gain_sq = float(window.sum()) ** 2

    accumulator = np.zeros(nfft, dtype=np.float64)
    for start in starts:
        accumulator += _frame_power(samples, int(start), nfft,
                                    window, gain_sq)
    return _to_db(accumulator / n_avg), n_avg


def local_spectrum(samples: np.ndarray, fs_hz: float, nfft: int,
                   n_averages: int, t_s: float
                   ) -> tuple[np.ndarray, float, float, int]:
    """Spectre courant autour de l'instant ``t_s``.

    Moyenne ``n_averages`` trames consécutives centrées sur la trame la plus
    proche de ``t_s`` (une seule trame si n_averages == 1). Renvoie
    (spectre_dB, début_de_fenetre_s, fin_de_fenetre_s, nombre_de_trames).
    """
    n_complex = samples.size // 2
    total_frames = n_complex // nfft
    frame = int(round(t_s * fs_hz / nfft))
    frame = min(max(frame, 0), total_frames - 1)

    n_avg = max(1, min(n_averages, total_frames))
    first = frame - (n_avg - 1) // 2
    first = min(max(first, 0), total_frames - n_avg)

    starts = (first + np.arange(n_avg, dtype=np.int64)) * nfft
    window = np.hanning(nfft)
    gain_sq = float(window.sum()) ** 2

    accumulator = np.zeros(nfft, dtype=np.float64)
    for start in starts:
        accumulator += _frame_power(samples, int(start), nfft,
                                    window, gain_sq)

    t_start = first * nfft / fs_hz
    t_end = (first + n_avg) * nfft / fs_hz
    return _to_db(accumulator / n_avg), t_start, t_end, n_avg


# ---------------------------------------------------------------------------
# Interface graphique
# ---------------------------------------------------------------------------
def create_figure(samples: np.ndarray, fs_hz: float, center_hz: float,
                  nfft: int, n_averages: int, current_averages: int,
                  iq_path: Path):
    """Construit la figure et renvoie (figure, slider)."""
    n_complex = samples.size // 2
    duration = n_complex / fs_hz
    frame_duration = nfft / fs_hz

    avg_db, used_averages = average_spectrum(samples, nfft, n_averages)
    x_mhz = frequency_axis_mhz(fs_hz, nfft, center_hz)

    t_init = 0.0
    cur_db, cur_t0, cur_t1, cur_used = local_spectrum(
        samples, fs_hz, nfft, current_averages, t_init
    )

    fig, ax = plt.subplots(figsize=(12, 7))
    try:
        fig.canvas.manager.set_window_title(
            f"Spectre IQ — {iq_path.name}"
        )
    except AttributeError:
        pass

    fig.subplots_adjust(left=0.09, right=0.98, top=0.88, bottom=0.24)

    line_avg, = ax.plot(
        x_mhz, avg_db, color="tab:blue", linewidth=1.1,
        label=f"Moyenne globale ({used_averages} × {nfft} pts)",
    )
    line_cur, = ax.plot(
        x_mhz, cur_db, color="tab:orange", linewidth=0.8, alpha=0.9,
        label="Spectre courant",
    )

    ax.set_xlabel("Fréquence (MHz)")
    ax.set_ylabel("Puissance relative (dBFS)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", framealpha=0.9)

    peak = max(float(np.max(avg_db)), float(np.max(cur_db)))
    noise = float(np.percentile(avg_db, 10))
    bottom = max(noise - 10.0, peak - 100.0)
    ax.set_ylim(bottom, peak + 10.0)
    ax.set_xlim(float(x_mhz[0]), float(x_mhz[-1]))

    mode = "1 trame" if cur_used == 1 else f"{cur_used} trames"
    ax.set_title(
        f"Fs = {fs_hz / 1e6:g} MHz — FFT {nfft} pts — "
        f"durée {duration:.6g} s\n"
        f"Spectre courant : {mode} × {nfft} pts",
        fontsize=9,
    )

    time_text = ax.text(
        0.01, 0.97, "", transform=ax.transAxes,
        va="top", ha="left", fontsize=9,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.85,
                  edgecolor="0.7"),
    )

    def describe_window(t_start: float, t_end: float, used: int) -> str:
        start_sample = int(round(t_start * fs_hz))
        if used == 1:
            return (f"t = {t_start:.6f} s   |   "
                    f"échantillon IQ {start_sample:,}".replace(",", " "))
        return (f"fenêtre {t_start:.6f} – {t_end:.6f} s   |   "
                f"{used} trames × {nfft} pts")

    def update(_value=None):
        t_value = slider.val if slider is not None else t_init
        new_db, t0, t1, used = local_spectrum(
            samples, fs_hz, nfft, current_averages, t_value
        )
        line_cur.set_ydata(new_db)
        time_text.set_text(describe_window(t0, t1, used))
        fig.canvas.draw_idle()

    slider = None
    max_time = max(duration - frame_duration, 0.0)

    if max_time > 0.0:
        slider_ax = fig.add_axes([0.14, 0.09, 0.72, 0.035])
        slider = Slider(
            slider_ax, "Temps (s)", 0.0, max_time,
            valinit=min(t_init, max_time), valfmt="%.6f",
        )
        slider.on_changed(update)

        # Flèches gauche/droite : avance/recul d'une trame.
        def on_key(event):
            if event.key not in ("left", "right"):
                return
            step = frame_duration
            value = slider.val + (step if event.key == "right" else -step)
            slider.set_val(min(max(value, slider.valmin), slider.valmax))

        fig.canvas.mpl_connect("key_press_event", on_key)

        update()
    else:
        # Fichier plus court qu'une trame : pas de curseur utile.
        print(
            "Attention : acquisition plus courte qu'une trame, "
            "le curseur est désactivé.",
            file=sys.stderr,
        )
        time_text.set_text(describe_window(0.0, frame_duration, 1))

    return fig, slider


# ---------------------------------------------------------------------------
# Ligne de commande
# ---------------------------------------------------------------------------
def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hackrf_iq_viewer.py",
        description=(
            "Affiche le spectre moyenné (1024 pts × 128) d'une capture IQ "
            "HackRF et permet de parcourir la capture avec un curseur."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "iq_file", type=Path,
        help="fichier IQ int16 LE ou fichier descripteur JSON",
    )
    parser.add_argument(
        "--fs", type=float, default=None, metavar="HZ",
        help="fréquence d'échantillonnage (Hz), sinon lue dans le JSON",
    )
    parser.add_argument(
        "--freq", type=float, default=None, metavar="HZ",
        help="fréquence centrale (Hz), sinon lue dans le JSON",
    )
    parser.add_argument(
        "--nfft", type=int, default=1024, metavar="N",
        help="nombre de points de la FFT",
    )
    parser.add_argument(
        "--averages", type=int, default=128, metavar="N",
        help="nombre de segments moyennés pour le spectre global",
    )
    parser.add_argument(
        "--current-averages", type=int, default=1, metavar="N",
        help="nombre de trames moyennées pour le spectre courant",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = create_parser()
    args = parser.parse_args(argv)

    if args.nfft < 8:
        parser.error("--nfft doit être supérieur ou égal à 8.")
    if args.averages < 1:
        parser.error("--averages doit être supérieur ou égal à 1.")
    if args.current_averages < 1:
        parser.error("--current-averages doit être supérieur ou égal à 1.")

    input_path = args.iq_file.expanduser()
    if not input_path.is_file():
        parser.error(f"fichier introuvable : {input_path}")

    # On accepte indifféremment le fichier IQ ou son descripteur JSON.
    try:
        iq_path, metadata = resolve_input(input_path)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if not iq_path.is_file():
        parser.error(f"fichier IQ introuvable : {iq_path}")

    fmt = iq_format.normalize_format(
        metadata.get("format")
        or metadata.get("sample_format")
        or "int16_le"
    )

    fs_hz = args.fs
    if fs_hz is None:
        fs_hz = metadata.get("sample_rate_hz")
    if (fs_hz is None or not math.isfinite(float(fs_hz))
            or float(fs_hz) <= 0):
        parser.error(
            "fréquence d'échantillonnage inconnue ou invalide : fournissez "
            "--fs (ou un fichier JSON de métadonnées à côté du fichier IQ)."
        )
    fs_hz = float(fs_hz)

    center_hz = args.freq
    if center_hz is None:
        center_hz = metadata.get("center_frequency_hz")
    if center_hz is None:
        center_hz = metadata.get("f0_hz", 0.0)
    center_hz = float(center_hz)
    if not math.isfinite(center_hz):
        parser.error("fréquence centrale invalide.")
    if (center_hz == 0.0
            and "center_frequency_hz" not in metadata
            and "f0_hz" not in metadata):
        print(
            "Note : fréquence centrale inconnue, l'axe affiche les "
            "fréquences de bande de base autour de 0 Hz.",
            file=sys.stderr,
        )

    try:
        samples = open_iq(iq_path, fmt)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    n_complex = samples.size // 2
    if n_complex < args.nfft:
        parser.error(
            f"le fichier contient {n_complex} échantillons IQ, "
            f"moins qu'une trame de {args.nfft} points."
        )

    duration = n_complex / fs_hz
    if input_path.suffix.lower() == ".json":
        print(f"Descripteur    : {input_path}")
    print(f"Fichier IQ     : {iq_path}")
    print(f"Échantillons IQ: {n_complex:,}".replace(",", " ")
          + f" ({duration:.6g} s à {fs_hz / 1e6:g} Méch/s)")
    print(f"Fréquence RF   : {center_hz / 1e6:.6f} MHz")
    print(f"FFT / moyennes : {args.nfft} pts / {args.averages} segments")
    print("Fenêtre ouverte ; utilisez le curseur pour parcourir la capture.")

    try:
        create_figure(
            samples, fs_hz, center_hz,
            args.nfft, args.averages, args.current_averages,
            iq_path,
        )
    except ValueError as exc:
        parser.error(str(exc))

    plt.show()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
