#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Interface Tkinter « analyseur de spectre » pour HackRF One / USRP B210 /
RTL-SDR.

Quatre onglets
--------------
1. **Acquisition** : choix du numériseur (HackRF One, USRP B210 ou RTL-SDR),
   fréquence, Fs, durée, fichier de sortie. Pour le HackRF : gains LNA/VGA,
   ampli RF et index de l'appareil. Pour l'USRP : gain RX et arguments UHD.
   Pour le RTL-SDR : gain AUTO ou valeur du tuner, correction PPM, bias tee
   et index du dongle. Un bouton « HORODATER » met à jour le nom de fichier.
2. **Spectre** : spectre courant FFT paramétrable, moyenné sur un nombre de
   salves paramétrable, avec détecteur moyenne / max hold, fenêtre de
   pondération, référence et échelle verticale, zoom de fréquence et marqueur
   de pic.
3. **Spectrogramme** : fenêtre temps-fréquence jusqu'à 4096 × 4096 points,
   avec nombre de points FFT, nombre de salves, moyennes par colonne, fenêtre
   et détecteur paramétrables. Le slider décale la fenêtre temporelle et
   recalcule l'image. Palette viridis par défaut.
4. **Live signal** : spectre moyenné et spectrogramme défilant en temps réel,
   calculés à partir des échantillons délivrés par le numériseur choisi dans
   l'onglet Acquisition (mêmes fréquence, Fs et gains). Le flux se lance et
   s'arrête avec un bouton dédié ; les points FFT, le moyennage, le nombre de
   salves et les fenêtres de pondération sont réglables séparément pour le
   spectre et le spectrogramme.

Sélection spatio-temporelle : un glisser au clic gauche dans le
spectrogramme trace un rectangle temps-fréquence ; un clic droit dans ce
rectangle ouvre la fenêtre d'extraction (nom et dossier). L'extrait est
décalé en bande de base, filtré, décimé au plus juste (marge de 10 %) et
enregistré en IQ int16 avec un descripteur JSON. Ce descripteur est
compatible avec ``../RF_transpondeur_characterization_with_DVB_analysis``.

L'acquisition s'exécute dans un thread séparé ; l'interface reste réactive.
Les fichiers IQ et JSON produits sont exploitables par les autres scripts.

Dépendances : voir requirements.txt, plus tkinter (paquet système
``python3-tk``) et libhackrf pour le HackRF. Le mode USRP B210 utilise le
driver UHD et nécessite les bindings Python UHD (``import uhd``), en plus
de ``libuhd``. Le mode RTL-SDR utilise pyrtlsdr et la bibliothèque système
librtlsdr.

Lancement :

    .venv/bin/python digitizer_gui.py
"""

from __future__ import annotations

import json
import math
import os
import queue
import re
import shutil
import threading
import time
import tkinter as tk
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Optional, Sequence

import numpy as np
import matplotlib
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

import hackrf_iq_capture as capture
import hackrf_iq_viewer as viewer
import iq_format
import live_capture
import rtlsdr_capture
import usrp_capture

# ---------------------------------------------------------------------------
# Palette et typographie « instrument de laboratoire »
# ---------------------------------------------------------------------------
C_BG = "#0a0e13"
C_PANEL = "#111820"
C_PANEL2 = "#0c1218"
C_PLOT_BG = "#03070a"
C_BORDER = "#263340"
C_FG = "#d7e0e8"
C_MUTED = "#93a1b0"
C_ACCENT = "#00e5a0"
C_ACCENT_DIM = "#00a878"
C_TRACE = "#00ffa3"
C_TRACE2 = "#ffc857"
C_GRID = "#16232d"
C_ERR = "#ff5d5d"
C_WARN = "#ffb020"
MONO = "DejaVu Sans Mono"

matplotlib.rcParams.update({
    "figure.facecolor": C_BG,
    "savefig.facecolor": C_BG,
    "axes.facecolor": C_PLOT_BG,
    "text.color": C_FG,
    "axes.labelcolor": C_MUTED,
    "xtick.color": C_MUTED,
    "ytick.color": C_MUTED,
    "axes.edgecolor": C_BORDER,
    "grid.color": C_GRID,
    "font.family": "monospace",
    "font.monospace": ["DejaVu Sans Mono", "Liberation Mono", "monospace"],
    "font.size": 9,
    "axes.titlesize": 9,
    "legend.facecolor": C_PANEL,
    "legend.edgecolor": C_BORDER,
})

# ---------------------------------------------------------------------------
# Constantes de l'application
# ---------------------------------------------------------------------------
DEFAULT_FREQ_HZ = 100e6
DEFAULT_FS_HZ = 10e6
DEFAULT_LNA_DB = 8
DEFAULT_VGA_DB = 20
DEFAULT_DURATION_S = 1.0
DEFAULT_USRP_GAIN_DB = 30.0
DEFAULT_RTL_FS_HZ = int(rtlsdr_capture.DEFAULT_FS_HZ)

DIGITIZER_HACKRF = "HackRF One"
DIGITIZER_USRP = "USRP B210"
DIGITIZER_RTL = "RTL-SDR"
DIGITIZERS = (DIGITIZER_HACKRF, DIGITIZER_USRP, DIGITIZER_RTL)

WINDOW_NAMES = (
    "Hann", "Hamming", "Blackman", "Blackman-Harris",
    "Rectangulaire", "Flat-top",
)
DETECTORS = ("Moyenne", "Max hold")
SPAN_NAMES = ("Pleine bande", "1/2", "1/4", "1/8", "1/16")
SPAN_FACTORS = {
    "Pleine bande": 1.0,
    "1/2": 0.5,
    "1/4": 0.25,
    "1/8": 0.125,
    "1/16": 0.0625,
}
SPECTRUM_NFFT_CHOICES = (256, 512, 1024, 2048, 4096, 8192)
SPECTRUM_AVG_CHOICES = (1, 2, 4, 8, 16, 32, 64, 128, 256)
SPECTROGRAM_NFFT_CHOICES = (128, 256, 512, 1024, 2048, 4096)
SPECTROGRAM_COL_CHOICES = (128, 256, 512, 1024, 2048, 4096)
SPECTROGRAM_AVG_CHOICES = (1, 2, 4, 8)
DBDIV_CHOICES = (1, 2, 5, 10, 20)
DYNAMIC_RANGE_CHOICES = (40, 60, 80, 100, 120)
CMAP_CHOICES = ("viridis", "turbo", "magma", "inferno", "plasma", "cividis")

DEFAULT_SPEC_NFFT = 1024
DEFAULT_SPEC_AVG = 64
DEFAULT_SG_NFFT = 1024
DEFAULT_SG_COLS = 1024
DEFAULT_SG_AVG = 1

SPECTROGRAM_MAX_SIDE = 4096
SPECTROGRAM_OVERVIEW_COLUMNS = 256

# Live signal : rafraîchissement à 10 Hz et tampon de 65 536 échantillons.
LIVE_UPDATE_HZ = 10.0
LIVE_UPDATE_MS = int(round(1000.0 / LIVE_UPDATE_HZ))
LIVE_MAX_SAMPLES = 65536
DEFAULT_LIVE_SPEC_NFFT = 1024
DEFAULT_LIVE_SPEC_AVG = 32
DEFAULT_LIVE_SG_NFFT = 1024
DEFAULT_LIVE_SG_COLS = 256
LIVE_SG_COL_CHOICES = (64, 128, 256, 512, 1024, 2048)
LIVE_DB_RANGE_DEFAULT = 80
LIVE_SPEC_DB_RANGE = 80


class CaptureAborted(Exception):
    """L'utilisateur a annulé le lancement de l'acquisition."""


def default_output_path() -> Path:
    """Nom de fichier par défaut, horodaté, dans le dossier captures/."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return (Path.cwd() / "captures" / f"capture_{stamp}.iq").resolve()


def parse_float(text) -> float:
    """Accepte la virgule décimale française."""
    return float(str(text).strip().replace(",", "."))


def make_window(name: str, size: int) -> np.ndarray:
    """Fenêtre de pondération demandée."""
    if size <= 1:
        return np.ones(max(size, 1), dtype=np.float64)
    n = np.arange(size, dtype=np.float64)
    angle = 2.0 * np.pi * n / (size - 1)
    if name == "Hamming":
        return np.hamming(size)
    if name == "Blackman":
        return np.blackman(size)
    if name == "Blackman-Harris":
        return (0.35875 - 0.48829 * np.cos(angle)
                + 0.14128 * np.cos(2 * angle)
                - 0.01168 * np.cos(3 * angle))
    if name == "Rectangulaire":
        return np.ones(size, dtype=np.float64)
    if name == "Flat-top":
        return (0.21557895 - 0.41663158 * np.cos(angle)
                + 0.277263158 * np.cos(2 * angle)
                - 0.083578947 * np.cos(3 * angle)
                + 0.006947368 * np.cos(4 * angle))
    return np.hanning(size)


def _column_power(samples: np.ndarray, base_frame: int,
                  frames_per_col: int, nfft: int, window: np.ndarray,
                  gain_sq: float, detector: str) -> np.ndarray:
    """Puissance d'une colonne (moyenne ou max de plusieurs trames)."""
    acc = None
    for k in range(frames_per_col):
        start = (base_frame + k) * nfft
        power = viewer._frame_power(
            samples, int(start), nfft, window, gain_sq
        )
        if acc is None:
            acc = power
        elif detector == "Max hold":
            np.maximum(acc, power, out=acc)
        else:
            acc += power
    if detector != "Max hold":
        acc /= frames_per_col
    return acc


def local_window_bounds(n_complex: int, fs_hz: float, nfft: int,
                        n_averages: int, t_s: float
                        ) -> tuple[int, int, float, float]:
    """Trame de départ, nombre de salves et bornes temporelles."""
    total_frames = n_complex // nfft
    if total_frames < 1:
        raise ValueError(
            f"le fichier ne contient pas assez d'échantillons pour "
            f"une trame de {nfft} points."
        )
    frame = int(round(t_s * fs_hz / nfft))
    frame = min(max(frame, 0), total_frames - 1)
    used = max(1, min(int(n_averages), total_frames))
    first = frame - (used - 1) // 2
    first = min(max(first, 0), total_frames - used)
    t0 = first * nfft / fs_hz
    t1 = (first + used) * nfft / fs_hz
    return first, used, t0, t1


def compute_local_spectrum(samples: np.ndarray, fs_hz: float, nfft: int,
                           n_averages: int, t_s: float, window_name: str,
                           detector: str
                           ) -> tuple[np.ndarray, float, float, int]:
    """Spectre courant moyenné (ou max hold) sur n_averages trames."""
    n_complex = samples.size // 2
    first, used, t0, t1 = local_window_bounds(
        n_complex, fs_hz, nfft, n_averages, t_s
    )
    window = make_window(window_name, nfft)
    gain_sq = float(window.sum()) ** 2
    power = _column_power(
        samples, first, used, nfft, window, gain_sq, detector
    )
    db = 10.0 * np.log10(power + viewer.DB_FLOOR)
    return db, t0, t1, used


def spectrogram_geometry(n_complex: int, nfft: int, requested_cols: int,
                         requested_avg: int
                         ) -> tuple[int, int, int, int, int]:
    """Géométrie effective du spectrogramme.

    Renvoie (colonnes, trames_par_colonne, trames_totales,
    trames_fenetre, trame_debut_max).
    """
    total_frames = n_complex // nfft
    if total_frames < 1:
        raise ValueError(
            f"le fichier ne contient pas assez d'échantillons pour "
            f"une trame de {nfft} points."
        )
    frames_per_col = max(1, min(int(requested_avg), total_frames))
    cols = max(
        1, min(int(requested_cols), total_frames // frames_per_col)
    )
    cols = min(cols, SPECTROGRAM_MAX_SIDE)
    window_frames = cols * frames_per_col
    max_start = max(0, total_frames - window_frames)
    return cols, frames_per_col, total_frames, window_frames, max_start


def compute_spectrogram_window(samples: np.ndarray, fs_hz: float, nfft: int,
                               start_frame: int, n_cols: int,
                               frames_per_col: int, window_name: str,
                               detector: str
                               ) -> tuple[np.ndarray, np.ndarray]:
    """Spectrogramme d'une fenêtre de n_cols colonnes consécutives."""
    n_complex = samples.size // 2
    total_frames = n_complex // nfft
    if total_frames < 1:
        raise ValueError(
            f"le fichier ne contient pas assez d'échantillons pour "
            f"une trame de {nfft} points."
        )
    frames_per_col = max(1, min(int(frames_per_col), total_frames))
    start_frame = min(
        max(int(start_frame), 0), total_frames - frames_per_col
    )
    max_cols = max(
        1, (total_frames - start_frame) // frames_per_col
    )
    n_cols = max(1, min(int(n_cols), max_cols))

    window = make_window(window_name, nfft)
    gain_sq = float(window.sum()) ** 2
    power = np.empty((n_cols, nfft), dtype=np.float64)
    for col in range(n_cols):
        base = start_frame + col * frames_per_col
        power[col] = _column_power(
            samples, base, frames_per_col, nfft, window, gain_sq,
            detector,
        )

    db = 10.0 * np.log10(power + viewer.DB_FLOOR)
    times = (
        start_frame + np.arange(n_cols) * frames_per_col
    ) * nfft / fs_hz
    return db, times


def compute_spectrogram_overview(samples: np.ndarray, fs_hz: float,
                                 nfft: int, max_columns: int,
                                 frames_per_col: int, window_name: str,
                                 detector: str
                                 ) -> np.ndarray:
    """Échantillon réparti sur toute l'acquisition (échelle de couleurs)."""
    n_complex = samples.size // 2
    total_frames = n_complex // nfft
    if total_frames < 1:
        raise ValueError(
            f"le fichier ne contient pas assez d'échantillons pour "
            f"une trame de {nfft} points."
        )
    frames_per_col = max(1, min(int(frames_per_col), total_frames))
    n_cols = max(
        1, min(int(max_columns), total_frames // frames_per_col)
    )
    if n_cols == 1:
        starts = np.array([0], dtype=np.int64)
    else:
        max_start = total_frames - frames_per_col
        starts = np.linspace(0, max_start, n_cols, dtype=np.int64)
        starts = np.unique(starts)

    window = make_window(window_name, nfft)
    gain_sq = float(window.sum()) ** 2
    power = np.empty((starts.size, nfft), dtype=np.float64)
    for index, base in enumerate(starts):
        power[index] = _column_power(
            samples, int(base), frames_per_col, nfft, window, gain_sq,
            detector,
        )
    return 10.0 * np.log10(power + viewer.DB_FLOOR)


def format_rbw(value_hz: float) -> str:
    if value_hz >= 1000.0:
        return f"{value_hz / 1e3:.3f} kHz"
    return f"{value_hz:.1f} Hz"


def format_window_seconds(value_s: float) -> str:
    if value_s >= 1.0:
        return f"{value_s:.3f} s"
    return f"{value_s * 1e3:.1f} ms"


class DigitizerGUI(tk.Tk):
    """Fenêtre principale de l'application."""

    def __init__(self) -> None:
        super().__init__()
        self.title("RF Digitizer — Analyseur de spectre")
        self.geometry("1280x800")
        self.minsize(1024, 700)
        self.configure(bg=C_BG)

        self._samples: Optional[np.ndarray] = None
        self._fs_hz: Optional[float] = None
        self._center_hz: float = 0.0
        self._duration: float = 0.0
        self._current_path: Optional[Path] = None
        self._metadata: dict = {}
        self._sample_format = iq_format.FORMAT_INT16
        self._extract_thread: Optional[threading.Thread] = None

        self._worker: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._queue: "queue.Queue[tuple]" = queue.Queue()
        self._closing = False

        # Spectre.
        self._spec_job: Optional[str] = None
        self._spec_adjusting = False
        self._spec_ready = False
        self._spec_last_db: Optional[np.ndarray] = None
        self._spec_last_freqs: Optional[np.ndarray] = None
        self._spec_ref_value = 0.0

        # Spectrogramme.
        self._sg_job: Optional[str] = None
        self._sg_job_kind = "window"
        self._sg_adjusting = False
        self._sg_image = None
        self._sg_cbar = None
        self._sg_nfft = DEFAULT_SG_NFFT
        self._sg_cols = 0
        self._sg_avg = 1
        self._sg_total_frames = 0
        self._sg_max_start_frame = 0
        self._sg_current_start = 0
        self._sg_pending_start = 0
        self._sg_vmax = 0.0
        self._sg_fmin = 0.0
        self._sg_fmax = 0.0
        self._sg_patch = None
        self._sg_sel_active = False
        self._sg_sel_start: Optional[tuple[float, float]] = None
        self._sg_sel_bounds: Optional[tuple[float, float, float, float]] = None

        # Live signal.
        self._live_source: Optional[live_capture.LiveAcquisition] = None
        self._live_buffer: Optional[live_capture.LiveSampleBuffer] = None
        self._live_start_thread: Optional[threading.Thread] = None
        self._live_job: Optional[str] = None
        self._live_running = False
        self._live_starting = False
        self._live_token = 0
        self._live_config: Optional[live_capture.LiveConfig] = None
        self._live_actual_fs: Optional[float] = None
        self._live_actual_freq: Optional[float] = None
        self._live_actual_gain = None
        self._live_spec_power: deque = deque(maxlen=DEFAULT_LIVE_SPEC_AVG)
        self._live_sg_data: Optional[np.ndarray] = None
        self._live_sg_count = 0
        self._live_vmax: Optional[float] = None
        self._live_spec_ref: Optional[float] = None

        self._setup_style()
        self._build_header()
        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self._update_acquisition_readouts()
        self.after(100, self._poll_queue)
        self._set_led("PRÊT", C_ACCENT)

    # ------------------------------------------------------------------
    # Style et en-tête
    # ------------------------------------------------------------------
    def _setup_style(self) -> None:
        self.option_add("*TCombobox*Listbox.background", C_PANEL)
        self.option_add("*TCombobox*Listbox.foreground", C_FG)
        self.option_add("*TCombobox*Listbox.selectBackground", C_ACCENT_DIM)
        self.option_add("*TCombobox*Listbox.selectForeground", "#001b12")
        self.option_add("*TCombobox*Listbox.font", (MONO, 9))

        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure(
            ".", background=C_BG, foreground=C_FG,
            fieldbackground=C_PANEL2, font=(MONO, 9),
        )
        style.configure("TFrame", background=C_BG)
        style.configure("TLabel", background=C_BG, foreground=C_FG)
        style.configure(
            "TNotebook", background=C_BG, borderwidth=0,
            tabmargins=(8, 6, 8, 0),
        )
        style.configure(
            "TNotebook.Tab", background=C_PANEL, foreground=C_MUTED,
            padding=(20, 8), borderwidth=0, font=(MONO, 9, "bold"),
        )
        style.map(
            "TNotebook.Tab",
            background=[("selected", C_PANEL2)],
            foreground=[("selected", C_ACCENT)],
        )
        style.configure(
            "TEntry", background=C_PANEL, fieldbackground=C_PANEL2,
            foreground=C_FG, insertcolor=C_ACCENT, bordercolor=C_BORDER,
            lightcolor=C_PANEL2, darkcolor=C_PANEL2, padding=4,
            selectbackground=C_ACCENT_DIM, selectforeground="#001b12",
            font=(MONO, 9),
        )
        style.configure(
            "TCombobox", background=C_PANEL, fieldbackground=C_PANEL2,
            foreground=C_FG, arrowcolor=C_ACCENT, bordercolor=C_BORDER,
            lightcolor=C_PANEL2, darkcolor=C_PANEL2, padding=3,
            font=(MONO, 9),
        )
        style.map(
            "TCombobox",
            fieldbackground=[("readonly", C_PANEL2)],
            foreground=[("readonly", C_FG)],
            selectbackground=[("readonly", C_PANEL2)],
            selectforeground=[("readonly", C_FG)],
        )
        style.configure(
            "TSpinbox", background=C_PANEL, fieldbackground=C_PANEL2,
            foreground=C_FG, arrowcolor=C_ACCENT, bordercolor=C_BORDER,
            lightcolor=C_PANEL2, darkcolor=C_PANEL2, padding=3,
            font=(MONO, 9),
        )
        style.configure(
            "Lab.Horizontal.TScale", background=C_PANEL,
            troughcolor=C_BORDER, bordercolor=C_BORDER,
            lightcolor=C_ACCENT, darkcolor=C_ACCENT_DIM,
            sliderlength=24, sliderthickness=16,
        )
        style.configure(
            "Lab.Horizontal.TProgressbar", background=C_ACCENT,
            troughcolor=C_PANEL2, bordercolor=C_BORDER,
            lightcolor=C_ACCENT, darkcolor=C_ACCENT_DIM,
        )
        style.configure(
            "Lab.TCheckbutton", background=C_PANEL, foreground=C_FG,
            indicatorbackground=C_PANEL2, indicatorforeground=C_ACCENT,
            indicatorsize=12, font=(MONO, 8),
        )
        style.map(
            "Lab.TCheckbutton",
            background=[("active", C_PANEL)],
            foreground=[("active", C_FG)],
            indicatorbackground=[("selected", C_ACCENT)],
            indicatorforeground=[("selected", "#001b12")],
        )

    def _build_header(self) -> None:
        header = tk.Frame(self, bg=C_BG)
        header.pack(fill="x", padx=14, pady=(10, 0))
        tk.Label(
            header, text="RF DIGITIZER", bg=C_BG, fg=C_ACCENT,
            font=(MONO, 18, "bold"),
        ).pack(side="left")
        tk.Label(
            header,
            text=("ANALYSEUR DE SPECTRE  ·  "
                  "HackRF One / USRP B210 / RTL-SDR"),
            bg=C_BG, fg=C_MUTED, font=(MONO, 9),
        ).pack(side="left", padx=(14, 0), pady=(7, 0))

        self._led_var = tk.StringVar(value="● PRÊT")
        self._led_label = tk.Label(
            header, textvariable=self._led_var, bg=C_BG, fg=C_ACCENT,
            font=(MONO, 10, "bold"),
        )
        self._led_label.pack(side="right", pady=(5, 0))
        tk.Label(
            header, text="IQ 16 bits  ·  USB", bg=C_BG, fg=C_MUTED,
            font=(MONO, 8),
        ).pack(side="right", padx=(0, 18), pady=(6, 0))

        tk.Frame(self, bg=C_BORDER, height=1).pack(
            fill="x", padx=14, pady=(8, 0)
        )

    def _set_led(self, text: str, color: str) -> None:
        self._led_var.set(f"● {text}")
        self._led_label.configure(fg=color)

    # ------------------------------------------------------------------
    # Aides de construction
    # ------------------------------------------------------------------
    def _readout_strip(self, parent, specs):
        strip = tk.Frame(parent, bg=C_BG)
        values = {}
        for col, (key, title) in enumerate(specs):
            strip.columnconfigure(col, weight=1, uniform="readout")
            box = tk.Frame(
                strip, bg=C_PANEL2, bd=0,
                highlightbackground=C_BORDER, highlightthickness=1,
            )
            box.grid(row=0, column=col, sticky="ew", padx=3)
            tk.Label(
                box, text=title, bg=C_PANEL2, fg=C_MUTED,
                font=(MONO, 7, "bold"), anchor="w",
            ).pack(fill="x", padx=6, pady=(3, 0))
            variable = tk.StringVar(value="—")
            tk.Label(
                box, textvariable=variable, bg=C_PANEL2, fg=C_ACCENT,
                font=(MONO, 9, "bold"), anchor="w",
            ).pack(fill="x", padx=6, pady=(0, 3))
            values[key] = variable
        return strip, values

    def _lab_button(self, parent, text: str, command, kind: str = "normal"):
        palettes = {
            "normal": (C_PANEL2, C_FG, C_PANEL, C_BORDER),
            "accent": (C_ACCENT_DIM, "#001b12", C_ACCENT, C_ACCENT),
            "danger": ("#5a1f24", "#ffd7d7", C_ERR, C_ERR),
        }
        bg, fg, active, border = palettes.get(kind, palettes["normal"])
        return tk.Button(
            parent, text=text, command=command, bg=bg, fg=fg,
            activebackground=active, activeforeground=fg,
            disabledforeground=C_MUTED, relief="flat", bd=0,
            highlightthickness=1, highlightbackground=border,
            highlightcolor=C_ACCENT, font=(MONO, 8, "bold"),
            padx=10, pady=5, cursor="hand2",
        )

    def _side_label(self, parent, text: str) -> tk.Label:
        label = tk.Label(
            parent, text=text, bg=C_PANEL, fg=C_MUTED,
            font=(MONO, 7, "bold"), anchor="w",
        )
        label.pack(fill="x", pady=(4, 0))
        return label

    def _side_combo(self, parent, title: str, variable: tk.StringVar,
                    values, command) -> ttk.Combobox:
        self._side_label(parent, title)
        combo = ttk.Combobox(
            parent, textvariable=variable, values=list(values),
            state="readonly", width=14,
        )
        combo.pack(fill="x", pady=(1, 2))
        combo.bind("<<ComboboxSelected>>", lambda _event: command())
        return combo

    def _side_spin(self, parent, title: str, variable: tk.StringVar,
                   from_: float, to: float, increment: float,
                   command) -> ttk.Spinbox:
        self._side_label(parent, title)
        spin = ttk.Spinbox(
            parent, from_=from_, to=to, increment=increment,
            textvariable=variable, width=14, command=command,
        )
        spin.pack(fill="x", pady=(1, 2))
        spin.bind("<Return>", lambda _event: command())
        spin.bind("<FocusOut>", lambda _event: command())
        return spin

    def _style_axes(self, ax) -> None:
        ax.set_facecolor(C_PLOT_BG)
        ax.tick_params(
            axis="both", colors=C_MUTED, labelsize=8, length=3,
        )
        ax.xaxis.label.set_color(C_MUTED)
        ax.yaxis.label.set_color(C_MUTED)
        ax.title.set_color(C_FG)
        for spine in ax.spines.values():
            spine.set_color(C_BORDER)
        ax.grid(True, color=C_GRID, linewidth=0.5, alpha=0.9)
        ax.set_axisbelow(True)

    def _style_colorbar(self, cbar) -> None:
        cbar.ax.set_facecolor(C_PLOT_BG)
        cbar.outline.set_edgecolor(C_BORDER)
        cbar.ax.yaxis.set_tick_params(
            colors=C_MUTED, labelcolor=C_MUTED, labelsize=8,
        )
        cbar.set_label("PUISSANCE (dBFS)", color=C_MUTED, fontsize=8)

    def _show_placeholder(self, ax, text: str) -> None:
        ax.clear()
        ax.set_facecolor(C_PLOT_BG)
        ax.text(
            0.5, 0.5, text, transform=ax.transAxes,
            ha="center", va="center", color=C_MUTED, fontsize=10,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(C_BORDER)
        ax.figure.canvas.draw_idle()

    def _span_limits(self, span_name: str) -> tuple[float, float]:
        """Bornes fréquentielles affichées, en Hz."""
        assert self._fs_hz is not None
        fraction = SPAN_FACTORS.get(span_name, 1.0)
        span_hz = self._fs_hz * fraction
        full_lo = self._center_hz - self._fs_hz / 2.0
        full_hi = self._center_hz + self._fs_hz / 2.0
        lo = max(full_lo, self._center_hz - span_hz / 2.0)
        hi = min(full_hi, self._center_hz + span_hz / 2.0)
        return lo, hi

    def _save_figure(self, figure: Figure, stem: str) -> None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = filedialog.asksaveasfilename(
            title="Enregistrer la figure",
            defaultextension=".png",
            initialfile=f"{stem}_{stamp}.png",
            filetypes=[
                ("Image PNG", "*.png"),
                ("PDF", "*.pdf"),
                ("SVG", "*.svg"),
            ],
        )
        if not path:
            return
        try:
            figure.savefig(
                path, dpi=150, facecolor=figure.get_facecolor()
            )
            self.status_var.set(f"Figure enregistrée : {path}")
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Enregistrement", str(exc))

    # ------------------------------------------------------------------
    # Construction générale
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill="both", expand=True, padx=10, pady=10)
        self._build_acquisition_tab()
        self._build_spectrum_tab()
        self._build_spectrogram_tab()
        self._build_live_tab()

    # ------------------------------------------------------------------
    # Onglet 1 : acquisition
    # ------------------------------------------------------------------
    def _build_acquisition_tab(self) -> None:
        tab = tk.Frame(self.notebook, bg=C_BG)
        self.notebook.add(tab, text="ACQUISITION")
        tab.columnconfigure(0, weight=1)

        header = tk.Frame(tab, bg=C_BG)
        header.grid(row=0, column=0, sticky="ew", padx=8, pady=(8, 6))
        strip, self.acq_ro = self._readout_strip(header, [
            ("cf", "FRÉQUENCE"),
            ("span", "BANDE"),
            ("gain", "GAIN RX"),
            ("dur", "DURÉE"),
            ("size", "TAILLE"),
        ])
        strip.pack(fill="x")

        form = tk.LabelFrame(
            tab, text=" PARAMÈTRES D'ACQUISITION ", bg=C_PANEL,
            fg=C_ACCENT, bd=0, highlightbackground=C_BORDER,
            highlightthickness=1, font=(MONO, 8, "bold"),
            padx=14, pady=10,
        )
        form.grid(row=1, column=0, sticky="ew", padx=8, pady=(0, 8))
        form.columnconfigure(0, minsize=210)
        form.columnconfigure(1, weight=1)

        self.digitizer_var = tk.StringVar(value=DIGITIZER_HACKRF)
        self.freq_var = tk.StringVar(value=str(int(DEFAULT_FREQ_HZ)))
        self.fs_var = tk.StringVar(value=str(int(DEFAULT_FS_HZ)))
        self.lna_var = tk.StringVar(value=str(DEFAULT_LNA_DB))
        self.gain_var = tk.StringVar(value=str(DEFAULT_VGA_DB))
        self.usrp_gain_var = tk.StringVar(value=f"{DEFAULT_USRP_GAIN_DB:g}")
        self.rtl_gain_var = tk.StringVar(value="AUTO")
        self.rtl_ppm_var = tk.StringVar(value="0")
        self.rtl_bias_var = tk.BooleanVar(value=False)
        self.rtl_status_var = tk.StringVar(value="Détection du dongle…")
        self.amp_var = tk.BooleanVar(value=False)
        self.format_var = tk.StringVar(value=iq_format.FORMAT_INT16)
        self.duration_var = tk.StringVar(value=f"{DEFAULT_DURATION_S:g}")
        self.output_var = tk.StringVar(value=str(default_output_path()))
        self.device_var = tk.StringVar(value="0")

        self._previous_digitizer = DIGITIZER_HACKRF
        self._digitizer_values = {
            DIGITIZER_HACKRF: {
                "freq": str(int(DEFAULT_FREQ_HZ)),
                "fs": str(int(DEFAULT_FS_HZ)),
            },
            DIGITIZER_USRP: {
                "freq": str(int(DEFAULT_FREQ_HZ)),
                "fs": str(int(DEFAULT_FS_HZ)),
            },
            DIGITIZER_RTL: {
                "freq": str(int(DEFAULT_FREQ_HZ)),
                "fs": str(DEFAULT_RTL_FS_HZ),
            },
        }
        self._device_values = {
            DIGITIZER_HACKRF: "0",
            DIGITIZER_USRP: usrp_capture.DEFAULT_DEVICE_ARGS,
            DIGITIZER_RTL: "0",
        }

        def form_label(row: int, text: str) -> None:
            tk.Label(
                form, text=text, bg=C_PANEL, fg=C_MUTED,
                font=(MONO, 8, "bold"), anchor="w",
            ).grid(row=row, column=0, sticky="w", pady=4)

        def unit_label(row: int, text: str) -> None:
            tk.Label(
                form, text=text, bg=C_PANEL, fg=C_MUTED,
                font=(MONO, 8), anchor="w",
            ).grid(row=row, column=2, sticky="w", padx=(6, 0))

        form_label(0, "NUMÉRISEUR")
        ttk.Combobox(
            form, textvariable=self.digitizer_var, width=18,
            state="readonly", values=DIGITIZERS,
        ).grid(row=0, column=1, sticky="w", padx=8, pady=4)
        unit_label(0, "libhackrf / UHD / RTL")

        form_label(1, "FRÉQUENCE CENTRALE")
        ttk.Entry(form, textvariable=self.freq_var, width=24).grid(
            row=1, column=1, sticky="ew", padx=8, pady=4
        )
        unit_label(1, "Hz")

        form_label(2, "FRÉQ. D'ÉCHANTILLONNAGE")
        ttk.Entry(form, textvariable=self.fs_var, width=24).grid(
            row=2, column=1, sticky="ew", padx=8, pady=4
        )
        unit_label(2, "Hz")

        # Sous-panneau des paramètres spécifiques au numériseur.
        self.specific_frame = tk.Frame(form, bg=C_PANEL)
        self.specific_frame.grid(
            row=3, column=0, columnspan=3, sticky="ew"
        )

        self.hackrf_frame = tk.Frame(self.specific_frame, bg=C_PANEL)
        self.hackrf_frame.columnconfigure(0, minsize=210)
        self.hackrf_frame.columnconfigure(1, weight=1)

        tk.Label(
            self.hackrf_frame, text="GAIN LNA (HackRF G1)",
            bg=C_PANEL, fg=C_MUTED, font=(MONO, 8, "bold"), anchor="w",
        ).grid(row=0, column=0, sticky="w", pady=4)
        self.lna_combo = ttk.Combobox(
            self.hackrf_frame, textvariable=self.lna_var, width=10,
            state="readonly", values=[str(v) for v in capture.LNA_GAINS_DB],
        )
        self.lna_combo.grid(
            row=0, column=1, sticky="w", padx=8, pady=4
        )
        tk.Label(
            self.hackrf_frame, text="dB / pas de 8", bg=C_PANEL,
            fg=C_MUTED, font=(MONO, 8), anchor="w",
        ).grid(row=0, column=2, sticky="w", padx=(6, 0))

        tk.Label(
            self.hackrf_frame, text="GAIN VGA (HackRF G2)",
            bg=C_PANEL, fg=C_MUTED, font=(MONO, 8, "bold"), anchor="w",
        ).grid(row=1, column=0, sticky="w", pady=4)
        self.vga_combo = ttk.Combobox(
            self.hackrf_frame, textvariable=self.gain_var, width=10,
            state="readonly", values=[str(v) for v in capture.VGA_GAINS_DB],
        )
        self.vga_combo.grid(
            row=1, column=1, sticky="w", padx=8, pady=4
        )
        tk.Label(
            self.hackrf_frame, text="dB / pas de 2", bg=C_PANEL,
            fg=C_MUTED, font=(MONO, 8), anchor="w",
        ).grid(row=1, column=2, sticky="w", padx=(6, 0))

        self.amp_check = ttk.Checkbutton(
            self.hackrf_frame, text="AMPLI RF FRONTAL (~11 dB)",
            variable=self.amp_var, style="Lab.TCheckbutton",
        )
        self.amp_check.grid(
            row=2, column=0, columnspan=3, sticky="w", pady=4
        )

        self.usrp_frame = tk.Frame(self.specific_frame, bg=C_PANEL)
        self.usrp_frame.columnconfigure(0, minsize=210)
        self.usrp_frame.columnconfigure(1, weight=1)

        tk.Label(
            self.usrp_frame, text="GAIN RX USRP",
            bg=C_PANEL, fg=C_MUTED, font=(MONO, 8, "bold"), anchor="w",
        ).grid(row=0, column=0, sticky="w", pady=4)
        self.usrp_gain_spin = ttk.Spinbox(
            self.usrp_frame, from_=usrp_capture.GAIN_MIN_DB,
            to=usrp_capture.GAIN_MAX_DB, increment=0.5,
            textvariable=self.usrp_gain_var, width=10,
        )
        self.usrp_gain_spin.grid(
            row=0, column=1, sticky="w", padx=8, pady=4
        )
        tk.Label(
            self.usrp_frame, text="dB (0–76)", bg=C_PANEL,
            fg=C_MUTED, font=(MONO, 8), anchor="w",
        ).grid(row=0, column=2, sticky="w", padx=(6, 0))
        tk.Label(
            self.usrp_frame,
            text="Gain global AD9361 du B210 (0 à 76 dB).",
            bg=C_PANEL, fg=C_MUTED, font=(MONO, 8), anchor="w",
        ).grid(row=1, column=0, columnspan=3, sticky="w", pady=(0, 4))

        self.rtl_frame = tk.Frame(self.specific_frame, bg=C_PANEL)
        self.rtl_frame.columnconfigure(0, minsize=210)
        self.rtl_frame.columnconfigure(1, weight=1)

        tk.Label(
            self.rtl_frame, text="GAIN RTL-SDR",
            bg=C_PANEL, fg=C_MUTED, font=(MONO, 8, "bold"), anchor="w",
        ).grid(row=0, column=0, sticky="w", pady=4)
        self.rtl_gain_combo = ttk.Combobox(
            self.rtl_frame, textvariable=self.rtl_gain_var, width=12,
            state="readonly",
            values=["AUTO"] + [
                f"{gain:g}" for gain in rtlsdr_capture.COMMON_GAINS_DB
            ],
        )
        self.rtl_gain_combo.grid(
            row=0, column=1, sticky="w", padx=8, pady=4
        )
        tk.Label(
            self.rtl_frame, text="AUTO ou dB", bg=C_PANEL,
            fg=C_MUTED, font=(MONO, 8), anchor="w",
        ).grid(row=0, column=2, sticky="w", padx=(6, 0))

        tk.Label(
            self.rtl_frame, text="CORRECTION PPM",
            bg=C_PANEL, fg=C_MUTED, font=(MONO, 8, "bold"), anchor="w",
        ).grid(row=1, column=0, sticky="w", pady=4)
        self.rtl_ppm_spin = ttk.Spinbox(
            self.rtl_frame, from_=rtlsdr_capture.PPM_MIN,
            to=rtlsdr_capture.PPM_MAX, increment=1,
            textvariable=self.rtl_ppm_var, width=10,
        )
        self.rtl_ppm_spin.grid(
            row=1, column=1, sticky="w", padx=8, pady=4
        )
        tk.Label(
            self.rtl_frame, text="ppm", bg=C_PANEL,
            fg=C_MUTED, font=(MONO, 8), anchor="w",
        ).grid(row=1, column=2, sticky="w", padx=(6, 0))

        self.rtl_bias_check = ttk.Checkbutton(
            self.rtl_frame, text="BIAS TEE ANTENNE",
            variable=self.rtl_bias_var, style="Lab.TCheckbutton",
        )
        self.rtl_bias_check.grid(
            row=2, column=0, columnspan=3, sticky="w", pady=4
        )

        tk.Label(
            self.rtl_frame, textvariable=self.rtl_status_var,
            bg=C_PANEL, fg=C_MUTED, font=(MONO, 8), anchor="w",
            justify="left", wraplength=520,
        ).grid(
            row=3, column=0, columnspan=3, sticky="w", pady=(0, 4)
        )

        form_label(4, "FORMAT IQ")
        ttk.Combobox(
            form, textvariable=self.format_var, width=14,
            state="readonly", values=list(iq_format.FORMATS),
        ).grid(row=4, column=1, sticky="w", padx=8, pady=4)
        unit_label(4, "LE · 4 ou 8 o/éch.")

        form_label(5, "DURÉE")
        ttk.Entry(form, textvariable=self.duration_var, width=24).grid(
            row=5, column=1, sticky="ew", padx=8, pady=4
        )
        unit_label(5, "s")

        form_label(6, "FICHIER IQ")
        output_frame = tk.Frame(form, bg=C_PANEL)
        output_frame.grid(
            row=6, column=1, columnspan=2, sticky="ew", padx=8, pady=4
        )
        output_frame.columnconfigure(0, weight=1)
        ttk.Entry(
            output_frame, textvariable=self.output_var
        ).grid(row=0, column=0, sticky="ew")
        self._lab_button(
            output_frame, "PARCOURIR…", self._choose_output
        ).grid(row=0, column=1, padx=(6, 0))
        self._lab_button(
            output_frame, "HORODATER", self._timestamp_output
        ).grid(row=0, column=2, padx=(6, 0))

        self.device_label_var = tk.StringVar(value="INDEX HACKRF")
        tk.Label(
            form, textvariable=self.device_label_var, bg=C_PANEL,
            fg=C_MUTED, font=(MONO, 8, "bold"), anchor="w",
        ).grid(row=7, column=0, sticky="w", pady=4)
        ttk.Entry(
            form, textvariable=self.device_var, width=24
        ).grid(row=7, column=1, sticky="ew", padx=8, pady=4)
        self.device_hint_var = tk.StringVar(value="index du HackRF")
        tk.Label(
            form, textvariable=self.device_hint_var, bg=C_PANEL,
            fg=C_MUTED, font=(MONO, 8), anchor="w",
        ).grid(row=7, column=2, sticky="w", padx=(6, 0))

        actions = tk.Frame(tab, bg=C_BG)
        actions.grid(row=2, column=0, sticky="ew", padx=8, pady=(4, 6))
        self.start_button = self._lab_button(
            actions, "DÉMARRER", self._start_capture, "accent"
        )
        self.start_button.pack(side="left")
        self.stop_button = self._lab_button(
            actions, "ARRÊTER", self._request_stop, "danger"
        )
        self.stop_button.pack(side="left", padx=(8, 0))
        self.stop_button.configure(
            state="disabled", bg=C_PANEL2, fg=C_MUTED
        )
        self.load_button = self._lab_button(
            actions, "CHARGER IQ/JSON", self._choose_input
        )
        self.load_button.pack(side="left", padx=(18, 0))
        self._lab_button(
            actions, "DÉFAUTS", self._reset_acquisition_defaults
        ).pack(side="left", padx=(8, 0))

        self.progress = ttk.Progressbar(
            tab, mode="determinate", maximum=100.0,
            style="Lab.Horizontal.TProgressbar",
        )
        self.progress.grid(row=3, column=0, sticky="ew", padx=8, pady=(4, 4))

        self.status_var = tk.StringVar(value="Prêt.")
        tk.Label(
            tab, textvariable=self.status_var, bg=C_BG, fg=C_FG,
            font=(MONO, 9), anchor="w",
        ).grid(row=4, column=0, sticky="ew", padx=8)

        tk.Label(
            tab,
            text=("HackRF One via libhackrf  ·  USRP B210 via UHD  ·  "
                  "RTL-SDR via pyrtlsdr\n"
                  "FORMAT : IQ int16 ou float32 little-endian · 4 ou 8 octets "
                  "par échantillon (I puis Q) · JSON de métadonnées à côté."),
            bg=C_BG, fg=C_MUTED, font=(MONO, 8), anchor="w",
            wraplength=1000, justify="left",
        ).grid(row=5, column=0, sticky="ew", padx=8, pady=(8, 8))

        for variable in (
            self.freq_var, self.fs_var, self.lna_var, self.gain_var,
            self.usrp_gain_var, self.rtl_gain_var, self.amp_var,
            self.format_var, self.duration_var,
        ):
            variable.trace_add(
                "write", lambda *_: self._update_acquisition_readouts()
            )
        self.digitizer_var.trace_add(
            "write", lambda *_: self._on_digitizer_changed()
        )
        self._on_digitizer_changed()

    def _update_acquisition_readouts(self) -> None:
        try:
            freq = parse_float(self.freq_var.get())
            if not math.isfinite(freq):
                raise ValueError
            self.acq_ro["cf"].set(f"{freq / 1e6:.6f} MHz")
        except ValueError:
            self.acq_ro["cf"].set("—")

        try:
            fs = parse_float(self.fs_var.get())
            if not math.isfinite(fs):
                raise ValueError
            self.acq_ro["span"].set(f"{fs / 1e6:.6f} MHz")
        except ValueError:
            fs = None
            self.acq_ro["span"].set("—")

        try:
            digitizer = self.digitizer_var.get()
            if digitizer == DIGITIZER_USRP:
                gain = parse_float(self.usrp_gain_var.get())
                if not math.isfinite(gain):
                    raise ValueError
                self.acq_ro["gain"].set(f"{gain:g} dB")
            elif digitizer == DIGITIZER_RTL:
                text = self.rtl_gain_var.get().strip()
                if text.upper() == "AUTO":
                    self.acq_ro["gain"].set("AUTO")
                else:
                    gain = parse_float(text)
                    if not math.isfinite(gain):
                        raise ValueError
                    self.acq_ro["gain"].set(f"{gain:g} dB")
            else:
                lna = int(self.lna_var.get())
                vga = int(self.gain_var.get())
                amp = 11 if self.amp_var.get() else 0
                self.acq_ro["gain"].set(f"{lna + vga + amp} dB")
        except ValueError:
            self.acq_ro["gain"].set("—")

        try:
            duration = parse_float(self.duration_var.get())
            if not math.isfinite(duration):
                raise ValueError
            self.acq_ro["dur"].set(f"{duration:g} s")
        except ValueError:
            duration = None
            self.acq_ro["dur"].set("—")

        if fs is not None and duration is not None:
            samples = int(round(fs * duration))
            bytes_per = iq_format.bytes_per_complex_sample(
                self.format_var.get()
            )
            self.acq_ro["size"].set(
                capture.format_bytes(samples * bytes_per)
            )
        else:
            self.acq_ro["size"].set("—")

    def _on_digitizer_changed(self) -> None:
        new = self.digitizer_var.get()
        if new not in DIGITIZERS:
            return
        old = self._previous_digitizer
        if new != old:
            self._digitizer_values[old]["freq"] = self.freq_var.get()
            self._digitizer_values[old]["fs"] = self.fs_var.get()
            default_device = {
                DIGITIZER_HACKRF: "0",
                DIGITIZER_USRP: usrp_capture.DEFAULT_DEVICE_ARGS,
                DIGITIZER_RTL: "0",
            }[old]
            self._device_values[old] = (
                self.device_var.get().strip() or default_device
            )
            self.freq_var.set(self._digitizer_values[new]["freq"])
            self.fs_var.set(self._digitizer_values[new]["fs"])
            self.device_var.set(self._device_values[new])

        self.hackrf_frame.pack_forget()
        self.usrp_frame.pack_forget()
        self.rtl_frame.pack_forget()
        if new == DIGITIZER_HACKRF:
            self.hackrf_frame.pack(fill="x", expand=True)
        elif new == DIGITIZER_USRP:
            self.usrp_frame.pack(fill="x", expand=True)
        else:
            self.rtl_frame.pack(fill="x", expand=True)

        hackrf_state = (
            "readonly" if new == DIGITIZER_HACKRF else "disabled"
        )
        self.lna_combo.configure(state=hackrf_state)
        self.vga_combo.configure(state=hackrf_state)
        self.amp_check.configure(
            state="normal" if new == DIGITIZER_HACKRF else "disabled"
        )
        self.usrp_gain_spin.configure(
            state="normal" if new == DIGITIZER_USRP else "disabled"
        )
        self.rtl_gain_combo.configure(
            state="readonly" if new == DIGITIZER_RTL else "disabled"
        )
        self.rtl_ppm_spin.configure(
            state="normal" if new == DIGITIZER_RTL else "disabled"
        )
        self.rtl_bias_check.configure(
            state="normal" if new == DIGITIZER_RTL else "disabled"
        )

        if new == DIGITIZER_HACKRF:
            self.device_label_var.set("INDEX HACKRF")
            self.device_hint_var.set("index du HackRF")
        elif new == DIGITIZER_USRP:
            self.device_label_var.set("ARGS UHD")
            self.device_hint_var.set("args UHD (ex. type=b200)")
        else:
            self.device_label_var.set("INDEX RTL-SDR")
            self.device_hint_var.set("index du dongle RTL-SDR")

        if new == DIGITIZER_RTL and new != old:
            self._refresh_rtl_info()

        self._previous_digitizer = new
        self._update_acquisition_readouts()

    def _set_rtl_gain_values(self, gains) -> None:
        values = ["AUTO"] + [
            f"{gain:g}"
            for gain in (gains or rtlsdr_capture.COMMON_GAINS_DB)
        ]
        self.rtl_gain_combo.configure(values=values)
        if self.rtl_gain_var.get() not in values:
            self.rtl_gain_var.set("AUTO")

    def _refresh_rtl_info(self) -> None:
        self.rtl_status_var.set("Recherche du dongle RTL-SDR…")
        self.update_idletasks()
        try:
            devices = rtlsdr_capture.list_devices()
        except Exception as exc:  # noqa: BLE001
            self.rtl_status_var.set(f"RTL-SDR indisponible : {exc}")
            self._set_rtl_gain_values([])
            return
        if not devices:
            self.rtl_status_var.set("Aucun dongle RTL-SDR détecté.")
            self._set_rtl_gain_values([])
            return

        try:
            requested_index = int(self.device_var.get())
        except ValueError:
            requested_index = 0
        match = next(
            (d for d in devices if d["index"] == requested_index),
            devices[0],
        )
        if match["index"] != requested_index:
            self.device_var.set(str(match["index"]))
        gains = rtlsdr_capture.available_gains(match["index"])
        self._set_rtl_gain_values(gains)
        self.rtl_status_var.set(
            f"Détecté : {match['name']} (index {match['index']})"
            + ("" if gains else " · gains indisponibles (AUTO seul)")
        )

    def _timestamped_output(self, directory: Path) -> Path:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        current = Path(self.output_var.get()).expanduser()
        match = re.match(
            r"^(.*)_\d{8}_\d{6}(?:_\d+)?$", current.stem
        )
        if match is not None and match.group(1):
            prefix = match.group(1)
        elif match is None and current.stem:
            prefix = current.stem
        else:
            prefix = "capture"
        candidate = directory / f"{prefix}_{stamp}.iq"
        index = 1
        while (candidate == current
               or candidate.exists()
               or capture.metadata_path(candidate).exists()):
            candidate = directory / f"{prefix}_{stamp}_{index}.iq"
            index += 1
        return candidate

    def _timestamp_output(self) -> None:
        current = Path(self.output_var.get()).expanduser()
        directory = current.parent
        if str(directory) in ("", "."):
            directory = Path.cwd()
        try:
            directory = directory.resolve()
            self.output_var.set(
                str(self._timestamped_output(directory))
            )
        except OSError as exc:
            messagebox.showerror(
                "Horodatage", f"Dossier invalide : {exc}"
            )

    def _reset_acquisition_defaults(self) -> None:
        self.digitizer_var.set(DIGITIZER_HACKRF)
        self._digitizer_values = {
            DIGITIZER_HACKRF: {
                "freq": str(int(DEFAULT_FREQ_HZ)),
                "fs": str(int(DEFAULT_FS_HZ)),
            },
            DIGITIZER_USRP: {
                "freq": str(int(DEFAULT_FREQ_HZ)),
                "fs": str(int(DEFAULT_FS_HZ)),
            },
            DIGITIZER_RTL: {
                "freq": str(int(DEFAULT_FREQ_HZ)),
                "fs": str(DEFAULT_RTL_FS_HZ),
            },
        }
        self._device_values = {
            DIGITIZER_HACKRF: "0",
            DIGITIZER_USRP: usrp_capture.DEFAULT_DEVICE_ARGS,
            DIGITIZER_RTL: "0",
        }
        self.freq_var.set(str(int(DEFAULT_FREQ_HZ)))
        self.fs_var.set(str(int(DEFAULT_FS_HZ)))
        self.lna_var.set(str(DEFAULT_LNA_DB))
        self.gain_var.set(str(DEFAULT_VGA_DB))
        self.usrp_gain_var.set(f"{DEFAULT_USRP_GAIN_DB:g}")
        self.rtl_gain_var.set("AUTO")
        self.rtl_ppm_var.set("0")
        self.rtl_bias_var.set(False)
        self.rtl_status_var.set("Détection du dongle…")
        self.amp_var.set(False)
        self.format_var.set(iq_format.FORMAT_INT16)
        self.duration_var.set(f"{DEFAULT_DURATION_S:g}")
        self.output_var.set(str(default_output_path()))
        self.device_var.set("0")
        self._previous_digitizer = DIGITIZER_HACKRF
        self._on_digitizer_changed()
        self._update_acquisition_readouts()

    def _choose_output(self) -> None:
        path = filedialog.asksaveasfilename(
            title="Fichier IQ de sortie",
            defaultextension=".iq",
            initialdir=str(Path(self.output_var.get()).expanduser().parent),
            filetypes=[("Fichier IQ", "*.iq"), ("Tous les fichiers", "*")],
        )
        if path:
            self.output_var.set(path)

    def _choose_input(self) -> None:
        path = filedialog.askopenfilename(
            title="Charger une acquisition (IQ ou JSON)",
            filetypes=[
                ("Acquisition IQ ou JSON", "*.iq *.json"),
                ("Tous les fichiers", "*"),
            ],
        )
        if path:
            self._load_capture_path(Path(path))

    # ------------------------------------------------------------------
    # Onglet 2 : spectre
    # ------------------------------------------------------------------
    def _build_spectrum_tab(self) -> None:
        tab = tk.Frame(self.notebook, bg=C_BG)
        self.notebook.add(tab, text="SPECTRE")
        tab.grid_rowconfigure(1, weight=1)
        tab.grid_columnconfigure(0, weight=1)

        header = tk.Frame(tab, bg=C_BG)
        header.grid(row=0, column=0, columnspan=2, sticky="ew",
                    padx=8, pady=(8, 6))
        strip, self.spec_ro = self._readout_strip(header, [
            ("cf", "FRÉQUENCE"),
            ("span", "SPAN"),
            ("rbw", "RBW"),
            ("ref", "RÉFÉRENCE"),
            ("nfft", "POINTS"),
            ("avg", "MOYENNES"),
            ("det", "DÉTECTEUR"),
        ])
        strip.pack(fill="x")

        plot_holder = tk.Frame(
            tab, bg=C_PLOT_BG, highlightbackground=C_BORDER,
            highlightthickness=1,
        )
        plot_holder.grid(row=1, column=0, sticky="nsew", padx=(8, 4))
        self.spec_fig = Figure(
            figsize=(9, 5.5), dpi=100, facecolor=C_BG,
            layout="constrained",
        )
        self.spec_ax = self.spec_fig.add_subplot(111)
        self.spec_canvas = FigureCanvasTkAgg(
            self.spec_fig, master=plot_holder
        )
        self.spec_canvas.get_tk_widget().configure(
            bg=C_PLOT_BG, highlightthickness=0
        )
        self.spec_canvas.get_tk_widget().pack(fill="both", expand=True)
        self._style_axes(self.spec_ax)

        side = tk.LabelFrame(
            tab, text=" RÉGLAGES ", bg=C_PANEL, fg=C_ACCENT, bd=0,
            highlightbackground=C_BORDER, highlightthickness=1,
            font=(MONO, 8, "bold"), padx=10, pady=8,
        )
        side.grid(row=1, column=1, sticky="ns", padx=(4, 8))

        self.spec_nfft_var = tk.StringVar(value=str(DEFAULT_SPEC_NFFT))
        self.spec_avg_var = tk.StringVar(value=str(DEFAULT_SPEC_AVG))
        self.spec_window_var = tk.StringVar(value="Hann")
        self.spec_detector_var = tk.StringVar(value="Moyenne")
        self.spec_span_var = tk.StringVar(value="Pleine bande")
        self.spec_ref_var = tk.StringVar(value="0")
        self.spec_dbdiv_var = tk.StringVar(value="10")

        self._side_combo(
            side, "POINTS FFT", self.spec_nfft_var,
            [str(v) for v in SPECTRUM_NFFT_CHOICES],
            self._on_spec_settings,
        )
        self._side_combo(
            side, "MOYENNES", self.spec_avg_var,
            [str(v) for v in SPECTRUM_AVG_CHOICES],
            self._on_spec_settings,
        )
        self._side_combo(
            side, "FENÊTRE", self.spec_window_var,
            WINDOW_NAMES, self._on_spec_settings,
        )
        self._side_combo(
            side, "DÉTECTEUR", self.spec_detector_var,
            DETECTORS, self._on_spec_settings,
        )
        self._side_combo(
            side, "SPAN", self.spec_span_var,
            SPAN_NAMES, self._on_spec_view,
        )
        self._side_spin(
            side, "RÉFÉRENCE (dBFS)", self.spec_ref_var,
            -200, 10, 5, self._on_spec_view,
        )
        self._side_combo(
            side, "dB/div", self.spec_dbdiv_var,
            [str(v) for v in DBDIV_CHOICES], self._on_spec_view,
        )
        self._lab_button(
            side, "AUTO RÉF.", self._auto_spec_ref
        ).pack(fill="x", pady=(10, 4))
        self._lab_button(
            side, "SAUVER PNG",
            lambda: self._save_figure(self.spec_fig, "spectre"),
        ).pack(fill="x", pady=4)

        slider_frame = tk.Frame(tab, bg=C_BG)
        slider_frame.grid(row=2, column=0, columnspan=2, sticky="ew",
                          padx=8, pady=(6, 8))
        tk.Label(
            slider_frame, text="TEMPS", bg=C_BG, fg=C_MUTED,
            font=(MONO, 8, "bold"),
        ).pack(side="left")
        self.spec_slider = tk.Scale(
            slider_frame, from_=0.0, to=1.0, orient="horizontal",
            command=self._on_spec_time, showvalue=0, resolution=0.0,
            sliderlength=30, width=16, bg=C_PANEL, fg=C_FG,
            troughcolor="#1f303c", activebackground=C_ACCENT,
            highlightthickness=0, bd=1, sliderrelief="flat",
        )
        self.spec_slider.pack(
            side="left", fill="x", expand=True, padx=8
        )
        self.spec_slider.configure(state="disabled")
        self.spec_time_var = tk.StringVar(value="—")
        tk.Label(
            slider_frame, textvariable=self.spec_time_var, bg=C_BG,
            fg=C_ACCENT, font=(MONO, 8), anchor="w",
        ).pack(side="left")

        self._show_placeholder(
            self.spec_ax,
            "AUCUNE ACQUISITION\n"
            "Spectre courant : FFT paramétrable et moyenne de salves",
        )

    # ------------------------------------------------------------------
    # Onglet 3 : spectrogramme
    # ------------------------------------------------------------------
    def _build_spectrogram_tab(self) -> None:
        tab = tk.Frame(self.notebook, bg=C_BG)
        self.notebook.add(tab, text="SPECTROGRAMME")
        tab.grid_rowconfigure(1, weight=1)
        tab.grid_columnconfigure(0, weight=1)

        header = tk.Frame(tab, bg=C_BG)
        header.grid(row=0, column=0, columnspan=2, sticky="ew",
                    padx=8, pady=(8, 6))
        strip, self.sg_ro = self._readout_strip(header, [
            ("cf", "FRÉQUENCE"),
            ("span", "SPAN"),
            ("rbw", "RBW"),
            ("nfft", "POINTS"),
            ("salves", "SALVES"),
            ("avgcol", "MOY/COL"),
            ("window", "FENÊTRE"),
        ])
        strip.pack(fill="x")

        plot_holder = tk.Frame(
            tab, bg=C_PLOT_BG, highlightbackground=C_BORDER,
            highlightthickness=1,
        )
        plot_holder.grid(row=1, column=0, sticky="nsew", padx=(8, 4))
        self.sg_fig = Figure(
            figsize=(9, 5.5), dpi=100, facecolor=C_BG,
            layout="constrained",
        )
        self.sg_ax = self.sg_fig.add_subplot(111)
        self.sg_canvas = FigureCanvasTkAgg(self.sg_fig, master=plot_holder)
        self.sg_canvas.get_tk_widget().configure(
            bg=C_PLOT_BG, highlightthickness=0
        )
        self.sg_canvas.get_tk_widget().pack(fill="both", expand=True)
        self._style_axes(self.sg_ax)
        self.sg_canvas.mpl_connect(
            "button_press_event", self._on_sg_press
        )
        self.sg_canvas.mpl_connect(
            "motion_notify_event", self._on_sg_motion
        )
        self.sg_canvas.mpl_connect(
            "button_release_event", self._on_sg_release
        )

        side = tk.LabelFrame(
            tab, text=" RÉGLAGES ", bg=C_PANEL, fg=C_ACCENT, bd=0,
            highlightbackground=C_BORDER, highlightthickness=1,
            font=(MONO, 8, "bold"), padx=10, pady=8,
        )
        side.grid(row=1, column=1, sticky="ns", padx=(4, 8))

        self.sg_nfft_var = tk.StringVar(value=str(DEFAULT_SG_NFFT))
        self.sg_cols_var = tk.StringVar(value=str(DEFAULT_SG_COLS))
        self.sg_avg_var = tk.StringVar(value=str(DEFAULT_SG_AVG))
        self.sg_window_var = tk.StringVar(value="Hann")
        self.sg_detector_var = tk.StringVar(value="Moyenne")
        self.sg_span_var = tk.StringVar(value="Pleine bande")
        self.sg_cmap_var = tk.StringVar(value="viridis")
        self.sg_range_var = tk.StringVar(value="80")

        self._side_combo(
            side, "POINTS FFT", self.sg_nfft_var,
            [str(v) for v in SPECTROGRAM_NFFT_CHOICES],
            self._on_sg_settings,
        )
        self._side_combo(
            side, "SALVES", self.sg_cols_var,
            [str(v) for v in SPECTROGRAM_COL_CHOICES],
            self._on_sg_settings,
        )
        self._side_combo(
            side, "MOY./COLONNE", self.sg_avg_var,
            [str(v) for v in SPECTROGRAM_AVG_CHOICES],
            self._on_sg_settings,
        )
        self._side_combo(
            side, "FENÊTRE", self.sg_window_var,
            WINDOW_NAMES, self._on_sg_settings,
        )
        self._side_combo(
            side, "DÉTECTEUR", self.sg_detector_var,
            DETECTORS, self._on_sg_settings,
        )
        self._side_combo(
            side, "SPAN", self.sg_span_var,
            SPAN_NAMES, self._on_sg_view,
        )
        self._side_combo(
            side, "PALETTE", self.sg_cmap_var,
            CMAP_CHOICES, self._on_sg_view,
        )
        self._side_combo(
            side, "PLAGE (dB)", self.sg_range_var,
            [str(v) for v in DYNAMIC_RANGE_CHOICES], self._on_sg_view,
        )
        self._lab_button(
            side, "SAUVER PNG",
            lambda: self._save_figure(self.sg_fig, "spectrogramme"),
        ).pack(fill="x", pady=(10, 4))

        slider_frame = tk.Frame(tab, bg=C_BG)
        slider_frame.grid(row=2, column=0, columnspan=2, sticky="ew",
                          padx=8, pady=(6, 8))
        tk.Label(
            slider_frame, text="TEMPS", bg=C_BG, fg=C_MUTED,
            font=(MONO, 8, "bold"),
        ).pack(side="left")
        self.sg_slider = tk.Scale(
            slider_frame, from_=0.0, to=1.0, orient="horizontal",
            command=self._on_sg_time, showvalue=0, resolution=0.0,
            sliderlength=30, width=16, bg=C_PANEL, fg=C_FG,
            troughcolor="#1f303c", activebackground=C_ACCENT,
            highlightthickness=0, bd=1, sliderrelief="flat",
        )
        self.sg_slider.pack(side="left", fill="x", expand=True, padx=8)
        self.sg_slider.configure(state="disabled")
        self.sg_time_var = tk.StringVar(value="—")
        tk.Label(
            slider_frame, textvariable=self.sg_time_var, bg=C_BG,
            fg=C_ACCENT, font=(MONO, 8), anchor="w",
        ).pack(side="left")

        info = tk.Frame(tab, bg=C_BG)
        info.grid(row=3, column=0, columnspan=2, sticky="ew",
                  padx=10, pady=(0, 8))
        self.sg_selection_var = tk.StringVar(value="SÉLECTION : —")
        tk.Label(
            info, textvariable=self.sg_selection_var, bg=C_BG,
            fg=C_TRACE2, font=(MONO, 8, "bold"), anchor="w",
        ).pack(side="left")
        tk.Label(
            info,
            text=("GLISSER : SÉLECTION   ·   "
                  "CLIC DROIT DANS LE RECTANGLE : EXTRAIRE"),
            bg=C_BG, fg=C_MUTED, font=(MONO, 7),
        ).pack(side="right")

        self._show_placeholder(
            self.sg_ax,
            "AUCUNE ACQUISITION\n"
            "Spectrogramme : fenêtre jusqu'à 4096 × 4096 points",
        )

    # ------------------------------------------------------------------
    # Onglet 4 : live signal
    # ------------------------------------------------------------------
    def _build_live_tab(self) -> None:
        tab = tk.Frame(self.notebook, bg=C_BG)
        self.notebook.add(tab, text="LIVE SIGNAL")
        self._live_tab = tab
        tab.grid_rowconfigure(1, weight=1)
        tab.grid_columnconfigure(0, weight=1)

        header = tk.Frame(tab, bg=C_BG)
        header.grid(row=0, column=0, columnspan=2, sticky="ew",
                    padx=8, pady=(8, 6))
        strip, self.live_ro = self._readout_strip(header, [
            ("digitizer", "NUMÉRISEUR"),
            ("cf", "FRÉQUENCE"),
            ("span", "BANDE"),
            ("gain", "GAIN RX"),
            ("state", "ÉTAT"),
            ("rate", "RAFRAÎCHISSEMENT"),
        ])
        strip.pack(fill="x")

        plot_holder = tk.Frame(
            tab, bg=C_PLOT_BG, highlightbackground=C_BORDER,
            highlightthickness=1,
        )
        plot_holder.grid(row=1, column=0, sticky="nsew", padx=(8, 4))
        self.live_fig = Figure(
            figsize=(9, 5.7), dpi=100, facecolor=C_BG,
            layout="constrained",
        )
        # Le spectrogramme partage l'axe des fréquences avec le spectre :
        # une seule échelle horizontale, alignée sur toute la hauteur.
        grid = self.live_fig.add_gridspec(2, 1, height_ratios=(1, 2))
        self.live_spec_ax = self.live_fig.add_subplot(grid[0, 0])
        self.live_sg_ax = self.live_fig.add_subplot(
            grid[1, 0], sharex=self.live_spec_ax
        )
        self._style_axes(self.live_spec_ax)
        self._style_axes(self.live_sg_ax)
        self.live_sg_ax.grid(False)
        self.live_spec_ax.tick_params(labelbottom=False)

        self.live_spec_ax.set_ylabel("AMPLITUDE (dBFS)")
        self.live_spec_ax.set_title(
            "SPECTRE MOYENNÉ LIVE", loc="left", color=C_ACCENT,
            fontsize=10, fontweight="bold",
        )
        self._live_spec_line, = self.live_spec_ax.plot(
            [], [], color=C_TRACE, linewidth=1.1,
        )
        self._live_peak_line = self.live_spec_ax.axvline(
            0.0, color=C_TRACE2, linewidth=0.8,
            linestyle="--", alpha=0.8,
        )
        self._live_peak_dot, = self.live_spec_ax.plot(
            [], [], marker="v", color=C_TRACE2, markersize=6,
            linestyle="none",
        )
        self._live_peak_text = self.live_spec_ax.text(
            0.995, 0.97, "", transform=self.live_spec_ax.transAxes,
            ha="right", va="top", color=C_TRACE2, fontsize=8,
            bbox=dict(
                boxstyle="round,pad=0.25", facecolor=C_PANEL,
                edgecolor=C_BORDER, alpha=0.9,
            ),
        )
        for artist in (
            self._live_peak_line, self._live_peak_dot,
            self._live_peak_text,
        ):
            artist.set_visible(False)

        self.live_sg_ax.set_xlabel("FRÉQUENCE (MHz)")
        self.live_sg_ax.set_ylabel("TEMPS (s)")
        self.live_sg_ax.set_title(
            "SPECTROGRAMME LIVE", loc="left", color=C_ACCENT,
            fontsize=10, fontweight="bold",
        )

        self._live_sg_data = np.full(
            (DEFAULT_LIVE_SG_NFFT, DEFAULT_LIVE_SG_COLS), -200.0
        )
        self._live_sg_count = 0
        fs0 = self._live_fs_hz()
        cf0 = self._live_freq_hz()
        span0 = (DEFAULT_LIVE_SG_COLS - 1) / LIVE_UPDATE_HZ
        self._live_sg_image = self.live_sg_ax.imshow(
            self._live_sg_data.T, aspect="auto", origin="lower",
            cmap="viridis", interpolation="nearest",
            extent=((cf0 - fs0 / 2.0) / 1e6,
                    (cf0 + fs0 / 2.0) / 1e6,
                    -span0, 0.0),
            vmin=-160.0, vmax=-80.0,
        )
        self._live_sg_cbar = self.live_fig.colorbar(
            self._live_sg_image, ax=self.live_sg_ax, pad=0.01
        )
        self._style_colorbar(self._live_sg_cbar)

        self.live_canvas = FigureCanvasTkAgg(
            self.live_fig, master=plot_holder
        )
        self.live_canvas.get_tk_widget().configure(
            bg=C_PLOT_BG, highlightthickness=0
        )
        self.live_canvas.get_tk_widget().pack(fill="both", expand=True)

        side = tk.LabelFrame(
            tab, text=" RÉGLAGES LIVE ", bg=C_PANEL, fg=C_ACCENT, bd=0,
            highlightbackground=C_BORDER, highlightthickness=1,
            font=(MONO, 8, "bold"), padx=10, pady=8,
        )
        side.grid(row=1, column=1, sticky="ns", padx=(4, 8))

        self.live_spec_nfft_var = tk.StringVar(
            value=str(DEFAULT_LIVE_SPEC_NFFT)
        )
        self.live_spec_avg_var = tk.StringVar(
            value=str(DEFAULT_LIVE_SPEC_AVG)
        )
        self.live_spec_window_var = tk.StringVar(value="Hann")
        self.live_sg_nfft_var = tk.StringVar(
            value=str(DEFAULT_LIVE_SG_NFFT)
        )
        self.live_sg_cols_var = tk.StringVar(
            value=str(DEFAULT_LIVE_SG_COLS)
        )
        self.live_sg_window_var = tk.StringVar(value="Hann")
        self.live_sg_range_var = tk.StringVar(
            value=str(LIVE_DB_RANGE_DEFAULT)
        )
        self.live_sg_cmap_var = tk.StringVar(value="viridis")

        self._side_label(side, "SPECTRE MOYENNÉ")
        self._side_combo(
            side, "POINTS FFT", self.live_spec_nfft_var,
            [str(v) for v in SPECTRUM_NFFT_CHOICES],
            self._on_live_spec_settings,
        )
        self._side_combo(
            side, "MOYENNES", self.live_spec_avg_var,
            [str(v) for v in SPECTRUM_AVG_CHOICES],
            self._on_live_spec_settings,
        )
        self._side_combo(
            side, "FENÊTRE", self.live_spec_window_var,
            WINDOW_NAMES, self._on_live_spec_settings,
        )

        self._side_label(side, "SPECTROGRAMME")
        self._side_combo(
            side, "POINTS FFT", self.live_sg_nfft_var,
            [str(v) for v in SPECTROGRAM_NFFT_CHOICES],
            self._on_live_sg_settings,
        )
        self._side_combo(
            side, "SALVES", self.live_sg_cols_var,
            [str(v) for v in LIVE_SG_COL_CHOICES],
            self._on_live_sg_settings,
        )
        self._side_combo(
            side, "FENÊTRE", self.live_sg_window_var,
            WINDOW_NAMES, self._on_live_sg_settings,
        )
        self._side_combo(
            side, "PLAGE (dB)", self.live_sg_range_var,
            [str(v) for v in DYNAMIC_RANGE_CHOICES],
            self._on_live_sg_settings,
        )
        self._side_combo(
            side, "PALETTE", self.live_sg_cmap_var,
            CMAP_CHOICES, self._on_live_sg_settings,
        )

        self._live_button = self._lab_button(
            side, "DÉMARRER", self._toggle_live, "accent"
        )
        self._live_button.pack(fill="x", pady=(12, 4))
        self._lab_button(
            side, "SAUVER PNG",
            lambda: self._save_figure(self.live_fig, "live"),
        ).pack(fill="x", pady=4)

        info = tk.Frame(tab, bg=C_BG)
        info.grid(row=2, column=0, columnspan=2, sticky="ew",
                  padx=10, pady=(0, 8))
        self.live_status_var = tk.StringVar(value="Arrêté.")
        tk.Label(
            info, textvariable=self.live_status_var, bg=C_BG,
            fg=C_TRACE2, font=(MONO, 8, "bold"), anchor="w",
        ).pack(side="left")
        tk.Label(
            info,
            text=("CONFIGURATION LUE DANS L'ONGLET ACQUISITION  ·  "
                  "MISE À JOUR 10 Hz"),
            bg=C_BG, fg=C_MUTED, font=(MONO, 7),
        ).pack(side="right")

        self._update_live_sg_extent()
        self._update_live_readouts()
        self.live_canvas.draw_idle()

    # ------------------------------------------------------------------
    # Acquisition : configuration et thread de capture
    # ------------------------------------------------------------------
    def _prepare_output(self, total_bytes: int) -> Path:
        output_text = self.output_var.get().strip()
        if not output_text:
            raise capture.ConfigError("indiquez un fichier de sortie.")
        output = Path(output_text).expanduser()
        if not output.suffix:
            output = output.with_suffix(".iq")
        output = output.resolve()
        if output.is_dir():
            raise capture.ConfigError(
                "le chemin de sortie est un dossier, pas un fichier."
            )

        if output.exists() or capture.metadata_path(output).exists():
            if not messagebox.askyesno(
                "Écrasement",
                f"Le fichier « {output} » existe déjà.\n"
                "Voulez-vous l'écraser ?",
            ):
                raise CaptureAborted()

        try:
            output.parent.mkdir(parents=True, exist_ok=True)
            free_bytes = shutil.disk_usage(output.parent).free
        except OSError as exc:
            raise capture.ConfigError(
                f"dossier de sortie inutilisable : {exc}"
            ) from exc
        if total_bytes > free_bytes:
            raise capture.ConfigError(
                f"espace disque insuffisant : "
                f"{capture.format_bytes(total_bytes)} nécessaires, "
                f"{capture.format_bytes(free_bytes)} disponibles."
            )

        self.output_var.set(str(output))
        return output

    def _build_capture_config(self) -> capture.CaptureConfig:
        try:
            freq_hz = capture.validate_frequency(
                parse_float(self.freq_var.get())
            )
        except ValueError as exc:
            if isinstance(exc, capture.ConfigError):
                raise
            raise capture.ConfigError(
                f"fréquence centrale invalide : {exc}"
            ) from exc

        try:
            fs_hz = capture.validate_sample_rate(
                parse_float(self.fs_var.get())
            )
        except ValueError as exc:
            if isinstance(exc, capture.ConfigError):
                raise
            raise capture.ConfigError(
                f"fréquence d'échantillonnage invalide : {exc}"
            ) from exc

        lna_gain = capture.validate_gain(
            "gain LNA", int(self.lna_var.get()), capture.LNA_GAINS_DB
        )
        vga_gain = capture.validate_gain(
            "gain VGA", int(self.gain_var.get()), capture.VGA_GAINS_DB
        )

        try:
            duration = parse_float(self.duration_var.get())
        except ValueError as exc:
            raise capture.ConfigError(f"durée invalide : {exc}") from exc
        if not math.isfinite(duration) or duration <= 0:
            raise capture.ConfigError(
                "la durée doit être strictement positive."
            )

        num_samples = int(round(fs_hz * duration))
        if num_samples < 1:
            raise capture.ConfigError("durée trop courte.")
        sample_format = iq_format.normalize_format(self.format_var.get())
        total_bytes = (
            num_samples * iq_format.bytes_per_complex_sample(sample_format)
        )
        output = self._prepare_output(total_bytes)

        try:
            device_index = int(self.device_var.get())
        except ValueError as exc:
            raise capture.ConfigError(
                f"index du HackRF invalide : {exc}"
            ) from exc
        if device_index < 0:
            raise capture.ConfigError("l'index du HackRF doit être positif.")

        return capture.CaptureConfig(
            freq_hz=freq_hz,
            fs_hz=fs_hz,
            lna_gain_db=lna_gain,
            vga_gain_db=vga_gain,
            amp_enabled=bool(self.amp_var.get()),
            duration_s=duration,
            num_samples=num_samples,
            total_bytes=total_bytes,
            output=output,
            device_index=device_index,
            write_metadata=True,
            sample_format=sample_format,
        )

    def _build_usrp_capture_config(self) -> usrp_capture.USRPCaptureConfig:
        try:
            freq_hz = usrp_capture.validate_frequency(
                parse_float(self.freq_var.get())
            )
            fs_hz = usrp_capture.validate_sample_rate(
                parse_float(self.fs_var.get())
            )
            gain_db = usrp_capture.validate_gain(
                parse_float(self.usrp_gain_var.get())
            )
        except ValueError as exc:
            raise capture.ConfigError(str(exc)) from exc

        try:
            duration = parse_float(self.duration_var.get())
        except ValueError as exc:
            raise capture.ConfigError(f"durée invalide : {exc}") from exc
        if not math.isfinite(duration) or duration <= 0:
            raise capture.ConfigError(
                "la durée doit être strictement positive."
            )

        num_samples = int(round(fs_hz * duration))
        if num_samples < 1:
            raise capture.ConfigError("durée trop courte.")
        sample_format = iq_format.normalize_format(self.format_var.get())
        total_bytes = (
            num_samples * iq_format.bytes_per_complex_sample(sample_format)
        )
        output = self._prepare_output(total_bytes)

        device_args = self.device_var.get().strip()
        if not device_args or device_args.isdigit():
            device_args = usrp_capture.DEFAULT_DEVICE_ARGS

        return usrp_capture.USRPCaptureConfig(
            freq_hz=freq_hz,
            fs_hz=fs_hz,
            gain_db=gain_db,
            duration_s=duration,
            num_samples=num_samples,
            total_bytes=total_bytes,
            output=output,
            device_args=device_args,
            sample_format=sample_format,
        )

    def _build_rtlsdr_capture_config(self) -> rtlsdr_capture.RTLSDRCaptureConfig:
        try:
            freq_hz = rtlsdr_capture.validate_frequency(
                parse_float(self.freq_var.get())
            )
            fs_hz = rtlsdr_capture.validate_sample_rate(
                parse_float(self.fs_var.get())
            )
            gain_text = self.rtl_gain_var.get().strip()
            if gain_text.upper() == "AUTO":
                gain_db = None
            else:
                gain_db = rtlsdr_capture.validate_gain(
                    parse_float(gain_text)
                )
            ppm = rtlsdr_capture.validate_ppm(
                parse_float(self.rtl_ppm_var.get())
            )
        except ValueError as exc:
            raise capture.ConfigError(str(exc)) from exc

        try:
            duration = parse_float(self.duration_var.get())
        except ValueError as exc:
            raise capture.ConfigError(f"durée invalide : {exc}") from exc
        if not math.isfinite(duration) or duration <= 0:
            raise capture.ConfigError(
                "la durée doit être strictement positive."
            )

        num_samples = int(round(fs_hz * duration))
        if num_samples < 1:
            raise capture.ConfigError("durée trop courte.")
        sample_format = iq_format.normalize_format(self.format_var.get())
        total_bytes = (
            num_samples * iq_format.bytes_per_complex_sample(sample_format)
        )
        output = self._prepare_output(total_bytes)

        try:
            device_index = int(self.device_var.get())
        except ValueError as exc:
            raise capture.ConfigError(
                f"index du RTL-SDR invalide : {exc}"
            ) from exc
        if device_index < 0:
            raise capture.ConfigError(
                "l'index du RTL-SDR doit être positif."
            )

        return rtlsdr_capture.RTLSDRCaptureConfig(
            freq_hz=freq_hz,
            fs_hz=fs_hz,
            gain_db=gain_db,
            ppm=ppm,
            bias_tee=bool(self.rtl_bias_var.get()),
            duration_s=duration,
            num_samples=num_samples,
            total_bytes=total_bytes,
            output=output,
            device_index=device_index,
            sample_format=sample_format,
        )

    def _start_capture(self) -> None:
        if self._worker is not None:
            return
        if (self._live_source is not None or self._live_running
                or self._live_starting):
            messagebox.showinfo(
                "Acquisition",
                "Le live signal est actif.\n"
                "Arrêtez-le avant de lancer une acquisition fichier.",
            )
            return
        digitizer = self.digitizer_var.get()
        try:
            if digitizer == DIGITIZER_USRP:
                cfg = self._build_usrp_capture_config()
            elif digitizer == DIGITIZER_RTL:
                cfg = self._build_rtlsdr_capture_config()
            else:
                cfg = self._build_capture_config()
        except CaptureAborted:
            self.status_var.set("Acquisition annulée.")
            self._set_led("PRÊT", C_ACCENT)
            return
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Paramètres invalides", str(exc))
            self.status_var.set("Paramètres invalides.")
            self._set_led("ERREUR", C_ERR)
            return

        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

        self._stop_event.clear()
        self._set_busy(True)
        self._set_led("ACQUISITION", C_WARN)
        self.progress["value"] = 0.0
        self.status_var.set(
            f"Acquisition {digitizer} en cours : {cfg.output.name} "
            f"({capture.format_int(cfg.num_samples)} échantillons IQ)…"
        )
        self._worker = threading.Thread(
            target=self._capture_worker, args=(cfg,), daemon=True,
        )
        self._worker.start()

    def _capture_worker(self, cfg) -> None:
        """Thread d'acquisition : ne touche jamais directement à Tk."""
        if isinstance(cfg, usrp_capture.USRPCaptureConfig):
            self._usrp_capture_worker(cfg)
        elif isinstance(cfg, rtlsdr_capture.RTLSDRCaptureConfig):
            self._rtl_capture_worker(cfg)
        else:
            self._hackrf_capture_worker(cfg)

    def _rtl_capture_worker(self, cfg: rtlsdr_capture.RTLSDRCaptureConfig) -> None:
        try:
            result = rtlsdr_capture.run_capture(
                cfg,
                stop_event=self._stop_event,
                progress_cb=lambda written: self._queue.put(
                    ("progress", written, cfg.total_bytes)
                ),
            )
        except Exception as exc:  # noqa: BLE001
            result = {
                "path": cfg.output,
                "error": str(exc),
                "complete": False,
                "stopped": False,
                "written_bytes": 0,
                "total_bytes": cfg.total_bytes,
            }
        self._queue.put(("done", result))

    def _usrp_capture_worker(self, cfg: usrp_capture.USRPCaptureConfig) -> None:
        try:
            result = usrp_capture.run_capture(
                cfg,
                stop_event=self._stop_event,
                progress_cb=lambda written: self._queue.put(
                    ("progress", written, cfg.total_bytes)
                ),
            )
        except Exception as exc:  # noqa: BLE001
            result = {
                "path": cfg.output,
                "error": str(exc),
                "complete": False,
                "stopped": False,
                "written_bytes": 0,
                "total_bytes": cfg.total_bytes,
            }
        self._queue.put(("done", result))

    def _hackrf_capture_worker(self, cfg: capture.CaptureConfig) -> None:
        device = None
        recorder = None
        streaming = False
        error: Optional[str] = None
        stopped = False

        try:
            hackrf = capture.load_hackrf()
            device = hackrf.HackRF(device_index=cfg.device_index)
            capture.configure_device(device, cfg)
            recorder = capture.IQRecorder(
                cfg.output, cfg.total_bytes, cfg.sample_format
            )
            device.start_rx(recorder.callback)
            streaming = True

            started = time.monotonic()
            timeout = max(10.0, cfg.duration_s * 3.0 + 5.0)
            last_report = 0.0
            while not recorder.done.wait(timeout=0.1):
                if self._stop_event.is_set():
                    stopped = True
                    break
                now = time.monotonic()
                if now - started > timeout:
                    raise TimeoutError(
                        "acquisition bloquée : aucune donnée reçue "
                        f"pendant {timeout:.0f} s."
                    )
                if now - last_report >= 0.1:
                    self._queue.put(
                        ("progress", recorder.written_bytes, cfg.total_bytes)
                    )
                    last_report = now
            self._queue.put(
                ("progress", recorder.written_bytes, cfg.total_bytes)
            )
        except Exception as exc:  # noqa: BLE001
            error = str(exc)
        finally:
            try:
                if streaming:
                    try:
                        device.stop_rx()
                    except Exception as exc:  # noqa: BLE001
                        if error is None:
                            error = f"arrêt du flux : {exc}"

                if recorder is not None:
                    try:
                        recorder.close()
                    except Exception as exc:  # noqa: BLE001
                        if error is None:
                            error = f"fermeture du fichier : {exc}"
                    if recorder.error is not None and error is None:
                        error = f"écriture du fichier : {recorder.error}"
                    if recorder.written_bytes > 0:
                        try:
                            capture.write_metadata(cfg, recorder, device)
                        except Exception as exc:  # noqa: BLE001
                            if error is None:
                                error = f"écriture des métadonnées : {exc}"

                if device is not None:
                    capture.close_device(device)
            except Exception as exc:  # noqa: BLE001
                if error is None:
                    error = f"finalisation de l'acquisition : {exc}"

            complete = (
                recorder is not None
                and recorder.written_bytes >= cfg.total_bytes
            )
            self._queue.put(("done", {
                "path": cfg.output,
                "error": error,
                "complete": complete,
                "stopped": stopped,
                "written_bytes": (
                    recorder.written_bytes if recorder is not None else 0
                ),
                "total_bytes": cfg.total_bytes,
                "sample_format": cfg.sample_format,
            }))

    def _request_stop(self) -> None:
        if self._worker is None:
            return
        self._stop_event.set()
        self.stop_button.configure(
            state="disabled", bg=C_PANEL2, fg=C_MUTED
        )
        self._set_led("ARRÊT…", C_WARN)
        self.status_var.set("Arrêt demandé, finalisation du fichier…")

    def _set_busy(self, busy: bool) -> None:
        if busy:
            self.start_button.configure(
                state="disabled", bg=C_PANEL2, fg=C_MUTED
            )
            self.stop_button.configure(
                state="normal", bg="#5a1f24", fg="#ffd7d7"
            )
            self.load_button.configure(
                state="disabled", bg=C_PANEL2, fg=C_MUTED
            )
        else:
            self.start_button.configure(
                state="normal", bg=C_ACCENT_DIM, fg="#001b12"
            )
            self.stop_button.configure(
                state="disabled", bg=C_PANEL2, fg=C_MUTED
            )
            self.load_button.configure(
                state="normal", bg=C_PANEL2, fg=C_FG
            )
        if hasattr(self, "_live_button"):
            if busy:
                self._live_button.configure(
                    state="disabled", bg=C_PANEL2, fg=C_MUTED
                )
            elif not (self._live_source is not None
                      or self._live_running or self._live_starting):
                self._live_button.configure(
                    text="DÉMARRER", state="normal",
                    bg=C_ACCENT_DIM, fg="#001b12",
                    activebackground=C_ACCENT,
                    activeforeground="#001b12",
                )

    def _poll_queue(self) -> None:
        if self._closing:
            return
        try:
            while True:
                message = self._queue.get_nowait()
                if message[0] == "progress":
                    _, written, total = message
                    if total > 0:
                        self.progress["value"] = min(
                            100.0, 100.0 * written / total
                        )
                    self.status_var.set(
                        f"Acquisition : "
                        f"{capture.format_int(written // 4)} / "
                        f"{capture.format_int(total // 4)} échantillons IQ"
                    )
                elif message[0] == "done":
                    self._handle_capture_done(message[1])
                elif message[0] == "extract_done":
                    self._handle_extract_done(message[1])
                elif message[0] == "live_ready":
                    self._handle_live_ready(message[1], message[2])
                elif message[0] == "live_error":
                    phase = message[2] if len(message) > 2 else "runtime"
                    token = message[3] if len(message) > 3 else None
                    self._handle_live_error(message[1], phase, token)
        except queue.Empty:
            pass
        self.after(100, self._poll_queue)

    def _handle_capture_done(self, result: dict) -> None:
        self._worker = None
        self._set_busy(False)

        written = int(result["written_bytes"])
        total = int(result["total_bytes"])
        if total > 0:
            self.progress["value"] = min(100.0, 100.0 * written / total)

        path = Path(result["path"])
        error = result["error"]
        sample_format = iq_format.normalize_format(
            result.get("sample_format", iq_format.FORMAT_INT16)
        )
        bytes_per_sample = iq_format.bytes_per_complex_sample(
            sample_format
        )
        enough_data = written >= 1024 * bytes_per_sample

        if error is not None:
            if enough_data:
                messagebox.showwarning(
                    "Acquisition",
                    f"{error}\n\nChargement des données partielles.",
                )
                if self._load_capture_path(path):
                    self.status_var.set(
                        f"Acquisition partielle (erreur) : {path.name}."
                    )
                    self._set_led("PARTIEL", C_WARN)
                else:
                    self._set_led("ERREUR", C_ERR)
            else:
                messagebox.showerror("Acquisition", error)
                self.status_var.set("Acquisition en échec.")
                self._set_led("ERREUR", C_ERR)
            return

        if not enough_data:
            self.status_var.set(
                "Acquisition arrêtée : données insuffisantes pour l'analyse."
            )
            self._set_led("ARRÊT", C_WARN)
            messagebox.showwarning(
                "Acquisition",
                "Aucune donnée exploitable n'a été enregistrée.",
            )
            return

        if self._load_capture_path(path):
            samples = written // bytes_per_sample
            if result["complete"]:
                self.status_var.set(
                    f"Acquisition terminée : {path.name} "
                    f"({capture.format_int(samples)} échantillons IQ)."
                )
                self._set_led("PRÊT", C_ACCENT)
            else:
                self.status_var.set(
                    f"Acquisition partielle : {path.name} "
                    f"({capture.format_int(samples)} échantillons IQ)."
                )
                self._set_led("PARTIEL", C_WARN)
        else:
            self._set_led("ERREUR", C_ERR)

    # ------------------------------------------------------------------
    # Chargement d'un fichier
    # ------------------------------------------------------------------
    def _load_capture_path(self, path: Path) -> bool:
        self._cancel_jobs()

        try:
            iq_path, metadata = viewer.resolve_input(path)
            fmt = iq_format.normalize_format(
                metadata.get("format")
                or metadata.get("sample_format")
                or iq_format.FORMAT_INT16
            )
            samples = viewer.open_iq(iq_path, fmt)
            n_complex = samples.size // 2
            if n_complex < 1024:
                raise ValueError(
                    f"le fichier ne contient que {n_complex} échantillons IQ."
                )

            fs_hz = metadata.get("sample_rate_hz")
            if fs_hz is None:
                fs_hz = parse_float(self.fs_var.get())
                note_fs = True
            else:
                note_fs = False
            fs_hz = float(fs_hz)
            if not math.isfinite(fs_hz) or fs_hz <= 0:
                raise ValueError("fréquence d'échantillonnage invalide.")

            center_hz = metadata.get("center_frequency_hz")
            if center_hz is None:
                center_hz = metadata.get("f0_hz")
            if center_hz is None:
                center_hz = parse_float(self.freq_var.get())
            center_hz = float(center_hz)
            if not math.isfinite(center_hz):
                raise ValueError("fréquence centrale invalide.")
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Chargement impossible", str(exc))
            self.status_var.set("Chargement impossible.")
            self._set_led("ERREUR", C_ERR)
            return False

        self._samples = samples
        self._fs_hz = fs_hz
        self._center_hz = center_hz
        self._duration = n_complex / fs_hz
        self._current_path = iq_path
        self._metadata = metadata
        self._sample_format = fmt

        # Adapte les résolutions à la taille du fichier.
        for var, choices in (
            (self.spec_nfft_var, SPECTRUM_NFFT_CHOICES),
            (self.sg_nfft_var, SPECTROGRAM_NFFT_CHOICES),
        ):
            try:
                current = int(var.get())
            except ValueError:
                current = choices[0]
            allowed = [c for c in choices if c <= n_complex]
            if current not in allowed:
                var.set(str(allowed[-1] if allowed else choices[0]))

        self._init_spectrum()
        self._init_spectrogram()

        self.title(f"RF Digitizer — {iq_path.name}")
        self.notebook.select(1)
        note = " (Fs/f0 pris dans le formulaire)" if note_fs else ""
        self.status_var.set(
            f"Capture chargée : {iq_path.name} — "
            f"{capture.format_int(n_complex)} échantillons IQ, "
            f"{self._duration:.6g} s{note}."
        )
        self._set_led("PRÊT", C_ACCENT)
        return True

    # ------------------------------------------------------------------
    # Spectre : calcul et mise à jour
    # ------------------------------------------------------------------
    def _spec_params(self) -> tuple[int, int, str, str]:
        return (
            int(self.spec_nfft_var.get()),
            int(self.spec_avg_var.get()),
            self.spec_window_var.get(),
            self.spec_detector_var.get(),
        )

    def _spec_span(self) -> tuple[float, float]:
        return self._span_limits(self.spec_span_var.get())

    def _spec_ref(self) -> tuple[float, int]:
        try:
            ref = parse_float(self.spec_ref_var.get())
            if not math.isfinite(ref):
                raise ValueError
        except ValueError:
            ref = self._spec_ref_value
        self._spec_ref_value = ref
        try:
            dbdiv = int(self.spec_dbdiv_var.get())
        except ValueError:
            dbdiv = 10
        return ref, dbdiv

    def _init_spectrum(self) -> None:
        self._spec_ready = False
        ax = self.spec_ax
        ax.clear()
        self._style_axes(ax)
        ax.set_xlabel("FRÉQUENCE (MHz)")
        ax.set_ylabel("AMPLITUDE (dBFS)")
        ax.set_title(
            "SPECTRE", loc="left", color=C_ACCENT,
            fontsize=10, fontweight="bold",
        )
        self._spec_line, = ax.plot(
            [], [], color=C_TRACE, linewidth=1.1,
        )
        self._spec_peak_line = ax.axvline(
            0.0, color=C_TRACE2, linewidth=0.8,
            linestyle="--", alpha=0.8,
        )
        self._spec_peak_dot, = ax.plot(
            [], [], marker="v", color=C_TRACE2, markersize=6,
            linestyle="none",
        )
        self._spec_peak_text = ax.text(
            0.995, 0.97, "", transform=ax.transAxes,
            ha="right", va="top", color=C_TRACE2, fontsize=8,
            bbox=dict(
                boxstyle="round,pad=0.25", facecolor=C_PANEL,
                edgecolor=C_BORDER, alpha=0.9,
            ),
        )
        self._spec_peak_line.set_visible(False)
        self._spec_peak_dot.set_visible(False)
        self._spec_peak_text.set_visible(False)

        self._spec_last_db = None
        self._spec_last_freqs = None
        self._spec_ready = True
        self._spec_adjusting = True
        try:
            self.spec_slider.set(0.0)
            self.spec_slider.configure(state="normal")
        finally:
            self._spec_adjusting = False

        self._apply_spec_trace(initial=True)

    def _on_spec_settings(self) -> None:
        if self._samples is None:
            return
        self._update_spec_readouts()
        if self._spec_job is not None:
            try:
                self.after_cancel(self._spec_job)
            except Exception:  # noqa: BLE001
                pass
        self._spec_job = self.after(80, self._apply_spec_trace)

    def _on_spec_time(self, value) -> None:
        if (self._samples is None or not self._spec_ready
                or self._spec_adjusting):
            return
        try:
            t_s = float(value)
        except (TypeError, ValueError):
            return
        self._update_spec_time_label(t_s)
        if self._spec_job is not None:
            try:
                self.after_cancel(self._spec_job)
            except Exception:  # noqa: BLE001
                pass
        self._spec_job = self.after(60, self._apply_spec_trace)

    def _update_spec_time_label(self, t_s: float) -> None:
        if self._samples is None or self._fs_hz is None:
            return
        try:
            nfft, avg, _window, _det = self._spec_params()
            first, used, t0, t1 = local_window_bounds(
                self._samples.size // 2, self._fs_hz, nfft, avg, t_s
            )
        except Exception:  # noqa: BLE001
            return
        self.spec_time_var.set(
            f"FENÊTRE {t0:.6f} – {t1:.6f} s   ·   {used} SALVES"
        )

    def _apply_spec_trace(self, initial: bool = False) -> None:
        self._spec_job = None
        if (self._samples is None or self._fs_hz is None
                or not self._spec_ready):
            return
        try:
            nfft, avg, window_name, detector = self._spec_params()
        except ValueError:
            return
        n_complex = self._samples.size // 2
        if nfft > n_complex:
            self.status_var.set(
                f"Résolution {nfft} pts supérieure à la taille du fichier."
            )
            self._set_led("ERREUR", C_ERR)
            return

        max_time = max(self._duration - nfft / self._fs_hz, 0.0)
        self._spec_adjusting = True
        try:
            self.spec_slider.configure(to=max(max_time, 1e-9))
            if max_time > 0.0:
                self.spec_slider.configure(state="normal")
                if self.spec_slider.get() > max_time:
                    self.spec_slider.set(max_time)
            else:
                self.spec_slider.configure(state="disabled")
                self.spec_slider.set(0.0)
        finally:
            self._spec_adjusting = False

        t_s = float(self.spec_slider.get())
        try:
            db, t0, t1, used = compute_local_spectrum(
                self._samples, self._fs_hz, nfft, avg, t_s,
                window_name, detector,
            )
        except Exception as exc:  # noqa: BLE001
            self.status_var.set(f"Calcul du spectre impossible : {exc}")
            self._set_led("ERREUR", C_ERR)
            return

        freqs = viewer.frequency_axis_mhz(
            self._fs_hz, nfft, self._center_hz
        )
        self._spec_line.set_data(freqs, db)
        self._spec_last_db = db
        self._spec_last_freqs = freqs

        if initial:
            peak = float(np.max(db))
            ref = math.ceil((peak + 5.0) / 10.0) * 10.0
            ref = max(min(ref, 10.0), -200.0)
            self.spec_ref_var.set(f"{ref:.0f}")
            self._spec_ref_value = ref

        self._update_spec_view()
        self.spec_time_var.set(
            f"FENÊTRE {t0:.6f} – {t1:.6f} s   ·   {used} SALVES"
        )
        self.spec_canvas.draw_idle()
        if self._worker is None:
            self._set_led("PRÊT", C_ACCENT)

    def _on_spec_view(self) -> None:
        if self._samples is None:
            return
        self._update_spec_view()

    def _update_spec_view(self) -> None:
        if (self._samples is None or self._fs_hz is None
                or self._spec_last_db is None):
            return

        lo_hz, hi_hz = self._spec_span()
        ref, dbdiv = self._spec_ref()
        self.spec_ax.set_xlim(lo_hz / 1e6, hi_hz / 1e6)
        self.spec_ax.set_ylim(ref - 10.0 * dbdiv, ref)
        ticks = [ref - i * dbdiv for i in range(11)]
        self.spec_ax.set_yticks(ticks)
        self.spec_ax.set_yticklabels([f"{tick:.0f}" for tick in ticks])

        self._update_spec_readouts()
        self._update_spec_marker()
        self.spec_canvas.draw_idle()

    def _update_spec_readouts(self) -> None:
        if self._samples is None or self._fs_hz is None:
            return
        try:
            nfft, avg, _window, detector = self._spec_params()
        except ValueError:
            return
        lo_hz, hi_hz = self._spec_span()
        ref, _dbdiv = self._spec_ref()
        self.spec_ro["cf"].set(f"{self._center_hz / 1e6:.6f} MHz")
        self.spec_ro["span"].set(f"{(hi_hz - lo_hz) / 1e6:.6f} MHz")
        self.spec_ro["rbw"].set(format_rbw(self._fs_hz / nfft))
        self.spec_ro["ref"].set(f"{ref:.0f} dBFS")
        self.spec_ro["nfft"].set(str(nfft))
        self.spec_ro["avg"].set(str(avg))
        self.spec_ro["det"].set("MAX" if detector == "Max hold" else "MOY")

    def _update_spec_marker(self) -> None:
        if self._spec_last_db is None or self._spec_last_freqs is None:
            return
        x_lo, x_hi = self.spec_ax.get_xlim()
        freqs = self._spec_last_freqs
        db = self._spec_last_db
        mask = (freqs >= x_lo) & (freqs <= x_hi)
        if not np.any(mask):
            self._spec_peak_line.set_visible(False)
            self._spec_peak_dot.set_visible(False)
            self._spec_peak_text.set_visible(False)
            return

        indices = np.flatnonzero(mask)
        index = int(indices[int(np.argmax(db[mask]))])
        freq = float(freqs[index])
        level = float(db[index])

        self._spec_peak_line.set_xdata([freq, freq])
        self._spec_peak_line.set_visible(True)
        self._spec_peak_dot.set_data([freq], [level])
        self._spec_peak_dot.set_visible(True)
        self._spec_peak_text.set_text(
            f"PIC {freq:.6f} MHz   {level:+.1f} dBFS"
        )
        self._spec_peak_text.set_visible(True)

    def _auto_spec_ref(self) -> None:
        if self._spec_last_db is None:
            return
        x_lo, x_hi = self.spec_ax.get_xlim()
        freqs = self._spec_last_freqs
        db = self._spec_last_db
        if freqs is None:
            return
        mask = (freqs >= x_lo) & (freqs <= x_hi)
        if not np.any(mask):
            return
        peak = float(np.max(db[mask]))
        ref = math.ceil((peak + 5.0) / 10.0) * 10.0
        ref = max(min(ref, 10.0), -200.0)
        self.spec_ref_var.set(f"{ref:.0f}")
        self._spec_ref_value = ref
        self._update_spec_view()

    # ------------------------------------------------------------------
    # Spectrogramme : calcul et mise à jour
    # ------------------------------------------------------------------
    def _sg_params(self) -> tuple[int, int, int, str, str]:
        return (
            int(self.sg_nfft_var.get()),
            int(self.sg_cols_var.get()),
            int(self.sg_avg_var.get()),
            self.sg_window_var.get(),
            self.sg_detector_var.get(),
        )

    def _sg_span(self) -> tuple[float, float]:
        return self._span_limits(self.sg_span_var.get())

    def _init_spectrogram(self) -> None:
        self._apply_sg_settings(initial=True)

    def _on_sg_settings(self) -> None:
        if self._samples is None:
            return
        self._schedule_sg("settings", 200)

    def _on_sg_time(self, value) -> None:
        if (self._samples is None or self._sg_image is None
                or self._sg_adjusting):
            return
        try:
            t_s = float(value)
        except (TypeError, ValueError):
            return
        start = int(round(t_s * self._fs_hz / self._sg_nfft))
        start = min(max(start, 0), self._sg_max_start_frame)
        self._sg_pending_start = start
        self._update_sg_time_label(start)
        if start != self._sg_current_start:
            self._schedule_sg("window", 120)

    def _schedule_sg(self, kind: str, delay_ms: int) -> None:
        if (kind == "window" and self._sg_job is not None
                and self._sg_job_kind == "settings"):
            return
        if self._sg_job is not None:
            try:
                self.after_cancel(self._sg_job)
            except Exception:  # noqa: BLE001
                pass
        self._sg_job_kind = kind
        self._sg_job = self.after(delay_ms, self._run_sg_job)

    def _run_sg_job(self) -> None:
        self._sg_job = None
        if self._sg_job_kind == "settings":
            self._apply_sg_settings()
        else:
            self._apply_sg_window()

    def _update_sg_time_label(self, start_frame: int) -> None:
        if self._fs_hz is None or self._sg_cols <= 0:
            return
        t0 = start_frame * self._sg_nfft / self._fs_hz
        t1 = t0 + (
            self._sg_cols * self._sg_avg * self._sg_nfft / self._fs_hz
        )
        self.sg_time_var.set(
            f"FENÊTRE {t0:.6f} – {t1:.6f} s"
        )

    def _apply_sg_settings(self, initial: bool = False) -> None:
        self._sg_job = None
        if (self._samples is None or self._fs_hz is None):
            return
        try:
            nfft, requested_cols, requested_avg, window_name, detector = (
                self._sg_params()
            )
        except ValueError:
            return
        n_complex = self._samples.size // 2
        if nfft > n_complex:
            self.status_var.set(
                f"Résolution {nfft} pts supérieure à la taille du fichier."
            )
            self._set_led("ERREUR", C_ERR)
            return

        if self._worker is None:
            self._set_led("CALCUL…", C_WARN)
        self.update_idletasks()

        try:
            cols, frames_per_col, total_frames, window_frames, max_start = (
                spectrogram_geometry(
                    n_complex, nfft, requested_cols, requested_avg
                )
            )
            overview_db = compute_spectrogram_overview(
                self._samples, self._fs_hz, nfft,
                SPECTROGRAM_OVERVIEW_COLUMNS, frames_per_col,
                window_name, detector,
            )

            if initial:
                start_frame = 0
            else:
                t_s = float(self.sg_slider.get())
                start_frame = int(round(t_s * self._fs_hz / nfft))
                start_frame = min(max(start_frame, 0), max_start)

            db, times = compute_spectrogram_window(
                self._samples, self._fs_hz, nfft, start_frame,
                cols, frames_per_col, window_name, detector,
            )
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Spectrogramme", str(exc))
            self._set_led("ERREUR", C_ERR)
            return

        cols = db.shape[0]
        window_frames = cols * frames_per_col
        max_start = max(0, total_frames - window_frames)

        self._sg_nfft = nfft
        self._sg_cols = cols
        self._sg_avg = frames_per_col
        self._sg_total_frames = total_frames
        self._sg_max_start_frame = max_start
        self._sg_current_start = start_frame
        self._sg_pending_start = start_frame

        vmax = max(
            float(np.max(overview_db)), float(np.max(db))
        ) + 3.0
        self._sg_vmax = vmax

        ax = self.sg_ax
        if self._sg_cbar is not None:
            try:
                self._sg_cbar.remove()
            except Exception:  # noqa: BLE001
                pass
            self._sg_cbar = None
        ax.clear()
        self._clear_sg_selection()
        self._style_axes(ax)

        freqs_mhz = viewer.frequency_axis_mhz(
            self._fs_hz, nfft, self._center_hz
        )
        self._sg_fmin = float(freqs_mhz[0])
        self._sg_fmax = float(freqs_mhz[-1])

        t0 = float(times[0])
        t1 = t0 + cols * frames_per_col * nfft / self._fs_hz

        vmin = vmax - int(self.sg_range_var.get())
        self._sg_image = ax.imshow(
            db.T, origin="lower", aspect="auto",
            extent=[t0, t1, self._sg_fmin, self._sg_fmax],
            cmap=self.sg_cmap_var.get(), vmin=vmin, vmax=vmax,
            interpolation="nearest",
        )
        ax.set_xlabel("TEMPS (s)")
        ax.set_ylabel("FRÉQUENCE (MHz)")
        ax.set_title(
            "SPECTROGRAMME", loc="left", color=C_ACCENT,
            fontsize=10, fontweight="bold",
        )
        ax.set_xlim(t0, t1)

        lo_hz, hi_hz = self._sg_span()
        ax.set_ylim(lo_hz / 1e6, hi_hz / 1e6)

        self._sg_cbar = self.sg_fig.colorbar(
            self._sg_image, ax=ax, pad=0.01
        )
        self._style_colorbar(self._sg_cbar)
        self._install_sg_patch()

        max_start_time = max_start * nfft / self._fs_hz
        self._sg_adjusting = True
        try:
            self.sg_slider.configure(to=max(max_start_time, 1e-9))
            if max_start_time > 0.0:
                self.sg_slider.configure(state="normal")
                self.sg_slider.set(start_frame * nfft / self._fs_hz)
            else:
                self.sg_slider.configure(state="disabled")
                self.sg_slider.set(0.0)
        finally:
            self._sg_adjusting = False

        self._update_sg_time_label(start_frame)
        self._update_sg_readouts()
        self.sg_canvas.draw_idle()
        if self._worker is None:
            self._set_led("PRÊT", C_ACCENT)

    def _apply_sg_window(self) -> None:
        self._sg_job = None
        if (self._samples is None or self._fs_hz is None
                or self._sg_image is None):
            return
        if self._worker is None:
            self._set_led("CALCUL…", C_WARN)
        self.update_idletasks()
        start_frame = self._sg_pending_start
        try:
            db, times = compute_spectrogram_window(
                self._samples, self._fs_hz, self._sg_nfft,
                start_frame, self._sg_cols, self._sg_avg,
                self.sg_window_var.get(), self.sg_detector_var.get(),
            )
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Spectrogramme", str(exc))
            self._set_led("ERREUR", C_ERR)
            return

        t0 = float(times[0])
        t1 = t0 + (
            self._sg_cols * self._sg_avg * self._sg_nfft / self._fs_hz
        )
        self._clear_sg_selection()
        self._sg_image.set_data(db.T)
        self._sg_image.set_extent(
            [t0, t1, self._sg_fmin, self._sg_fmax]
        )
        self.sg_ax.set_xlim(t0, t1)
        self._sg_current_start = start_frame
        self._update_sg_time_label(start_frame)
        self._install_sg_patch()
        self.sg_canvas.draw_idle()
        if self._worker is None:
            self._set_led("PRÊT", C_ACCENT)

    def _on_sg_view(self) -> None:
        if (self._samples is None or self._sg_image is None):
            return
        try:
            cmap = self.sg_cmap_var.get()
            dynamic_range = int(self.sg_range_var.get())
        except ValueError:
            return
        self._sg_image.set_cmap(cmap)
        self._sg_image.set_clim(
            self._sg_vmax - dynamic_range, self._sg_vmax
        )
        lo_hz, hi_hz = self._sg_span()
        self.sg_ax.set_ylim(lo_hz / 1e6, hi_hz / 1e6)

        if self._sg_cbar is not None:
            try:
                self._sg_cbar.remove()
            except Exception:  # noqa: BLE001
                pass
        self._sg_cbar = self.sg_fig.colorbar(
            self._sg_image, ax=self.sg_ax, pad=0.01
        )
        self._style_colorbar(self._sg_cbar)
        self._update_sg_readouts()
        self.sg_canvas.draw_idle()

    def _update_sg_readouts(self) -> None:
        if self._samples is None or self._fs_hz is None:
            return
        try:
            nfft, _cols, _avg, _window, _det = self._sg_params()
        except ValueError:
            return
        lo_hz, hi_hz = self._sg_span()
        window_s = (
            self._sg_cols * self._sg_avg * self._sg_nfft / self._fs_hz
        )
        self.sg_ro["cf"].set(f"{self._center_hz / 1e6:.6f} MHz")
        self.sg_ro["span"].set(f"{(hi_hz - lo_hz) / 1e6:.6f} MHz")
        self.sg_ro["rbw"].set(format_rbw(self._fs_hz / nfft))
        self.sg_ro["nfft"].set(str(nfft))
        self.sg_ro["salves"].set(str(self._sg_cols))
        self.sg_ro["avgcol"].set(str(self._sg_avg))
        self.sg_ro["window"].set(format_window_seconds(window_s))

    # ------------------------------------------------------------------
    # Sélection spatio-temporelle et extraction
    # ------------------------------------------------------------------
    def _install_sg_patch(self) -> None:
        self._sg_patch = Rectangle(
            (0.0, 0.0), 0.0, 0.0,
            facecolor=(0.0, 0.9, 0.6, 0.08),
            edgecolor=C_TRACE2, linewidth=1.2, linestyle="--",
            visible=False, zorder=10,
        )
        self.sg_ax.add_patch(self._sg_patch)

    def _clear_sg_selection(self, install_patch: bool = False) -> None:
        if self._sg_patch is not None:
            try:
                self._sg_patch.remove()
            except Exception:  # noqa: BLE001
                pass
            self._sg_patch = None
        self._sg_sel_active = False
        self._sg_sel_start = None
        self._sg_sel_bounds = None
        if hasattr(self, "sg_selection_var"):
            self.sg_selection_var.set("SÉLECTION : —")
        if install_patch and self._sg_image is not None:
            self._install_sg_patch()

    def _on_sg_press(self, event) -> None:
        if (self._samples is None or self._sg_image is None
                or event.inaxes is not self.sg_ax):
            return
        if event.xdata is None or event.ydata is None:
            return
        if event.button == 1:
            x_lo, x_hi = self.sg_ax.get_xlim()
            y_lo, y_hi = self.sg_ax.get_ylim()
            x = min(max(float(event.xdata), min(x_lo, x_hi)),
                    max(x_lo, x_hi))
            y = min(max(float(event.ydata), min(y_lo, y_hi)),
                    max(y_lo, y_hi))
            self._sg_sel_active = True
            self._sg_sel_start = (x, y)
            self._sg_sel_bounds = None
            if self._sg_patch is None:
                self._install_sg_patch()
            if self._sg_patch is not None:
                self._sg_patch.set_visible(False)
            self.sg_selection_var.set("SÉLECTION EN COURS…")
            self.sg_canvas.draw_idle()
        elif event.button == 3:
            if (self._sg_sel_bounds is not None
                    and self._inside_sg_selection(
                        event.xdata, event.ydata
                    )):
                self._open_extract_dialog()
            else:
                self.status_var.set(
                    "Clic droit dans le rectangle de sélection "
                    "pour extraire."
                )

    def _on_sg_motion(self, event) -> None:
        if (not self._sg_sel_active
                or self._sg_sel_start is None
                or event.inaxes is not self.sg_ax):
            return
        if event.xdata is None or event.ydata is None:
            return
        x_lo, x_hi = self.sg_ax.get_xlim()
        y_lo, y_hi = self.sg_ax.get_ylim()
        x = min(max(float(event.xdata), min(x_lo, x_hi)),
                max(x_lo, x_hi))
        y = min(max(float(event.ydata), min(y_lo, y_hi)),
                max(y_lo, y_hi))
        x0, y0 = self._sg_sel_start
        t0, t1 = sorted((x0, x))
        f0, f1 = sorted((y0, y))
        self._sg_sel_bounds = (t0, t1, f0, f1)
        if self._sg_patch is None:
            self._install_sg_patch()
        if self._sg_patch is not None:
            self._sg_patch.set_xy((t0, f0))
            self._sg_patch.set_width(t1 - t0)
            self._sg_patch.set_height(f1 - f0)
            self._sg_patch.set_visible(True)
        self._update_sg_selection_label()
        self.sg_canvas.draw_idle()

    def _on_sg_release(self, event) -> None:
        if event.button != 1 or not self._sg_sel_active:
            return
        self._sg_sel_active = False
        bounds = self._sg_sel_bounds
        if bounds is None:
            self._clear_sg_selection(install_patch=True)
            self.status_var.set("Sélection annulée.")
            self.sg_canvas.draw_idle()
            return

        t0, t1, f0, f1 = bounds
        fs_hz = self._fs_hz or 1.0
        min_time = 64.0 / fs_hz
        min_bw = max(
            100.0, fs_hz / max(self._sg_nfft, 1)
        ) / 1e6
        if (t1 - t0) < min_time or (f1 - f0) < min_bw:
            self._clear_sg_selection(install_patch=True)
            self.status_var.set("Sélection trop petite.")
            self.sg_canvas.draw_idle()
            return

        self._update_sg_selection_label()
        self.status_var.set(
            "Sélection prête : clic droit dans le rectangle "
            "pour extraire."
        )
        self.sg_canvas.draw_idle()

    def _inside_sg_selection(self, x: float, y: float) -> bool:
        bounds = self._sg_sel_bounds
        return (
            bounds is not None
            and bounds[0] <= x <= bounds[1]
            and bounds[2] <= y <= bounds[3]
        )

    def _update_sg_selection_label(self) -> None:
        bounds = self._sg_sel_bounds
        if bounds is None:
            self.sg_selection_var.set("SÉLECTION : —")
            return
        t0, t1, f0, f1 = bounds
        self.sg_selection_var.set(
            f"SÉLECTION  {t0:.6f} – {t1:.6f} s   ·   "
            f"{f0:.6f} – {f1:.6f} MHz"
        )

    def _build_extract_plan(self, bounds) -> dict:
        if (self._samples is None or self._fs_hz is None
                or self._current_path is None):
            raise ValueError("Aucune acquisition chargée.")
        if self._sg_nfft <= 0:
            raise ValueError("Spectrogramme non initialisé.")

        t0, t1, f0_mhz, f1_mhz = bounds
        fs_in = float(self._fs_hz)
        n_total = int(self._samples.size // 2)
        t0 = max(0.0, min(float(t0), self._duration))
        t1 = max(0.0, min(float(t1), self._duration))
        if t1 <= t0:
            raise ValueError("Plage temporelle invalide.")

        i0 = int(round(t0 * fs_in))
        i1 = int(round(t1 * fs_in))
        i0 = min(max(i0, 0), n_total)
        i1 = min(max(i1, 0), n_total)
        n_in = i1 - i0
        if n_in < 64:
            raise ValueError(
                "Segment temporel trop court (minimum 64 échantillons)."
            )

        f_lo = min(f0_mhz, f1_mhz) * 1e6
        f_hi = max(f0_mhz, f1_mhz) * 1e6
        full_lo = self._center_hz - fs_in / 2.0
        full_hi = self._center_hz + fs_in / 2.0
        f_lo = max(f_lo, full_lo)
        f_hi = min(f_hi, full_hi)
        bandwidth = f_hi - f_lo
        min_bw = max(100.0, fs_in / max(self._sg_nfft, 1))
        if bandwidth < min_bw:
            raise ValueError(
                f"Bande sélectionnée trop étroite "
                f"(minimum {format_rbw(min_bw)})."
            )

        fc = (f_lo + f_hi) / 2.0 - self._center_hz
        guard = 1.10
        decimation = max(
            1, int(math.floor(fs_in / (bandwidth * guard)))
        )
        fs_out = fs_in / decimation
        n_out = (n_in + decimation - 1) // decimation
        if n_out < 16:
            raise ValueError(
                "Durée trop courte pour la décimation automatique : "
                "sélectionnez un segment plus long ou une bande "
                "plus large."
            )

        pad = min(65536, max(1024, n_in // 8))
        start = max(0, i0 - pad)
        stop = min(n_total, i1 + pad)
        n_seg = stop - start
        if n_seg < 1 or bandwidth < fs_in / n_seg:
            raise ValueError(
                "Bande trop étroite pour la durée sélectionnée."
            )

        f_center_abs = self._center_hz + fc
        source = self._current_path
        default_dir = source.parent / "extracts"
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        default_name = (
            f"extract_{f_center_abs / 1e6:.3f}MHz_"
            f"{bandwidth / 1e3:.1f}kHz_{stamp}"
        )

        return {
            "t0": t0,
            "t1": t1,
            "f_lo": f_lo,
            "f_hi": f_hi,
            "bandwidth": bandwidth,
            "fc": fc,
            "f_center_abs": f_center_abs,
            "i0": i0,
            "i1": i1,
            "n_in": n_in,
            "decimation": decimation,
            "fs_out": fs_out,
            "n_out": n_out,
            "pad": pad,
            "start": start,
            "stop": stop,
            "n_seg": n_seg,
            "guard": guard,
            "samples": self._samples,
            "fs_in": fs_in,
            "center_in": self._center_hz,
            "source_path": source,
            "source_metadata": dict(self._metadata),
            "source_format": iq_format.normalize_format(
                self._sample_format
            ),
            "default_sample_format": iq_format.normalize_format(
                self._sample_format
            ),
            "default_dir": default_dir,
            "default_name": default_name,
        }

    def _open_extract_dialog(self) -> None:
        if self._samples is None or self._sg_sel_bounds is None:
            return
        if (self._extract_thread is not None
                and self._extract_thread.is_alive()):
            messagebox.showinfo(
                "Extraction", "Une extraction est déjà en cours."
            )
            return
        try:
            plan = self._build_extract_plan(self._sg_sel_bounds)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Extraction", str(exc))
            return
        ExtractDialog(self, plan)

    def _start_extraction(self, plan: dict) -> None:
        if (self._extract_thread is not None
                and self._extract_thread.is_alive()):
            messagebox.showinfo(
                "Extraction", "Une extraction est déjà en cours."
            )
            return
        out_path = Path(plan["out_path"])
        self._extract_thread = threading.Thread(
            target=self._extract_worker, args=(plan,), daemon=True
        )
        self._extract_thread.start()
        if self._worker is None:
            self._set_led("EXTRACTION", C_WARN)
        self.status_var.set(
            f"Extraction en cours : {out_path.name}…"
        )

    def _extract_worker(self, plan: dict) -> None:
        out_path = Path(plan["out_path"])
        json_path = Path(plan["json_path"])
        tmp_iq = out_path.with_name(out_path.name + ".part")
        tmp_json = json_path.with_name(json_path.name + ".part")

        try:
            samples = plan["samples"]
            fs_in = float(plan["fs_in"])
            start = int(plan["start"])
            stop = int(plan["stop"])
            i0 = int(plan["i0"])
            n_in = int(plan["n_in"])
            bandwidth = float(plan["bandwidth"])
            decimation = int(plan["decimation"])
            fs_out = float(plan["fs_out"])
            source_format = iq_format.normalize_format(
                plan.get("source_format", iq_format.FORMAT_INT16)
            )
            output_format = iq_format.normalize_format(
                plan.get("sample_format", iq_format.FORMAT_INT16)
            )

            raw = np.asarray(samples[2 * start:2 * stop])
            iq = (
                raw[0::2].astype(np.float64)
                + 1j * raw[1::2].astype(np.float64)
            )
            if not iq_format.is_float_format(source_format):
                iq *= 1.0 / 32768.0
            n_abs = np.arange(start, stop, dtype=np.float64)
            iq *= np.exp(
                -2j * np.pi * float(plan["fc"]) * n_abs / fs_in
            )

            n_fft = iq.size
            spectrum = np.fft.fft(iq)
            freqs = np.fft.fftfreq(n_fft, d=1.0 / fs_in)
            abs_freqs = np.abs(freqs)
            pass_edge = bandwidth / 2.0
            stop_edge = fs_out / 2.0

            if stop_edge > pass_edge + 1e-9:
                ratio = (
                    (abs_freqs - pass_edge)
                    / (stop_edge - pass_edge)
                )
                ratio = np.clip(ratio, 0.0, 1.0)
                mask = np.where(
                    abs_freqs <= pass_edge, 1.0,
                    np.where(
                        abs_freqs >= stop_edge, 0.0,
                        0.5 * (1.0 + np.cos(np.pi * ratio)),
                    ),
                )
            else:
                mask = np.ones(n_fft, dtype=np.float64)

            spectrum *= mask
            filtered = np.fft.ifft(spectrum)
            offset = i0 - start
            filtered = filtered[offset:offset + n_in]
            out = filtered[::decimation]
            output_is_float = iq_format.is_float_format(output_format)

            if output_is_float:
                interleaved = np.empty(2 * out.size, dtype="<f4")
                interleaved[0::2] = out.real.astype("<f4")
                interleaved[1::2] = out.imag.astype("<f4")
            else:
                real = np.clip(
                    np.rint(out.real * 32767.0), -32768, 32767
                ).astype("<i2")
                imag = np.clip(
                    np.rint(out.imag * 32767.0), -32768, 32767
                ).astype("<i2")
                interleaved = np.empty(2 * out.size, dtype="<i2")
                interleaved[0::2] = real
                interleaved[1::2] = imag

            out_path.parent.mkdir(parents=True, exist_ok=True)
            interleaved.tofile(str(tmp_iq))
            os.replace(tmp_iq, out_path)

            source = plan.get("source_metadata", {})
            extraction = {
                "source_file": plan["source_path"].name,
                "source_path": str(plan["source_path"]),
                "source_center_frequency_hz": plan["center_in"],
                "source_sample_rate_hz": fs_in,
                "requested_time_start_s": plan["t0"],
                "requested_time_stop_s": plan["t1"],
                "actual_time_start_s": i0 / fs_in,
                "actual_time_stop_s": plan["i1"] / fs_in,
                "frequency_low_hz": plan["f_lo"],
                "frequency_high_hz": plan["f_hi"],
                "selected_bandwidth_hz": bandwidth,
                "selected_center_frequency_hz": plan["f_center_abs"],
                "decimation_factor": decimation,
                "decimation_guard": plan["guard"],
                "output_sample_rate_hz": fs_out,
                "output_samples": int(out.size),
                "output_format": output_format,
                "output_duration_s": out.size / fs_out,
                "filter": "FFT raised-cosine band-pass",
                "passband_edge_hz": pass_edge,
                "stopband_edge_hz": stop_edge,
                "start_sample": i0,
                "stop_sample": plan["i1"],
                "pad_samples": plan["pad"],
            }

            output_full_scale = iq_format.full_scale(output_format)
            descriptor = {
                "descriptor": "acquisition",
                "version": "1.0",
                "f0_hz": plan["f_center_abs"],
                "sample_rate_hz": fs_out,
                "format": output_format,
                "signal_file": out_path.name,
                "bandwidth_hz": bandwidth,
                "source": "hackrf_extract",
                "scale": output_full_scale,
                "full_scale": output_full_scale,
                "n_samples": int(out.size),
                "complete": True,
                "created_utc": datetime.now(
                    timezone.utc
                ).isoformat(timespec="seconds"),
                "iq_file": out_path.name,
                "sample_format": output_format,
                "center_frequency_hz": plan["f_center_abs"],
                "channel_order": ["I", "Q"],
                "bytes_per_complex_sample": (
                    iq_format.bytes_per_complex_sample(output_format)
                ),
                "sample_scaling": (
                    "float32 normalisé"
                    if output_is_float
                    else "int16 = round(float × 32767)"
                ),
                "extraction": extraction,
            }
            for key in (
                "lna_gain_db", "vga_gain_db", "rf_amp_enabled",
                "estimated_total_rx_gain_db",
                "baseband_filter_bandwidth_hz",
            ):
                if key in source:
                    descriptor[key] = source[key]

            with open(tmp_json, "w", encoding="utf-8") as stream:
                json.dump(
                    descriptor, stream, indent=2, ensure_ascii=False
                )
                stream.write("\n")
            os.replace(tmp_json, json_path)

            self._queue.put(("extract_done", {
                "error": None,
                "iq_path": str(out_path),
                "json_path": str(json_path),
                "n_samples": int(out.size),
            }))
        except Exception as exc:  # noqa: BLE001
            for temporary in (tmp_iq, tmp_json):
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass
            self._queue.put(("extract_done", {
                "error": str(exc),
                "iq_path": str(out_path),
                "json_path": str(json_path),
            }))

    def _handle_extract_done(self, result: dict) -> None:
        self._extract_thread = None
        if result.get("error") is not None:
            self.status_var.set("Extraction en échec.")
            if self._worker is None:
                self._set_led("ERREUR", C_ERR)
            messagebox.showerror("Extraction", result["error"])
            return

        self.status_var.set(
            f"Extrait enregistré : {result['json_path']}"
        )
        if self._worker is None:
            self._set_led("PRÊT", C_ACCENT)
        if messagebox.askyesno(
            "Extraction terminée",
            f"Extrait enregistré :\n{result['iq_path']}\n\n"
            "Charger l'extrait dans l'interface ?",
        ):
            self._load_capture_path(Path(result["json_path"]))

    # ------------------------------------------------------------------
    # Live signal : configuration, source et boucle d'affichage
    # ------------------------------------------------------------------
    def _live_fs_hz(self) -> float:
        if self._live_actual_fs is not None:
            return float(self._live_actual_fs)
        try:
            return parse_float(self.fs_var.get())
        except (TypeError, ValueError):
            return DEFAULT_FS_HZ

    def _live_freq_hz(self) -> float:
        if self._live_actual_freq is not None:
            return float(self._live_actual_freq)
        try:
            return parse_float(self.freq_var.get())
        except (TypeError, ValueError):
            return DEFAULT_FREQ_HZ

    def _update_live_sg_extent(self) -> None:
        if not hasattr(self, "_live_sg_image"):
            return
        try:
            cols = max(1, int(self.live_sg_cols_var.get()))
        except (TypeError, ValueError):
            return
        fs_hz = self._live_fs_hz()
        center_hz = self._live_freq_hz()
        if not math.isfinite(fs_hz) or fs_hz <= 0:
            fs_hz = DEFAULT_FS_HZ
        f_lo = (center_hz - fs_hz / 2.0) / 1e6
        f_hi = (center_hz + fs_hz / 2.0) / 1e6
        span_s = max(cols - 1, 1) / LIVE_UPDATE_HZ
        self._live_sg_image.set_extent((f_lo, f_hi, -span_s, 0.0))
        self.live_sg_ax.set_xlim(f_lo, f_hi)
        self.live_sg_ax.set_ylim(-span_s, 0.0)
        # Axe des fréquences partagé avec le spectre.
        self.live_spec_ax.set_xlim(f_lo, f_hi)

    def _update_live_readouts(self) -> None:
        if not hasattr(self, "live_ro"):
            return
        digitizer = self.digitizer_var.get()
        self.live_ro["digitizer"].set(digitizer)

        try:
            center_hz = self._live_freq_hz()
            fs_hz = self._live_fs_hz()
            self.live_ro["cf"].set(f"{center_hz / 1e6:.6f} MHz")
            self.live_ro["span"].set(f"{fs_hz / 1e6:.6f} MHz")
        except (TypeError, ValueError):
            self.live_ro["cf"].set("—")
            self.live_ro["span"].set("—")

        gain = self._live_actual_gain
        if gain is None:
            if digitizer == DIGITIZER_USRP:
                try:
                    gain = float(parse_float(self.usrp_gain_var.get()))
                except (TypeError, ValueError):
                    gain = None
            elif digitizer == DIGITIZER_RTL:
                text = self.rtl_gain_var.get().strip()
                if text.upper() == "AUTO":
                    gain = "AUTO"
                else:
                    try:
                        gain = float(parse_float(text))
                    except (TypeError, ValueError):
                        gain = None
            else:
                try:
                    gain = (
                        int(self.lna_var.get())
                        + int(self.gain_var.get())
                        + (11 if bool(self.amp_var.get()) else 0)
                    )
                except (TypeError, ValueError):
                    gain = None
        if isinstance(gain, str):
            self.live_ro["gain"].set(gain)
        elif gain is None:
            self.live_ro["gain"].set("—")
        else:
            self.live_ro["gain"].set(f"{float(gain):g} dB")

        if self._live_running:
            state = "LIVE"
        elif self._live_starting:
            state = "OUVERTURE…"
        else:
            state = "ARRÊTÉ"
        self.live_ro["state"].set(state)
        self.live_ro["rate"].set(f"{LIVE_UPDATE_HZ:g} Hz")

    def _on_live_spec_settings(self) -> None:
        if self._live_running:
            try:
                avg = max(1, int(self.live_spec_avg_var.get()))
            except (TypeError, ValueError):
                avg = DEFAULT_LIVE_SPEC_AVG
            self._live_spec_power = deque(maxlen=avg)
        self._update_live_readouts()

    def _on_live_sg_settings(self) -> None:
        try:
            nfft = max(2, int(self.live_sg_nfft_var.get()))
            cols = max(1, int(self.live_sg_cols_var.get()))
        except (TypeError, ValueError):
            return
        if (self._live_sg_data is None
                or self._live_sg_data.shape != (nfft, cols)):
            self._live_sg_data = np.full((nfft, cols), -200.0)
            self._live_sg_count = 0
            self._live_sg_image.set_data(self._live_sg_data.T)
        self._live_sg_image.set_cmap(self.live_sg_cmap_var.get())
        self._live_vmax = None
        self._update_live_sg_extent()
        self._update_live_readouts()

    def _build_live_config(self) -> live_capture.LiveConfig:
        digitizer = self.digitizer_var.get()
        try:
            if digitizer == DIGITIZER_USRP:
                freq_hz = usrp_capture.validate_frequency(
                    parse_float(self.freq_var.get())
                )
                fs_hz = usrp_capture.validate_sample_rate(
                    parse_float(self.fs_var.get())
                )
                gain_db = usrp_capture.validate_gain(
                    parse_float(self.usrp_gain_var.get())
                )
                device_args = self.device_var.get().strip()
                if not device_args or device_args.isdigit():
                    device_args = usrp_capture.DEFAULT_DEVICE_ARGS
                return live_capture.LiveConfig(
                    digitizer=digitizer,
                    freq_hz=freq_hz,
                    fs_hz=fs_hz,
                    usrp_gain_db=gain_db,
                    device_args=device_args,
                )

            if digitizer == DIGITIZER_RTL:
                freq_hz = rtlsdr_capture.validate_frequency(
                    parse_float(self.freq_var.get())
                )
                fs_hz = rtlsdr_capture.validate_sample_rate(
                    parse_float(self.fs_var.get())
                )
                gain_text = self.rtl_gain_var.get().strip()
                if gain_text.upper() == "AUTO":
                    gain_db = None
                else:
                    gain_db = rtlsdr_capture.validate_gain(
                        parse_float(gain_text)
                    )
                ppm = rtlsdr_capture.validate_ppm(
                    parse_float(self.rtl_ppm_var.get())
                )
                device_index = int(self.device_var.get())
                if device_index < 0:
                    raise ValueError(
                        "l'index du RTL-SDR doit être positif."
                    )
                return live_capture.LiveConfig(
                    digitizer=digitizer,
                    freq_hz=freq_hz,
                    fs_hz=fs_hz,
                    rtl_gain_db=gain_db,
                    rtl_ppm=ppm,
                    rtl_bias_tee=bool(self.rtl_bias_var.get()),
                    rtl_device_index=device_index,
                )

            freq_hz = capture.validate_frequency(
                parse_float(self.freq_var.get())
            )
            fs_hz = capture.validate_sample_rate(
                parse_float(self.fs_var.get())
            )
            lna_gain = capture.validate_gain(
                "gain LNA", int(self.lna_var.get()),
                capture.LNA_GAINS_DB,
            )
            vga_gain = capture.validate_gain(
                "gain VGA", int(self.gain_var.get()),
                capture.VGA_GAINS_DB,
            )
            device_index = int(self.device_var.get())
            if device_index < 0:
                raise ValueError("l'index du HackRF doit être positif.")
            return live_capture.LiveConfig(
                digitizer=digitizer,
                freq_hz=freq_hz,
                fs_hz=fs_hz,
                lna_gain_db=lna_gain,
                vga_gain_db=vga_gain,
                amp_enabled=bool(self.amp_var.get()),
                device_index=device_index,
            )
        except ValueError as exc:
            if isinstance(exc, capture.ConfigError):
                raise
            raise capture.ConfigError(str(exc)) from exc

    def _toggle_live(self) -> None:
        if (self._live_source is not None or self._live_running
                or self._live_starting):
            self._stop_live()
        else:
            self._start_live()

    def _start_live(self) -> None:
        if (self._live_source is not None or self._live_running
                or self._live_starting):
            return
        if self._worker is not None:
            messagebox.showinfo(
                "Live signal",
                "Une acquisition fichier est en cours.\n"
                "Attendez sa fin ou arrêtez-la avant de démarrer le live.",
            )
            return
        try:
            cfg = self._build_live_config()
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Paramètres live invalides", str(exc))
            self.live_status_var.set("Paramètres invalides.")
            self._set_led("ERREUR", C_ERR)
            return

        self._live_token += 1
        token = self._live_token
        self._live_config = cfg
        self._live_buffer = live_capture.LiveSampleBuffer(LIVE_MAX_SAMPLES)
        self._live_actual_fs = None
        self._live_actual_freq = None
        self._live_actual_gain = None
        self._live_vmax = None
        self._live_spec_ref = None
        try:
            avg = max(1, int(self.live_spec_avg_var.get()))
        except (TypeError, ValueError):
            avg = DEFAULT_LIVE_SPEC_AVG
        self._live_spec_power = deque(maxlen=avg)
        try:
            sg_nfft = max(2, int(self.live_sg_nfft_var.get()))
            sg_cols = max(1, int(self.live_sg_cols_var.get()))
        except (TypeError, ValueError):
            sg_nfft, sg_cols = (
                DEFAULT_LIVE_SG_NFFT, DEFAULT_LIVE_SG_COLS
            )
        self._live_sg_data = np.full((sg_nfft, sg_cols), -200.0)
        self._live_sg_count = 0
        self._live_sg_image.set_data(self._live_sg_data)
        self._live_sg_image.set_cmap(self.live_sg_cmap_var.get())
        self._update_live_sg_extent()

        self._live_starting = True
        self._live_running = False
        self._live_button.configure(
            text="INITIALISATION…", state="disabled",
            bg=C_PANEL2, fg=C_MUTED,
        )
        self.live_status_var.set(f"Ouverture de {cfg.digitizer}…")
        self.status_var.set(f"Live signal : ouverture de {cfg.digitizer}…")
        self._set_led("LIVE…", C_WARN)
        self._update_live_readouts()

        def on_block(block: np.ndarray) -> None:
            if self._live_buffer is not None:
                self._live_buffer.push(block)

        def on_error(message: str) -> None:
            self._queue.put(
                ("live_error", message, "runtime", token)
            )

        source = live_capture.LiveAcquisition(cfg, on_block, on_error)
        self._live_source = source
        self._live_start_thread = threading.Thread(
            target=self._live_start_worker,
            args=(source, token),
            daemon=True,
        )
        self._live_start_thread.start()

    def _live_start_worker(
        self,
        source: live_capture.LiveAcquisition,
        token: int,
    ) -> None:
        try:
            info = source.start()
        except Exception as exc:  # noqa: BLE001
            self._queue.put(("live_error", str(exc), "start", token))
            return
        if token != self._live_token or self._live_source is not source:
            # L'utilisateur a arrêté le live pendant l'ouverture.
            try:
                source.stop()
            except Exception:  # noqa: BLE001
                pass
            return
        self._queue.put(("live_ready", info, token))

    def _handle_live_ready(self, info: dict, token: int) -> None:
        if token != self._live_token or self._live_source is None:
            return
        self._live_start_thread = None
        self._live_starting = False
        self._live_running = True
        try:
            self._live_actual_fs = float(
                info.get("actual_fs") or self._live_config.fs_hz
            )
            self._live_actual_freq = float(
                info.get("actual_freq") or self._live_config.freq_hz
            )
        except (TypeError, ValueError):
            self._live_actual_fs = float(self._live_config.fs_hz)
            self._live_actual_freq = float(self._live_config.freq_hz)
        self._live_actual_gain = info.get("actual_gain")
        self._live_spec_ref = None
        self._live_vmax = None
        self._live_sg_count = 0
        self._update_live_sg_extent()
        self._live_button.configure(
            text="ARRÊTER", state="normal",
            bg="#5a1f24", fg="#ffd7d7",
            activebackground=C_ERR, activeforeground="#ffd7d7",
        )
        fs_mhz = self._live_actual_fs / 1e6
        cf_mhz = self._live_actual_freq / 1e6
        self.live_status_var.set(
            f"Flux actif — {cf_mhz:.6f} MHz, "
            f"{fs_mhz:.6f} Méch/s."
        )
        self.status_var.set(
            f"Live signal actif : {self._live_config.digitizer} à "
            f"{cf_mhz:.6f} MHz, {fs_mhz:.6f} Méch/s."
        )
        self._set_led("LIVE", C_ACCENT)
        self._update_live_readouts()
        self._live_tick()

    def _handle_live_error(
        self,
        message: str,
        phase: str = "runtime",
        token: Optional[int] = None,
    ) -> None:
        if token is not None and token != self._live_token:
            return
        self._stop_live(silent=True)
        self.live_status_var.set(f"Erreur : {message}")
        self.status_var.set(f"Live signal — erreur : {message}")
        self._set_led("ERREUR", C_ERR)
        if phase == "start":
            messagebox.showerror("Live signal", message)
        else:
            messagebox.showwarning(
                "Live signal", f"Flux interrompu :\n{message}"
            )

    def _stop_live(self, silent: bool = False) -> None:
        was_active = (
            self._live_source is not None
            or self._live_running
            or self._live_starting
        )
        self._live_token += 1
        self._live_running = False
        self._live_starting = False
        if self._live_job is not None:
            try:
                self.after_cancel(self._live_job)
            except Exception:  # noqa: BLE001
                pass
            self._live_job = None

        source = self._live_source
        self._live_source = None
        if source is not None:
            try:
                source.stop()
            except Exception as exc:  # noqa: BLE001
                if not silent:
                    self.status_var.set(f"Arrêt du live : {exc}")

        self._live_buffer = None
        self._live_config = None
        self._live_actual_fs = None
        self._live_actual_freq = None
        self._live_actual_gain = None
        self._live_spec_ref = None
        self._live_vmax = None
        try:
            avg = max(1, int(self.live_spec_avg_var.get()))
        except (TypeError, ValueError):
            avg = DEFAULT_LIVE_SPEC_AVG
        self._live_spec_power = deque(maxlen=avg)

        if hasattr(self, "_live_button"):
            self._live_button.configure(
                text="DÉMARRER", state="normal",
                bg=C_ACCENT_DIM, fg="#001b12",
                activebackground=C_ACCENT, activeforeground="#001b12",
            )
        if hasattr(self, "live_status_var"):
            self.live_status_var.set("Arrêté.")
        self._update_live_readouts()
        if not silent:
            self._set_led("PRÊT", C_ACCENT)
            if was_active:
                self.status_var.set("Live signal arrêté.")

    def _live_tick(self) -> None:
        self._live_job = None
        if not self._live_running or self._live_buffer is None:
            return
        try:
            spec_nfft, spec_avg, spec_window = (
                max(2, int(self.live_spec_nfft_var.get())),
                max(1, int(self.live_spec_avg_var.get())),
                self.live_spec_window_var.get(),
            )
            sg_nfft, sg_cols, sg_window, sg_range, sg_cmap = (
                max(2, int(self.live_sg_nfft_var.get())),
                max(1, int(self.live_sg_cols_var.get())),
                self.live_sg_window_var.get(),
                max(10, int(self.live_sg_range_var.get())),
                self.live_sg_cmap_var.get(),
            )
        except (TypeError, ValueError):
            self._live_job = self.after(LIVE_UPDATE_MS, self._live_tick)
            return

        max_nfft = max(spec_nfft, sg_nfft)
        block, total = self._live_buffer.latest(max_nfft)
        if total < max_nfft:
            self._live_job = self.after(LIVE_UPDATE_MS, self._live_tick)
            return

        fs_hz = float(self._live_actual_fs or DEFAULT_FS_HZ)
        center_hz = float(self._live_actual_freq or DEFAULT_FREQ_HZ)
        if not math.isfinite(fs_hz) or fs_hz <= 0:
            fs_hz = DEFAULT_FS_HZ

        try:
            # Spectre moyenné : une FFT par mise à jour, moyenne glissante.
            spec_block = block[-spec_nfft:]
            spec_win = make_window(spec_window, spec_nfft)
            spec_gain = float(spec_win.sum()) ** 2
            spectrum = np.fft.fftshift(
                np.fft.fft(
                    spec_block.astype(np.complex128, copy=False) * spec_win
                )
            )
            power = (
                spectrum.real ** 2 + spectrum.imag ** 2
            ) / spec_gain
            if self._live_spec_power.maxlen != spec_avg:
                self._live_spec_power = deque(
                    self._live_spec_power, maxlen=spec_avg
                )
            self._live_spec_power.append(power)
            avg_power = np.mean(
                np.asarray(self._live_spec_power), axis=0
            )
            db = 10.0 * np.log10(avg_power + viewer.DB_FLOOR)
            freqs = viewer.frequency_axis_mhz(
                fs_hz, spec_nfft, center_hz
            )
            self._live_spec_line.set_data(freqs, db)
            f_left = (center_hz - fs_hz / 2.0) / 1e6
            f_right = (center_hz + fs_hz / 2.0) / 1e6
            self.live_spec_ax.set_xlim(f_left, f_right)

            peak = float(np.max(db))
            target_ref = math.ceil((peak + 5.0) / 10.0) * 10.0
            target_ref = max(min(target_ref, 10.0), -200.0)
            if self._live_spec_ref is None:
                self._live_spec_ref = target_ref
            elif target_ref > self._live_spec_ref:
                self._live_spec_ref = target_ref
            else:
                self._live_spec_ref = max(
                    target_ref, self._live_spec_ref - 1.0
                )
            ref = self._live_spec_ref
            self.live_spec_ax.set_ylim(
                ref - LIVE_SPEC_DB_RANGE, ref
            )
            ticks = [
                ref - i * 10
                for i in range(LIVE_SPEC_DB_RANGE // 10 + 1)
            ]
            self.live_spec_ax.set_yticks(ticks)
            self.live_spec_ax.set_yticklabels(
                [f"{tick:g}" for tick in ticks]
            )
            self._update_live_marker(freqs, db)

            # Spectrogramme : une colonne par mise à jour, défilement.
            sg_block = block[-sg_nfft:]
            sg_win = make_window(sg_window, sg_nfft)
            sg_gain = float(sg_win.sum()) ** 2
            sg_spectrum = np.fft.fftshift(
                np.fft.fft(
                    sg_block.astype(np.complex128, copy=False) * sg_win
                )
            )
            sg_power = (
                sg_spectrum.real ** 2 + sg_spectrum.imag ** 2
            ) / sg_gain
            sg_db = 10.0 * np.log10(sg_power + viewer.DB_FLOOR)

            if (self._live_sg_data is None
                    or self._live_sg_data.shape != (sg_nfft, sg_cols)):
                self._live_sg_data = np.full(
                    (sg_nfft, sg_cols), -200.0
                )
                self._live_sg_count = 0
                self._live_vmax = None
                self._live_sg_image.set_data(self._live_sg_data.T)

            if self._live_sg_count == 0:
                self._live_sg_data[:, -1] = sg_db
            else:
                self._live_sg_data[:, :-1] = self._live_sg_data[:, 1:]
                self._live_sg_data[:, -1] = sg_db
            self._live_sg_count = min(
                self._live_sg_count + 1, sg_cols
            )

            # Pendant le remplissage initial, n'affiche que les colonnes
            # réellement acquises : l'axe temps grandit jusqu'à la durée
            # maximale, puis l'image défile verticalement.
            count = self._live_sg_count
            view = self._live_sg_data[:, sg_cols - count:]
            self._live_sg_image.set_data(view.T)
            self._live_sg_image.set_cmap(sg_cmap)

            f_lo = (center_hz - fs_hz / 2.0) / 1e6
            f_hi = (center_hz + fs_hz / 2.0) / 1e6
            span_s = max(count - 1, 1) / LIVE_UPDATE_HZ
            self._live_sg_image.set_extent(
                (f_lo, f_hi, -span_s, 0.0)
            )
            self.live_sg_ax.set_xlim(f_lo, f_hi)
            self.live_sg_ax.set_ylim(-span_s, 0.0)

            top = float(np.max(view))
            target_vmax = math.ceil((top + 2.0) / 5.0) * 5.0
            if self._live_vmax is None:
                self._live_vmax = target_vmax
            elif target_vmax > self._live_vmax:
                self._live_vmax = target_vmax
            else:
                self._live_vmax = max(
                    target_vmax, self._live_vmax - 1.0
                )
            self._live_sg_image.set_clim(
                self._live_vmax - float(sg_range),
                self._live_vmax,
            )

            # Ne redessine que lorsque l'onglet est visible : le calcul
            # continue en arrière-plan, mais le rendu Matplotlib ne vole
            # pas le GIL au thread de réception quand on regarde ailleurs.
            try:
                visible = self.notebook.select() == str(self._live_tab)
            except Exception:  # noqa: BLE001
                visible = True
            if visible:
                self.live_canvas.draw_idle()
            self._update_live_readouts()
        except Exception as exc:  # noqa: BLE001
            self._handle_live_error(f"calcul live : {exc}")
            return

        self._live_job = self.after(LIVE_UPDATE_MS, self._live_tick)

    def _update_live_marker(
        self, freqs: np.ndarray, db: np.ndarray
    ) -> None:
        x_lo, x_hi = self.live_spec_ax.get_xlim()
        mask = (freqs >= x_lo) & (freqs <= x_hi)
        if not np.any(mask):
            self._live_peak_line.set_visible(False)
            self._live_peak_dot.set_visible(False)
            self._live_peak_text.set_visible(False)
            return
        indices = np.flatnonzero(mask)
        index = int(indices[int(np.argmax(db[mask]))])
        freq = float(freqs[index])
        level = float(db[index])
        self._live_peak_line.set_xdata([freq, freq])
        self._live_peak_line.set_visible(True)
        self._live_peak_dot.set_data([freq], [level])
        self._live_peak_dot.set_visible(True)
        self._live_peak_text.set_text(
            f"PIC {freq:.6f} MHz   {level:+.1f} dBFS"
        )
        self._live_peak_text.set_visible(True)

    # ------------------------------------------------------------------
    # Fermeture
    # ------------------------------------------------------------------
    def _cancel_jobs(self) -> None:
        for attr in ("_spec_job", "_sg_job"):
            job = getattr(self, attr, None)
            if job is not None:
                try:
                    self.after_cancel(job)
                except Exception:  # noqa: BLE001
                    pass
                setattr(self, attr, None)

    def _on_close(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            if not messagebox.askyesno(
                "Quitter",
                "Une acquisition est en cours.\n"
                "L'arrêter et quitter l'application ?",
            ):
                return
            self._stop_event.set()
            self._worker.join(timeout=5.0)
        if (self._live_source is not None or self._live_running
                or self._live_starting):
            self._stop_live(silent=True)
        self._cancel_jobs()
        self._closing = True
        self.destroy()


class ExtractDialog(tk.Toplevel):
    """Fenêtre de nommage et de validation d'un extrait spatio-temporel."""

    def __init__(self, app: DigitizerGUI, plan: dict) -> None:
        super().__init__(app)
        self.app = app
        self.plan = plan
        self.title("Extraire un segment IQ")
        self.configure(bg=C_BG)
        self.transient(app)
        self.resizable(False, False)
        self.protocol("WM_DELETE_WINDOW", self._cancel)

        tk.Label(
            self, text="EXTRAIRE UN SEGMENT IQ", bg=C_BG, fg=C_ACCENT,
            font=(MONO, 13, "bold"),
        ).pack(anchor="w", padx=16, pady=(14, 8))

        info = tk.Frame(
            self, bg=C_PANEL, bd=0,
            highlightbackground=C_BORDER, highlightthickness=1,
        )
        info.pack(fill="x", padx=16, pady=(0, 10))
        info.columnconfigure(1, weight=1)

        def add_info(row: int, title: str, value: str) -> None:
            tk.Label(
                info, text=title, bg=C_PANEL, fg=C_MUTED,
                font=(MONO, 7, "bold"), anchor="w",
            ).grid(row=row, column=0, sticky="nw", padx=(10, 14), pady=3)
            tk.Label(
                info, text=value, bg=C_PANEL, fg=C_FG,
                font=(MONO, 8), anchor="w", justify="left",
                wraplength=520,
            ).grid(row=row, column=1, sticky="w", padx=(0, 10), pady=3)

        add_info(
            0, "TEMPS",
            f"{plan['t0']:.6f} – {plan['t1']:.6f} s   "
            f"(durée {plan['t1'] - plan['t0']:.6f} s)",
        )
        add_info(
            1, "FRÉQUENCE",
            f"{plan['f_lo'] / 1e6:.6f} – "
            f"{plan['f_hi'] / 1e6:.6f} MHz",
        )
        add_info(2, "BANDE", f"{plan['bandwidth'] / 1e3:.3f} kHz")
        add_info(
            3, "CENTRE EXTRAIT",
            f"{plan['f_center_abs'] / 1e6:.6f} MHz",
        )
        add_info(
            4, "DÉCIMATION",
            f"{plan['decimation']} ×   →   Fs = "
            f"{self._format_rate(plan['fs_out'])}",
        )
        add_info(
            5, "ÉCHANTILLONS",
            f"{plan['n_in']} en entrée   →   "
            f"{plan['n_out']} en sortie",
        )
        add_info(6, "FILTRE", "FFT passe-bande, marge 10 %")

        form = tk.Frame(self, bg=C_BG)
        form.pack(fill="x", padx=16, pady=(0, 8))
        form.columnconfigure(1, weight=1)

        tk.Label(
            form, text="NOM DE L'EXTRAIT", bg=C_BG, fg=C_MUTED,
            font=(MONO, 7, "bold"), anchor="w",
        ).grid(row=0, column=0, sticky="w", pady=(0, 4))
        self.name_var = tk.StringVar(value=plan["default_name"])
        self.name_entry = ttk.Entry(
            form, textvariable=self.name_var, width=48
        )
        self.name_entry.grid(
            row=0, column=1, sticky="ew", padx=(10, 0), pady=(0, 4)
        )

        tk.Label(
            form, text="FORMAT EXTRAIT", bg=C_BG, fg=C_MUTED,
            font=(MONO, 7, "bold"), anchor="w",
        ).grid(row=1, column=0, sticky="w", pady=4)
        self.format_var = tk.StringVar(
            value=iq_format.normalize_format(
                plan.get(
                    "default_sample_format", iq_format.FORMAT_INT16
                )
            )
        )
        ttk.Combobox(
            form, textvariable=self.format_var, width=14,
            state="readonly", values=list(iq_format.FORMATS),
        ).grid(row=1, column=1, sticky="w", padx=(10, 0), pady=4)

        tk.Label(
            form, text="DOSSIER", bg=C_BG, fg=C_MUTED,
            font=(MONO, 7, "bold"), anchor="w",
        ).grid(row=2, column=0, sticky="w", pady=4)
        self.dir_var = tk.StringVar(value=str(plan["default_dir"]))
        ttk.Entry(
            form, textvariable=self.dir_var, width=48
        ).grid(row=2, column=1, sticky="ew", padx=(10, 0), pady=4)
        self.app._lab_button(
            form, "PARCOURIR…", self._choose_dir
        ).grid(row=2, column=2, padx=(6, 0), pady=4)

        self.path_var = tk.StringVar(value="")
        tk.Label(
            self, textvariable=self.path_var, bg=C_BG, fg=C_MUTED,
            font=(MONO, 8), anchor="w", justify="left",
            wraplength=620,
        ).pack(fill="x", padx=16, pady=(0, 8))

        note = tk.Label(
            self,
            text=("L'extrait est centré sur la bande sélectionnée, "
                  "filtré puis décimé automatiquement."),
            bg=C_BG, fg=C_MUTED, font=(MONO, 7), anchor="w",
        )
        note.pack(fill="x", padx=16, pady=(0, 8))

        buttons = tk.Frame(self, bg=C_BG)
        buttons.pack(fill="x", padx=16, pady=(0, 14))
        self.app._lab_button(
            buttons, "EXTRAIRE", self._extract, "accent"
        ).pack(side="right")
        self.app._lab_button(
            buttons, "ANNULER", self._cancel
        ).pack(side="right", padx=(0, 8))

        self.name_var.trace_add("write", lambda *_: self._update_paths())
        self.dir_var.trace_add("write", lambda *_: self._update_paths())
        self._update_paths()
        self.bind("<Return>", lambda _event: self._extract())
        self.bind("<Escape>", lambda _event: self._cancel())

        self.update_idletasks()
        width = max(self.winfo_reqwidth(), 700)
        height = self.winfo_reqheight()
        x = app.winfo_rootx() + max(
            0, (app.winfo_width() - width) // 2
        )
        y = app.winfo_rooty() + max(
            0, (app.winfo_height() - height) // 2
        )
        self.geometry(f"{width}x{height}+{x}+{y}")
        try:
            self.grab_set()
        except tk.TclError:
            pass
        self.name_entry.focus_set()
        self.name_entry.select_range(0, "end")

    @staticmethod
    def _format_rate(hz: float) -> str:
        if hz >= 1e6:
            return f"{hz / 1e6:.6f} MHz"
        if hz >= 1e3:
            return f"{hz / 1e3:.3f} kHz"
        return f"{hz:.1f} Hz"

    @staticmethod
    def _clean_name(text: str) -> str:
        name = str(text).strip()
        if name.lower().endswith(".json"):
            name = name[:-5]
        if name.lower().endswith(".iq"):
            name = name[:-3]
        return name.strip()

    def _output_paths(self):
        name = self._clean_name(self.name_var.get())
        directory = self.dir_var.get().strip()
        if not name or not directory:
            return None, None, None
        destination = Path(directory).expanduser()
        out_path = destination / f"{name}.iq"
        json_path = out_path.with_name(out_path.name + ".json")
        return name, out_path, json_path

    def _update_paths(self) -> None:
        name, out_path, json_path = self._output_paths()
        if name is None:
            self.path_var.set("FICHIER IQ : —")
            return
        self.path_var.set(
            f"FICHIER IQ : {out_path}\n"
            f"DESCRIPTEUR : {json_path}"
        )

    def _choose_dir(self) -> None:
        path = filedialog.askdirectory(
            parent=self,
            initialdir=self.dir_var.get() or str(Path.cwd()),
            title="Dossier de destination de l'extrait",
        )
        if path:
            self.dir_var.set(path)

    def _extract(self) -> None:
        name, out_path, json_path = self._output_paths()
        if (not name or name in (".", "..")
                or "/" in name or "\\" in name):
            messagebox.showerror(
                "Extraction", "Nom d'extrait invalide.", parent=self
            )
            return
        if out_path is None or json_path is None:
            messagebox.showerror(
                "Extraction", "Dossier de destination invalide.",
                parent=self,
            )
            return

        if out_path.exists() or json_path.exists():
            if not messagebox.askyesno(
                "Écrasement",
                f"Le fichier « {out_path} » existe déjà.\n"
                "Voulez-vous l'écraser ?",
                parent=self,
            ):
                return

        try:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            free = shutil.disk_usage(out_path.parent).free
        except OSError as exc:
            messagebox.showerror(
                "Extraction", f"Dossier inutilisable : {exc}",
                parent=self,
            )
            return

        self.plan["sample_format"] = iq_format.normalize_format(
            self.format_var.get()
        )
        needed = (
            int(self.plan["n_out"])
            * iq_format.bytes_per_complex_sample(
                self.plan["sample_format"]
            )
        )
        if needed > free:
            messagebox.showerror(
                "Extraction",
                f"Espace disque insuffisant : "
                f"{capture.format_bytes(needed)} nécessaires, "
                f"{capture.format_bytes(free)} disponibles.",
                parent=self,
            )
            return

        self.plan["out_path"] = out_path
        self.plan["json_path"] = json_path
        self.plan["dest_dir"] = out_path.parent
        self.app._start_extraction(self.plan)
        self.grab_release()
        self.destroy()

    def _cancel(self) -> None:
        try:
            self.grab_release()
        except tk.TclError:
            pass
        self.destroy()


def main(argv: Optional[Sequence[str]] = None) -> int:
    _ = argv
    app = DigitizerGUI()
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
