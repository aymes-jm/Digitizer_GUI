#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Acquisition de signal IQ avec un numériseur RF HackRF One.

Le script pilote directement le HackRF via les bindings Python de libhackrf
(module ``hackrf``, paquet PyPI ``libhackrf``). Aucune couche intermédiaire
(SoapySDR, GNU Radio, ...) n'est utilisée.

Paramètres d'entrée
-------------------
* ``--freq``     : fréquence centrale, de 1 MHz à 6 GHz (défaut : 100 MHz) ;
* ``--fs``       : fréquence d'échantillonnage, de 2 à 20 Méch/s
  (défaut : 10 Méch/s) ;
* ``--gain``     : gain du VGA (bande de base), 0 à 62 dB par pas de 2 dB
  (défaut : 20 dB) ;
* ``--lna-gain`` : gain du LNA (FI), 0 à 40 dB par pas de 8 dB
  (défaut : 8 dB, LNA actif) ;
* ``--amp``      : active l'ampli RF frontal (gain nominal ~11 dB, variable).

Toute valeur hors de ces plages, ou qui n'est pas un pas autorisé pour les
gains, est refusée avant l'ouverture du matériel.

Format d'enregistrement
-----------------------
Fichier brut, sans en-tête, contenant des échantillons IQ entrelacés, au
choix (``--format``) :

* ``int16_le`` : ``I0, Q0, ...`` en entiers signés 16 bits, 4 octets par
  échantillon complexe. Le HackRF fournit des échantillons signés 8 bits ;
  ils sont convertis par ``valeur_int16 = valeur_int8 << 8`` ;
* ``float32_le`` : ``I0, Q0, ...`` en flottants 32 bits normalisés,
  8 octets par échantillon complexe, avec ``valeur_float32 =
  valeur_int8 / 128.0``. Le descripteur utilise ``scale = 1.0``.

Le format est enregistré dans le descripteur JSON, ce qui permet aux
viewers et au projet DVB de relire le fichier sans ambiguïté.

Un fichier JSON de métadonnées est écrit à côté du fichier IQ (sauf avec
``--no-metadata``). Il contient les champs détaillés du projet digitizer
(``iq_file``, gains, filtre, etc.) ainsi que le descripteur d'acquisition
canonique attendu par ``../RF_transpondeur_characterization_with_DVB_analysis``
(``descriptor``, ``version``, ``f0_hz``, ``sample_rate_hz``, ``format``,
``signal_file``, ``bandwidth_hz``, ``source``, ``scale``, ``full_scale``,
``n_samples``).

Dépendances
-----------
Système (Debian/Ubuntu) :

    sudo apt install libhackrf0

Python :

    pip install libhackrf numpy

Le paquet PyPI ``libhackrf`` fournit le module ``hackrf``.

Exemples
--------
    # Valeurs par défaut : 100 MHz, 10 Méch/s, LNA 8 dB, VGA 20 dB
    python3 hackrf_iq_capture.py -t 2 -o capture.iq

    # Bande FM, réglages explicites, ampli RF activé
    python3 hackrf_iq_capture.py -f 98e6 -s 8e6 -g 24 --lna-gain 24 \
        --amp -t 5 -o fm_98MHz.iq

Lecture du fichier obtenu :

    import numpy as np
    raw = np.fromfile("fm_98MHz.iq", dtype="<i2")
    iq = raw[0::2] + 1j * raw[1::2]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Sequence

try:
    import numpy as np
except ImportError:  # géré avec un message explicite dans main()
    np = None

import iq_format


# ---------------------------------------------------------------------------
# Limites matérielles du HackRF One
# ---------------------------------------------------------------------------
FREQ_MIN_HZ = 1_000_000          # 1 MHz
FREQ_MAX_HZ = 6_000_000_000      # 6 GHz
FS_MIN_HZ = 2_000_000            # 2 Méch/s
FS_MAX_HZ = 20_000_000           # 20 Méch/s
FS_RECOMMENDED_MIN_HZ = 8_000_000

# Gains du récepteur : valeurs discrètes réellement supportées.
LNA_GAINS_DB = tuple(range(0, 41, 8))    # 0, 8, 16, 24, 32, 40 dB
VGA_GAINS_DB = tuple(range(0, 63, 2))    # 0, 2, ..., 62 dB

# Gain nominal de l'ampli RF (dépend de la fréquence, ~11 dB).
RF_AMP_NOMINAL_GAIN_DB = 11

# Un échantillon complexe = I (int16) + Q (int16).
BYTES_PER_SAMPLE = 4


class ConfigError(ValueError):
    """Paramètre invalide fourni par l'utilisateur."""


@dataclass(frozen=True)
class CaptureConfig:
    freq_hz: int
    fs_hz: int
    lna_gain_db: int
    vga_gain_db: int
    amp_enabled: bool
    duration_s: float
    num_samples: int
    total_bytes: int
    output: Path
    device_index: int
    write_metadata: bool
    sample_format: str = iq_format.FORMAT_INT16


# ---------------------------------------------------------------------------
# Validation stricte des paramètres
# ---------------------------------------------------------------------------
def validate_frequency(value_hz: float) -> int:
    if not math.isfinite(value_hz):
        raise ConfigError("la fréquence doit être un nombre fini.")
    freq_hz = int(round(value_hz))
    if not (FREQ_MIN_HZ <= freq_hz <= FREQ_MAX_HZ):
        raise ConfigError(
            f"fréquence {value_hz:.0f} Hz hors plage : le HackRF One accepte "
            f"de {FREQ_MIN_HZ / 1e6:g} MHz à {FREQ_MAX_HZ / 1e9:g} GHz."
        )
    return freq_hz


def validate_sample_rate(value_hz: float) -> int:
    if not math.isfinite(value_hz):
        raise ConfigError("la fréquence d'échantillonnage doit être un nombre fini.")
    fs_hz = int(round(value_hz))
    if not (FS_MIN_HZ <= fs_hz <= FS_MAX_HZ):
        raise ConfigError(
            f"fréquence d'échantillonnage {value_hz:.0f} Hz hors plage : "
            f"le HackRF One accepte de {FS_MIN_HZ / 1e6:g} à "
            f"{FS_MAX_HZ / 1e6:g} Méch/s."
        )
    return fs_hz


def validate_gain(name: str, value_db: int, allowed: Sequence[int]) -> int:
    if value_db not in allowed:
        valeurs = ", ".join(str(v) for v in allowed)
        raise ConfigError(
            f"{name} = {value_db} dB non supporté. "
            f"Valeurs autorisées : {valeurs} dB."
        )
    return value_db


# ---------------------------------------------------------------------------
# Ligne de commande et construction de la configuration
# ---------------------------------------------------------------------------
def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hackrf_iq_capture.py",
        description=(
            "Acquisition IQ avec un HackRF One, enregistrée en int16 ou "
            "float32 little-endian entrelacé I/Q."
        ),
        epilog=(
            "Valeurs autorisées :\n"
            f"  fréquence      : {FREQ_MIN_HZ} à {FREQ_MAX_HZ} Hz\n"
            f"  Fs             : {FS_MIN_HZ} à {FS_MAX_HZ} Hz\n"
            f"  gain VGA       : {', '.join(map(str, VGA_GAINS_DB))} dB\n"
            f"  gain LNA       : {', '.join(map(str, LNA_GAINS_DB))} dB\n\n"
            "Valeurs par défaut : 100 MHz, 10 Méch/s, LNA 8 dB, VGA 20 dB\n\n"
            "Exemples :\n"
            "  %(prog)s -t 2 -o capture.iq\n"
            "  %(prog)s -f 433.92e6 -s 8e6 -g 24 --lna-gain 24 -t 5 --amp"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "-f", "--freq", type=float, default=100e6, metavar="HZ",
        help="fréquence centrale en Hz (défaut : 100e6)",
    )
    parser.add_argument(
        "-s", "--fs", type=float, default=10e6, metavar="HZ",
        help="fréquence d'échantillonnage en Hz (défaut : 10e6)",
    )
    parser.add_argument(
        "-g", "--gain", type=int, default=20, metavar="DB",
        help="gain VGA / bande de base en dB, pas de 2 dB (défaut : 20)",
    )
    parser.add_argument(
        "--lna-gain", type=int, default=8, metavar="DB",
        help="gain LNA / FI en dB, pas de 8 dB (défaut : 8, LNA actif)",
    )
    parser.add_argument(
        "--amp", action="store_true",
        help="active l'ampli RF frontal (~11 dB, gain variable selon la fréquence)",
    )
    parser.add_argument(
        "-t", "--duration", type=float, default=1.0, metavar="S",
        help="durée d'acquisition en secondes (défaut : 1.0)",
    )
    parser.add_argument(
        "-o", "--output", type=Path, default=None, metavar="FICHIER",
        help="fichier IQ de sortie (défaut : nom horodaté)",
    )
    parser.add_argument(
        "--format", choices=iq_format.FORMATS,
        default=iq_format.FORMAT_INT16, metavar="FORMAT",
        help=("format IQ : int16_le (4 o/échantillon) ou float32_le "
              "(8 o/échantillon) (défaut : int16_le)"),
    )
    parser.add_argument(
        "--device", type=int, default=0, metavar="INDEX",
        help="index du HackRF à ouvrir, voir HackRF.enumerate() (défaut : 0)",
    )
    parser.add_argument(
        "--no-metadata", action="store_true",
        help="ne pas écrire le fichier JSON de métadonnées",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="autoriser l'écrasement du fichier de sortie",
    )
    return parser


def build_config(args: argparse.Namespace,
                 parser: argparse.ArgumentParser) -> CaptureConfig:
    try:
        freq_hz = validate_frequency(args.freq)
        fs_hz = validate_sample_rate(args.fs)
        lna_gain_db = validate_gain("gain LNA (--lna-gain)",
                                    args.lna_gain, LNA_GAINS_DB)
        vga_gain_db = validate_gain("gain VGA (--gain)",
                                    args.gain, VGA_GAINS_DB)

        if args.device < 0:
            raise ConfigError("l'index du HackRF (--device) doit être positif ou nul.")
        if not math.isfinite(args.duration) or args.duration <= 0:
            raise ConfigError("la durée (-t/--duration) doit être strictement positive.")

        num_samples = int(round(fs_hz * args.duration))
        if num_samples < 1:
            raise ConfigError(
                "durée trop courte : aucun échantillon à acquérir."
            )
        sample_format = iq_format.normalize_format(args.format)
        total_bytes = (
            num_samples * iq_format.bytes_per_complex_sample(sample_format)
        )

        if fs_hz < FS_RECOMMENDED_MIN_HZ:
            print(
                f"Note : Fs = {fs_hz / 1e6:g} Méch/s est autorisé par le "
                f"HackRF One mais déconseillé (minimum recommandé : "
                f"{FS_RECOMMENDED_MIN_HZ / 1e6:g} Méch/s).",
                file=sys.stderr,
            )

        if args.output is None:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output = Path(
                f"hackrf_{freq_hz / 1e6:.6f}MHz_"
                f"{fs_hz / 1e6:g}Msps_{stamp}.iq"
            )
        else:
            output = args.output
        output = output.expanduser().resolve()

        metadata = metadata_path(output)
        if not args.force and (output.exists()
                               or (not args.no_metadata and metadata.exists())):
            raise ConfigError(
                f"le fichier « {output} » existe déjà "
                "(utilisez --force pour l'écraser)."
            )

        output.parent.mkdir(parents=True, exist_ok=True)
        free_bytes = shutil.disk_usage(output.parent).free
        if total_bytes > free_bytes:
            raise ConfigError(
                f"espace disque insuffisant : {format_bytes(total_bytes)} "
                f"nécessaires, {format_bytes(free_bytes)} disponibles dans "
                f"« {output.parent} »."
            )

        return CaptureConfig(
            freq_hz=freq_hz,
            fs_hz=fs_hz,
            lna_gain_db=lna_gain_db,
            vga_gain_db=vga_gain_db,
            amp_enabled=bool(args.amp),
            duration_s=float(args.duration),
            num_samples=num_samples,
            total_bytes=total_bytes,
            output=output,
            device_index=args.device,
            write_metadata=not args.no_metadata,
            sample_format=sample_format,
        )
    except (ConfigError, OSError) as exc:
        parser.error(str(exc))
        raise AssertionError("inatteignable")  # pour les vérificateurs de types


# ---------------------------------------------------------------------------
# Chargement des bindings HackRF
# ---------------------------------------------------------------------------
def load_hackrf():
    try:
        import hackrf  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "le module Python « hackrf » est introuvable. Installez les "
            "bindings avec « pip install libhackrf » "
            "(le paquet PyPI libhackrf fournit le module hackrf)."
        ) from exc
    except OSError as exc:
        raise RuntimeError(
            "libhackrf.so.0 est introuvable. Installez la bibliothèque "
            "système HackRF (Debian/Ubuntu : « sudo apt install libhackrf0 »)."
        ) from exc

    if not hasattr(hackrf, "HackRF"):
        raise RuntimeError(
            "le module « hackrf » importé ne fournit pas de classe HackRF ; "
            "vérifiez qu'il provient bien du paquet « libhackrf »."
        )
    return hackrf


# ---------------------------------------------------------------------------
# Enregistreur IQ : conversion int8 -> int16 LE et écriture disque
# ---------------------------------------------------------------------------
class IQRecorder:
    """Écrit les blocs bruts du HackRF dans un fichier IQ int16 ou float32.

    Le callback est appelé par libhackrf depuis son thread USB. Il convertit
    les échantillons signés 8 bits selon le format demandé et s'arrête dès
    que le nombre d'octets demandé est atteint.
    """

    def __init__(self, path: Path, total_bytes: int,
                 sample_format: str = iq_format.FORMAT_INT16) -> None:
        self.path = path
        self.total_bytes = total_bytes
        self.sample_format = iq_format.normalize_format(sample_format)
        self.bytes_per_complex_sample = (
            iq_format.bytes_per_complex_sample(self.sample_format)
        )
        # Octets de sortie par valeur int8 d'entrée.
        self._bytes_per_input = (
            4 if iq_format.is_float_format(self.sample_format) else 2
        )
        self.written_bytes = 0
        self.done = threading.Event()
        self.error: Optional[BaseException] = None
        self._closed = False
        self._lock = threading.Lock()
        self._file = open(path, "wb", buffering=1024 * 1024)

    def callback(self, chunk: bytes) -> int:
        """Callback libhackrf ; renvoie 1 pour arrêter le flux, 0 sinon."""
        try:
            with self._lock:
                if self._closed or self.error is not None:
                    return 1

                # Un échantillon IQ fait 2 octets (I puis Q) dans le flux
                # 8 bits : on ne garde que des paires complètes.
                if len(chunk) & 1:
                    chunk = chunk[:-1]

                remaining = self.total_bytes - self.written_bytes
                if len(chunk) * self._bytes_per_input > remaining:
                    keep = remaining // self._bytes_per_input
                    keep -= keep & 1          # nombre pair d'octets source
                    chunk = chunk[:keep]

                if chunk:
                    values = np.frombuffer(chunk, dtype=np.int8)
                    if iq_format.is_float_format(self.sample_format):
                        normalized = (
                            values.astype(np.float32) / 128.0
                        )
                        self._file.write(
                            normalized.astype("<f4", copy=False).tobytes()
                        )
                    else:
                        int16 = values.astype(np.int16) << 8
                        self._file.write(
                            int16.astype("<i2", copy=False).tobytes()
                        )
                    self.written_bytes += (
                        len(chunk) * self._bytes_per_input
                    )

                if self.written_bytes >= self.total_bytes:
                    self.done.set()
                    return 1
                return 0
        except BaseException as exc:  # ne jamais laisser remonter dans le C
            self.error = exc
            self.done.set()
            return 1

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            try:
                self._file.flush()
                os.fsync(self._file.fileno())
            finally:
                self._file.close()


# ---------------------------------------------------------------------------
# Pilotage du matériel
# ---------------------------------------------------------------------------
def configure_device(device, cfg: CaptureConfig) -> None:
    """Applique la configuration validée au HackRF."""
    # hackrf_set_sample_rate() règle aussi automatiquement le filtre de
    # bande de base à 75 % de Fs (valeur valide la plus proche).
    device.sample_rate = cfg.fs_hz
    device.center_freq = cfg.freq_hz
    device.lna_gain = cfg.lna_gain_db
    device.vga_gain = cfg.vga_gain_db
    device.amplifier_on = cfg.amp_enabled
    device.bias_tee_on = False


def run_acquisition(device, recorder: IQRecorder, duration_s: float) -> None:
    """Lance le flux RX et attend la fin de l'acquisition."""
    # L'acquisition est en temps réel ; cette marge ne sert qu'à détecter
    # un blocage (déconnexion USB, erreur de streaming...).
    timeout_s = max(10.0, duration_s * 3.0 + 5.0)
    deadline = time.monotonic() + timeout_s
    show_progress = sys.stderr.isatty() and duration_s >= 2.0

    device.start_rx(recorder.callback)
    try:
        last_progress = time.monotonic()
        while not recorder.done.wait(timeout=0.5):
            now = time.monotonic()
            if now >= deadline:
                captured = (
                    recorder.written_bytes
                    // recorder.bytes_per_complex_sample
                )
                raise TimeoutError(
                    f"acquisition bloquée après {timeout_s:.0f} s "
                    f"({format_int(captured)} échantillons écrits)."
                )
            if show_progress and now - last_progress >= 1.0:
                ratio = 100.0 * recorder.written_bytes / recorder.total_bytes
                print(f"\r  acquisition : {ratio:5.1f} %",
                      end="", file=sys.stderr, flush=True)
                last_progress = now
    finally:
        try:
            device.stop_rx()
        except Exception:
            # Une erreur ici ne doit pas masquer l'erreur d'origine.
            pass
        if show_progress:
            print(file=sys.stderr)

    if recorder.error is not None:
        raise RuntimeError(
            f"erreur pendant l'écriture du fichier : {recorder.error}"
        ) from recorder.error


def close_device(device) -> None:
    # Le binding libhackrf 0.2 ne remet pas son drapeau interne à False dans
    # close() (il écrit « device_opened » au lieu de « _device_opened »).
    # De plus, _check_error() ferme déjà l'appareil en cas d'erreur. On se
    # fie donc à « device_opened » pour ne jamais fermer deux fois, puis on
    # remet le vrai drapeau à False pour empêcher __del__ de recommencer.
    already_closed = getattr(device, "device_opened", True) is False
    if not already_closed:
        try:
            device.close()
        except Exception as exc:
            print(f"Attention : erreur à la fermeture du HackRF : {exc}",
                  file=sys.stderr)
            return
    device._device_opened = False


# ---------------------------------------------------------------------------
# Affichage et métadonnées
# ---------------------------------------------------------------------------
def format_int(value: int) -> str:
    return f"{value:,}".replace(",", " ")


def format_bytes(value: float) -> str:
    units = ("o", "Kio", "Mio", "Gio", "Tio")
    for unit in units:
        if value < 1024.0 or unit == units[-1]:
            if unit == "o":
                return f"{int(value)} o"
            return f"{value:.1f} {unit}"
        value /= 1024.0
    raise AssertionError("inatteignable")


def metadata_path(output: Path) -> Path:
    return output.with_name(output.name + ".json")


def print_config(cfg: CaptureConfig) -> None:
    amp_gain = RF_AMP_NOMINAL_GAIN_DB if cfg.amp_enabled else 0
    total_gain = cfg.lna_gain_db + cfg.vga_gain_db + amp_gain
    rows = [
        ("Fréquence centrale", f"{cfg.freq_hz / 1e6:.6f} MHz"),
        ("Fréquence d'échantillonnage", f"{cfg.fs_hz / 1e6:g} Méch/s"),
        ("Gain LNA (FI)", f"{cfg.lna_gain_db} dB"),
        ("Gain VGA (bande de base)", f"{cfg.vga_gain_db} dB"),
        ("Ampli RF", "activé (~11 dB)" if cfg.amp_enabled else "désactivé"),
        ("Gain RX estimé", f"~{total_gain} dB"),
        ("Durée", f"{cfg.duration_s:g} s"),
        ("Échantillons IQ", format_int(cfg.num_samples)),
        ("Format IQ", iq_format.display_name(cfg.sample_format)),
        ("Taille du fichier", format_bytes(cfg.total_bytes)),
        ("Sortie", str(cfg.output)),
    ]
    print("Configuration de l'acquisition :")
    for label, value in rows:
        print(f"  {label:<28}: {value}")
    print()


def write_metadata(cfg: CaptureConfig, recorder: IQRecorder, device) -> None:
    bytes_per_sample = iq_format.bytes_per_complex_sample(cfg.sample_format)
    captured = recorder.written_bytes // bytes_per_sample
    sample_is_float = iq_format.is_float_format(cfg.sample_format)
    full_scale = iq_format.full_scale(cfg.sample_format)
    try:
        filter_bw = int(device.filter_bandwidth)
    except Exception:
        filter_bw = None

    amp_gain = RF_AMP_NOMINAL_GAIN_DB if cfg.amp_enabled else 0
    meta = {
        # Format descripteur attendu par
        # ../RF_transpondeur_characterization_with_DVB_analysis
        # (acquisition.py / build_descriptor).
        "descriptor": "acquisition",
        "version": "1.0",
        "f0_hz": cfg.freq_hz,
        "sample_rate_hz": cfg.fs_hz,
        "format": cfg.sample_format,
        "signal_file": cfg.output.name,
        "bandwidth_hz": cfg.fs_hz,
        "source": "hackrf_one",
        "scale": full_scale,
        "full_scale": full_scale,
        "n_samples": captured,
        # Métadonnées détaillées du projet digitizer.
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "iq_file": cfg.output.name,
        "hackrf_device_index": cfg.device_index,
        "sample_format": cfg.sample_format,
        "channel_order": ["I", "Q"],
        "bytes_per_complex_sample": bytes_per_sample,
        "sample_scaling": (
            "valeur_float32 = valeur_int8 / 128.0"
            if sample_is_float
            else "valeur_int16 = valeur_int8 << 8"
        ),
        "center_frequency_hz": cfg.freq_hz,
        "baseband_filter_bandwidth_hz": filter_bw,
        "lna_gain_db": cfg.lna_gain_db,
        "vga_gain_db": cfg.vga_gain_db,
        "rf_amp_enabled": cfg.amp_enabled,
        "rf_amp_nominal_gain_db": RF_AMP_NOMINAL_GAIN_DB if cfg.amp_enabled else 0,
        "estimated_total_rx_gain_db": cfg.lna_gain_db + cfg.vga_gain_db + amp_gain,
        "requested_duration_s": cfg.duration_s,
        "requested_samples": cfg.num_samples,
        "captured_samples": captured,
        "captured_duration_s": captured / cfg.fs_hz,
        "file_size_bytes": recorder.written_bytes,
        "complete": captured == cfg.num_samples,
    }
    if not sample_is_float:
        meta["int8_to_int16_scaling"] = "valeur_int16 = valeur_int8 << 8"
    tmp = metadata_path(cfg.output)
    try:
        with open(tmp, "w", encoding="utf-8") as stream:
            json.dump(meta, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
    except OSError as exc:
        print(f"Attention : métadonnées non écrites ({exc}).", file=sys.stderr)


def print_summary(cfg: CaptureConfig, recorder: IQRecorder,
                  incomplete: bool) -> None:
    captured = (
        recorder.written_bytes // recorder.bytes_per_complex_sample
    )
    duration = captured / cfg.fs_hz
    etat = "partielle" if incomplete else "terminée"
    print(f"Acquisition {etat} : {format_int(captured)} échantillons IQ "
          f"({duration:.6g} s), {format_bytes(recorder.written_bytes)}.")
    if captured != cfg.num_samples:
        print(f"  Demandé : {format_int(cfg.num_samples)} échantillons "
              f"({format_bytes(cfg.total_bytes)}).")
    print(f"Fichier IQ   : {cfg.output}")
    if cfg.write_metadata:
        print(f"Métadonnées  : {metadata_path(cfg.output)}")


# ---------------------------------------------------------------------------
# Programme principal
# ---------------------------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = create_parser()
    args = parser.parse_args(argv)

    if np is None:
        parser.error(
            "numpy est requis (pip install numpy) pour la conversion IQ int16."
        )

    cfg = build_config(args, parser)
    hackrf = load_hackrf()

    device = None
    recorder = None
    interrupted = False
    incomplete = False

    try:
        try:
            device = hackrf.HackRF(device_index=cfg.device_index)
        except ValueError as exc:
            raise RuntimeError(
                f"{exc}. Vérifiez la connexion USB du HackRF et les droits "
                "udev (groupe plugdev)."
            ) from exc

        configure_device(device, cfg)
        print_config(cfg)

        recorder = IQRecorder(
            cfg.output, cfg.total_bytes, cfg.sample_format
        )
        try:
            run_acquisition(device, recorder, cfg.duration_s)
        except KeyboardInterrupt:
            interrupted = True
            print("\nInterruption demandée, finalisation du fichier...",
                  file=sys.stderr)
        except TimeoutError as exc:
            incomplete = True
            print(f"Attention : {exc}", file=sys.stderr)
        finally:
            recorder.close()

        if recorder.error is not None:
            raise RuntimeError(
                f"erreur pendant l'écriture du fichier : {recorder.error}"
            ) from recorder.error

        if cfg.write_metadata:
            write_metadata(cfg, recorder, device)

        if recorder.written_bytes < cfg.total_bytes:
            incomplete = True
        print_summary(cfg, recorder, incomplete)

        if interrupted:
            return 130
        return 1 if incomplete else 0
    finally:
        if recorder is not None:
            recorder.close()
        if device is not None:
            close_device(device)


def cli(argv: Optional[Sequence[str]] = None) -> int:
    try:
        return main(argv)
    except KeyboardInterrupt:
        print("\nInterrompu.", file=sys.stderr)
        return 130
    except RuntimeError as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(cli())
