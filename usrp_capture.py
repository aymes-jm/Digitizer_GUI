#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Acquisition IQ avec un USRP B210 via le driver UHD.

Le module est volontairement indépendant de l'interface Tkinter : il expose
une configuration validée et une fonction d'acquisition utilisable dans un
thread. L'import de ``uhd`` est différé pour que l'interface puisse démarrer
même si les bindings Python UHD ne sont pas installés.

Le fichier produit est identique à celui du HackRF : IQ entrelacé int16
little-endian, sans en-tête, avec un descripteur JSON canonique
(``descriptor``, ``f0_hz``, ``sample_rate_hz``, ``signal_file``,
``bandwidth_hz``, ``scale``, ``full_scale``, ``n_samples``) compatible avec
``../RF_transpondeur_characterization_with_DVB_analysis``.

Le B210 est piloté en ``fc32`` côté CPU, ``sc16`` côté flux ; les échantillons
complex64 sont convertis en int16 par ``round(x * 32767)``.
"""

from __future__ import annotations

import ctypes
import glob
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import numpy as np

import iq_format

# Limites typiques d'un USRP B210 / AD9361. UHD peut arrondir la fréquence
# d'échantillonnage ou le gain ; les valeurs réellement appliquées sont
# relues sur le matériel et inscrites dans le descripteur.
FREQ_MIN_HZ = 70e6
FREQ_MAX_HZ = 6e9
FS_MIN_HZ = 200e3
FS_MAX_HZ = 61.44e6
GAIN_MIN_DB = 0.0
GAIN_MAX_DB = 76.0

DEFAULT_DEVICE_ARGS = "type=b200"
DEFAULT_ANTENNA = "RX2"
BYTES_PER_SAMPLE = 4
INT16_SCALE = 32767.0


@dataclass(frozen=True)
class USRPCaptureConfig:
    freq_hz: float
    fs_hz: float
    gain_db: float
    duration_s: float
    num_samples: int
    total_bytes: int
    output: Path
    device_args: str
    sample_format: str = iq_format.FORMAT_INT16


def metadata_path(output: Path) -> Path:
    return output.with_name(output.name + ".json")


def validate_frequency(value_hz: float) -> float:
    if not math.isfinite(value_hz):
        raise ValueError("la fréquence doit être un nombre fini.")
    if not (FREQ_MIN_HZ <= value_hz <= FREQ_MAX_HZ):
        raise ValueError(
            f"fréquence {value_hz / 1e6:g} MHz hors plage USRP B210 : "
            f"{FREQ_MIN_HZ / 1e6:g} MHz à {FREQ_MAX_HZ / 1e9:g} GHz."
        )
    return float(value_hz)


def validate_sample_rate(value_hz: float) -> float:
    if not math.isfinite(value_hz):
        raise ValueError(
            "la fréquence d'échantillonnage doit être un nombre fini."
        )
    if not (FS_MIN_HZ <= value_hz <= FS_MAX_HZ):
        raise ValueError(
            f"fréquence d'échantillonnage {value_hz / 1e6:g} Méch/s "
            f"hors plage USRP B210 : {FS_MIN_HZ / 1e3:g} kéch/s à "
            f"{FS_MAX_HZ / 1e6:g} Méch/s."
        )
    return float(value_hz)


def validate_gain(value_db: float) -> float:
    if not math.isfinite(value_db):
        raise ValueError("le gain doit être un nombre fini.")
    if not (GAIN_MIN_DB <= value_db <= GAIN_MAX_DB):
        raise ValueError(
            f"gain {value_db:g} dB hors plage USRP B210 : "
            f"{GAIN_MIN_DB:g} à {GAIN_MAX_DB:g} dB."
        )
    return float(value_db)


def _import_uhd_modules():
    import uhd  # type: ignore
    import uhd.usrp  # type: ignore  # noqa: F401
    import uhd.types  # type: ignore  # noqa: F401
    return uhd


def _prepare_uhd_images() -> None:
    """Trouve le dossier d'images UHD (firmware B200/B210) si nécessaire."""
    if os.environ.get("UHD_IMAGES_DIR"):
        return
    for candidate in (
        "/usr/local/share/uhd/images",
        "/usr/share/uhd/images",
    ):
        if os.path.isfile(os.path.join(candidate, "usrp_b200_fw.hex")):
            os.environ["UHD_IMAGES_DIR"] = candidate
            return


def _preload_system_uhd() -> list[str]:
    """Précharge une libuhd système compatible avec les bindings Python.

    Certaines installations mélangent un binding Python récent avec une
    ancienne libuhd locale (boost/Python obsolètes). Charger d'abord la
    libuhd système dans le processus permet au binding de fonctionner.
    """
    loaded = []
    candidates = sorted(
        glob.glob("/usr/lib/*/libuhd.so.*"), reverse=True
    )
    for candidate in candidates:
        try:
            ctypes.CDLL(candidate, mode=ctypes.RTLD_GLOBAL)
            loaded.append(candidate)
        except OSError:
            continue
    return loaded


def load_uhd():
    """Importe le module Python UHD, avec un message d'erreur explicite."""
    errors = []
    _prepare_uhd_images()
    try:
        return _import_uhd_modules()
    except (ImportError, OSError) as exc:
        errors.append(str(exc))

    # Les bindings UHD fournis par les paquets Linux sont souvent dans
    # dist-packages, absent d'un venv créé sans --system-site-packages.
    for parent in (
        "/usr/lib/python3/dist-packages",
        "/usr/local/lib/python3.10/site-packages",
    ):
        if parent in sys.path:
            continue
        if os.path.isdir(os.path.join(parent, "uhd")):
            sys.path.append(parent)
            try:
                return _import_uhd_modules()
            except (ImportError, OSError) as exc:
                errors.append(str(exc))

    # Compatibilité avec les installations UHD hétérogènes.
    if _preload_system_uhd():
        try:
            return _import_uhd_modules()
        except (ImportError, OSError) as exc:
            errors.append(str(exc))

    detail = " | ".join(dict.fromkeys(errors))
    raise RuntimeError(
        "bindings Python UHD indisponibles ou incomplets "
        "(import uhd impossible). Installez UHD avec le support Python "
        "(paquet python3-uhd ou compilation UHD avec -DENABLE_PYTHON=ON), "
        "vérifiez que « uhd_find_devices » fonctionne, puis relancez. "
        f"Détail : {detail}"
    )


def _metadata_error(uhd, metadata) -> Optional[str]:
    """Retourne None si l'erreur de métadonnées UHD est « none »."""
    error = metadata.error_code
    none = getattr(uhd.types.RXMetadataErrorCode, "none", None)
    if none is not None and error == none:
        return None
    return str(error)


def _write_descriptor(cfg: USRPCaptureConfig, result: dict,
                      actual_fs: float, actual_freq: float,
                      actual_gain: float, antenna: Optional[str]) -> None:
    sample_format = iq_format.normalize_format(cfg.sample_format)
    is_float = iq_format.is_float_format(sample_format)
    bytes_per_sample = iq_format.bytes_per_complex_sample(sample_format)
    full_scale = iq_format.full_scale(sample_format)
    meta = {
        # Descripteur canonique (projet DVB).
        "descriptor": "acquisition",
        "version": "1.0",
        "f0_hz": actual_freq,
        "sample_rate_hz": actual_fs,
        "format": sample_format,
        "signal_file": cfg.output.name,
        "bandwidth_hz": actual_fs,
        "source": "usrp_b210",
        "scale": full_scale,
        "full_scale": full_scale,
        "n_samples": int(result["written_samples"]),
        # Métadonnées détaillées du projet digitizer.
        "created_utc": datetime.now(timezone.utc).isoformat(
            timespec="seconds"
        ),
        "iq_file": cfg.output.name,
        "sample_format": sample_format,
        "center_frequency_hz": actual_freq,
        "channel_order": ["I", "Q"],
        "bytes_per_complex_sample": bytes_per_sample,
        "sample_scaling": (
            "complex64 [-1, 1] → float32"
            if is_float
            else "complex64 [-1, 1] × 32767 → int16"
        ),
        "requested_duration_s": cfg.duration_s,
        "requested_samples": cfg.num_samples,
        "captured_samples": int(result["written_samples"]),
        "captured_duration_s": (
            result["written_samples"] / actual_fs if actual_fs > 0 else 0.0
        ),
        "file_size_bytes": int(result["written_bytes"]),
        "complete": bool(result["complete"]),
        "usrp": {
            "model": "USRP B210",
            "device_args": cfg.device_args,
            "requested_sample_rate_hz": cfg.fs_hz,
            "actual_sample_rate_hz": actual_fs,
            "requested_center_frequency_hz": cfg.freq_hz,
            "actual_center_frequency_hz": actual_freq,
            "requested_gain_db": cfg.gain_db,
            "actual_gain_db": actual_gain,
            "antenna": antenna,
            "cpu_format": "fc32",
            "otw_format": "sc16",
            "overflows": int(result.get("overflows", 0)),
            "stopped": bool(result.get("stopped", False)),
            "error": result.get("error"),
        },
    }
    tmp = metadata_path(cfg.output).with_name(
        metadata_path(cfg.output).name + ".part"
    )
    with open(tmp, "w", encoding="utf-8") as stream:
        json.dump(meta, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    os.replace(tmp, metadata_path(cfg.output))


def run_capture(
    cfg: USRPCaptureConfig,
    *,
    stop_event=None,
    progress_cb: Optional[Callable[[int], None]] = None,
) -> dict:
    """Exécute une acquisition B210 et retourne un dictionnaire de résultat.

    Les erreurs de configuration (UHD absent, appareil non trouvé, réglage
    refusé) sont levées avant l'ouverture du fichier. Les erreurs de flux
    sont retournées dans ``result['error']`` après finalisation du fichier
    partiel et de son descripteur.
    """
    uhd = load_uhd()

    try:
        usrp = uhd.usrp.MultiUSRP(cfg.device_args)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            f"ouverture du USRP B210 impossible "
            f"({cfg.device_args!r}) : {exc}"
        ) from exc

    try:
        usrp.set_rx_rate(cfg.fs_hz, 0)
        actual_fs = float(usrp.get_rx_rate(0))
        usrp.set_rx_freq(uhd.types.TuneRequest(cfg.freq_hz), 0)
        actual_freq = float(usrp.get_rx_freq(0))
        usrp.set_rx_gain(cfg.gain_db, 0)
        actual_gain = float(usrp.get_rx_gain(0))
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            f"configuration UHD impossible : {exc}"
        ) from exc

    if actual_fs <= 0:
        raise RuntimeError("UHD a retourné une fréquence d'échantillonnage nulle.")

    antenna: Optional[str] = DEFAULT_ANTENNA
    try:
        usrp.set_rx_antenna(antenna, 0)
    except Exception:  # noqa: BLE001
        antenna = None

    try:
        stream_args = uhd.usrp.StreamArgs("fc32", "sc16")
        try:
            stream_args.channels = [0]
        except Exception:  # noqa: BLE001
            pass
        rx_streamer = usrp.get_rx_stream(stream_args)
        max_samps = int(rx_streamer.get_max_num_samps())
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"création du flux UHD impossible : {exc}") from exc

    if max_samps <= 0:
        raise RuntimeError("UHD a retourné une taille de bloc invalide.")

    buffer = np.empty((1, max_samps), dtype=np.complex64)
    metadata = uhd.types.RXMetadata()

    sample_format = iq_format.normalize_format(cfg.sample_format)
    output_is_float = iq_format.is_float_format(sample_format)
    bytes_per_sample = iq_format.bytes_per_complex_sample(sample_format)
    written_bytes = 0
    written_samples = 0
    overflows = 0
    timeouts = 0
    error: Optional[str] = None
    stopped = False
    streaming = False

    expected_s = cfg.num_samples / actual_fs
    deadline = time.monotonic() + max(10.0, expected_s * 3.0 + 5.0)

    cfg.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(cfg.output, "wb") as handle:
            try:
                start_cmd = uhd.types.StreamCMD(
                    uhd.types.StreamMode.start_cont
                )
                start_cmd.stream_now = True
                rx_streamer.issue_stream_cmd(start_cmd)
                streaming = True

                last_progress = 0.0
                while written_bytes < cfg.total_bytes:
                    if stop_event is not None and stop_event.is_set():
                        stopped = True
                        break
                    if time.monotonic() > deadline:
                        error = (
                            "timeout UHD : aucune donnée reçue dans le "
                            "délai imparti."
                        )
                        break

                    try:
                        received = int(
                            rx_streamer.recv(buffer, metadata, 1.0)
                        )
                    except Exception as exc:  # noqa: BLE001
                        error = f"erreur de flux UHD : {exc}"
                        break

                    err_text = _metadata_error(uhd, metadata)
                    if err_text is not None:
                        lowered = err_text.lower()
                        if "overflow" in lowered:
                            overflows += 1
                        elif "timeout" in lowered:
                            timeouts += 1
                            if timeouts > 5 and received <= 0:
                                error = (
                                    "aucun échantillon reçu (timeout UHD)."
                                )
                                break
                        else:
                            error = f"erreur UHD : {err_text}"
                            break

                    if received <= 0:
                        continue
                    timeouts = 0

                    remaining = (
                        cfg.total_bytes - written_bytes
                    ) // bytes_per_sample
                    if remaining <= 0:
                        break
                    received = min(received, remaining)

                    samples = buffer[0, :received]
                    if output_is_float:
                        interleaved = np.empty(
                            2 * received, dtype="<f4"
                        )
                        interleaved[0::2] = samples.real.astype("<f4")
                        interleaved[1::2] = samples.imag.astype("<f4")
                    else:
                        real = np.clip(
                            np.rint(
                                samples.real.astype(np.float64)
                                * INT16_SCALE
                            ),
                            -32768, 32767,
                        ).astype("<i2")
                        imag = np.clip(
                            np.rint(
                                samples.imag.astype(np.float64)
                                * INT16_SCALE
                            ),
                            -32768, 32767,
                        ).astype("<i2")
                        interleaved = np.empty(2 * received, dtype="<i2")
                        interleaved[0::2] = real
                        interleaved[1::2] = imag
                    handle.write(interleaved.tobytes())

                    written_bytes += received * bytes_per_sample
                    written_samples += received
                    now = time.monotonic()
                    if progress_cb is not None and now - last_progress >= 0.1:
                        progress_cb(written_bytes)
                        last_progress = now
            except Exception as exc:  # noqa: BLE001
                error = f"acquisition UHD interrompue : {exc}"
            finally:
                if streaming:
                    try:
                        stop_cmd = uhd.types.StreamCMD(
                            uhd.types.StreamMode.stop_cont
                        )
                        rx_streamer.issue_stream_cmd(stop_cmd)
                    except Exception:  # noqa: BLE001
                        pass
    except OSError as exc:
        raise RuntimeError(
            f"écriture du fichier IQ impossible : {exc}"
        ) from exc

    complete = (
        error is None and written_bytes >= cfg.total_bytes
    )
    result = {
        "path": cfg.output,
        "error": error,
        "complete": complete,
        "stopped": stopped,
        "written_bytes": written_bytes,
        "total_bytes": cfg.total_bytes,
        "written_samples": written_samples,
        "actual_sample_rate_hz": actual_fs,
        "actual_center_frequency_hz": actual_freq,
        "actual_gain_db": actual_gain,
        "overflows": overflows,
        "sample_format": sample_format,
    }

    if progress_cb is not None:
        progress_cb(written_bytes)

    if written_bytes > 0:
        try:
            _write_descriptor(
                cfg, result, actual_fs, actual_freq, actual_gain, antenna
            )
        except Exception as exc:  # noqa: BLE001
            if result["error"] is None:
                result["error"] = (
                    f"écriture du descripteur JSON impossible : {exc}"
                )

    return result
