#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Acquisition IQ avec un dongle RTL-SDR (pyrtlsdr / librtlsdr).

Le module est indépendant de l'interface Tkinter. L'import de ``rtlsdr`` est
différé afin que l'application puisse démarrer sans dongle.

Les échantillons natifs du RTL-SDR sont des couples I/Q non signés 8 bits.
``read_samples()`` de pyrtlsdr les normalise dans [-1, 1] ; ils sont ensuite
convertis en int16 little-endian (× 32767). Le descripteur JSON produit suit
le format canonique utilisé par le HackRF, l'USRP et le projet
``../RF_transpondeur_characterization_with_DVB_analysis``.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import numpy as np

import iq_format

# Plage typique d'un RTL-SDR équipé d'un tuner R820T/R820T2.
FREQ_MIN_HZ = 24e6
FREQ_MAX_HZ = 1766e6

# Rates acceptés par librtlsdr : deux plages séparées.
FS_RANGES = (
    (225001.0, 300000.0),
    (900001.0, 3200000.0),
)
DEFAULT_FS_HZ = 2.4e6

GAIN_MIN_DB = 0.0
GAIN_MAX_DB = 50.0
PPM_MIN = -1000
PPM_MAX = 1000

DEFAULT_DEVICE_INDEX = 0
BYTES_PER_SAMPLE = 4
INT16_SCALE = 32767.0

# Liste de repli si l'ouverture du dongle pour interroger les gains échoue.
COMMON_GAINS_DB = (
    0.0, 0.9, 1.4, 2.7, 3.7, 7.7, 8.7, 12.5, 14.4, 15.7,
    16.6, 19.7, 20.7, 22.9, 25.4, 28.0, 29.7, 32.8, 33.8,
    36.4, 37.2, 38.6, 40.2, 42.1, 43.4, 43.9, 44.5, 48.0, 49.6,
)


@dataclass(frozen=True)
class RTLSDRCaptureConfig:
    freq_hz: float
    fs_hz: float
    gain_db: Optional[float]
    ppm: int
    bias_tee: bool
    duration_s: float
    num_samples: int
    total_bytes: int
    output: Path
    device_index: int
    sample_format: str = iq_format.FORMAT_INT16


def metadata_path(output: Path) -> Path:
    return output.with_name(output.name + ".json")


def load_rtlsdr():
    """Importe pyrtlsdr avec un message d'erreur explicite."""
    try:
        import rtlsdr  # type: ignore
        return rtlsdr
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            "module Python pyrtlsdr/rtlsdr introuvable ou incomplet. "
            "Installez-le avec « pip install pyrtlsdr » et vérifiez que "
            "librtlsdr est présente (paquet système rtl-sdr / librtlsdr0). "
            f"Détail : {exc}"
        ) from exc


def validate_frequency(value_hz: float) -> float:
    if not math.isfinite(value_hz):
        raise ValueError("la fréquence doit être un nombre fini.")
    if not (FREQ_MIN_HZ <= value_hz <= FREQ_MAX_HZ):
        raise ValueError(
            f"fréquence {value_hz / 1e6:g} MHz hors plage RTL-SDR "
            f"(R820T) : {FREQ_MIN_HZ / 1e6:g} à "
            f"{FREQ_MAX_HZ / 1e6:g} MHz."
        )
    return float(value_hz)


def validate_sample_rate(value_hz: float) -> float:
    if not math.isfinite(value_hz):
        raise ValueError(
            "la fréquence d'échantillonnage doit être un nombre fini."
        )
    for low, high in FS_RANGES:
        if low <= value_hz <= high:
            return float(value_hz)
    raise ValueError(
        f"fréquence d'échantillonnage {value_hz / 1e6:g} Méch/s "
        "non supportée par librtlsdr : utiliser 225–300 kéch/s ou "
        "900 kéch/s–3,2 Méch/s."
    )


def validate_gain(value_db: float) -> float:
    if not math.isfinite(value_db):
        raise ValueError("le gain doit être un nombre fini.")
    if not (GAIN_MIN_DB <= value_db <= GAIN_MAX_DB):
        raise ValueError(
            f"gain {value_db:g} dB hors plage RTL-SDR : "
            f"{GAIN_MIN_DB:g} à {GAIN_MAX_DB:g} dB."
        )
    return float(value_db)


def validate_ppm(value_ppm: float) -> int:
    if not math.isfinite(value_ppm):
        raise ValueError("la correction PPM doit être un nombre fini.")
    ppm = int(round(value_ppm))
    if not (PPM_MIN <= ppm <= PPM_MAX):
        raise ValueError(
            f"correction PPM {ppm} hors plage : {PPM_MIN} à {PPM_MAX} ppm."
        )
    return ppm


def _device_name(rtlsdr, index: int) -> str:
    try:
        name = rtlsdr.librtlsdr.rtlsdr_get_device_name(int(index))
    except Exception:  # noqa: BLE001
        return f"RTL-SDR {index}"
    if isinstance(name, bytes):
        name = name.decode("utf-8", errors="replace")
    return str(name or f"RTL-SDR {index}")


def list_devices() -> list[dict]:
    """Liste les dongles RTL-SDR attachés, sans les ouvrir."""
    rtlsdr = load_rtlsdr()
    try:
        count = int(rtlsdr.librtlsdr.rtlsdr_get_device_count())
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"énumération RTL-SDR impossible : {exc}") from exc
    return [
        {"index": index, "name": _device_name(rtlsdr, index)}
        for index in range(count)
    ]


def available_gains(device_index: int = DEFAULT_DEVICE_INDEX) -> list[float]:
    """Ouvre brièvement le dongle pour lire les gains discrets supportés."""
    rtlsdr = load_rtlsdr()
    sdr = None
    try:
        sdr = rtlsdr.RtlSdr(int(device_index))
        return [float(g) for g in sdr.valid_gains_db]
    except Exception:  # noqa: BLE001
        return []
    finally:
        if sdr is not None:
            try:
                sdr.close()
            except Exception:  # noqa: BLE001
                pass


def _write_descriptor(cfg: RTLSDRCaptureConfig, result: dict,
                      actual_fs: float, actual_freq: float,
                      actual_gain, gain_mode: str, actual_ppm: int,
                      ppm_error: Optional[str],
                      bias_tee_applied: bool,
                      bias_tee_error: Optional[str],
                      device_name: str, tuner_type) -> None:
    sample_format = iq_format.normalize_format(cfg.sample_format)
    is_float = iq_format.is_float_format(sample_format)
    bytes_per_sample = iq_format.bytes_per_complex_sample(sample_format)
    full_scale = iq_format.full_scale(sample_format)
    meta = {
        "descriptor": "acquisition",
        "version": "1.0",
        "f0_hz": actual_freq,
        "sample_rate_hz": actual_fs,
        "format": sample_format,
        "signal_file": cfg.output.name,
        "bandwidth_hz": actual_fs,
        "source": "rtl_sdr",
        "scale": full_scale,
        "full_scale": full_scale,
        "n_samples": int(result["written_samples"]),
        "created_utc": datetime.now(timezone.utc).isoformat(
            timespec="seconds"
        ),
        "iq_file": cfg.output.name,
        "sample_format": sample_format,
        "center_frequency_hz": actual_freq,
        "channel_order": ["I", "Q"],
        "bytes_per_complex_sample": bytes_per_sample,
        "sample_scaling": (
            "uint8 I/Q → normalisé [-1, 1] par pyrtlsdr → float32"
            if is_float
            else "uint8 I/Q → normalisé [-1, 1] par pyrtlsdr → int16 ×32767"
        ),
        "requested_duration_s": cfg.duration_s,
        "requested_samples": cfg.num_samples,
        "captured_samples": int(result["written_samples"]),
        "captured_duration_s": (
            result["written_samples"] / actual_fs if actual_fs > 0 else 0.0
        ),
        "file_size_bytes": int(result["written_bytes"]),
        "complete": bool(result["complete"]),
        "rtl_sdr": {
            "device_index": cfg.device_index,
            "device_name": device_name,
            "tuner_type": tuner_type,
            "requested_sample_rate_hz": cfg.fs_hz,
            "actual_sample_rate_hz": actual_fs,
            "requested_center_frequency_hz": cfg.freq_hz,
            "actual_center_frequency_hz": actual_freq,
            "requested_gain_db": cfg.gain_db,
            "actual_gain": actual_gain,
            "gain_mode": gain_mode,
            "frequency_correction_ppm": actual_ppm,
            "ppm_error": ppm_error,
            "bias_tee_requested": bool(cfg.bias_tee),
            "bias_tee_applied": bool(bias_tee_applied),
            "bias_tee_error": bias_tee_error,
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
    cfg: RTLSDRCaptureConfig,
    *,
    stop_event=None,
    progress_cb: Optional[Callable[[int], None]] = None,
) -> dict:
    """Acquisition RTL-SDR ; retourne un dictionnaire de résultat."""
    rtlsdr = load_rtlsdr()
    try:
        sdr = rtlsdr.RtlSdr(int(cfg.device_index))
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            f"ouverture du RTL-SDR (index {cfg.device_index}) impossible : "
            f"{exc}"
        ) from exc

    try:
        sdr.sample_rate = cfg.fs_hz
        actual_fs = float(sdr.sample_rate)
        sdr.center_freq = int(round(cfg.freq_hz))
        actual_freq = float(sdr.center_freq)

        if cfg.gain_db is None:
            sdr.gain = "auto"
            gain_mode = "auto"
            # pyrtlsdr renvoie 0.0 pour le mode auto : on préfère
            # conserver l'information « auto » dans le descripteur.
            actual_gain = "auto"
        else:
            sdr.gain = float(cfg.gain_db)
            gain_mode = "manual"
            actual_gain = sdr.gain

        actual_ppm = 0
        ppm_error: Optional[str] = None
        if int(cfg.ppm) != 0:
            try:
                sdr.freq_correction = int(cfg.ppm)
                actual_ppm = int(sdr.freq_correction)
            except Exception as exc:  # noqa: BLE001
                # La correction PPM reste optionnelle : on continue sans.
                ppm_error = str(exc)
                actual_ppm = 0
        else:
            try:
                actual_ppm = int(sdr.freq_correction)
            except Exception:  # noqa: BLE001
                actual_ppm = 0

        bias_tee_applied = False
        bias_tee_error: Optional[str] = None
        try:
            sdr.set_bias_tee(bool(cfg.bias_tee))
            bias_tee_applied = bool(cfg.bias_tee)
        except Exception as exc:  # noqa: BLE001
            bias_tee_error = str(exc)

        device_name = _device_name(rtlsdr, cfg.device_index)
        try:
            tuner_type = sdr.get_tuner_type()
        except Exception:  # noqa: BLE001
            tuner_type = None
    except Exception as exc:  # noqa: BLE001
        try:
            sdr.close()
        except Exception:  # noqa: BLE001
            pass
        raise RuntimeError(
            f"configuration du RTL-SDR impossible : {exc}"
        ) from exc

    sample_format = iq_format.normalize_format(cfg.sample_format)
    output_is_float = iq_format.is_float_format(sample_format)
    bytes_per_sample = iq_format.bytes_per_complex_sample(sample_format)
    written_bytes = 0
    written_samples = 0
    error: Optional[str] = None
    stopped = False
    cancel_requested = False
    block_samples = 32768
    last_progress = 0.0

    def callback(samples, context) -> None:
        nonlocal written_bytes, written_samples, error, stopped
        nonlocal cancel_requested, last_progress
        if cancel_requested:
            return
        if stop_event is not None and stop_event.is_set():
            stopped = True
            cancel_requested = True
            try:
                sdr.cancel_read_async()
            except Exception:  # noqa: BLE001
                pass
            return

        try:
            array = np.asarray(samples)
            if array.size == 0:
                return
            remaining = cfg.num_samples - written_samples
            if remaining <= 0:
                cancel_requested = True
                sdr.cancel_read_async()
                return
            take = min(int(array.size), remaining)
            array = array[:take]

            if output_is_float:
                interleaved = np.empty(2 * take, dtype="<f4")
                interleaved[0::2] = array.real.astype("<f4")
                interleaved[1::2] = array.imag.astype("<f4")
            else:
                real = np.clip(
                    np.rint(array.real * INT16_SCALE), -32768, 32767
                ).astype("<i2")
                imag = np.clip(
                    np.rint(array.imag * INT16_SCALE), -32768, 32767
                ).astype("<i2")
                interleaved = np.empty(2 * take, dtype="<i2")
                interleaved[0::2] = real
                interleaved[1::2] = imag
            handle.write(interleaved.tobytes())

            written_samples += take
            written_bytes += take * bytes_per_sample

            now = time.monotonic()
            if (progress_cb is not None
                    and now - last_progress >= 0.1):
                progress_cb(written_bytes)
                last_progress = now
            if written_samples >= cfg.num_samples:
                cancel_requested = True
                sdr.cancel_read_async()
        except Exception as exc:  # noqa: BLE001
            error = f"écriture des échantillons RTL-SDR impossible : {exc}"
            cancel_requested = True
            try:
                sdr.cancel_read_async()
            except Exception:  # noqa: BLE001
                pass

    cfg.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(cfg.output, "wb") as handle:
            try:
                if stop_event is not None and stop_event.is_set():
                    stopped = True
                else:
                    # La lecture asynchrone de librtlsdr est indispensable
                    # aux débits RTL-SDR ; la lecture synchrone déborde.
                    sdr.read_samples_async(
                        callback, num_samples=block_samples
                    )
            except Exception as exc:  # noqa: BLE001
                if error is None:
                    error = f"lecture RTL-SDR impossible : {exc}"
    except OSError as exc:
        try:
            sdr.close()
        except Exception:  # noqa: BLE001
            pass
        raise RuntimeError(
            f"écriture du fichier IQ impossible : {exc}"
        ) from exc
    finally:
        try:
            sdr.close()
        except Exception:  # noqa: BLE001
            pass

    complete = error is None and written_samples >= cfg.num_samples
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
        "actual_gain": actual_gain,
        "frequency_correction_ppm": actual_ppm,
        "ppm_error": ppm_error,
        "bias_tee_applied": bias_tee_applied,
        "sample_format": sample_format,
    }

    if progress_cb is not None:
        progress_cb(written_bytes)

    if written_bytes > 0:
        try:
            _write_descriptor(
                cfg, result, actual_fs, actual_freq, actual_gain,
                gain_mode, actual_ppm, ppm_error, bias_tee_applied,
                bias_tee_error, device_name, tuner_type,
            )
        except Exception as exc:  # noqa: BLE001
            if result["error"] is None:
                result["error"] = (
                    f"écriture du descripteur JSON impossible : {exc}"
                )

    return result
