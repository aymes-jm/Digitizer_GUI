#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Sources temps réel pour l'onglet « Live signal ».

Le module fournit une petite abstraction commune aux trois numériseurs :

* HackRF One via libhackrf ;
* USRP B210 via UHD ;
* RTL-SDR via pyrtlsdr.

Chaque source délivre des blocs de samples complexes normalisés (complex64)
à un callback. Aucun fichier n'est écrit : l'interface graphique consomme
les blocs pour calculer le spectre et le spectrogramme en direct.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

import hackrf_iq_capture as hackrf_capture
import rtlsdr_capture
import usrp_capture


@dataclass
class LiveConfig:
    digitizer: str
    freq_hz: float
    fs_hz: float
    # HackRF
    lna_gain_db: int = 8
    vga_gain_db: int = 20
    amp_enabled: bool = False
    device_index: int = 0
    # USRP
    usrp_gain_db: float = 30.0
    device_args: str = "type=b200"
    # RTL-SDR
    rtl_gain_db: Optional[float] = None
    rtl_ppm: int = 0
    rtl_bias_tee: bool = False
    rtl_device_index: int = 0


class LiveSampleBuffer:
    """Conserve les derniers échantillons complexes reçus.

    Le stockage est un tampon circulaire préalloué : les blocs reçus sont
    recopiés une seule fois, sans réallocation ni concaténation à chaque
    callback. Cela évite de provoquer des overflows sur les flux à haut
    débit (10 Méch/s et plus).
    """

    def __init__(self, max_samples: int = 65536) -> None:
        self._max = max(1, int(max_samples))
        self._data = np.zeros(self._max, dtype=np.complex64)
        self._write = 0
        self._count = 0
        self._total = 0
        self._lock = threading.Lock()

    def push(self, block: np.ndarray) -> None:
        block = np.asarray(block)
        if block.size == 0:
            return
        block = np.ascontiguousarray(
            block, dtype=np.complex64
        ).reshape(-1)
        size = int(block.size)
        with self._lock:
            if size >= self._max:
                self._data[:] = block[-self._max:]
                self._write = 0
                self._count = self._max
            else:
                end = self._write + size
                if end <= self._max:
                    self._data[self._write:end] = block
                else:
                    first = self._max - self._write
                    self._data[self._write:] = block[:first]
                    self._data[:size - first] = block[first:]
                self._write = end % self._max
                self._count = min(self._count + size, self._max)
            self._total += size

    def latest(self, count: int) -> tuple[np.ndarray, int]:
        with self._lock:
            count = min(max(1, int(count)), self._max)
            count = min(count, self._count)
            if count <= 0:
                return np.empty(0, dtype=np.complex64), self._total
            start = (self._write - count) % self._max
            end = start + count
            if end <= self._max:
                data = self._data[start:end].copy()
            else:
                data = np.concatenate(
                    (self._data[start:], self._data[:end - self._max])
                )
            return data, self._total


class LiveAcquisition:
    """Flux temps réel pour HackRF One, USRP B210 ou RTL-SDR."""

    def __init__(
        self,
        config: LiveConfig,
        on_block: Callable[[np.ndarray], None],
        on_error: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.config = config
        self.on_block = on_block
        self.on_error = on_error
        self.actual_fs = float(config.fs_hz)
        self.actual_freq = float(config.freq_hz)
        self.actual_gain = None

        self._running = False
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._device = None
        self._usrp = None
        self._streamer = None
        self._sdr = None

    # ------------------------------------------------------------------
    def start(self) -> dict:
        self._stop_event.clear()
        self._running = True
        try:
            if self.config.digitizer == "HackRF One":
                self._start_hackrf()
            elif self.config.digitizer == "USRP B210":
                self._start_usrp()
            elif self.config.digitizer == "RTL-SDR":
                self._start_rtl()
            else:
                raise ValueError(
                    f"numériseur inconnu pour le live : "
                    f"{self.config.digitizer!r}"
                )
        except Exception:
            self._running = False
            self._cleanup()
            raise
        return {
            "actual_fs": self.actual_fs,
            "actual_freq": self.actual_freq,
            "actual_gain": self.actual_gain,
        }

    def stop(self) -> None:
        self._running = False
        self._stop_event.set()
        self._cleanup()

    # ------------------------------------------------------------------
    def _emit(self, block: np.ndarray) -> None:
        if not self._running:
            return
        try:
            self.on_block(block)
        except Exception as exc:  # noqa: BLE001
            self._report_error(f"traitement des échantillons : {exc}")

    def _report_error(self, message: str) -> None:
        if self.on_error is not None:
            try:
                self.on_error(message)
            except Exception:  # noqa: BLE001
                pass

    def _cleanup(self) -> None:
        if self.config.digitizer == "HackRF One" and self._device is not None:
            try:
                self._device.stop_rx()
            except Exception:  # noqa: BLE001
                pass
            try:
                hackrf_capture.close_device(self._device)
            except Exception:  # noqa: BLE001
                pass
            self._device = None

        if self.config.digitizer == "USRP B210":
            if self._thread is not None:
                self._thread.join(timeout=2.0)
                self._thread = None
            self._streamer = None
            self._usrp = None

        if self.config.digitizer == "RTL-SDR":
            if self._sdr is not None:
                try:
                    self._sdr.cancel_read_async()
                except Exception:  # noqa: BLE001
                    pass
            if self._thread is not None:
                self._thread.join(timeout=2.0)
                self._thread = None
            if self._sdr is not None:
                try:
                    self._sdr.close()
                except Exception:  # noqa: BLE001
                    pass
                self._sdr = None

    # ------------------------------------------------------------------
    def _start_hackrf(self) -> None:
        hackrf = hackrf_capture.load_hackrf()
        device = hackrf.HackRF(device_index=self.config.device_index)
        self._device = device
        device.sample_rate = self.config.fs_hz
        device.center_freq = self.config.freq_hz
        device.lna_gain = self.config.lna_gain_db
        device.vga_gain = self.config.vga_gain_db
        device.amplifier_on = self.config.amp_enabled
        device.bias_tee_on = False

        self.actual_fs = float(getattr(device, "sample_rate", self.config.fs_hz))
        self.actual_freq = float(
            getattr(device, "center_freq", self.config.freq_hz)
        )
        self.actual_gain = (
            self.config.lna_gain_db + self.config.vga_gain_db
            + (11 if self.config.amp_enabled else 0)
        )

        def callback(chunk: bytes) -> int:
            if not self._running:
                return 1
            try:
                values = np.frombuffer(chunk, dtype=np.int8)
                normalized = values.astype(np.float32) / 128.0
                if normalized.size & 1:
                    normalized = normalized[:-1]
                iq = (
                    normalized[0::2]
                    + 1j * normalized[1::2]
                ).astype(np.complex64)
                self._emit(iq)
            except Exception as exc:  # noqa: BLE001
                self._report_error(f"flux HackRF : {exc}")
                return 1
            return 0

        device.start_rx(callback)

    # ------------------------------------------------------------------
    def _start_usrp(self) -> None:
        uhd = usrp_capture.load_uhd()
        usrp = uhd.usrp.MultiUSRP(self.config.device_args)
        self._usrp = usrp
        usrp.set_rx_rate(self.config.fs_hz, 0)
        self.actual_fs = float(usrp.get_rx_rate(0))
        usrp.set_rx_freq(
            uhd.types.TuneRequest(self.config.freq_hz), 0
        )
        self.actual_freq = float(usrp.get_rx_freq(0))
        usrp.set_rx_gain(self.config.usrp_gain_db, 0)
        self.actual_gain = float(usrp.get_rx_gain(0))
        try:
            usrp.set_rx_antenna("RX2", 0)
        except Exception:  # noqa: BLE001
            pass

        stream_args = uhd.usrp.StreamArgs("fc32", "sc16")
        try:
            stream_args.channels = [0]
        except Exception:  # noqa: BLE001
            pass
        # Plus de trames en file absorbe les à-coups du thread graphique
        # (dessin Matplotlib) sans provoquer d'overflow USB.
        try:
            stream_args.args = "num_recv_frames=512"
        except Exception:  # noqa: BLE001
            pass
        self._streamer = usrp.get_rx_stream(stream_args)
        self._uhd = uhd
        self._thread = threading.Thread(
            target=self._usrp_loop, daemon=True
        )
        self._thread.start()

    def _usrp_loop(self) -> None:
        uhd = self._uhd
        streamer = self._streamer
        max_samps = int(streamer.get_max_num_samps())
        buffer = np.empty((1, max_samps), dtype=np.complex64)
        metadata = uhd.types.RXMetadata()
        started = False
        timeouts = 0
        try:
            start_cmd = uhd.types.StreamCMD(
                uhd.types.StreamMode.start_cont
            )
            start_cmd.stream_now = True
            streamer.issue_stream_cmd(start_cmd)
            started = True
            while self._running and not self._stop_event.is_set():
                try:
                    received = int(streamer.recv(buffer, metadata, 0.5))
                except Exception as exc:  # noqa: BLE001
                    self._report_error(f"flux UHD : {exc}")
                    break
                err = metadata.error_code
                none = getattr(
                    uhd.types.RXMetadataErrorCode, "none", None
                )
                if none is not None and err != none:
                    if "overflow" not in str(err).lower():
                        self._report_error(f"erreur UHD : {err}")
                        break
                if received <= 0:
                    timeouts += 1
                    if timeouts > 10:
                        self._report_error(
                            "flux UHD : aucun échantillon reçu (timeout)."
                        )
                        break
                    continue
                timeouts = 0
                self._emit(buffer[0, :received].copy())
        except Exception as exc:  # noqa: BLE001
            self._report_error(f"flux UHD : {exc}")
        finally:
            if started:
                try:
                    stop_cmd = uhd.types.StreamCMD(
                        uhd.types.StreamMode.stop_cont
                    )
                    streamer.issue_stream_cmd(stop_cmd)
                except Exception:  # noqa: BLE001
                    pass

    # ------------------------------------------------------------------
    def _start_rtl(self) -> None:
        rtlsdr = rtlsdr_capture.load_rtlsdr()
        sdr = rtlsdr.RtlSdr(int(self.config.rtl_device_index))
        self._sdr = sdr
        sdr.sample_rate = self.config.fs_hz
        self.actual_fs = float(sdr.sample_rate)
        sdr.center_freq = int(round(self.config.freq_hz))
        self.actual_freq = float(sdr.center_freq)
        if self.config.rtl_gain_db is None:
            sdr.gain = "auto"
            self.actual_gain = "auto"
        else:
            sdr.gain = float(self.config.rtl_gain_db)
            self.actual_gain = sdr.gain
        if int(self.config.rtl_ppm) != 0:
            try:
                sdr.freq_correction = int(self.config.rtl_ppm)
            except Exception:  # noqa: BLE001
                pass
        try:
            sdr.set_bias_tee(bool(self.config.rtl_bias_tee))
        except Exception:  # noqa: BLE001
            pass

        def callback(samples, context) -> None:
            if not self._running:
                return
            try:
                array = np.asarray(samples).astype(
                    np.complex64, copy=False
                )
                self._emit(array)
            except Exception as exc:  # noqa: BLE001
                self._report_error(f"flux RTL-SDR : {exc}")

        def run() -> None:
            try:
                sdr.read_samples_async(callback, num_samples=32768)
            except Exception as exc:  # noqa: BLE001
                if self._running:
                    self._report_error(f"flux RTL-SDR : {exc}")

        self._rtl_callback = callback
        self._thread = threading.Thread(target=run, daemon=True)
        self._thread.start()
