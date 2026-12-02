"""Драйвер YDLIDAR T-mini Pro по UART.

ВАЖНО: протокол собран по документации серии ToF (T-mini / TG) и на реальном
железе ещё не проверялся. Если точки будут «мусором» — сначала снимите дамп
байтов (--dump-serial) и сверьте формат пакета с мануалом.

Формат пакета (предполагаемый):
    AA 55 | CT | LSN | FSA(2, LE) | LSA(2, LE) | CS | 3 * LSN байт
    sample: dist_mm(2, LE) + intensity(1)
    угол точки i: FSA + i * (LSA - FSA) / (LSN - 1)
    CS — XOR полей пакета (проверяется мягко, чтобы не терять данные).
"""

from __future__ import annotations

import math
import time

import numpy as np


class TminiLidar:
    def __init__(self, port: str, baudrate: int = 230400, timeout: float = 1.0, strict_checksum: bool = False):
        import serial  # pyserial

        self.ser = serial.Serial(port, baudrate=baudrate, timeout=timeout)
        self.strict_checksum = strict_checksum
        self._buf = bytearray()
        self._scan_angles: list[float] = []
        self._scan_ranges: list[float] = []
        self._last_angle = -1.0
        self._last = (np.empty(0), np.empty(0))
        self._max_points = 2000
        self._scan_complete = False

    def close(self) -> None:
        try:
            self.ser.close()
        except Exception:
            pass

    # ------------------------------------------------------------------
    def scan(self):
        """Читает порт до конца очередного оборота и отдаёт (angles, ranges)."""
        deadline = time.time() + 0.5
        while time.time() < deadline:
            chunk = self.ser.read(4096)
            if chunk:
                self._buf.extend(chunk)
                self._parse()
            if self._scan_complete:
                self._scan_complete = False
                angles = np.array(self._scan_angles, dtype=float)
                ranges = np.array(self._scan_ranges, dtype=float)
                self._last = (angles, ranges)
        return self._last

    # ------------------------------------------------------------------
    def _parse(self) -> None:
        buf = self._buf
        while True:
            start = buf.find(b"\xaa\x55")
            if start < 0:
                del buf[: max(0, len(buf) - 1)]
                return
            if start:
                del buf[:start]
            if len(buf) < 9:
                return

            ct = buf[2]
            lsn = buf[3]
            fsa = buf[4] | (buf[5] << 8)
            lsa = buf[6] | (buf[7] << 8)
            cs = buf[8]
            size = 9 + lsn * 3
            if len(buf) < size:
                return

            payload = bytes(buf[2:8])
            checksum = 0
            for b in payload:
                checksum ^= b
            if self.strict_checksum and checksum != cs:
                del buf[:1]
                continue

            data = bytes(buf[9:size])
            if lsn > 0:
                self._append_packet(fsa, lsa, lsn, data)
            del buf[:size]

    def _append_packet(self, fsa: int, lsa: int, lsn: int, data: bytes) -> None:
        start = fsa / 100.0
        end = lsa / 100.0
        if end < start:
            end += 360.0
        step = (end - start) / (lsn - 1) if lsn > 1 else 0.0

        for i in range(lsn):
            off = i * 3
            dist_mm = data[off] | (data[off + 1] << 8)
            if dist_mm == 0:
                continue
            angle = (start + step * i) % 360.0
            dist = dist_mm / 1000.0

            # новый оборот: угол резко уменьшился
            if self._scan_angles and self._last_angle - angle > 180.0:
                if len(self._scan_angles) > 20:
                    self._scan_complete = True
                self._scan_angles = []
                self._scan_ranges = []

            self._last_angle = angle
            if len(self._scan_angles) < self._max_points:
                self._scan_angles.append(angle)
                self._scan_ranges.append(dist)


def dump_raw(port: str, baudrate: int, seconds: float, path: str) -> None:
    """Сырой дамп порта в hex — для сверки протокола."""
    import serial

    ser = serial.Serial(port, baudrate=baudrate, timeout=0.2)
    deadline = time.time() + seconds
    total = 0
    with open(path, "w", encoding="utf-8") as fh:
        while time.time() < deadline:
            data = ser.read(4096)
            if not data:
                continue
            total += len(data)
            fh.write(data.hex())
            fh.write("\n")
    ser.close()
    print(f"Записано {total} байт в {path}")
