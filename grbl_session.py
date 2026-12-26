"""Serial GRBL session for the CoreXY pen plotter.

Standalone copy of the proven beta3 serial layer (live_common.py), so
this project touches nothing outside its own directory. The behavior is
identical: open the port, wait out the Arduino auto-reset, send lines
one at a time and wait for the ``ok`` ack. Port auto-detection is
cross-platform (macOS / Linux / Windows COM ports).

Machine dialect defaults (grbl-servo profile):
    pen up   M3 S40
    pen down M3 S0
    feed     250 mm/min
Operator overrides: --up='M3 S45' --down='M3 S20'
"""

from __future__ import annotations

import re
import sys
import time

import serial

PEN_UP_DEFAULT = 'M3 S40'
PEN_DOWN_DEFAULT = 'M3 S0'
BAUD = 115200


def _overrides_from_argv():
    """--up=/--down= operator overrides, same convention as beta3."""
    up, down = PEN_UP_DEFAULT, PEN_DOWN_DEFAULT
    for arg in sys.argv:
        if arg.startswith('--up='):
            up = arg[5:]
        if arg.startswith('--down='):
            down = arg[7:]
    return up, down


PEN_UP, PEN_DOWN = _overrides_from_argv()


def _plausible_port(info):
    """Wired USB-serial candidates only (skips Bluetooth internals)."""
    desc = (info.description or '').lower()
    dev = (info.device or '').lower()
    if 'bluetooth' in desc:
        return False
    # macOS names every serial-ish thing /dev/cu.*; only wired USB
    # adapters are /dev/cu.usbmodem* or /dev/cu.usbserial*
    if dev.startswith('/dev/cu.') and not dev.startswith('/dev/cu.usb'):
        return False
    return True


def find_port():
    """First serial device that looks like an Arduino, on any OS.

    Works on macOS (/dev/cu.usbmodem*), Linux (/dev/ttyUSB*, /dev/ttyACM*)
    and Windows (COM3, ...) via pyserial's port list. Arduino boards are
    preferred; Bluetooth and other non-USB serial endpoints are skipped.
    """
    try:
        from serial.tools import list_ports
        infos = list(list_ports.comports())
    except Exception:
        infos = []

    fallback = None
    for info in infos:
        if not _plausible_port(info):
            continue
        if 'arduino' in (info.description or '').lower():
            return info.device
        if fallback is None:
            fallback = info
    if fallback is not None:
        return fallback.device
    raise SystemExit(
        'no serial port found — plug the Arduino in '
        '(on Windows you can pass --port COM3)')


class GrblSession:
    """Serial session with ok/error acknowledgement handling."""

    def __init__(self, port=None, baud=BAUD, pen_up=None, pen_down=None):
        self.pen_up_cmd = pen_up or PEN_UP
        self.pen_down_cmd = pen_down or PEN_DOWN
        self.ser = serial.Serial(port or find_port(), baud, timeout=0.3)
        time.sleep(2.5)  # Arduino auto-reset on port open

    def drain(self, t=0.4):
        buf = b''
        t0 = time.time()
        while time.time() - t0 < t:
            buf += self.ser.read(4096)
        return buf.decode(errors='replace')

    def cmd(self, line, timeout=180.0):
        """Send one line, wait for ok/error. Returns (ok, text)."""
        self.ser.write((line + '\n').encode())
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            for ln in self.drain(0.15).splitlines():
                ln = ln.strip()
                if ln == 'ok':
                    return True, 'ok'
                if ln.startswith(('error', 'ALARM')):
                    return False, ln
        return False, f'timeout waiting for ok: {line}'

    def status(self):
        self.ser.write(b'?')
        return self.drain(0.5)

    def pen_up(self):
        return self.cmd(self.pen_up_cmd)

    def pen_down(self):
        return self.cmd(self.pen_down_cmd)

    def close(self):
        try:
            self.ser.close()
        except Exception:
            pass


def stop_safely(session):
    """Feed-hold + pen up. Used by Ctrl-C handlers."""
    try:
        session.ser.write(b'!')
        time.sleep(0.3)
        session.ser.write((session.pen_up_cmd + '\n').encode())
        time.sleep(0.5)
        session.close()
    except Exception:
        pass


def stream_gcode(lines, port=None, pen_up=None, pen_down=None,
                 on_progress=None, stop_check=None):
    """Send G-code lines one by one with per-line acks.

    Returns (ok, sent, failed_line, error_text). `stop_check` may raise
    KeyboardInterrupt sources are handled by the caller's signal handler.
    """
    session = GrblSession(port=port, pen_up=pen_up, pen_down=pen_down)
    banner = session.drain(1.0)
    if 'grbl' not in banner.lower() and banner.strip():
        # not fatal: some adapters swallow the banner; the first ack decides
        print(f'[warn] unexpected banner: {banner.strip()[:60]!r}')
    sent = 0
    try:
        for i, line in enumerate(lines):
            s = line.split(';', 1)[0].strip()
            if not s:
                continue
            ok, text = session.cmd(s)
            if not ok:
                session.pen_up()
                session.close()
                return False, sent, s, text
            sent += 1
            if on_progress and sent % 25 == 0:
                on_progress(sent, len(lines))
        session.pen_up()
    except KeyboardInterrupt:
        stop_safely(session)
        return False, sent, None, 'interrupted by operator'
    finally:
        session.close()
    return True, sent, None, None
