"""Tests for the cross-platform serial port detection (no hardware needed)."""

from types import SimpleNamespace

import grbl_session as gs


def _info(device, description):
    return SimpleNamespace(device=device, description=description)


class TestPlausiblePort:
    def test_macos_arduino(self):
        assert gs._plausible_port(
            _info('/dev/cu.usbmodem14201', 'Arduino Uno'))

    def test_macos_usb_serial(self):
        assert gs._plausible_port(
            _info('/dev/cu.usbserial-A50285BI', 'USB Serial Port'))

    def test_macos_bluetooth_headset_skipped(self):
        assert not gs._plausible_port(
            _info('/dev/cu.soundcoreQ20i', 'n/a'))

    def test_macos_bluetooth_incoming_skipped(self):
        assert not gs._plausible_port(
            _info('/dev/cu.Bluetooth-Incoming-Port', 'n/a'))

    def test_windows_arduino(self):
        assert gs._plausible_port(_info('COM3', 'Arduino Uno'))

    def test_windows_bluetooth_com_port_skipped(self):
        assert not gs._plausible_port(
            _info('COM5', 'Bluetooth Serial Port'))

    def test_linux_usb_serial(self):
        assert gs._plausible_port(_info('/dev/ttyUSB0', 'USB Serial Port'))

    def test_linux_acm(self):
        assert gs._plausible_port(_info('/dev/ttyACM0', 'Arduino Uno'))
