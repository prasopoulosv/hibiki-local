"""A port another program holds doesn't stop Hibiki: the launcher picks a free
one for this run and tells every part, through HIBIKI_<NAME>_PORT."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from hibiki import app, config, personas, procs, system  # noqa: E402


def busy(*ports):
    return patch.object(system, "port_free", lambda port: port not in ports)


class ChoosePortsTests(unittest.TestCase):
    def test_free_defaults_are_kept(self):
        with busy():
            self.assertEqual(config.choose_ports(), {k: v for k, v in config.PORTS.items() if k != "app"})

    def test_a_taken_port_gets_the_next_free_one(self):
        with busy(8000):
            chosen = config.choose_ports()
        self.assertEqual(chosen["service_generation"], 8001)
        self.assertEqual(chosen["service"], config.PORTS["service"])

    def test_never_takes_another_parts_port(self):
        # 8000 and 8001 are taken; 8002 is free but belongs to Generation.
        with busy(8000, 8001):
            chosen = config.choose_ports()
        self.assertEqual(chosen["service_generation"], 8003)
        self.assertEqual(chosen["generation"], 8002)
        self.assertEqual(len(set(chosen.values())), len(chosen))

    def test_a_port_an_old_hibiki_holds_is_kept(self):
        # So the page offers "Stop the old Hibiki" rather than running two copies.
        with busy(config.PORTS["service"]):
            chosen = config.choose_ports(keep={config.PORTS["service"]})
        self.assertEqual(chosen["service"], config.PORTS["service"])


class UsePortsTests(unittest.TestCase):
    def setUp(self):
        saved = dict(config.PORTS)
        self.addCleanup(config.use_ports, saved)

    def test_every_part_learns_the_chosen_ports(self):
        config.use_ports({**config.PORTS, "service": 5012, "client": 5183})
        services = {s.name: s for s in config.SERVICES}
        self.assertEqual(services["service-client"].port, 5012)
        self.assertEqual(services["client"].port, 5183)
        self.assertEqual(config.CHAT_URL, "http://127.0.0.1:5183")
        self.assertEqual(config.client_settings()["SERVICE_URL"], "http://127.0.0.1:5012/api/")
        environment = procs.child_environment()
        self.assertEqual(environment["HIBIKI_SERVICE_PORT"], "5012")
        self.assertEqual(environment["HIBIKI_CLIENT_PORT"], "5183")

    def test_a_part_started_with_a_port_uses_it(self):
        # The chat page server (and the Service's /config.json) import hibiki.config
        # in their own process; they must see the launcher's choice.
        result = subprocess.run(
            [sys.executable, "-c", "from hibiki import config; print(config.CLIENT_PORT, config.SERVICE_PORT)"],
            env={**os.environ, "HIBIKI_CLIENT_PORT": "5999", "HIBIKI_SERVICE_PORT": "5998"},
            cwd=REPO, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.stdout.split(), ["5999", "5998"], result.stderr)


class AppPortTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        patcher = patch.object(config, "ROOT", Path(tmp.name))
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_the_page_moves_when_another_program_has_its_port(self):
        with patch.object(app, "hello", return_value=False), busy(config.APP_PORT):
            self.assertEqual(app.find_or_choose_port(), (config.APP_PORT + 1, False))

    def test_a_second_start_finds_the_page_where_it_moved(self):
        with patch.object(app, "hello", return_value=False), busy(config.APP_PORT):
            port, _ = app.find_or_choose_port()
        with patch.object(app, "hello", side_effect=lambda p: p == port):
            self.assertEqual(app.find_or_choose_port(), (port, True))


if __name__ == "__main__":
    unittest.main()
