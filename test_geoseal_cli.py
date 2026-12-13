"""Offline regression tests for GeoSeal's public CLI contract."""
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile
import unittest


CLI = Path(__file__).with_name("aethermoore.py")


class GeoSealCLITest(unittest.TestCase):
    def setUp(self):
        self.key = secrets.token_hex(32)
        self.payload = "agent handoff: café 🌊".encode()

    def cli(self, *args, key=None, data=b""):
        env = dict(os.environ)
        env.pop("GEOSEAL_KEY", None)
        if key is not None:
            env["GEOSEAL_KEY"] = key
        return subprocess.run(
            [sys.executable, str(CLI), *args],
            input=data, capture_output=True, env=env, timeout=30,
        )

    def seal(self, command="geoseal-seal", key=None):
        return self.cli(command, "--lat", "0", "--lon", "0", "--tag",
                        "demo", key=key, data=self.payload)

    def envelope(self):
        result = self.seal(key=self.key)
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def verify(self, envelope, command="geoseal-verify", key=None, tag="demo"):
        return self.cli(command, "--sealed", json.dumps(envelope),
                        "--expect-tag", tag, key=key)

    def test_keyless_selftest(self):
        result = self.cli("selftest")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_missing_and_blank_keys_rejected(self):
        envelope = self.envelope()
        for key in (None, "", "   "):
            with self.subTest(key=key):
                for result in (self.seal(key=key), self.verify(envelope, key=key)):
                    self.assertEqual(result.returncode, 3)
                    self.assertEqual(result.stdout, b"")
                    self.assertIn(b"GEOSEAL_KEY is required", result.stderr)

    def test_round_trip_and_legacy_aliases(self):
        for command in ("geoseal-seal", "geoseal-encrypt"):
            sealed = self.seal(command, key=self.key)
            self.assertEqual(sealed.returncode, 0, sealed.stderr)
            for verify in ("geoseal-verify", "geoseal-decrypt"):
                result = self.verify(json.loads(sealed.stdout), verify, key=self.key)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout, self.payload)

    def test_token_handoff_over_stdio(self):
        payload = bytes(range(256))
        encoded = self.cli("encode", "--tongue", "KO", data=payload)
        self.assertEqual(encoded.returncode, 0, encoded.stderr)
        sealed = self.cli("geoseal-seal", "--lat", "0", "--lon", "0",
                          "--tag", "demo", key=self.key, data=encoded.stdout)
        self.assertEqual(sealed.returncode, 0, sealed.stderr)
        envelope = json.loads(sealed.stdout)
        verified = self.verify(envelope, key=self.key)
        self.assertEqual(verified.returncode, 0, verified.stderr)
        decoded = self.cli("decode", "--tongue", "KO", data=verified.stdout)
        self.assertEqual(decoded.returncode, 0, decoded.stderr)
        self.assertEqual(decoded.stdout, payload)

    def test_clay_rejects_missing_and_wrong_keys_without_overwriting(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "clay"
            args = ("train", "--home", str(home), "--status")
            missing = self.cli(*args)
            self.assertEqual(missing.returncode, 2, missing.stderr)
            self.assertIn(b"GEOSEAL_KEY is required", missing.stderr)
            self.assertFalse(home.exists())
            created = self.cli(*args, key=self.key)
            self.assertEqual(created.returncode, 0, created.stderr)
            state = home / "sessions" / "default" / "state.geoseal.json"
            original = state.read_bytes()
            wrong = self.cli(*args, key=secrets.token_hex(32))
            self.assertEqual(wrong.returncode, 2, wrong.stderr)
            self.assertIn(b"GeoSeal MAC mismatch", wrong.stderr)
            self.assertEqual(state.read_bytes(), original)

    def test_wrong_key_and_wrong_tag_rejected(self):
        sealed = self.envelope()
        for result in (self.verify(sealed, key=secrets.token_hex(32)),
                       self.verify(sealed, key=self.key, tag="another-recipient")):
            self.assertEqual(result.returncode, 3)
            self.assertEqual(result.stdout, b"")


if __name__ == "__main__":
    unittest.main()
