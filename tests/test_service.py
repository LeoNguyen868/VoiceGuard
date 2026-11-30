"""Tests of the service around the model: authentication, call storage, recordings, verification, number
lists, webhook, statistics and the public endpoints. They run on CPU with the ~2 M parameter random model
(VG_RANDOM=tiny), so scores are meaningless and every test relies only on rules that do not depend on them:
an unknown caller is raised to at least MEDIUM, a blacklisted caller is HIGH without scoring.

  python -m unittest discover -s tests -v
"""
import os
import secrets
import sqlite3
import sys
import tempfile
import time
import unittest
from pathlib import Path

TMP = Path(tempfile.mkdtemp(prefix="vg_test_"))
PASSWORD = secrets.token_urlsafe(16)
API_KEY = secrets.token_urlsafe(16)
(TMP / "samples").mkdir()
(TMP / "samples" / "clip.wav").write_bytes(b"RIFF0000WAVE")
(TMP / "secret.txt").write_text("outside the samples folder")
os.environ.update(VG_RANDOM="tiny", VG_DEVICE="cpu", VG_DB=str(TMP / "vg.db"), VG_RECORD_DIR=str(TMP / "rec"),
                  VG_AUDIT_LOG=str(TMP / "audit.jsonl"), VG_SAMPLES=str(TMP / "samples"), VG_API_KEY=API_KEY,
                  VG_ADMIN_PASSWORD=PASSWORD, VG_RECORD="flagged", VG_BATCH="0")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from voiceguard import api  # noqa: E402

PBX = {"Authorization": f"Bearer {API_KEY}"}
NUMBER = "0912345678"


def speech(seconds, seed=0):
    """Speech-like noise as 16 kHz signed 16-bit PCM bytes (loud enough to pass the silence check)."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 0.1, int(seconds * 16000)) * np.sin(np.linspace(0, 40 * np.pi, int(seconds * 16000))) ** 2
    return (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()


class ServiceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(api.app).__enter__()
        cls.sent = []
        cls._orig_webhook = api._webhook
        api._webhook = cls.sent.append

    @classmethod
    def tearDownClass(cls):
        api._webhook = cls._orig_webhook
        cls.client.__exit__(None, None, None)

    def login(self, client=None):
        c = client or self.client
        r = c.post("/v1/auth/login", data=dict(username="admin", password=PASSWORD))
        self.assertEqual(r.status_code, 200)
        return r

    def call(self, number, seconds=6.0):
        r = self.client.post("/v1/calls", data=dict(caller_number=number), headers=PBX)
        self.assertEqual(r.status_code, 200)
        cid = r.json()["call_id"]
        pcm = speech(seconds)
        for i in range(0, len(pcm), 64000):
            self.assertEqual(self.client.post(f"/v1/calls/{cid}/audio", content=pcm[i:i + 64000],
                                              headers=PBX).status_code, 200)
        end = self.client.post(f"/v1/calls/{cid}/end", headers=PBX)
        self.assertEqual(end.status_code, 200)
        return cid, end.json()

    # ---- public endpoints and authentication

    def test_health_is_minimal_without_login(self):
        c = TestClient(api.app)
        self.assertEqual(set(c.get("/health").json()), {"status", "model_loaded", "version"})
        self.login(c)
        self.assertIn("policy", c.get("/health").json())

    def test_console_endpoints_need_a_session_and_reject_the_pbx_key(self):
        c = TestClient(api.app)
        for path in ("/v1/calls", "/v1/stats", "/v1/numbers", "/v1/auth/me"):
            self.assertEqual(c.get(path).status_code, 401, path)
            self.assertEqual(c.get(path, headers=PBX).status_code, 403, path)
        self.assertEqual(c.post("/v1/calls", data=dict(caller_number="")).status_code, 401)

    def test_session_cookie_flags(self):
        r = self.login(TestClient(api.app))
        cookie = r.headers["set-cookie"].lower()
        self.assertIn("httponly", cookie)
        self.assertIn("samesite=strict", cookie)

    def test_lockout_after_five_failed_logins(self):
        c = TestClient(api.app)
        api._store().set_user("locktest", "right-password", "Kiểm thử")
        for _ in range(5):
            self.assertEqual(c.post("/v1/auth/login", data=dict(username="locktest", password="wrong")).status_code, 401)
        r = c.post("/v1/auth/login", data=dict(username="locktest", password="right-password"))
        self.assertEqual(r.status_code, 429)

    def test_password_is_hashed_with_pbkdf2(self):
        row = sqlite3.connect(os.environ["VG_DB"]).execute(
            "SELECT pw_salt, pw_hash FROM users WHERE username='admin'").fetchone()
        self.assertNotIn(PASSWORD, "".join(row))
        self.assertEqual(api._store().PBKDF2_ITERATIONS, 200000)

    def test_samples_need_login_and_stay_inside_their_folder(self):
        c = TestClient(api.app)
        self.assertEqual(c.get("/samples/clip.wav").status_code, 401)
        self.login(c)
        self.assertEqual(c.get("/samples/clip.wav").status_code, 200)
        self.assertEqual(c.get("/samples/../secret.txt").status_code, 404)
        self.assertEqual(c.get("/samples/%2e%2e/secret.txt").status_code, 404)
        self.assertEqual(c.get("/samples/..%2fsecret.txt").status_code, 404)

    # ---- calls, storage and recordings

    def test_unknown_caller_is_recorded_and_stored_without_the_number(self):
        cid, end = self.call(NUMBER)
        self.assertIn(end["max_level"], ("MEDIUM", "HIGH"))
        self.login()
        detail = self.client.get(f"/v1/calls/{cid}").json()
        self.assertEqual(detail["caller_masked"], "*******678")
        self.assertGreaterEqual(len(detail["windows"]), 2)
        rec = self.client.get(f"/v1/calls/{cid}/recording")
        self.assertEqual(rec.status_code, 200)
        self.assertEqual(rec.content[:4], b"RIFF")
        db = Path(os.environ["VG_DB"]).read_bytes()
        self.assertNotIn(NUMBER.encode(), db)
        self.assertNotIn(NUMBER, Path(os.environ["VG_AUDIT_LOG"]).read_text())

    def test_no_recording_when_recording_is_off(self):
        os.environ["VG_RECORD"] = "none"
        try:
            cid, _ = self.call("0987000111")
        finally:
            os.environ["VG_RECORD"] = "flagged"
        self.login()
        self.assertEqual(self.client.get(f"/v1/calls/{cid}/recording").status_code, 404)

    def test_expired_recordings_are_purged(self):
        d = api._rec_dir()
        old, new = d / "old.wav", d / "new.wav"
        old.write_bytes(b"x")
        new.write_bytes(b"x")
        past = time.time() - 31 * 86400
        os.utime(old, (past, past))
        api._purge_recordings()
        self.assertFalse(old.exists())
        self.assertTrue(new.exists())
        self.assertIsNotNone(api._state.get("purge_task"))

    # ---- verification, number lists, webhook, statistics

    def test_fraud_verdict_blacklists_the_caller_and_alerts(self):
        number = "0933222111"
        cid, _ = self.call(number)
        self.login()
        r = self.client.post(f"/v1/calls/{cid}/verdict", data=dict(verdict="fraud", note="kiểm thử"))
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["verdict"], "fraud")
        masks = [n["masked"] for n in self.client.get("/v1/numbers", params=dict(list="blacklist")).json()]
        self.assertIn("*******111", masks)
        self.sent.clear()
        opened = self.client.post("/v1/calls", data=dict(caller_number=number), headers=PBX).json()
        self.assertEqual(opened["caller_category"], "blacklist")
        self.assertEqual(opened["risk_level"], "HIGH")
        self.assertTrue(any(e["type"] == "alert" for e in self.sent))
        self.client.post(f"/v1/calls/{opened['call_id']}/end", headers=PBX)

    def test_hold_and_transfer_reach_the_webhook(self):
        cid, _ = self.call("0944555666")
        self.login()
        for action, expected in (("continue", False), ("hold", True), ("transfer", True)):
            self.sent.clear()
            self.assertEqual(self.client.post(f"/v1/calls/{cid}/action", data=dict(action=action)).status_code, 200)
            self.assertEqual(any(e["type"] == "action" for e in self.sent), expected, action)
        self.assertEqual(self.client.post(f"/v1/calls/{cid}/action", data=dict(action="delete")).status_code, 422)

    def test_number_lists_add_and_remove(self):
        self.login()
        self.assertEqual(self.client.post("/v1/numbers", data=dict(number="0955000999", list="registered")).status_code, 200)
        reg = self.client.get("/v1/numbers", params=dict(list="registered")).json()
        entry = next(n for n in reg if n["masked"] == "*******999")
        self.assertEqual(self.client.delete(f"/v1/numbers/{entry['key']}", params=dict(list="registered")).status_code, 200)
        self.assertEqual(self.client.delete(f"/v1/numbers/{entry['key']}", params=dict(list="registered")).status_code, 404)

    def test_stats_count_calls_by_peak_level(self):
        self.call("0966777888")
        self.login()
        s = self.client.get("/v1/stats").json()
        self.assertGreaterEqual(s["total"], 1)
        self.assertEqual(s["total"], (s["high"] or 0) + (s["medium"] or 0) + (s["low"] or 0) + (s["active"] or 0))


if __name__ == "__main__":
    unittest.main()
