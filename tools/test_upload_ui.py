"""Run with: python -m unittest discover -s tools -p 'test_*.py'."""
import argparse
from collections import deque
import http.client
import json
import os
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import library_server as server
import scene_progress as progress


class UploadUiTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        (self.root / "scenes").mkdir()
        (self.root / "uploads").mkdir()
        (self.root / "scenes" / "demo.pds").write_bytes(b"PDS0" + b"\x00" * 1024)
        (self.root / "scenes" / "demo.json").write_text(
            json.dumps({"id": "demo", "title": "Demo Scene", "format": "pds1"}),
            encoding="utf-8",
        )
        opts = argparse.Namespace(
            pipeline="true",
            sharp_dir="",
            sharp_pythonpath="",
            tools_dir=str(Path(__file__).parent),
            max_splats=100,
            reveal_scale=0.86,
            mirror_x=True,
        )
        for ctx in (
            patch.object(server, "LIB", root.name, create=True),
            patch.object(server, "OPTS", opts, create=True),
            patch.object(server, "BUNDLED", {"demo"}),
            patch.object(server, "JOBS", {}),
            patch.object(server, "JOB_QUEUE", deque()),
            patch.object(server, "_QUEUE_WORKER", None),
            patch.object(server, "SCENES", {}),
        ):
            ctx.start()
            self.addCleanup(ctx.stop)
        server.refresh()
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self._stop_server)

    def _stop_server(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5)

    def _request(self, method: str, path: str, body: bytes | None = None, headers: dict | None = None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            conn.request(method, path, body=body, headers=headers or {})
            resp = conn.getresponse()
            return resp.status, dict(resp.getheaders()), resp.read()
        finally:
            conn.close()

    def test_root_page_is_mobile_first_and_gradient_free(self):
        status, headers, body = self._request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn("text/html", headers.get("Content-Type", ""))
        html_text = body.decode("utf-8")
        self.assertIn('<html lang="en">', html_text)
        self.assertIn("viewport-fit=cover", html_text)
        self.assertIn("PinchDrop", html_text)
        self.assertIn('id="lang-en"', html_text)
        self.assertIn('id="lang-ru"', html_text)
        self.assertIn('data-lang="en" aria-pressed="true"', html_text)
        self.assertIn("Choose a photo", html_text)
        self.assertNotIn("gradient(", html_text.lower())

    def test_scenes_and_jobs_include_ui_metadata(self):
        status, _, body = self._request("GET", "/api/scenes")
        self.assertEqual(status, 200)
        scenes = json.loads(body)["scenes"]
        self.assertEqual(len(scenes), 1)
        self.assertEqual(scenes[0]["id"], "demo")
        self.assertTrue(scenes[0]["bundled"])

        rep = progress.SceneProgress("job1", "Lake", custom=False)
        rep.stage("Converting splats")
        server.JOBS["job1"] = {
            "id": "job1", "title": "Lake", "state": "running",
            "progress": rep, "log": [],
        }
        server.JOBS["job2"] = {
            "id": "job2", "title": "Broken", "state": "error",
            "log": ["[pipeline] sharp predict failed"],
        }
        status, _, body = self._request("GET", "/api/jobs")
        self.assertEqual(status, 200)
        jobs = json.loads(body)
        self.assertEqual(jobs["job1"]["stage"], "Converting splats")
        self.assertIsInstance(jobs["job1"]["percent"], int)
        self.assertEqual(jobs["job2"]["error"], "[pipeline] sharp predict failed")

    def test_upload_supports_json_and_redirect_responses(self):
        boundary = "----PinchDropTestBoundary"
        payload = (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="title"\r\n\r\n'
            "Test Sunset\r\n"
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="photo"; filename="sunset"\r\n'
            "Content-Type: image/jpeg\r\n\r\n"
            "fake-jpg-bytes\r\n"
            f"--{boundary}--\r\n"
        ).encode("utf-8")
        headers = {"Content-Type": f"multipart/form-data; boundary={boundary}"}

        with patch.object(server, "worker"):
            status, _, body = self._request(
                "POST", "/upload", body=payload, headers={**headers, "Accept": "application/json"},
            )
            self.assertEqual(status, 200)
            data = json.loads(body)
            self.assertTrue(data["ok"])
            self.assertEqual(data["title"], "Test Sunset")
            # Extensionless upload filename falls back cleanly to .jpg
            self.assertTrue(server.JOBS[data["id"]]["photo"].endswith(".jpg"))

            status, resp_headers, _ = self._request("POST", "/upload", body=payload, headers=headers)
            self.assertEqual(status, 303)
            self.assertEqual(resp_headers.get("Location"), "/")
            t = server._QUEUE_WORKER
            if t is not None:
                t.join(timeout=5)
