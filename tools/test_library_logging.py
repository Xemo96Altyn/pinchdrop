import contextlib
import http.client
import io
import os
import sys
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(__file__))
import library_server


class LoggingTestHandler(library_server.Handler):
    def do_GET(self):
        if self.path == "/not-modified":
            self.send_response(304)
            self.end_headers()
            return
        if self.path == "/error":
            self.send_error(500, "test failure")
            return
        super().do_GET()


class RequestLoggingTest(unittest.TestCase):
    def test_access_logs_keep_errors_and_mutations_only(self):
        previous_library = library_server.LIB
        previous_scenes = dict(library_server.SCENES)
        try:
            with tempfile.TemporaryDirectory() as root:
                library_server.LIB = root
                os.makedirs(library_server.scene_dir())
                output = io.StringIO()
                with contextlib.redirect_stderr(output):
                    server = ThreadingHTTPServer(("127.0.0.1", 0), LoggingTestHandler)
                    thread = threading.Thread(target=server.serve_forever, daemon=True)
                    thread.start()
                    try:
                        connection = http.client.HTTPConnection(*server.server_address, timeout=3)
                        try:
                            for method, path, expected in (
                                ("GET", "/", 200),
                                ("GET", "/api/jobs", 200),
                                ("GET", "/not-modified", 304),
                                ("GET", "/missing", 404),
                                ("GET", "/error", 500),
                                ("POST", "/api/rescan", 200),
                            ):
                                with self.subTest(method=method, path=path):
                                    connection.request(method, path)
                                    response = connection.getresponse()
                                    response.read()
                                    self.assertEqual(response.status, expected)
                        finally:
                            connection.close()
                    finally:
                        server.shutdown()
                        thread.join()
                        server.server_close()
        finally:
            library_server.LIB = previous_library
            library_server.SCENES.clear()
            library_server.SCENES.update(previous_scenes)

        logs = output.getvalue()
        self.assertNotIn("GET / HTTP/1.1", logs)
        self.assertNotIn("GET /api/jobs HTTP/1.1", logs)
        self.assertNotIn("GET /not-modified HTTP/1.1", logs)
        self.assertIn('"GET /missing HTTP/1.1" 404', logs)
        self.assertIn("code 404, message Not Found", logs)
        self.assertIn('"GET /error HTTP/1.1" 500', logs)
        self.assertIn("code 500, message test failure", logs)
        self.assertIn('"POST /api/rescan HTTP/1.1" 200', logs)


if __name__ == "__main__":
    unittest.main()
