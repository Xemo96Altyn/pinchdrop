import contextlib
import io
import unittest
from unittest.mock import Mock, patch

import library_server as server


class LibraryDiscoveryTests(unittest.TestCase):
    def test_primary_port_uses_default_bind_even_on_windows(self):
        primary = Mock()
        output = io.StringIO()
        with patch.object(server.socket, "socket", return_value=primary) as open_socket, \
                patch.object(server.socket, "SO_EXCLUSIVEADDRUSE", 123, create=True), \
                contextlib.redirect_stdout(output):
            self.assertIs(server.open_discovery_socket(8080), primary)
        open_socket.assert_called_once()
        primary.setsockopt.assert_not_called()
        primary.bind.assert_called_once_with(("", 47831))
        primary.close.assert_not_called()

    def test_windows_access_error_uses_fallback(self):
        primary = Mock()
        primary.bind.side_effect = OSError(10013, "access forbidden")
        fallback = Mock()
        stdout, stderr = io.StringIO(), io.StringIO()
        with patch.object(server.socket, "socket", side_effect=[primary, fallback]), \
                contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            self.assertIs(server.open_discovery_socket(8081), fallback)
        primary.close.assert_called_once()
        fallback.bind.assert_called_once_with(("", 47832))
        self.assertIn("47831", stderr.getvalue())
        self.assertIn("http://<PC-LAN-IP>:8081", stdout.getvalue())

    def test_both_ports_in_use_reports_conflict_and_manual_sync(self):
        sockets = [Mock(), Mock()]
        for sock in sockets:
            sock.bind.side_effect = OSError(10048, "address already in use")
        output = io.StringIO()
        with patch.object(server.socket, "socket", side_effect=sockets), \
                patch.object(server.sys, "platform", "win32"), contextlib.redirect_stderr(output):
            self.assertIsNone(server.open_discovery_socket(8081))
        for sock in sockets:
            sock.close.assert_called_once()
        self.assertIn("neither UDP port could be bound", output.getvalue())
        self.assertIn("Get-NetUDPEndpoint -LocalPort 47831,47832", output.getvalue())
        self.assertIn("web library is still available", output.getvalue())
        self.assertIn("http://<PC-LAN-IP>:8081", output.getvalue())


if __name__ == "__main__":
    unittest.main()
