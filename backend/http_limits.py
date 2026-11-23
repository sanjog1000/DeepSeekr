"""Bounded HTTP framing shared by loopback gateway and embedding transport."""
import io
import socket
import time

HEADER_SECONDS = 2.0
HEADER_BYTES = 16384
BODY_SECONDS = 15.0

class DeadlineInput(io.RawIOBase):
    def __init__(self, connection):
        self.connection = connection
        self.deadline = time.monotonic() + HEADER_SECONDS
        self.header_bytes = 0
        self.in_headers = True

    def readable(self):
        return True

    def readinto(self, buffer):
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError('HTTP deadline expired')
        self.connection.settimeout(min(1.0, remaining))
        size = len(buffer)
        if self.in_headers:
            size = min(size, HEADER_BYTES - self.header_bytes)
            if size <= 0:
                raise ValueError('HTTP headers too large')
        count = self.connection.recv_into(buffer, size)
        if self.in_headers:
            self.header_bytes += count
        return count

class BoundedHeadersMixin:
    def setup(self):
        super().setup()
        self.rfile.close()
        self.deadline_input = DeadlineInput(self.connection)
        if hasattr(self.server, 'accepted_at'):
            with self.server.metrics_lock:
                accepted = self.server.accepted_at.get(self.connection, time.monotonic())
            self.deadline_input.deadline = accepted+HEADER_SECONDS
        self.rfile = io.BufferedReader(self.deadline_input, buffer_size=4096)

    def parse_request(self):
        if not super().parse_request():
            return False
        if len(self.raw_requestline) > 8192 or len(self.headers) > 64:
            self.send_error(431, 'Request headers too large')
            return False
        for key in ('Host', 'Content-Length', 'Origin', 'Transfer-Encoding'):
            if len(self.headers.get_all(key, [])) > 1:
                self.send_error(400, 'Duplicate framing header')
                return False
        self.deadline_input.in_headers = False
        self.deadline_input.deadline = time.monotonic() + BODY_SECONDS
        self.connection.settimeout(5)
        return True
