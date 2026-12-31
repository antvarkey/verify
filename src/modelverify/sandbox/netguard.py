"""In-process egress guard.

Stops accidents and ordinary library calls, not hostile native code: do not run
untrusted model code behind this alone. See docs/ENVIRONMENT_ASSURANCE_PLAN.md.
"""

from __future__ import annotations

import ipaddress
import socket
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from typing import Any


class NetworkBlocked(RuntimeError):
    pass


def _allowed(address: Any, allow: frozenset[str]) -> bool:
    if not isinstance(address, tuple):  # AF_UNIX etc. are local IPC
        return True
    host = str(address[0])
    if host in allow:
        return True
    if "127.0.0.1" in allow:
        try:
            return ipaddress.ip_address(host).is_loopback
        except ValueError:
            return host == "localhost"
    return False


@contextmanager
def no_network(allow_hosts: Iterable[str] = ()) -> Iterator[None]:
    allow = frozenset(allow_hosts)
    o_connect, o_connect_ex = socket.socket.connect, socket.socket.connect_ex
    o_sendto, o_gai = socket.socket.sendto, socket.getaddrinfo

    def guard(address: Any) -> None:
        if not _allowed(address, allow):
            raise NetworkBlocked(f"blocked network access to {address!r}")

    def connect(self: socket.socket, address: Any) -> None:
        guard(address)
        o_connect(self, address)

    def connect_ex(self: socket.socket, address: Any) -> int:
        guard(address)
        return o_connect_ex(self, address)

    def sendto(self: socket.socket, data: Any, *args: Any) -> int:
        guard(args[-1])
        return o_sendto(self, data, *args)

    def getaddrinfo(host: Any, *args: Any, **kw: Any) -> Any:
        # DNS is itself an exfiltration channel: block lookups, not just connects.
        guard((host, 0))
        return o_gai(host, *args, **kw)

    socket.socket.connect = connect  # type: ignore[assignment,method-assign]
    socket.socket.connect_ex = connect_ex  # type: ignore[assignment,method-assign]
    socket.socket.sendto = sendto  # type: ignore[assignment,method-assign]
    socket.getaddrinfo = getaddrinfo
    try:
        yield
    finally:
        socket.socket.connect = o_connect  # type: ignore[method-assign]
        socket.socket.connect_ex = o_connect_ex  # type: ignore[method-assign]
        socket.socket.sendto = o_sendto  # type: ignore[method-assign]
        socket.getaddrinfo = o_gai
