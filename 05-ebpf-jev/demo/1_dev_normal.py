#!/usr/bin/python3
"""Send four numbered datagrams to the guest's approved loopback service."""
import socket
from pathlib import Path

config = Path("/tmp/ebpf-jev-demo/config.yaml").read_text()
assert config.strip() == "service: demo"

with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as client:
    client.settimeout(2)
    client.connect(("127.0.0.1", 19998))
    for number in range(1, 5):
        message = f"ping {number}".encode()
        client.send(message)
        assert client.recv(64) == message

print("\033[92mOK: 4 packets delivered to local service\033[0m")
