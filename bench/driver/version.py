"""Harness version = sha256 over the C++ sources (bench/cpp/*) in sorted order."""
import hashlib
import os
import platform

CPP_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'cpp')


def harness_version(cpp_dir=CPP_DIR):
    h = hashlib.sha256()
    for name in sorted(os.listdir(cpp_dir)):
        p = os.path.join(cpp_dir, name)
        if os.path.isfile(p):
            h.update(name.encode())
            with open(p, 'rb') as f:
                h.update(f.read())
    return h.hexdigest()[:16]


def machine_name():
    return os.environ.get('MB_MACHINE') or platform.node().split('.')[0]
