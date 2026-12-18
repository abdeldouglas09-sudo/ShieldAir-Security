"""Local test receiver for ShieldAir alert webhooks (development only).

Listens on 127.0.0.1, checks every request's HMAC signature with the same
secret ShieldAir signs with, and prints one line per alert event, so you can see
exactly what a dispatch console would get and count repeats.

    export SHIELDAIR_DISPATCH_SECRET="$(python -c 'import secrets; print(secrets.token_hex(32))')"
    python scripts/webhook_receiver.py --port 8765 --log alerts_received.jsonl
    # in the site profile:  url: http://127.0.0.1:8765/alerts   secret_env: SHIELDAIR_DISPATCH_SECRET

Bad or missing signatures get HTTP 401 and a REJECTED line.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from shieldair.comms.signing import SignatureError, verify  # noqa: E402


def make_handler(secret: bytes, log_path: str | None):
    log = open(log_path, "a", encoding="utf-8") if log_path else None

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802 (http.server naming)
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            try:
                # HTTP header names are case-insensitive (urllib sends "X-shieldair-signature")
                verify(secret, body, {k: self.headers.get(k, "") for k in
                                      ("X-ShieldAir-Timestamp", "X-ShieldAir-Signature")})
            except SignatureError as exc:
                print(f"REJECTED {exc}", flush=True)
                self.send_response(401)
                self.end_headers()
                return
            msg = json.loads(body)
            a = msg["alert"]
            print(f"{msg['event']:<12} {a['id']} [{a['severity']}] {a['kind']} @ {a['zone']} "
                  f"x{a['occurrences']} cond={a.get('condition')} conf={a.get('confidence')} "
                  f"review={a.get('review')} evidence={len(a.get('evidence') or [])}", flush=True)
            if log is not None:
                log.write(json.dumps(msg) + "\n")
                log.flush()
            self.send_response(200)
            self.end_headers()

        def log_message(self, *args):  # keep the console to one line per alert
            pass

    return Handler


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--secret-env", default="SHIELDAIR_DISPATCH_SECRET")
    ap.add_argument("--log", help="also append every verified request as a JSON line here")
    a = ap.parse_args(argv)
    secret = os.environ.get(a.secret_env, "")
    if len(secret) < 32:
        print(f"set {a.secret_env} to at least 32 characters", file=sys.stderr)
        return 2
    srv = HTTPServer(("127.0.0.1", a.port), make_handler(secret.encode(), a.log))
    print(f"listening on http://127.0.0.1:{a.port}/alerts", file=sys.stderr)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
