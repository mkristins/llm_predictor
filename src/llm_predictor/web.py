"""Small local web interface for the model based compressor."""

import argparse
import gzip
import json
import logging
import struct
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import lzss

from . import compress


ASSET_DIR = Path(__file__).with_name("web_assets")
CODEC_LOCK = threading.Lock()
LOG = logging.getLogger("llm_predictor.web")


def encode(text):
    data = text.encode("utf-8")
    original_bytes = len(data)
    with CODEC_LOCK:
        words, first_id, count = compress.model_encoder(data)
    packed = compress.HEADER.pack(first_id, count) + struct.pack(f"<{len(words)}I", *words)
    bits = "".join(f"{byte:08b}" for byte in packed)
    lz77_bytes = len(lzss.compress(data))
    return {
        "bits": bits,
        "ratio": original_bytes / len(packed),
        "lz77_ratio": original_bytes / lz77_bytes if lz77_bytes else None,
        "gzip_ratio": original_bytes / len(gzip.compress(data)),
        "original_bytes": original_bytes,
        "packed_bytes": len(packed),
    }


def decode(bits):
    if not isinstance(bits, str):
        raise ValueError("Bits must be a string.")
    bit_text = "".join(bits.split())
    if not bit_text or any(char not in "01" for char in bit_text) or len(bit_text) % 32:
        raise ValueError("Paste 0s and 1s in groups of 32 bits.")
    encoded = bytes(
        int(bit_text[offset : offset + 8], 2)
        for offset in range(0, len(bit_text), 8)
    )
    if len(encoded) < compress.HEADER.size:
        raise ValueError("The bitstream has an invalid size.")
    first_id, count = compress.HEADER.unpack_from(encoded)
    word_count = (len(encoded) - compress.HEADER.size) // 4
    if word_count == 0 and first_id == count == 0:
        return {"text": ""}
    if word_count < 2:
        raise ValueError("The bitstream has an invalid header.")
    words = struct.unpack_from(f"<{word_count}I", encoded, compress.HEADER.size)
    if words[-1] == 0 and words[-2] < (1 << 31):
        raise ValueError("The bitstream contains an invalid initial state.")
    with CODEC_LOCK:
        _, model = compress.load_model()
        if first_id >= model.config.vocab_size:
            raise ValueError("The bitstream contains an invalid token ID.")
        try:
            output = compress.model_decompress(words, first_id, count)
        except IndexError as exc:
            raise ValueError("The bitstream ended before all text could be decoded.") from exc
    try:
        text = output.decode("utf-8")
    except UnicodeDecodeError:
        text = output.decode("latin-1")
    return {"text": text}


class Handler(BaseHTTPRequestHandler):
    server_version = "LLMPredictorWeb/1.0"

    def _json(self, status, value):
        payload = json.dumps(value, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _asset(self, name, content_type):
        path = ASSET_DIR / name
        try:
            payload = path.read_bytes()
        except OSError:
            self.send_error(404, "Web asset not found")
            return
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/":
            self._asset("index.html", "text/html; charset=utf-8")
        elif path == "/style.css":
            self._asset("style.css", "text/css; charset=utf-8")
        elif path == "/app.js":
            self._asset("app.js", "text/javascript; charset=utf-8")
        else:
            self.send_error(404)

    def do_POST(self):
        path = urlsplit(self.path).path
        if path not in ("/api/encode", "/api/decode"):
            self._json(404, {"error": "Unknown endpoint."})
            return
        try:
            if self.headers.get_content_type() != "application/json":
                raise ValueError("Send a JSON request with Content-Type application/json.")
            length = int(self.headers.get("Content-Length", ""))
            if length < 0:
                raise ValueError("Invalid request length.")
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("Request must be a JSON object.")
            if path == "/api/encode":
                value = payload.get("text")
                if not isinstance(value, str):
                    raise ValueError("Text must be a string.")
                result = encode(value)
            else:
                result = decode(payload.get("bits"))
            self._json(200, result)
        except (ValueError, struct.error) as exc:
            self._json(400, {"error": str(exc) or "Invalid request."})
        except Exception:
            LOG.exception("Codec request failed")
            self._json(500, {"error": "The model operation failed. See the server log for details."})

    def log_message(self, fmt, *args):
        LOG.info("%s - %s", self.address_string(), fmt % args)


def main():
    parser = argparse.ArgumentParser(description="Run the local compressor web UI.")
    parser.add_argument("--port", type=int, default=8000, help="HTTP port (default: 8000)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    LOG.info("Serving local UI at http://127.0.0.1:%d", server.server_port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        LOG.info("Stopping web server")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
