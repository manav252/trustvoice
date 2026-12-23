#!/usr/bin/env python3
"""Run the Noise Cleaner web page on this computer and open it in the browser.

    python3 scripts/noise_cleaner_web.py              # then http://localhost:8765
    python3 scripts/noise_cleaner_web.py --prepare    # only download what the page needs
    python3 scripts/noise_cleaner_web.py --site DIR   # copy the page, ready for a web host, to DIR

Standard library only. The first run downloads the noise filter and its runtime (about 40 MB) into
frontend/noise_cleaner/vendor/ and makes the windy voice sample; none of that goes into Git.
"""

import functools
import hashlib
import http.server
import io
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "frontend/noise_cleaner"
PORT = 8765
MODEL = (
    "https://huggingface.co/Ceva-IP/DPDFNet/resolve/dd6818d00f50c836fed43a6243ebe49116de5964/onnx/dpdfnet4.onnx",
    "42a386d3601922f474c4309927e1f471cce422e9bd8e3fd3967bb943bac36c01",
)
RUNTIME = (
    "https://registry.npmjs.org/onnxruntime-web/-/onnxruntime-web-1.22.0.tgz",
    "e293551f9d36d003e293d0f2937fee7b3dfdcef76d71d1449b55e2d4157c7aea",
)
RUNTIME_FILES = [
    "ort.wasm.min.js",
    "ort-wasm-simd-threaded.mjs",
    "ort-wasm-simd-threaded.wasm",
]


def download(what, url, sha256):
    print(f"Downloading {what} ...", flush=True)
    with urllib.request.urlopen(url, timeout=120) as r:
        data = r.read()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise SystemExit(f"{url} is damaged or has changed; not used. Run this again.")
    return data


def prepare():
    vendor = PAGE / "vendor"
    vendor.mkdir(exist_ok=True)
    if not (vendor / "dpdfnet4.onnx").exists():
        (vendor / "dpdfnet4.onnx").write_bytes(download("the noise filter (12 MB)", *MODEL))
    if not all((vendor / f).exists() for f in RUNTIME_FILES):
        data = download("its runtime", *RUNTIME)
        with tarfile.open(fileobj=io.BytesIO(data)) as t:
            for f in RUNTIME_FILES:
                (vendor / f).write_bytes(t.extractfile(f"package/dist/{f}").read())
    if not (PAGE / "windy_voice.wav").exists():
        data_dir = Path(os.environ.get("TRUSTVOICE_DATA_ROOT", Path.home() / "trustvoice-data"))
        sample = data_dir / "wind_sample/windy_voice.wav"
        if not sample.exists():
            print("Making the windy voice sample ...", flush=True)
            subprocess.run([sys.executable, ROOT / "scripts/fetch_noise_sample.py"], check=False)
        if sample.exists():
            shutil.copyfile(sample, PAGE / "windy_voice.wav")


LICENCES = {
    "DPDFNet-LICENSE.txt": "https://raw.githubusercontent.com/ceva-ip/DPDFNet/main/LICENSE",
    "onnxruntime-LICENSE.txt": "https://raw.githubusercontent.com/microsoft/onnxruntime/v1.22.0/LICENSE",
}


def site(folder):
    """Everything the page needs, with the licences, but without the voice sample."""
    (folder / "vendor").mkdir(parents=True, exist_ok=True)
    for f in ["index.html", "app.js", "dpdfnet.js", "gtcrn.js", "weights.js", "gtcrn-LICENSE.txt"]:
        shutil.copyfile(PAGE / f, folder / f)
    for f in ["dpdfnet4.onnx", *RUNTIME_FILES]:
        shutil.copyfile(PAGE / "vendor" / f, folder / "vendor" / f)
    for name, url in LICENCES.items():
        with urllib.request.urlopen(url, timeout=60) as r:
            (folder / "vendor" / name).write_bytes(r.read())
    (folder / ".nojekyll").touch()  # GitHub Pages: serve the files as they are


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".mjs": "text/javascript",
        ".wasm": "application/wasm",
    }

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_message(self, *args):
        pass


def open_page(url):
    if sys.platform == "darwin" and Path("/Applications/Google Chrome.app").exists():
        subprocess.run(["open", "-a", "Google Chrome", url], check=False)
    else:
        webbrowser.open(url)


def main():
    prepare()
    if "--prepare" in sys.argv:
        return 0
    if "--site" in sys.argv:
        site(Path(sys.argv[sys.argv.index("--site") + 1]))
        return 0
    url = f"http://localhost:{PORT}"
    handler = functools.partial(Handler, directory=str(PAGE))
    try:
        server = http.server.ThreadingHTTPServer(("127.0.0.1", PORT), handler)
    except OSError:
        raise SystemExit(f"Port {PORT} is in use. If the page already runs, open {url}") from None
    print(
        f"Noise Cleaner is running at {url}\nKeep this window open. Press Ctrl+C to stop.",
        flush=True,
    )
    open_page(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
