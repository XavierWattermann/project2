#!/usr/bin/env python3
"""
Project 2: Interactive 3D Hubble & JWST Galaxy Navigator - Web Server
Course: CEG6500 Computer Graphics
Author: Xavier Wattermann

Primary application runner:

Usage:
    # Run the live server (default on port 8050):
    python app.py

    # Run on a custom port or host:
    python app.py --port 5000 --host 0.0.0.0

    # Run with a specific default dataset:
    python app.py --dataset hudf_complete

    # Export standalone index.html for GitHub Pages or offline archiving:
    python app.py --export
"""

import argparse
import json
import os
import sys
import urllib.parse
from http import HTTPStatus
from http.server import HTTPServer, SimpleHTTPRequestHandler

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from build_navigator import build_navigator, discover_datasets, process_dataset


class DatasetCache:
    """In-memory cache for processed datasets and generated JSON/HTML."""

    def __init__(self, datasets, default_dataset_id=None):
        self.datasets = datasets
        self.dataset_map = {ds["id"]: ds for ds in datasets}
        self.default_dataset_id = default_dataset_id or (
            datasets[0]["id"] if datasets else None
        )
        self.bundles = {}
        self.json_payloads = {}
        self.cached_index_html = None

    def get_bundle(self, ds_id):
        if ds_id not in self.dataset_map:
            return None
        if ds_id not in self.bundles:
            self.bundles[ds_id] = process_dataset(self.dataset_map[ds_id])
        return self.bundles[ds_id]

    def get_dataset_json(self, ds_id):
        if ds_id not in self.json_payloads:
            bundle = self.get_bundle(ds_id)
            if bundle is None:
                return None
            self.json_payloads[ds_id] = json.dumps(bundle).encode("utf-8")
        return self.json_payloads[ds_id]

    def get_index_html(self):
        if self.cached_index_html is None:
            if self.default_dataset_id:
                self.get_bundle(self.default_dataset_id)
            self.cached_index_html = build_navigator(
                datasets=self.datasets,
                out_html=None,
                default_dataset_id=self.default_dataset_id,
                server_mode=True,
                precomputed=self.bundles,
            ).encode("utf-8")
        return self.cached_index_html


class GalaxyNavigatorHandler(SimpleHTTPRequestHandler):
    """HTTP Request Handler serving the dynamic WebGL Navigator and dataset API."""

    def __init__(self, *args, cache=None, **kwargs):
        self.cache = cache
        super().__init__(*args, directory=SCRIPT_DIR, **kwargs)

    def do_GET(self):
        parsed_url = urllib.parse.urlparse(self.path)
        path = parsed_url.path

        # Root route: Serve lightweight Server Mode HTML (active dataset only)
        if path in ("/", "/index.html"):
            content = self.cache.get_index_html()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)
            return

        # Single-dataset JSON endpoint for dynamic switching
        if path == "/api/dataset":
            query = urllib.parse.parse_qs(parsed_url.query)
            ds_id = query.get("id", [None])[0]
            payload = self.cache.get_dataset_json(ds_id) if ds_id else None
            if payload is None:
                self.send_response(HTTPStatus.NOT_FOUND)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"error": "Dataset not found"}')
                return

            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return

        # Dataset metadata list route
        if path == "/api/datasets":
            payload = json.dumps(
                [
                    {
                        "id": ds["id"],
                        "name": ds["name"],
                        "short_name": ds["short_name"],
                        "description": ds["description"],
                        "path": ds["path"],
                    }
                    for ds in self.cache.datasets
                ]
            ).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return

        # Export endpoint: Save standalone offline index.html
        if path == "/api/export":
            out_file = os.path.join(SCRIPT_DIR, "index.html")
            for ds in self.cache.datasets:
                self.cache.get_bundle(ds["id"])
            build_navigator(
                datasets=self.cache.datasets,
                out_html=out_file,
                default_dataset_id=self.cache.default_dataset_id,
                server_mode=False,
                precomputed=self.cache.bundles,
            )
            msg = b'{"status": "success", "file": "index.html"}'
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(msg)))
            self.end_headers()
            self.wfile.write(msg)
            return

        # Healthcheck endpoint
        if path == "/healthz":
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            self.wfile.write(b"OK")
            return

        return super().do_GET()

    def log_message(self, format, *args):
        sys.stderr.write(f"[{self.log_date_time_string()}] {format % args}\n")


def run_server(host="0.0.0.0", port=8050, datasets=None, default_dataset_id=None):
    if datasets is None:
        datasets = discover_datasets(SCRIPT_DIR)

    cache = DatasetCache(datasets, default_dataset_id=default_dataset_id)

    print("=" * 72)
    print(" Project 2: Starting Multi-Dataset 3D Galaxy Navigator Live Server")
    print("=" * 72)
    print("[*] Building initial active dataset in memory (Server Mode)...")
    html_bytes = cache.get_index_html()
    print(f"[✓] Server ready! Initial HTML payload: {len(html_bytes) / 1024.0:,.1f} KB")

    def handler_factory(*args, **kwargs):
        return GalaxyNavigatorHandler(*args, cache=cache, **kwargs)

    httpd = HTTPServer((host, port), handler_factory)
    display_host = "localhost" if host in ("0.0.0.0", "127.0.0.1") else host
    print("\n" + "-" * 72)
    print(f" [★] Live Server Running at: http://{display_host}:{port}")
    print(f"     Available Datasets: {len(datasets)} (loaded on demand)")
    for ds in datasets:
        print(f"       • {ds['name']}")
    print("     Press Ctrl+C to stop the server.")
    print("-" * 72 + "\n")

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[*] Shutting down server gracefully...")
        httpd.server_close()


def main():
    parser = argparse.ArgumentParser(
        description="Run the 3D Galaxy Navigator Live Server or Export HTML"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("PORT", 8050)),
        help="Port to bind (default: $PORT or 8050)",
    )
    parser.add_argument(
        "--host",
        type=str,
        default=os.environ.get("HOST", "0.0.0.0"),
        help="Host to bind (default: 0.0.0.0)",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Default active dataset ID (e.g. hudf_curated, hudf_complete)",
    )
    parser.add_argument(
        "--export",
        action="store_true",
        help="Export standalone index.html and exit without running the server",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="index.html",
        help="Output file for --export (default: index.html)",
    )
    args = parser.parse_args()

    datasets = discover_datasets(SCRIPT_DIR)

    if args.export:
        out_path = args.out
        if not os.path.isabs(out_path):
            out_path = os.path.join(SCRIPT_DIR, out_path)
        build_navigator(
            datasets=datasets,
            out_html=out_path,
            default_dataset_id=args.dataset,
            server_mode=False,
        )
        sys.exit(0)

    run_server(
        host=args.host,
        port=args.port,
        datasets=datasets,
        default_dataset_id=args.dataset,
    )


if __name__ == "__main__":
    main()
