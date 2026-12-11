"""Download and verify the two official CytoSAE checkpoints."""
import argparse
import hashlib
import http.client
import logging
import os
import tempfile
import time
import shutil
from pathlib import Path
import urllib.request

from deployment_paths import CHECKPOINTS, add_root, checkpoint_dir


class HTTPSRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not newurl.startswith("https://"):
            raise ValueError(f"Refusing non-HTTPS redirect: {newurl}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def verify(path, size, expected_md5):
    if path.stat().st_size != size:
        raise ValueError(f"{path}: expected {size} bytes, found {path.stat().st_size}")
    md5, sha256 = hashlib.md5(), hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            md5.update(chunk)
            sha256.update(chunk)
    if md5.hexdigest() != expected_md5:
        raise ValueError(f"{path}: MD5 mismatch, observed {md5.hexdigest()}")
    return sha256.hexdigest()


def acquire(directory, spec, verify_only, downloads=None, import_only=False):
    name, size, md5, url = spec
    final = directory / name
    if final.exists() or verify_only:
        sha256 = verify(final, size, md5)
    elif downloads is not None and (downloads / name).is_file():
        candidate = downloads / name
        verify(candidate, size, md5)
        with tempfile.NamedTemporaryFile(dir=directory, prefix=name + ".", suffix=".import",
                                         delete=False) as stream:
            temporary = Path(stream.name)
            with candidate.open("rb") as source:
                shutil.copyfileobj(source, stream)
        sha256 = verify(temporary, size, md5)
        os.link(temporary, final)
        temporary.unlink()
        candidate.unlink()
    elif import_only:
        raise FileNotFoundError(f"No official file named {name} in {downloads}")
    else:
        opener = urllib.request.build_opener(HTTPSRedirect())
        request = urllib.request.Request(url, headers={"Accept-Encoding": "identity"})
        with tempfile.NamedTemporaryFile(dir=directory, prefix=f"{name}.", suffix=".part",
                                         delete=False) as destination:
            temporary = directory / os.path.basename(destination.name)
            logging.info("Downloading %s to %s", name, temporary)
            received = 0
            start = last = time.monotonic()
            with opener.open(request, timeout=20) as response:
                logging.info("HTTP %s %s", response.status, response.url)
                if response.status != 200 or response.headers.get("Content-Range"):
                    raise ValueError(f"Expected full HTTP 200 response, got {response.status}")
                length = response.headers.get("Content-Length")
                if length is not None and int(length) != size:
                    raise ValueError(f"Unexpected Content-Length {length}, expected {size}")
                for chunk in iter(lambda: response.read(256 * 1024), b""):
                    if time.monotonic() - start > 180:
                        raise TimeoutError("180-second transfer budget reached")
                    received += len(chunk)
                    if received > size:
                        raise ValueError("Response exceeded official file size")
                    destination.write(chunk)
                    now = time.monotonic()
                    if now - last >= 1 or received == size:
                        print(f"{name}: {received / size:6.1%}  "
                              f"{received / max(now - start, 0.001) / 1048576:.2f} MiB/s",
                              flush=True)
                        last = now
        sha256 = verify(temporary, size, md5)
        # Atomic publication without overwriting an existing file, even across concurrent runs.
        os.link(temporary, final)
        temporary.unlink()
    logging.info("VERIFIED %s bytes=%d md5=%s sha256=%s", final, size, md5, sha256)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_root(parser)
    parser.add_argument("--weight", choices=["all", *CHECKPOINTS], default="all")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--downloads", type=Path, default=Path.home() / "Downloads" if os.name == "posix" else None)
    parser.add_argument("--import-only", action="store_true")
    args = parser.parse_args()
    directory = checkpoint_dir(args.root)
    if not args.verify_only:
        if not args.root.is_dir():
            parser.error(f"Project root does not exist: {args.root}")
        directory.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if not args.verify_only:
        handler = logging.FileHandler(directory / "download.log", encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logging.getLogger().addHandler(handler)
    selected = CHECKPOINTS if args.weight == "all" else [args.weight]
    failed = False
    for key in selected:
        started = time.monotonic()
        try:
            acquire(directory, CHECKPOINTS[key], args.verify_only, args.downloads, args.import_only)
        except KeyboardInterrupt:
            logging.error("%s interrupted. Any temporary file was retained.", key)
            return 130
        except (OSError, ValueError, http.client.HTTPException) as exc:
            logging.error("%s FAILED: %s", key, exc)
            failed = True
        finally:
            name = CHECKPOINTS[key][0]
            partials = {p.name: p.stat().st_size for p in directory.glob(name + ".*") if p.is_file()}
            logging.info("%s elapsed=%.2fs retained_bytes=%s", key, time.monotonic() - started, partials)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
