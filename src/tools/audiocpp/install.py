"""Install a pinned audio.cpp build and optional models outside the app.

Only the local user runs this tool. The service never downloads or builds code.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request

HERE = Path(__file__).resolve().parent
CATALOG = json.loads((HERE / "catalog.json").read_text(encoding="utf-8"))
UPSTREAM = "https://github.com/0xShug0/audio.cpp.git"
PIN = "97ec89001d49c9b51e4f15d659e5175195c04af7"
FAMILIES = "full"
DEVICES = ("cpu", "cuda", "metal", "hip", "vulkan")
SERVER = "audiocpp_server.exe" if os.name == "nt" else "audiocpp_server"


def write_notices(source, output, patches):
    """Preserve attribution for the server and vendored libraries in one file."""
    paths = sorted(
        path for folder in ("external", "assets", "src")
        for path in (source / folder).rglob("*")
        if path.is_file() and path.name.upper().startswith(("LICENSE", "COPYING", "THIRD_PARTY_NOTICES"))
    )
    with output.open("wb") as notices:
        notices.write(b"audio.cpp, Copyright 2026 ShugoAI LLC\n")
        for patch in patches:
            notices.write(f"ACE Music modification: {patch}\n".encode())
        for path in paths:
            notices.write(f"\n--- {path.relative_to(source).as_posix()} ---\n".encode())
            notices.write(path.read_bytes())


def build(args, target):
    """Stage on the destination volume so an interrupted build stays invisible."""
    settings = dict(revision=args.revision, backend=args.backend, families=args.families)
    if target.exists():
        manifest = target / "build.json"
        if (target / SERVER).is_file() and manifest.exists():
            existing = json.loads(manifest.read_text(encoding="utf-8"))
            if existing.pop("model_set", None) == "full":
                existing["families"] = "full"
            if existing == settings:
                print(f"Reusing {target}")
                return
        raise SystemExit(f"Different or incomplete build at {target}. Choose another --build-id.")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".build-") as temp:
        source = Path(temp) / "src"
        source.mkdir()
        output = source.parent / "build"

        def run(*command):
            subprocess.run(command, cwd=source, check=True)

        run("git", "init", "-q")
        run("git", "fetch", "--depth=1", args.source or UPSTREAM, args.revision)
        run("git", "checkout", "--detach", args.revision)
        patches = []
        # GCC 11 finds the empty braced initializer ambiguous with the copy constructor.
        # The upstream constructor already defaults its config to the same empty value.
        if args.revision == PIN and sys.platform != "darwin":
            run("git", "apply", HERE / "euler-constructor.patch")
            patches.append("YingMusic default sampler constructor (euler-constructor.patch)")
        if args.families == "full" or "ace_music" in args.families.split(","):
            patch = HERE / "natural-duration.patch"
            if not subprocess.call(["git", "apply", "--check", patch], cwd=source):
                run("git", "apply", patch)
                patches.append("Flash duration selection (natural-duration.patch)")
            elif args.revision == PIN:
                raise SystemExit("Could not apply the Flash natural-duration patch")
            else:
                print("Flash patch does not apply. Unrestricted Flash requires natural_duration support.")

        flags = [
            f"-DENGINE_ENABLE_{device.upper()}={'ON' if args.backend == device else 'OFF'}"
            for device in DEVICES
            if device != "cpu"
        ]
        if args.portable:
            # Distribute one executable, independent of the runner CPU and OpenMP DLLs.
            flags.extend(("-DENGINE_ENABLE_NATIVE_CPU=OFF", "-DENGINE_ENABLE_CPU_ALL_VARIANTS=OFF"))
            if os.name == "nt":
                flags.append("-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded")
        if args.backend == "metal" or args.portable:
            flags.extend(("-DENGINE_ENABLE_OPENMP=OFF", "-DGGML_OPENMP=OFF"))
        run(
            "cmake",
            "-S",
            ".",
            "-B",
            output,
            "-G",
            "Ninja",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DAUDIOCPP_MODEL_SET=" + ("full" if args.families == "full" else "custom"),
            f"-DAUDIOCPP_MODELS={args.families}",
            *flags,
        )
        run("cmake", "--build", output, "--target", "audiocpp_server", "--parallel", str(args.jobs))
        binaries = output / "bin"
        if not (binaries / SERVER).is_file():
            raise SystemExit("Build did not produce audiocpp_server")
        shutil.copytree(source / "model_specs", binaries / "model_specs", dirs_exist_ok=True)
        shutil.copy2(source / "LICENSE", binaries / "LICENSE.audio.cpp")
        write_notices(source, binaries / "NOTICES.audio.cpp", patches)
        if args.families == "full":
            settings["model_set"] = "full"
            settings["families"] = ",".join(sorted(p.stem for p in (source / "model_specs").glob("*.json")))
        (binaries / "build.json").write_text(json.dumps(settings), encoding="utf-8")
        binaries.rename(target)


def verify(path, item):
    if path.stat().st_size == item["size"]:
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() == item["sha256"]:
                return
    raise SystemExit(f"Size or SHA-256 mismatch for {path}")


def add_model(root, name, backend):
    item = CATALOG[name]
    directory = root / "audio.cpp"
    directory.mkdir(parents=True, exist_ok=True)
    recipe = directory / f"{name}.json"
    weights = directory / item["url"].rsplit("/", 1)[1]
    config = {"backend": backend, "path": weights.name, **item["recipe"]}
    if recipe.exists() and json.loads(recipe.read_text(encoding="utf-8")) != config:
        raise SystemExit(f"Keeping existing custom recipe {recipe}. Use another model directory.")
    if weights.exists():
        verify(weights, item)
    else:
        print(f"Fetching {name} ({item['size'] / 1e9:.2f} GB)", flush=True)
        with tempfile.TemporaryDirectory(dir=directory) as temp:
            part = Path(temp) / weights.name
            with urllib.request.urlopen(item["url"], timeout=90) as response, part.open("wb") as stream:
                shutil.copyfileobj(response, stream, length=1024 * 1024)
            verify(part, item)
            part.rename(weights)
    if not recipe.exists():
        with recipe.open("x", encoding="utf-8") as stream:
            json.dump(config, stream, indent=2)
    print(f"Verified {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--portable", action="store_true", help="Build a standalone desktop engine")
    parser.add_argument("--output", type=Path, help="Stage a desktop build in this directory")
    parser.add_argument("--backend", required=True, choices=DEVICES)
    parser.add_argument("--revision", default=PIN, help="Full 40-character upstream Git commit")
    parser.add_argument("--build-id", help="Optional private build name for another device or model set")
    parser.add_argument("--source", type=Path, help="Trusted local Git checkout for an offline build")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--families", default=FAMILIES, help="full (default) or comma-separated audio.cpp family IDs")
    parser.add_argument("--models", type=Path, help="Same model directory as the app")
    parser.add_argument("--add", choices=sorted(CATALOG), action="append", default=[])
    args = parser.parse_args()
    if not re.fullmatch("[0-9a-f]{40}", args.revision):
        parser.error("Use a full lowercase commit SHA")
    name = args.build_id or args.revision[:12]
    if not re.fullmatch("[A-Za-z0-9_-]{1,64}", name) or name == "external":
        parser.error("Invalid build ID")
    if name == PIN[:12] and args.revision != PIN:
        parser.error("The recommended build ID is reserved for the pinned revision")
    if args.jobs < 1 or not re.fullmatch(r"[a-z0-9_]+(,[a-z0-9_]+)*", args.families):
        parser.error("Expected a positive job count and a comma-separated list of families")
    if args.source:
        args.source = args.source.resolve(strict=True)
    if args.add and args.models is None:
        parser.error("--add requires --models")
    for model in args.add:
        if args.families != "full" and CATALOG[model]["recipe"]["family"] not in args.families.split(","):
            parser.error(f"Build does not include {model}")
    target = args.output.resolve() if args.output else Path.home() / ".local/share/acemusic/audiocpp" / name
    build(args, target)
    print(f"Installed audio.cpp build {name}")
    for model in args.add:
        add_model(args.models, model, args.backend)


if __name__ == "__main__":
    main()
