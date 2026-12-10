#!/usr/bin/env python3
"""One-command launcher for the LAN scene library.

Creates a local Python environment, installs the converter dependencies and Apple ML-SHARP
(from Apple's repository, not redistributed here), then starts library_server.py. The headset
finds the server by UDP broadcast; the upload page opens in the browser.

    python tools/start_library.py

First run needs Python, git and disk space for ML-SHARP (CUDA is optional but faster).
Later runs reuse library/.venv.
"""
from __future__ import annotations

import argparse
import os
import shutil
import socket
import subprocess
import sys
import threading
import venv
import webbrowser

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIBRARY = os.path.join(ROOT, "library")
VENV = os.path.join(LIBRARY, ".venv")
SHARP = os.path.join(ROOT, "vendor", "ml-sharp")
SHARP_REPO = "https://github.com/apple-aiml-research/ml-sharp"
LICENSE_URL = "https://github.com/apple-aiml-research/ml-sharp/blob/main/LICENSE_MODEL"
SCENES = os.path.join(ROOT, "unity", "Project", "Assets", "StreamingAssets", "scenes")
SUPPORTED = ((3, 12), (3, 13))
CACHE = os.path.join(LIBRARY, ".cache")
PIP_CACHE = os.path.join(CACHE, "pip")
TORCH_HOME = os.path.join(CACHE, "torch")
HF_HOME = os.path.join(CACHE, "huggingface")
# shortcut: the default ML-SHARP checkpoint name; if Apple renames it, the old cache stays
# where it is and the new model downloads into library/.cache.
SHARP_MODEL = "sharp_2572gikvuh.pt"
SDXL_PACKAGES = ("diffusers", "transformers", "accelerate")
SDXL_MODEL_REPO_DIR = "models--diffusers--stable-diffusion-xl-1.0-inpainting-0.1"


def venv_python() -> str:
    return os.path.join(VENV, "Scripts" if os.name == "nt" else "bin",
                        "python.exe" if os.name == "nt" else "python")


def run(cmd: list[str], cwd: str | None = None) -> None:
    print(">", " ".join(f'"{c}"' if " " in c else c for c in cmd))
    subprocess.run(cmd, cwd=cwd, check=True)


def pip_install(py: str, args: list[str], cwd: str | None = None) -> None:
    os.makedirs(PIP_CACHE, exist_ok=True)
    cache = ["--cache-dir", PIP_CACHE]
    try:
        run([py, "-m", "pip", "install", "--disable-pip-version-check", *cache, *args],
            cwd=cwd)
    except subprocess.CalledProcessError:
        print("\nPackage index did not provide everything; retrying with pypi.org ...")
        run([py, "-m", "pip", "install", "--disable-pip-version-check",
             "--index-url", "https://pypi.org/simple", *cache, *args], cwd=cwd)


def python_version(py: str) -> tuple[int, int] | None:
    try:
        out = subprocess.check_output(
            [py, "-c", "import sys; print('%d.%d' % sys.version_info[:2])"],
            text=True, stderr=subprocess.DEVNULL)
        return tuple(map(int, out.strip().split(".")))
    except (OSError, ValueError, subprocess.CalledProcessError):
        return None


def migrate_pip_cache(py: str) -> None:
    if os.path.exists(PIP_CACHE):
        return
    try:
        default = subprocess.check_output(
            [py, "-m", "pip", "cache", "dir"],
            text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return
    if not default or not os.path.isdir(default):
        return
    if os.path.normcase(os.path.abspath(default)) == os.path.normcase(os.path.abspath(PIP_CACHE)):
        return
    print(f"Moving the pip cache into {PIP_CACHE} ...")
    os.makedirs(CACHE, exist_ok=True)
    try:
        shutil.move(default, PIP_CACHE)
    except OSError as e:
        print(f"Could not move the pip cache: {e}")


def migrate_torch_cache() -> None:
    global_model = os.path.join(os.path.expanduser("~"), ".cache", "torch", "hub",
                                "checkpoints", SHARP_MODEL)
    local_model = os.path.join(TORCH_HOME, "hub", "checkpoints", SHARP_MODEL)
    if os.path.isfile(local_model) or not os.path.isfile(global_model):
        return
    print(f"Moving the ML-SHARP checkpoint into {TORCH_HOME} ...")
    os.makedirs(os.path.dirname(local_model), exist_ok=True)
    try:
        shutil.move(global_model, local_model)
    except OSError as e:
        print(f"Could not move the ML-SHARP checkpoint: {e}")


def ensure_venv() -> tuple[str, bool]:
    py = venv_python()
    if os.path.isfile(py):
        ver = python_version(py)
        if ver and ver not in SUPPORTED:
            raise SystemExit(
                f"library/.venv uses Python {ver[0]}.{ver[1]}; ML-SHARP needs "
                f"Python {SUPPORTED[0][0]}.{SUPPORTED[0][1]} or "
                f"{SUPPORTED[1][0]}.{SUPPORTED[1][1]}.\n"
                f"Delete {VENV} and run again with Python 3.12 or 3.13.")
        return py, False
    if sys.version_info[:2] not in SUPPORTED:
        raise SystemExit(
            f"ML-SHARP needs Python {SUPPORTED[0][0]}.{SUPPORTED[0][1]} or "
            f"{SUPPORTED[1][0]}.{SUPPORTED[1][1]}; this is {sys.version.split()[0]}.\n"
            "Install Python 3.12 or 3.13 from https://www.python.org/downloads/ and run again.")
    os.makedirs(LIBRARY, exist_ok=True)
    print("Creating library/.venv ...")
    venv.EnvBuilder(with_pip=True, clear=False).create(VENV)
    if not os.path.isfile(py):
        raise SystemExit(f"could not create a virtual environment at {VENV}")
    return py, True


def install_requirements(py: str) -> None:
    pip_install(py, ["numpy", "plyfile", "Pillow"])


def accept_license(yes: bool) -> None:
    print("""
ML-SHARP is developed and licensed by Apple for noncommercial scientific research and
academic development only. Product development and commercial use are not permitted.
The model is downloaded from Apple's repository, not redistributed by PinchDrop.
""")
    print("License:", LICENSE_URL)
    if not yes:
        if not sys.stdin.isatty():
            raise SystemExit("Run again with --yes to accept the ML-SHARP licence.")
        if input("Continue and install ML-SHARP? [y/N] ").strip().lower() not in ("y", "yes"):
            raise SystemExit("ML-SHARP not installed; the upload page will not render photos.")


def write_marker(target: str, name: str) -> None:
    with open(os.path.join(target, name), "w", encoding="utf-8") as f:
        f.write("accepted\n")


def ensure_sharp(py: str, sharp_dir: str, yes: bool, reinstall: bool) -> str:
    if sharp_dir:
        target = os.path.abspath(os.path.expanduser(sharp_dir))
        if not os.path.isdir(target):
            raise SystemExit(f"--sharp-dir does not exist: {target}")
        license_marker = os.path.join(target, ".pinchdrop-license-accepted")
        if not os.path.isfile(license_marker):
            accept_license(yes)
            write_marker(target, ".pinchdrop-license-accepted")
    else:
        target = SHARP
        license_marker = os.path.join(target, ".pinchdrop-license-accepted")
        if not os.path.isdir(os.path.join(target, "src", "sharp")):
            if not shutil.which("git"):
                raise SystemExit("git is required to fetch ML-SHARP; install git and run again.")
            accept_license(yes)
            os.makedirs(os.path.dirname(target), exist_ok=True)
            print("Fetching Apple ML-SHARP ...")
            run(["git", "clone", "--depth", "1", SHARP_REPO, target])
            write_marker(target, ".pinchdrop-license-accepted")
        elif not os.path.isfile(license_marker):
            accept_license(yes)
            write_marker(target, ".pinchdrop-license-accepted")

    marker = os.path.join(target, ".pinchdrop-ready")
    if reinstall or not os.path.isfile(marker):
        req = os.path.join(target, "requirements.txt")
        if not os.path.isfile(req):
            raise SystemExit(f"no requirements.txt in {target}")
        print("Installing ML-SHARP (large: PyTorch and model dependencies; this can take a while) ...")
        try:
            pip_install(py, ["setuptools", "wheel", "setuptools-scm"])
            pip_install(py, ["--no-build-isolation", "-r", req], cwd=target)
        except subprocess.CalledProcessError:
            print("\nCould not install ML-SHARP.")
            print("Check pip's index and proxy settings with: pip config list")
            raise
        with open(marker, "w", encoding="utf-8") as f:
            f.write("ready\n")
    return target


def wants_sdxl_inpaint(extra: list[str]) -> bool:
    if "--fill-occlusions" not in extra:
        return False
    mode = "inpaint"
    i = 0
    while i < len(extra):
        arg = extra[i]
        if arg == "--pipeline" or arg.startswith("--pipeline="):
            return False
        if arg == "--fill-mode" and i + 1 < len(extra):
            mode = extra[i + 1]
            i += 2
            continue
        if arg.startswith("--fill-mode="):
            mode = arg.split("=", 1)[1]
        i += 1
    return mode == "inpaint"


def has_cached_sdxl_weights(hf_home: str, prefer_fp16: bool | None = None) -> bool:
    snaps = os.path.join(hf_home, "hub", SDXL_MODEL_REPO_DIR, "snapshots")
    if not os.path.isdir(snaps):
        return False
    configs = (
        "model_index.json",
        os.path.join("scheduler", "scheduler_config.json"),
        os.path.join("unet", "config.json"),
        os.path.join("vae", "config.json"),
        os.path.join("text_encoder", "config.json"),
        os.path.join("text_encoder_2", "config.json"),
    )
    fp16_weights = (
        os.path.join("unet", "diffusion_pytorch_model.fp16.safetensors"),
        os.path.join("vae", "diffusion_pytorch_model.fp16.safetensors"),
        os.path.join("text_encoder", "model.fp16.safetensors"),
        os.path.join("text_encoder_2", "model.fp16.safetensors"),
    )
    fp32_weights = (
        os.path.join("unet", "diffusion_pytorch_model.safetensors"),
        os.path.join("vae", "diffusion_pytorch_model.safetensors"),
        os.path.join("text_encoder", "model.safetensors"),
        os.path.join("text_encoder_2", "model.safetensors"),
    )
    weight_sets = (
        (fp16_weights,) if prefer_fp16 is True
        else (fp32_weights,) if prefer_fp16 is False
        else (fp16_weights, fp32_weights)
    )
    for name in os.listdir(snaps):
        snap = os.path.join(snaps, name)
        if not os.path.isdir(snap):
            continue
        if not all(os.path.isfile(os.path.join(snap, rel)) for rel in configs):
            continue
        if any(all(os.path.isfile(os.path.join(snap, rel)) for rel in wset) for wset in weight_sets):
            return True
    return False


def ensure_sdxl(py: str, env: dict[str, str], reinstall: bool = False) -> None:
    pkgs_ready = subprocess.call(
        [
            py,
            "-c",
            "import importlib.util, sys; "
            f"sys.exit(0 if all(importlib.util.find_spec(p) for p in {SDXL_PACKAGES!r}) else 1)",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    ) == 0
    if reinstall or not pkgs_ready:
        print("Installing SDXL inpainting dependencies (diffusers, transformers, accelerate) ...")
        pip_install(py, list(SDXL_PACKAGES))

    prefer_fp16 = subprocess.call(
        [py, "-c", "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    ) == 0
    if reinstall or not has_cached_sdxl_weights(HF_HOME, prefer_fp16=prefer_fp16):
        os.makedirs(HF_HOME, exist_ok=True)
        print(f"Downloading SDXL inpainting weights into {HF_HOME} ...")
        subprocess.run(
            [py, os.path.join(ROOT, "tools", "inpaint_scene.py"), "--download-only"],
            env=env,
            check=True,
        )


def lan_ip() -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def main() -> int:
    ap = argparse.ArgumentParser(description="Start the PinchDrop LAN library")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--sharp-dir", default="", help="existing ML-SHARP checkout (default: vendor/ml-sharp)")
    ap.add_argument("--no-sharp", action="store_true", help="serve existing scenes only; uploads will fail")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--reinstall-sharp", action="store_true")
    ap.add_argument("--yes", action="store_true", help="accept the ML-SHARP licence non-interactively")
    args, extra = ap.parse_known_args()

    try:
        py, created = ensure_venv()
        migrate_pip_cache(py)
        if args.no_sharp:
            install_requirements(py)
            sharp = ""
        else:
            sharp = ensure_sharp(py, args.sharp_dir, args.yes,
                                 args.reinstall_sharp or created)
            migrate_torch_cache()
    except subprocess.CalledProcessError as e:
        print(f"\nSetup failed: {e}")
        return 1

    env = os.environ.copy()
    env["TORCH_HOME"] = TORCH_HOME
    env["HF_HOME"] = HF_HOME

    if sharp and wants_sdxl_inpaint(extra):
        try:
            ensure_sdxl(py, env, reinstall=args.reinstall_sharp)
        except subprocess.CalledProcessError as e:
            print(f"\nSDXL setup failed: {e}")
            return 1

    cmd = [py, os.path.join(ROOT, "tools", "library_server.py"),
           "--port", str(args.port), "--root", LIBRARY]
    if sharp:
        cmd += ["--sharp-dir", sharp]
    if os.path.isdir(SCENES):
        cmd += ["--seed-dir", SCENES]
    cmd += extra

    url = f"http://127.0.0.1:{args.port}/"
    print()
    print("Upload page: ", url)
    print("On the headset: keep it on the same Wi-Fi; it finds the server automatically.")
    print("From a phone:  ", f"http://{lan_ip()}:{args.port}/")
    print("Press Ctrl+C to stop.")
    print()
    if not args.no_browser:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    try:
        return subprocess.call(cmd, env=env)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
