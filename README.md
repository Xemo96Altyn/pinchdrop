# PinchDrop for Quest

Pinch a photo out of a floating archive, release it, and the photo opens into a
Gaussian-splat scene around you. This is a Meta Quest 3 / 3S port of
[PinchDrop](https://github.com/xibihe/PinchDrop) by XBH, built with Unity and OpenXR
instead of Apple's visionOS frameworks.

Two scenes are bundled for a quick test:

- **Beijing · Ginkgo** (`autumn`)
- **Irkutsk · Pink Snow at Night** (`snow`)

More scenes can be added locally or served over the LAN; see below.

## Quick start

1. **Install the app.** Grab the APK from [Releases](../../releases) and sideload it with
   `adb install -r pinchdrop.apk` or SideQuest.
2. **Start the library.** On the PC, run `start.bat` (Windows) or
   `./start.sh` (macOS/Linux). The first run creates `library/.venv`, installs the
   converters, fetches Apple **ML-SHARP** into `vendor/ml-sharp`, and opens the upload
   page. Later runs only start the server.
3. **Upload a photo.** Open the printed URL on any device on the same Wi-Fi, pick a photo,
   and press **Upload**. The headset finds the server automatically and the scene appears
   in the archive within a few minutes.

The first run downloads several GB and needs Python 3.12 or 3.13 and git. ML-SHARP prediction runs
on CPU, CUDA, or Apple MPS; a CUDA GPU is much faster. ML-SHARP is not bundled: Apple
licenses its code and pretrained weights for noncommercial scientific research and
academic development only, not for product development or commercial use. If your firewall blocks
the library, allow its Python process on your private network. To skip UDP discovery, set
`libraryUrl` manually as described in [Configuration](#configuration). If pip cannot find
a package (for example `setuptools`),
the launcher retries against `pypi.org`; if that fails too, check `pip config list` and
your proxy or VPN.

## Manual scene setup (developers)

The launcher above is the normal path. This section is for offline builds, custom
generators, or debugging the converter.

A scene is a `.pds` container, its source photo, and an optional `.json` sidecar with
the display title.

### From your own photo

The launcher installs ML-SHARP and runs it for you. To do it by hand, install
**Apple ML-SHARP** from its repository (it is not distributed here; Apple licenses the
pretrained weights for noncommercial scientific research and academic development only,
not for product development). Then convert its Gaussian PLY:

`ply_to_splat.py` needs `numpy` and `plyfile` (`pip install plyfile`).

```bash
python3 tools/ply_to_splat.py /path/to/sharp-output.ply -o my-trip.splat
python3 tools/pdsbuild.py build my-trip.splat \
  -o unity/Project/Assets/StreamingAssets/scenes/my-trip.pds \
  --id my-trip --title "My Trip" --photo my-trip.jpg \
  --max-splats 600000 --min-depth 0.32
```

If you already have a Gaussian `.splat` or 3DGS `.ply`, skip the generator and pass it
to `pdsbuild.py` directly. Verify the container with:

```bash
python3 tools/pdsbuild.py verify \
  unity/Project/Assets/StreamingAssets/scenes/my-trip.pds \
  --source /path/to/my-trip.splat
```

Put `my-trip.pds`, `my-trip.jpg`, and `my-trip.json` next to autumn and snow in
`unity/Project/Assets/StreamingAssets/scenes/`, then add a matching entry to the
`scenes` array in `AppConfig.ExampleJson()` in
[`core/PinchDrop.Core/AppConfig.cs`](core/PinchDrop.Core/AppConfig.cs) and run
`tools/sync_core.py`. Scenes are extracted from the APK into app-owned storage on
first launch.

Scenes other than autumn and snow are intentionally ignored by Git. This keeps the
public repository free of personal photos and generated captures; they still work in a
local build.

The app also discovers any `.pds` dropped next to the app's `config.json` in its
persistent data directory.

### LAN library server

`start.bat` / `start.sh` runs `tools/start_library.py`, which starts
`tools/library_server.py` and opens the upload page. The server is only the orchestration
and delivery layer: its default pipeline calls ML-SHARP
(`--sharp-dir vendor/ml-sharp`), then `ply_to_splat.py`, then `pdsbuild.py`. It does not
include a photo-to-splat generator; without ML-SHARP it can still serve `.pds` files
already on disk, but uploading a photo will fail. Use `--pipeline` to plug in a different
generator. The server is intended for a trusted local network.

Each scene generation prints a labeled console progress bar with its current stage,
elapsed time, and approximate time remaining, updated every five seconds and on stage
changes. Estimates start with rough defaults and learn from completed stages during
the current server session; first-run model downloads or slower hardware can exceed
them, in which case ETA is shown as unknown until the next stage. Successful GET
requests (including library/status polling) are quiet; errors
and requests that change the library are still logged.

The headset finds the server by UDP broadcast and pulls scene changes from
`/api/scenes` over HTTP. Discovery uses UDP `47831`, with `47832` as a fallback if the
first port cannot be bound. The fallback requires an updated headset build.
`start_library.py` passes
`--seed-dir unity/Project/Assets/StreamingAssets/scenes`, so autumn and snow stay in the
manifest; do the same if you run `library_server.py` by hand.

**Web works but the headset doesn't update:** If both discovery ports fail to bind,
automatic discovery can't start even if it is enabled. On Windows, `WinError 10048`
means the address is already in use. Check the port owners in PowerShell:

```powershell
Get-NetUDPEndpoint -LocalPort 47831,47832 | Select-Object LocalAddress, LocalPort, OwningProcess
```

If you identify another PinchDrop server, stop it and restart the intended one.
For `WinError 10013` without a listener, check whether Windows reserves the port
with `netsh interface ipv4 show excludedportrange protocol=udp`.
If discovery still fails, set `libraryUrl` in the headset's app config to the LAN
address printed by the launcher (for example, `http://192.168.1.20:8080`), keep
`libraryAutoSync` true, and restart the app. Do not use `localhost`. Check that a
phone on the same Wi-Fi can open that address; the headset needs the HTTP port even
when skipping discovery. If the error instead names a **TCP** port, check for a second
server instance or start with a free `--port` and use that port in the URL.

### Experimental hidden-area fill

Run `./start.sh --fill-occlusions` (Windows: `start.bat --fill-occlusions`) to extend
background splats behind foreground depth edges for new photo uploads. It copies
nearby background color and shape, rather than reconstructing unseen objects.
The default is off; existing scenes and custom pipelines are unchanged. Use
`--fill-radius 16` to reduce the extension distance if the result looks stretched.
See [the feasibility notes and standalone converter](docs/occlusion-fill.md) for
limitations and the route to generative scene completion.

## Configuration

The app writes a `config.json` into its persistent data directory on first run
(`Android/data/com.pinchdrop.quest/files/` on Quest). If the app's log shows that it
uses `config-app.json` instead, edit that file. The config
controls language, scenes, render budgets, placement, input, passthrough, and
benchmarking. The defaults are the source of truth in
[`core/PinchDrop.Core/AppConfig.cs`](core/PinchDrop.Core/AppConfig.cs); edit that file
and run `tools/sync_core.py` to change what a fresh install starts with. An existing
configuration is kept until its schema version is older than the bundled one.

`libraryUrl` defaults to `"auto"`: the headset discovers the server on the LAN. Set a real
`http://host:8080` URL to skip discovery, or `""` to disable syncing. `libraryAutoSync`
defaults to true.

## Repository layout

- [`unity/Project/`](unity/Project/) — Unity project, build helper, XR settings, and the
  two bundled scene assets.
- [`unity/PinchDrop/`](unity/PinchDrop/) — local UPM package: runtime, shaders, fonts,
  and the synced core copy.
- [`core/`](core/) — portable C# core and console regression runner.
- [`tools/`](tools/) — PDS builder, core sync, launcher, and LAN library server.
- `start.bat` / `start.sh` — one-command launcher for the LAN library.

## Licence and attribution

The port's code is available under **PolyForm Noncommercial 1.0.0**; see
[`LICENSE`](LICENSE) and [`NOTICE`](NOTICE). It is derived from PinchDrop by
希彼赫 (XBH). The bundled photographic works and their paired scenes are supplied for
noncommercial use with PinchDrop; do not redistribute them as a standalone asset pack.
Generators and model weights have their own terms — in particular, Apple's ML-SHARP
pretrained weights are restricted to noncommercial scientific research and are not
included here.
