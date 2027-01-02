# Installation and updating

The shortest way is the [quick start](../README.md#quick-start): run the configurator, which downloads the model you choose
and writes the settings, then start the server. This page has the requirements, what the serving image
and `scripts/serve.sh` do, how to update, and the Windows package.

## Requirements

- An RTX 5090 (other GPUs are not supported: the kernels use SM120 block-scaled MMAs and are tuned for its 32 GB).
- A recent NVIDIA driver for CUDA 13 (tested with 617.42), and one of:
  - **Linux or WSL2** with Docker and the NVIDIA Container Toolkit, or
  - **Windows** (64-bit, native): nothing else, the [Windows package](#windows-native) brings its own Python.
- Host RAM: at least 16 GB for Qwen3.8-27B (the engine pins about 8 GB: the embedding table, the prefix cache, the
  vision tower; with every model up to 4 GiB more for conversations that wait, `QJET_KV_RAM_GIB`, as far as RAM is free); 16 GB for Qwen4-35B-A3B (its n-gram table stays on the SSD, about 0.7 GB of RAM;
  `QWEN4_PLE_IO=ram` pins 11.5 GB more, `QWEN4_EXPERTS_RAM_GIB` pins what it moves out of VRAM, and a 1M context
  pins about 12 GB more for its KV cache, `QWEN4_KV_RAM_GIB`: 32 GB in all); 16 GB for Muse Glimmer 1.5 30B (the
  vision tower and the prefix cache pin about 6 GB); 32 GB for the server alone for NemoChonk Nano's MXFP4 release
  (it pins about 24 GB of experts), so a PC with more; 64 GB with the Windows package, where the GPU can use half of the
  RAM ([what fits](models/nemochonk-nano-95b-a7b.md#what-fits)).
- Disk: the weights of the models you use (19 to 64 GB each, [Models and downloads](models/README.md#downloads)); 140 MB
  for the serving image (a 60 MB download) or 90 MB for the Windows package (a 43 MB zip; the development image, for the tests
  and benchmarks, is 20 GB).
- On Linux, only to download weights [without the configurator](models/README.md#from-the-command-line): Python 3.11+
  (standard library only) or [uv](https://docs.astral.sh/uv/) for `scripts/download-weights.sh`.

## Docker image and scripts

`scripts/configurator.sh` comes first: it opens the settings and the models in the browser ([the
configurator](configuration.md#configurator)). The first time it asks for the model, downloads it into `./hf` and writes
`config/qjet.toml`; later the same command changes the model or the settings, and a running server follows the file. It runs in the serving image, which
it pulls if there is none and which has the engine library its estimates of the context and the memory need. With Docker the
address and the port are `HOST` and `PORT` in `.env`, not the ones its last step asks for
([other machines](configuration.md#using-it-from-other-machines)).

`scripts/serve.sh up` then starts the server and waits until it answers (`up --idle`: the server only, no VRAM until
the engine is started at `/ui`; `up --build`; `update`: pull first; `down`, `status`). Started without settings
(no `config/qjet.toml`, no `WEIGHTS`), it looks for the weights of `qwen3.8-27b-nvfp4`.

The serving image ([Dockerfile](../Dockerfile), published by [a workflow](../.github/workflows/image.yml)) compiles the
engine libraries in the CUDA devel image and keeps only the result on a distroless base (glibc and libstdc++): the CUDA runtime library (the driver comes
from the NVIDIA Container Toolkit), the engine libraries (`libq27.so`, `libqwen4.so`, `libglimmer.so`, `libnemochonk.so` and the `libqjet_common.so` they share), Python and the server's three packages (`frontend/requirements.txt`:
tokenizers, jinja2, pillow). No compiler, PyTorch or transformers. `docker compose up -d --build serve` builds it from the checkout instead (a few minutes the first
time, then only the engine sources that changed), e.g. after changing the code.

To start the server in WSL2 from Windows, double-click
`\\wsl.localhost\<distro>\<path to the checkout>\scripts\windows\serve.cmd`, or put a shortcut to it on the desktop
or in `shell:startup` (`serve.cmd idle` there, to start with the logon without taking the GPU). It starts the
container in the WSL distro the checkout is in, opens the stats page, and keeps the distro running while the
container runs (WSL shuts an idle distro down, and Docker with it).

## Updating

Updating never downloads the weights again: they stay in `./hf` (or the Windows package's folder). Replacing the
server ends the requests in progress and reloads the engine.

### Docker

Docker keeps using the image it already has until you ask for a newer one: `docker compose up -d serve` or
`docker compose restart serve` alone does not update anything. Run these in the folder of the checkout:

```bash
git pull                      # the newest compose.yaml and scripts
docker compose pull serve     # download the newest image (60 MB at most)
docker compose up -d serve    # replace the running container with one from the new image
docker compose logs -f serve  # wait for "engine ready", then Ctrl+C (the server keeps running)
```

`scripts/serve.sh update` does the last three steps in one and returns once the server answers; the engine may still be
loading then (`/health` turns 200 when it is ready). From Windows, run `serve.cmd update` the same way. Run `git pull`
first in either case.

- **Which version is running:** this prints the commit of the image you have, to compare with the
  [commits](https://github.com/mkyt/qjet/commits/main). (The output is empty for an image built here with
  `--build`.)

  ```bash
  docker image inspect ghcr.io/mkyt/qjet:latest --format '{{index .Config.Labels "org.opencontainers.image.revision"}}'
  ```

- **Where the image comes from:** every image that GitHub Actions publishes carries a signed build provenance
  attestation, which the [GitHub CLI](https://cli.github.com/) checks against this repository (it prints the workflow
  and commit that built it):

  ```bash
  gh attestation verify oci://ghcr.io/mkyt/qjet:latest --repo mkyt/qjet
  ```

- **Going back to another version:** set `SERVE_TAG` to a release version or `sha-<commit>` (the
  [package](https://github.com/mkyt/qjet/pkgs/container/qjet) lists them) on both commands. It only
  applies to the command it is on, so a later `docker compose up -d serve` without it uses `latest` again.
  Versions before v0.10.0 are under the old image name: `docker compose` from a checkout of that version
  (`git checkout v0.9.0`) finds them.

  ```bash
  SERVE_TAG=0.10.0 docker compose pull serve
  SERVE_TAG=0.10.0 docker compose up -d serve
  ```

- **Freeing disk space:** each update leaves the previous image behind, without a name.
  `docker image prune` deletes such images, including those of other projects, and asks first.

### Windows package

Run `update.cmd` in the package's folder (from v0.3.1): it downloads the latest
[release](https://github.com/mkyt/qjet/releases), checks its SHA-256, quits the tray app, replaces the program and
starts the tray app again. `qjet.toml`, the weights and the log stay ([docs/configuration.md](configuration.md#updating):
other versions, and by hand).

### From a version before v0.10.0

The project was called qwen3-27b-5090 before v0.10.0. The repository, the image, the container and the Windows
package now have the name QJet; the old names keep working for a while, but the update needs one step more.

- **Docker:** GitHub forwards the repository's old URL, so `git pull` works in the old checkout. The container is now
  called `qjet` and the image `ghcr.io/mkyt/qjet` (the old image name still gets the same images for now). Remove the
  old container once, before the commands of [Docker](#docker) above, or the new one cannot take the port:

  ```bash
  docker rm -f qwen3-27b-5090
  git remote set-url origin https://github.com/mkyt/qjet  # optional: GitHub forwards the old URL
  ```

  `.env` and `./hf` stay as they are. Switches of the shared engine code were renamed from `Q27_*` to `QJET_*`
  (such as `QJET_LOAD_THREADS`, `QJET_LIB`); the old names still work, with a warning in the log.
- **Windows package:** `update.cmd` of v0.3.1 and later updates to it like to any release. The zip is now
  `qjet-<version>-windows-x64.zip` and the tray app `qjet-tray.exe`; the folder keeps its name, the old
  `qwen3-27b-tray.exe` is moved away, and a ticked **Start at logon** moves to the new name at the first start.
- **Draft model:** updating from a version before DSpine became the default draft (v0.5.0), run
  `scripts/download-weights.sh` to add it (4.1 GB); until then the server keeps using DFlash2 and says so in its log.
  The Windows package downloads it at its next start.
- **Qwen3.8-27B GGUF:** before v0.10.0 a GGUF also needed the gdnfp4 checkpoint (for the tokenizer and the vision
  tower). It now takes both from the GGUF and its `mmproj-BF16.gguf`: run the download of the GGUF once more to add
  the mmproj file (0.9 GB); gdnfp4 can then be deleted if you only serve the GGUF.

## Windows (native)

The same engine and server also run on Windows itself, without WSL2 or Docker, and as fast: decode measured
326.6 / 1,393 tok/s (one / eight requests) natively against 325.4 / 1,386 under WSL2 on the same day, and the output
is bit-identical to Linux on the golden set. The package, `qjet-<version>-windows-x64.zip` (43 MB,
attached to the [releases](https://github.com/mkyt/qjet/releases);
`scripts/windows/package.ps1` builds it from a checkout), holds the engine libraries `q27.dll` (Qwen3.8-27B),
`qwen4.dll` (Qwen4-35B-A3B), `glimmer.dll` (Muse Glimmer 1.5 30B), `nemochonk.dll` (NemoChonk Nano 95B A7B) and the `qjet_common.dll` they share, the embeddable Python from python.org with the server's packages, and
the tray app `qjet-tray.exe`, `start.cmd` and `update.cmd`. It needs no VC++ redistributable, CUDA toolkit or administrator rights.

Unzip it anywhere and run `qjet-tray.exe`: an icon appears in the notification area, its color and tooltip show
the state, and its menu starts and stops the server, opens the configurator (the settings, the models and their
downloads), the stats page and the log, and sets the start at logon. The first start opens the configurator, which
asks where to keep the models and which model to use, downloads it, and starts the server. The
server then takes no VRAM until the first request and frees it after 30 minutes without one
([docs/configuration.md](configuration.md#tray-app)). The program is not signed, so Windows may warn about it at the
first start. To check the download, compare the zip's SHA-256 with the release's, or check its signed
build provenance with the [GitHub CLI](https://cli.github.com/): `gh attestation verify
qjet-v0.19.1-windows-x64.zip --repo mkyt/qjet` (also for `qjet-tray.exe` and
`app\engine\build\q27.dll`, `qwen4.dll`, `glimmer.dll`, `nemochonk.dll` and `qjet_common.dll` in it).

Or run `start.cmd`, which keeps the server in a console window and loads the engine at once. Choose the model first: with
the configurator (`python\python.exe app\frontend\configurator.py --open`, or the tray app), or by its profile (`profile =
"qwen4-35b-gguf"` in `qjet.toml`, copied from `qjet.example.toml`); without a choice it is `qwen3.8-27b-nvfp4`. `start.cmd`
downloads the weights if they are missing (into the folder; an interrupted download resumes), then the server listens on
http://127.0.0.1:8000 and the browser opens its stats page. `update.cmd` rewrites the settings of an older package (`settings.ini`, or the profile
tables of v0.11.0) into the files of the new one.

The package is portable: its settings (`qjet.toml`), weights and log stay in its folder, so
it needs one you can write to. Versions before the tray app downloaded the weights to
`%USERPROFILE%\.cache\huggingface`: set `hf_home` there under `[server]` in `qjet.toml` to use them instead of downloading again
([docs/configuration.md](configuration.md#windows-package)). Reading the weights from a Windows disk is also
faster natively (about 5.8 GB/s against 2.6–2.8 GB/s from WSL2's `/mnt`).
