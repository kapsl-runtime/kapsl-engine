# Public installers

This directory contains the source scripts published at
`https://downloads.kapsl.net/`. Repository paths are internal; the release
workflows publish each script under its existing filename, so public install
commands remain stable.

- `install.sh` and `install.ps1` contain the shared installer implementation.
- `install-cuda.*` and `install-tensorrt.ps1` select stable accelerator builds.
  Since 0.3.2 Windows runs on the CPU, so the `.ps1` accelerator wrappers only
  forward to `install.ps1`, which says so; they stay for old links.
- `install-beta*` selects the beta channel and its accelerator variants.

Before downloading, `install.sh` and `install.ps1` check that the download
server answers and stop with the reason when it does not (name resolution,
refused connection, timeout or TLS). They show the free disk space where Kapsl,
the download and the backend packs go, the free memory, and the free memory of
each NVIDIA GPU; those lines are information only. A download stops before it
starts when the disk cannot hold it, and again before unpacking when the disk
cannot hold what the archive contains. The wrappers download the installer
before running it, so a failed download stops them too.

Keep public filenames backward compatible. If a filename must change, retain
the old published entry point as a forwarding wrapper for at least one release
cycle.

Run `.github/scripts/test-install-script.sh` after changing a shell installer,
and `.github/scripts/test-install-ps1.ps1` (Windows) after changing
`install.ps1`. The PowerShell test adds its install directories to the user's
PATH, as `install.ps1` does, so CI runs it on a throwaway runner.

`.github/scripts/verify-installer-assets.sh` lists every asset name these
scripts request. Both release workflows run it before and after publishing,
so add a name there when an installer starts to download a new asset.
