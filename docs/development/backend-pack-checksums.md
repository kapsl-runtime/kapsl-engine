# Signed installed-file checksums

A pack entry in the backend index may carry `files_blake3` next to its SHA-256
`files` map. It maps the same normalized relative paths to the 64-hex-digit
unkeyed BLAKE3 digest of each complete installed file, and its key set must
equal the `files` key set exactly; an empty, partial, extra or malformed map
is rejected. Without it (or with JSON `null`), Kapsl verifies with SHA-256.
Engines that predate the field ignore it and keep checking `files`.

The index signature covers both maps; the artifact SHA-256 and artifact
signature are unchanged. Installed receipts are not trusted on their own:
discovery compares them with the signature-verified index, and validation
compares the full expected manifest with the receipt, so editing a receipt
cannot replace a signed digest or turn verification off.

Installation checks every SHA-256 digest and, when present, every BLAKE3
digest before the pack becomes visible. Index generation
(`.github/scripts/generate-backend-index.py`, which needs
`.github/requirements-backend-index.txt` for this field) verifies both maps
against an extract pack's archive before signing; the files of a bootstrap
pack are checked at install time. Integration packaging must
compute the map from the exact packaged bytes and carry it through its signed
release catalog; an unsigned sidecar or a locally computed receipt is not
enough.

Every later load hashes every covered file again: with BLAKE3 when the signed
map exists, otherwise SHA-256, and never falling back to SHA-256 after a
BLAKE3 failure. Up to four workers read with 1 MiB buffers, largest files
first; small packs (under 32 MiB in total) are checked by one thread. Missing
files, read errors, worker failures and content mismatches fail validation,
and the tree and symlink checks still run. Verification does not protect
against a process with write access changing files after they were checked.

## Timing the check

For a manual diagnostic run, set `KAPSL_PACK_VERIFICATION_PROFILING=1` with
info logging. Each installed-file verification then logs one
`KAPSL_PACK_VERIFICATION_PROFILE` JSON record after its workers finish. Leave
it unset for performance measurements, since the extra clocks add work.

The record names the process, validation call, cache root, hash algorithm,
expected file count, and outcome. Each attempted file has its manifest-relative
path, worker, start and finish offsets, bytes read, and open, read, and hash
times in nanoseconds. Group records by `(process_id, validation_id)` to spot
repeated validation. Worker intervals overlap, so do not add them up as
startup time, and read times include page-cache effects. The verification
itself, its checksums, and its fail-closed behavior are the same with or
without profiling. Records contain cache paths and filenames, never file
contents.
