#!/usr/bin/env python3
"""Host-only regression tests for fast preflight and parallel release builds."""

import base64
import fnmatch
import functools
import glob
import hashlib
from http.server import BaseHTTPRequestHandler, SimpleHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import textwrap
import threading
from unittest import TestCase, main, mock


ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github/workflows"


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(name + ".py"))
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


environment = load("preflight_release_environment")
build = load("release_build_inputs")
sdk = load("verify_published_sdk")


def workflow(name):
    return (WORKFLOWS / (name + ".yml")).read_text()


def job(source, name):
    match = re.search(rf"(?ms)^  {re.escape(name)}:\n(.*?)(?=^  [\w-]+:|\Z)", source)
    if not match:
        raise AssertionError(f"Job {name} is missing")
    return match[1]


def step(source, name):
    match = re.search(rf"(?ms)^      - name: {re.escape(name)}\n(.*?)(?=^      - |\Z)", source)
    if not match:
        raise AssertionError(f"Step {name} is missing")
    return match[1]


class GpuHarnessAuthenticationTests(TestCase):
    def test_lifecycle_client_authenticates_and_rejects_invalid_credentials(self):
        token = "host-only-disposable-test-token"
        requests = []

        class Handler(BaseHTTPRequestHandler):
            def handle_request(self):
                payload = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                authorized = self.headers.get("Authorization") == "Bearer " + token
                requests.append((self.command, self.path, payload, authorized))
                self.send_response(200 if authorized else 401)
                self.end_headers()
                self.wfile.write(b'{"ok":true}' if authorized else b'{"error":"unauthorized"}')

            do_GET = handle_request
            do_POST = handle_request

            def log_message(self, *_args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            env = os.environ | {
                "KAPSL_GPU_INTEGRATION": "0",
                "KAPSL_TEST_HARNESS": str(ROOT / ".github/scripts/test-gpu-device-pool-integration.sh"),
                "KAPSL_TEST_BASE_URL": f"http://127.0.0.1:{server.server_port}",
            }
            preamble = '''source "$KAPSL_TEST_HARNESS" ''
base_url="$KAPSL_TEST_BASE_URL"
api_admin_token="$KAPSL_TEST_TOKEN"
'''
            for credential in ("", "wrong-test-token", token):
                for command in (
                    "api_get /api/models",
                    '''api_post /api/models/0/stop -H 'Content-Type: application/json' --data-binary '{"probe":true}' ''',
                ):
                    with self.subTest(authorized=credential == token, command=command):
                        result = subprocess.run(
                            ["bash", "-c", preamble + command],
                            env=env | {"KAPSL_TEST_TOKEN": credential},
                            text=True, capture_output=True, timeout=10,
                        )
                        self.assertEqual(result.returncode, 0 if credential == token else 22)
                        self.assertNotIn(token, result.stdout + result.stderr)
            self.assertEqual(requests[-2:], [
                ("GET", "/api/models", b"", True),
                ("POST", "/api/models/0/stop", b'{"probe":true}', True),
            ])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)


class PublishedSdkTests(TestCase):
    def packages(self):
        return [{"name": name, "version": version, "source": sdk.CRATES_IO, "checksum": "a" * 64}
                for name, version in sdk.EXPECTED_VERSIONS.items()]

    def test_independent_crate_versions_and_current_lockfile_pass(self):
        sdk.validate_packages(self.packages(), require_checksums=True)
        sdk.verify_lockfile(ROOT / "kapsl-runtime/Cargo.lock")
        # The engine links neither ONNX Runtime nor llama.cpp; packs carry them.
        for name in ("kapsl-ipc", "kapsl-shm", "kapsl-transport", "kapsl-backends",
                     "kapsl-llama-cpp-2", "kapsl-llama-cpp-sys-2"):
            self.assertNotIn(name, sdk.EXPECTED_VERSIONS)
        self.assertEqual(sdk.EXPECTED_VERSIONS["kapsl-communication"], "0.6.1")
        self.assertEqual(sdk.EXPECTED_VERSIONS["kapsl-engine-api"], "0.3.3")
        self.assertEqual(sdk.EXPECTED_VERSIONS["kapsl-hal"], "0.4.1")
        self.assertEqual(sdk.EXPECTED_VERSIONS["kapsl-backend-abi"], "0.3.0")
        self.assertEqual(sdk.EXPECTED_VERSIONS["kapsl-kv-abi"], "0.6.4")
        self.assertEqual(sdk.EXPECTED_VERSIONS["kapsl-llm"], "0.7.0")

    def test_stale_or_uniform_sdk_versions_are_rejected(self):
        for name, wrong in (("kapsl-hal", "0.3.1"), ("kapsl-communication", "0.4.0"), ("kapsl-engine-api", "0.4.0"),
                            ("kapsl-kv-abi", "0.6.1"), ("kapsl-llm", "0.3.7")):
            packages = self.packages()
            next(p for p in packages if p["name"] == name)["version"] = wrong
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name + ": expected"):
                sdk.validate_packages(packages)

    def test_missing_and_duplicate_sdk_packages_fail_closed(self):
        packages = self.packages()
        for candidates in (packages[1:], packages + [packages[0]],
                           packages + [packages[0] | {"version": "0.1.0"}]):
            with self.subTest(candidates=candidates), self.assertRaisesRegex(ValueError, "expected one"):
                sdk.validate_packages(candidates)

    def test_paths_git_and_other_registries_are_rejected_without_echoing_credentials(self):
        for source in (None, "git+https://fixture-secret@example.invalid/sdk", "registry+https://other.invalid"):
            packages = self.packages()
            packages[0]["source"] = source
            with self.subTest(source=source), self.assertRaisesRegex(ValueError, "must resolve from crates.io") as error:
                sdk.validate_packages(packages)
            self.assertNotIn("fixture-secret", str(error.exception))

    def test_lockfile_requires_registry_checksums_but_metadata_does_not_supply_them(self):
        for checksum in (None, "", "b" * 63, "z" * 64):
            packages = self.packages()
            packages[0]["checksum"] = checksum
            sdk.validate_packages(packages)
            with self.subTest(checksum=checksum), self.assertRaisesRegex(ValueError, "registry checksum"):
                sdk.validate_packages(packages, require_checksums=True)

    def test_workspace_and_third_party_crates_do_not_need_sdk_versions(self):
        sdk.validate_packages(self.packages() + [
            {"name": "kapsl", "version": "0.2.8", "source": None},
            {"name": "kapsl-backend-llama-cpp", "version": "0.1.0", "source": None},
            {"name": "third-party", "version": "1.2.3", "source": sdk.CRATES_IO},
        ])

    def test_invalid_package_lists_and_metadata_format_are_rejected(self):
        for packages in (None, {}, ["invalid"], []):
            with self.subTest(packages=packages), self.assertRaises(ValueError):
                sdk.validate_packages(packages)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "metadata.json"
            for content in ([], {}, {"version": 2, "packages": self.packages()}):
                path.write_text(json.dumps(content))
                with self.subTest(content=content), self.assertRaises(ValueError):
                    sdk.verify_metadata(path)

    def test_cli_checks_both_inputs_and_exits_nonzero_for_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "metadata.json"
            packages = self.packages()
            path.write_text(json.dumps({"version": 1, "packages": packages}))
            for flag, source in (("--metadata", path), ("--lockfile", ROOT / "kapsl-runtime/Cargo.lock")):
                result = subprocess.run([sys.executable, sdk.__file__, flag, str(source)],
                                        capture_output=True, text=True, check=False)
                self.assertEqual(result.returncode, 0, result.stderr)
            packages[0]["version"] = "99.0.0"
            path.write_text(json.dumps({"version": 1, "packages": packages}))
            result = subprocess.run([sys.executable, sdk.__file__, "--metadata", str(path)],
                                    capture_output=True, text=True, check=False)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("expected 0.3.0, resolved 99.0.0", result.stderr)
            self.assertNotIn("Traceback", result.stderr)


class EnvironmentTests(TestCase):
    def lock(self, content):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "vllm-integration.lock"
        path.write_text(content)
        return path

    def test_vllm_integration_commit_must_resolve_before_build_fanout(self):
        values = {"GH_TOKEN": "fixture-token"}
        lock = self.lock("a" * 40 + "\n")
        with mock.patch.object(environment.subprocess, "run") as request:
            request.return_value.stdout = "a" * 40 + "\n"
            environment.validate_vllm_integration(values, lock)
            self.assertEqual(request.call_args.kwargs["timeout"], 30)
            self.assertEqual(request.call_args.args[0][:3], [
                "gh", "api", "repos/kapsl-runtime/kapsl-integrations/commits/" + "a" * 40,
            ])
            request.return_value.stdout = "b" * 40
            with self.assertRaisesRegex(environment.PreflightError, "exact requested revision"):
                environment.validate_vllm_integration(values, lock)
            request.reset_mock()
            for content in ("main\n", "a" * 39 + "\n", "A" * 40 + "\n",
                            "a" * 40 + "\n" + "b" * 40 + "\n", ""):
                with self.subTest(content=content), self.assertRaises(environment.PreflightError):
                    environment.validate_vllm_integration(values, self.lock(content))
            with self.assertRaises(environment.PreflightError):
                environment.validate_vllm_integration(values, lock.with_name("missing.lock"))
            with self.assertRaises(environment.PreflightError):
                environment.validate_vllm_integration({}, lock)
            request.assert_not_called()

    def test_committed_vllm_integration_lock_is_the_default_preflight_input(self):
        self.assertEqual(environment.VLLM_INTEGRATION_LOCK, ROOT / ".github/vllm-integration.lock")
        self.assertRegex(environment.vllm_integration_ref(), r"\A[0-9a-f]{40}\Z")

    def test_signing_requires_matching_trust_and_publication_credentials(self):
        with tempfile.TemporaryDirectory() as directory:
            key = Path(directory) / "fixture.pem"
            subprocess.run(["openssl", "genpkey", "-algorithm", "ED25519", "-out", str(key)],
                           check=True, capture_output=True)
            public = subprocess.check_output(["openssl", "pkey", "-in", str(key),
                                               "-pubout", "-outform", "DER"])[-32:]
            values = {
                "KAPSL_BACKEND_SIGNING_KEY_B64": base64.b64encode(key.read_bytes()).decode(),
                "KAPSL_BACKEND_PUBLIC_KEYS": base64.b64encode(public).decode(),
                "R2_ACCESS_KEY_ID": "fixture-access-id",
                "R2_SECRET_ACCESS_KEY": "fixture-access-secret",
            }
            environment.validate_signing(values)
            for name in values:
                with self.subTest(missing=name), self.assertRaises(environment.PreflightError):
                    environment.validate_signing(values | {name: ""})
            with self.assertRaisesRegex(environment.PreflightError, "does not match"):
                environment.validate_signing(values | {
                    "KAPSL_BACKEND_PUBLIC_KEYS": base64.b64encode(bytes(32)).decode()
                })
            secret = "malformed-sensitive-material"
            result = subprocess.run(
                [sys.executable, str(Path(environment.__file__)), "--signing"],
                env=os.environ | values | {"KAPSL_BACKEND_SIGNING_KEY_B64": secret},
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertNotIn(secret, result.stdout + result.stderr)
            self.assertNotIn("Traceback", result.stderr)


class BuildPlanTests(TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.manifest = Path(temporary.name) / "Cargo.toml"
        self.manifest.write_text('[package]\nversion = "0.2.7"\n')
        self.lock = Path(temporary.name) / "vllm-integration.lock"
        self.lock.write_text("a" * 40 + "\n")
        self.values = {
            "RELEASE_VERSION": "0.2.7", "RELEASE_CHANNEL": "stable",
            "STABLE_RELEASE": "true", "CACHE_ONLY": "false",
            "GITHUB_REF": "refs/tags/v0.2.7", "GITHUB_REF_TYPE": "tag",
            "GITHUB_REF_NAME": "v0.2.7", "GITHUB_EVENT_NAME": "push",
        }

    def test_stable_parallelizes_engine_and_backend_builds_without_rebuilding_ort(self):
        version, matrix = build.plan(self.values, self.manifest, self.lock)
        self.assertEqual(version, "0.2.7")
        self.assertEqual([item["component"] for item in matrix["include"]],
                         ["engine", "llama-cpu", "llama-cuda12", "vllm", "sglang",
                          "transformers-cpu", "transformers-cu130"])
        targets = [item["target"] for item in matrix["include"] if item["target"]]
        self.assertEqual(len(targets), len(set(targets)))

    def test_beta_includes_certified_cpu_but_never_legacy_accelerator_components(self):
        version, matrix = build.plan(self.values | {
            "STABLE_RELEASE": "false", "RELEASE_CHANNEL": "beta",
            "RELEASE_VERSION": "0.2.7-beta.20260907.abcdef12",
            "GITHUB_REF": "refs/heads/develop", "GITHUB_REF_TYPE": "branch",
        }, self.manifest, self.lock)
        self.assertIn("beta", version)
        self.assertEqual(matrix["include"][-1]["component"], "ort-cpu")
        self.assertIn("sglang", [item["component"] for item in matrix["include"]])
        self.assertFalse(any("onnx" in item["component"] for item in matrix["include"]))

    def test_the_transformers_pack_is_built_once_per_profile_on_every_channel(self):
        for stable in (True, False):
            profiles = {item["component"]: item["profile"] for item in build.components(stable)
                        if item["component"].startswith("transformers-")}
            self.assertEqual(profiles, {"transformers-cpu": "cpu", "transformers-cu130": "cu130"})
        self.assertFalse(any(item["component"].startswith("transformers-")
                             for item in build.components(False, cache_only=True)))
        source = workflow("build-linux-accelerators")
        package = source[source.index("Package the Transformers"):]
        package = package[:package.index("\n\n")]
        self.assertIn("if: startsWith(matrix.component, 'transformers-')", package)
        self.assertIn("KAPSL_TRANSFORMERS_PACK_PROFILE: ${{ matrix.profile }}", package)
        self.assertIn("run: .github/scripts/package-linux-transformers-backend.sh", package)

    def test_every_managed_pack_gets_an_image_published_from_it(self):
        # docker/backend/Dockerfile installs a pack's own bootstrap payload.
        # Every managed pack a release packages gets its image and no other
        # pack does: the contract runs only managed packs in a container.
        for stable in (True, False):
            managed = {item["component"] for item in build.components(stable)
                       if item["component"] in ("vllm", "sglang")
                       or item["component"].startswith("transformers-")}
            self.assertEqual(managed, {"vllm", "sglang", "transformers-cpu", "transformers-cu130"})
        # The pack build stages each image in a private repository, so its
        # digest is known before the release is signed. A failed one does not
        # stop a release: the packs that run in it stay out.
        staging = job(workflow("build-linux-accelerators"), "backend-images")
        self.assertIn("needs: [prepare, components]", staging)
        self.assertIn("if: '!inputs.cache_only'", staging)
        self.assertIn("continue-on-error: true", staging)
        self.assertIn("name: build-cuda-${{ matrix.component }}-${{ github.sha }}", staging)
        login = step(staging, "Log in to ghcr.io")
        self.assertIn("GH_TOKEN: ${{ github.token }}", login)
        self.assertIn("--password-stdin", login)
        stage = step(staging, "Build, check and stage the ${{ matrix.component }} image")
        self.assertIn('KAPSL_BACKEND_IMAGE_PUSH: "1"', stage)
        self.assertIn(".github/scripts/build-backend-image.sh", stage)
        self.assertIn("name: backend-image-${{ matrix.component }}-${{ github.sha }}", staging)
        rows = re.findall(r"- \{component: ([\w-]+), archive: ([\w-]+), backend: (\w+), profile: ([\w-]+)\}",
                          staging)
        self.assertEqual({row[0] for row in rows}, managed)
        script = (ROOT / ".github/scripts/build-backend-image.sh").read_text()
        self.assertIn('staging="${KAPSL_BACKEND_IMAGE_STAGING_REPOSITORY:-$repository-staging}"', script)
        self.assertIn('docker push --quiet "$staged_tag"', script)
        # The record names the image the public repository will hold, by the
        # digest it was staged with, as a container pack's manifest names it.
        self.assertIn('image="\\"$repository@$digest\\""', script)
        self.assertIn('"image": $image,', script)
        # Before the release is published, publication copies the images the
        # release was signed with, as they are, so the digest stays the one
        # the record names. It is required: a release whose index names an
        # image nobody can pull is not published.
        source = workflow("publish-backend-images")
        self.assertIn("on:\n  workflow_call:\n", source)
        copy = job(source, "copy")
        self.assertNotIn("continue-on-error", copy)
        self.assertIn("name: signed-backend-image-records-${{ github.sha }}", copy)
        self.assertNotIn("pattern:", copy)
        self.assertIn("mapfile -t records < records/RECORDS", copy)
        self.assertIn("GH_TOKEN: ${{ github.token }}", step(copy, "Log in to ghcr.io"))
        self.assertIn(".github/scripts/publish-backend-image.sh", copy)
        self.assertNotIn("build-backend-image.sh", copy)
        publish = (ROOT / ".github/scripts/publish-backend-image.sh").read_text()
        self.assertIn("skopeo copy --quiet --preserve-digests", publish)
        self.assertNotIn("publish-backend-images", workflow("release-build-cache"))
        # A beta is published only once its images are (the stable pipeline:
        # PublicationGateTests).
        beta_source = workflow("beta-runtime-installers")
        beta = job(beta_source, "publish-backend-images")
        self.assertIn("needs: [prepare-version, build-runtime-installers, build-cuda-runtime]", beta)
        beta_release = job(beta_source, "publish-beta-release")
        self.assertIn("publish-backend-images",
                      re.search(r"(?m)^    needs: \[(.*)\]$", beta_release)[1].split(", "))
        self.assertNotIn("    if:", beta_release.split("runs-on:")[0])
        stable = job(workflow("release-runtime-installers"), "publish-backend-images")
        for caller in (beta, stable):
            self.assertIn("uses: ./.github/workflows/publish-backend-images.yml", caller)
            self.assertIn("version: ${{ needs.prepare-version.outputs.version }}", caller)
        # The pull request check stages and publishes one image the same way,
        # to a registry on the runner.
        check = workflow("backend-images")
        self.assertIn("KAPSL_BACKEND_IMAGE_REPOSITORY: localhost:5000/kapsl-backend", check)
        self.assertIn(".github/scripts/publish-backend-image.sh", check)
        self.assertRegex(check, r"registry@sha256:[0-9a-f]{64}")
        for component, archive, backend, profile in rows:
            with self.subTest(component=component):
                self.assertEqual(archive, f"kapsl-backend-{component}")
                self.assertIn(f"  {backend}/{profile}) module=", script)
        # The base is pinned like every image a pack names: by digest.
        dockerfile = (ROOT / "docker/backend/Dockerfile").read_text()
        self.assertRegex(dockerfile, r"(?m)^ARG BASE_IMAGE=[^\s@]+@sha256:[0-9a-f]{64}$")
        # The image holds the pack as the engine installs it on a host, with
        # its backend-pack.json, where an adapter reads its profile.
        self.assertIn('cp "$1/backend-pack.json" /opt/kapsl/backend/backend-pack.json', dockerfile)
        self.assertIn("/opt/kapsl/backend/backend-pack.json", script)

    def test_a_container_pack_names_the_image_the_run_staged(self):
        # Each Transformers profile also ships the pack that runs it in its
        # image. The assembly names the staged image in that pack's manifest,
        # from the records of backend-images, before the index is signed.
        packager = (ROOT / ".github/scripts/package-linux-transformers-backend.sh").read_text()
        self.assertIn('container_archive_name="kapsl-backend-transformers-${profile}-container-'
                      '${KAPSL_VERSION}-linux-x86_64.tar.gz"', packager)
        self.assertIn('--container-template "dist/${container_archive_name}.manifest.json"', packager)
        source = workflow("build-linux-accelerators")
        assemble_job = job(source, "assemble")
        self.assertIn("needs: [prepare, components, ort-gpu, cpu-packs, backend-images]", assemble_job)
        # The job's condition does not wait for the images to succeed.
        condition = " ".join(assemble_job.split("runs-on:")[0].split())
        self.assertNotIn("needs.backend-images.result", condition)
        records = step(assemble_job, "Download the image records of this run")
        self.assertIn("continue-on-error: true", records)
        self.assertIn("pattern: backend-image-*-${{ github.sha }}", records)
        self.assertIn("merge-multiple: true", records)
        self.assertIn("--images image-records",
                      step(assemble_job, "Verify component set and assemble without duplicate filenames"))
        # Assembly comes before signing.
        self.assertLess(assemble_job.index("--images image-records"),
                        assemble_job.index("generate-backend-index.py"))
        # It keeps the records it assembled with, for the copy to the public
        # repository; RECORDS is there even when no image was built.
        kept = step(assemble_job, "Keep the image records of this release")
        self.assertIn("image-records/RECORDS", kept)
        self.assertLess(assemble_job.index("--images image-records"),
                        assemble_job.index("Keep the image records of this release"))
        upload = step(assemble_job, "Upload the image records of this release")
        self.assertIn("name: signed-backend-image-records-${{ github.sha }}", upload)
        self.assertIn("if-no-files-found: error", upload)

    def test_the_llama_cpp_packs_build_on_the_oldest_supported_linux(self):
        # Linked on Ubuntu 22.04 they needed GLIBCXX_3.4.30, which the RHEL 9
        # family lacks (engine #574); the rest keep the Ubuntu image and its caches.
        for stable, cache_only in ((True, False), (False, False), (False, True)):
            for item in build.components(stable, cache_only):
                with self.subTest(stable=stable, cache_only=cache_only, component=item["component"]):
                    expected = (build.ROCKY_CUDA_IMAGE if item["component"].startswith("llama-")
                                else build.UBUNTU_CUDA_IMAGE)
                    self.assertEqual({"image": item["image"], "distro": item["distro"]}, expected)
        # The same CUDA and cuDNN, only the distribution differs.
        self.assertEqual(build.UBUNTU_CUDA_IMAGE["image"].rsplit("-", 1)[0],
                         build.ROCKY_CUDA_IMAGE["image"].rsplit("-", 1)[0])
        source = workflow("build-linux-accelerators")
        block = job(source, "components")
        self.assertIn("    container:\n      image: ${{ matrix.image }}\n", block)
        self.assertNotIn("nvidia/cuda:", block)
        apt = block[block.index("Install CUDA build dependencies"):]
        self.assertIn("if: matrix.distro == 'ubuntu2204'", apt[:apt.index("\n\n")])
        self.assertLess(block.index("dnf -y install git-core"), block.index("uses: actions/checkout"))
        rocky = block[block.index("Install Rocky Linux 9 build dependencies"):]
        rocky = rocky[:rocky.index("\n\n")]
        self.assertIn("if: matrix.distro == 'rockylinux9'", rocky)
        self.assertIn("run: .github/scripts/install-rocky-linux-9-build-deps.sh", rocky)
        self.assertEqual(re.findall(r"key: (.+)", block),
                         ["release-linux-x86_64-cuda1263-${{ matrix.distro }}-${{ matrix.component }}"] * 2)
        # The other Linux pack builds on the host of the arm runner, so it runs
        # the same packager in a Rocky Linux 9 container.
        cpu = job(source, "cpu-packs")
        self.assertNotIn("apt-get", cpu)
        package = cpu[cpu.index("Package the llama.cpp CPU pack"):]
        package = package[:package.index("\n\n")]
        self.assertLess(package.index(".github/scripts/package-llama-cpp-pack-on-rocky-linux-9.sh"),
                        package.index(".github/scripts/package-llama-cpp-backend-packs.sh"))
        self.assertIn('if [ "$RUNNER_OS" = Linux ]; then', package)
        wrapper = (ROOT / ".github/scripts/package-llama-cpp-pack-on-rocky-linux-9.sh").read_text()
        self.assertIn('image="${KAPSL_ROCKY_LINUX_9_IMAGE:-rockylinux:9}"', wrapper)
        self.assertIn(".github/scripts/install-rocky-linux-9-build-deps.sh", wrapper)
        self.assertIn(".github/scripts/package-llama-cpp-backend-packs.sh", wrapper)
        # Every Linux artifact is checked against the floor where it is packaged.
        for script in ("package-llama-cpp-backend-packs.sh", "package-linux-cuda-runtime.sh",
                       "package-portable-runtime.sh"):
            with self.subTest(script=script):
                self.assertIn("check-linux-abi-ceiling.py",
                              (ROOT / ".github/scripts" / script).read_text())

    def test_cache_warming_is_main_only_and_produces_no_vllm_or_ort_release_parts(self):
        values = self.values | {"CACHE_ONLY": "true", "STABLE_RELEASE": "false",
                                "GITHUB_REF": "refs/heads/main"}
        # Cache warming builds no vLLM pack, so it never reads the connector pin.
        missing = self.lock.with_name("missing.lock")
        self.assertEqual(len(build.plan(values, self.manifest, missing)[1]["include"]), 3)
        with self.assertRaisesRegex(ValueError, "restricted to main"):
            build.plan(values | {"GITHUB_REF": "refs/heads/develop"}, self.manifest, self.lock)

    def test_invalid_stable_context_version_and_connector_pin_are_rejected(self):
        for name, value in (
            ("GITHUB_EVENT_NAME", "workflow_dispatch"), ("GITHUB_EVENT_NAME", "pull_request"),
            ("GITHUB_REF_TYPE", "branch"), ("GITHUB_REF_NAME", "v0.2.7-beta.1"),
            ("RELEASE_VERSION", "0.2.8"), ("RELEASE_CHANNEL", "beta"),
            ("RELEASE_VERSION", "0.2.7/../../invalid"),
            ("CACHE_ONLY", "yes"), ("STABLE_RELEASE", "yes"),
        ):
            with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                build.plan(self.values | {name: value}, self.manifest, self.lock)
        with self.assertRaisesRegex(ValueError, "missing"):
            build.plan(self.values, self.manifest, self.lock.with_name("missing.lock"))
        for content in ("main\n", "a" * 39 + "\n", "A" * 40 + "\n",
                        "a" * 40 + "\n" + "b" * 40 + "\n", ""):
            self.lock.write_text(content)
            with self.subTest(lock=content), self.assertRaisesRegex(ValueError, "40-hex"):
                build.plan(self.values, self.manifest, self.lock)


class RockyBuildDependencyTests(TestCase):
    """dnf_install in install-rocky-linux-9-build-deps.sh, run with a stub dnf."""

    SCRIPT = ROOT / ".github/scripts/install-rocky-linux-9-build-deps.sh"
    STUB = """#!/bin/sh
printf '%s\\n' "$*" >> "$DNF_LOG"
if [ "$1 $2" = "-y install" ]; then
  [ "$(grep -c '^-y install' "$DNF_LOG")" -gt "$DNF_FAILURES" ] || exit 1
fi
exit 0
"""

    def install(self, root, failures, epel_release=True):
        binary = root / "bin"
        binary.mkdir()
        (binary / "dnf").write_text(self.STUB)
        (binary / "dnf").chmod(0o755)
        repos = root / "repos"
        repos.mkdir()
        if epel_release:
            (repos / "epel.repo").write_text("[epel]\n")
        log = root / "dnf.log"
        log.touch()
        # Sourced, the script defines its functions and does not run main.
        run = subprocess.run(
            ["bash", "-c", 'source "$1"; epel_repo="$2/epel.repo"; '
             'epel_main_site_repo="$2/epel-main-site.repo"; retry_delay_seconds=0; '
             'dnf_install patchelf', "test", self.SCRIPT.as_posix(), repos.as_posix()],
            env=os.environ | {"PATH": str(binary) + os.pathsep + os.environ["PATH"],
                              "DNF_LOG": str(log), "DNF_FAILURES": str(failures)},
            capture_output=True, text=True, check=False)
        return run, log.read_text().splitlines(), repos / "epel-main-site.repo"

    def test_an_install_that_works_runs_once(self):
        with tempfile.TemporaryDirectory() as directory:
            run, calls, main_site = self.install(Path(directory), failures=0)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(calls, ["-y install patchelf"])
        self.assertFalse(main_site.exists())

    def test_a_failed_install_takes_epel_from_its_main_site(self):
        with tempfile.TemporaryDirectory() as directory:
            run, calls, main_site = self.install(Path(directory), failures=1)
            repo = main_site.read_text()
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(calls, ["-y install patchelf", "clean metadata",
                                 "config-manager --set-disabled epel", "-y install patchelf"])
        self.assertIn("Taking EPEL from dl.fedoraproject.org", run.stderr)
        self.assertIn("baseurl=https://dl.fedoraproject.org/pub/epel/9/Everything/$basearch/\n", repo)
        self.assertIn("gpgcheck=1\n", repo)
        self.assertIn("gpgkey=file:///etc/pki/rpm-gpg/RPM-GPG-KEY-EPEL-9\n", repo)

    def test_an_install_before_epel_release_retries_the_same_repositories(self):
        with tempfile.TemporaryDirectory() as directory:
            run, calls, main_site = self.install(Path(directory), failures=1, epel_release=False)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(calls, ["-y install patchelf", "clean metadata", "-y install patchelf"])
        self.assertFalse(main_site.exists())

    def test_an_install_that_keeps_failing_stops_after_three_tries(self):
        with tempfile.TemporaryDirectory() as directory:
            run, calls, _ = self.install(Path(directory), failures=5)
        self.assertNotEqual(run.returncode, 0)
        self.assertEqual(calls.count("-y install patchelf"), 3)
        self.assertEqual(calls.count("config-manager --set-disabled epel"), 1)
        self.assertIn("dnf install failed 3 times: patchelf", run.stderr)


class AssemblyTests(TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "parts"
        self.root.mkdir()
        self.output = self.root.parent / "dist"
        self.commit = "a" * 40
        self.version = "0.2.7"
        self.add_parts(build.assembled_components(True))

    def add_parts(self, names):
        for name in names:
            directory = self.root / f"build-cuda-{name}-{self.commit}"
            directory.mkdir()
            archive = directory / f"kapsl-{name}-{self.version}-linux-x86_64.tar.gz"
            archive.write_bytes(name.encode())
            digest = hashlib.sha256(archive.read_bytes()).hexdigest()
            archive.with_name(archive.name + ".sha256").write_text(f"{digest}  dist/{archive.name}\n")
            if name != "engine":
                archive.with_name(archive.name + ".manifest.json").write_text("{}\n")

    def assemble(self):
        build.assemble(self.root, self.output, self.version, self.commit, True)

    def test_complete_component_set_is_moved_without_duplicate_disk_usage(self):
        self.assemble()
        # The engine archive and checksum, plus archive, checksum and manifest
        # for each of the six linux-x86_64 packs (llama CPU and CUDA, vLLM,
        # SGLang, Transformers CPU and CUDA) and the six CPU packs of the
        # other platforms.
        self.assertEqual(len(list(self.output.iterdir())), 38)
        self.assertTrue(all(not list(directory.iterdir()) for directory in self.root.iterdir()))

    def test_a_beta_also_needs_its_linux_ort_packs(self):
        with self.assertRaisesRegex(ValueError, "component set"):
            build.assemble(self.root, self.output, self.version, self.commit, False)
        self.add_parts(["ort-cpu", "ort-cuda12"])
        with self.assertRaisesRegex(ValueError, "component set"):
            build.assemble(self.root, self.output, self.version, self.commit, False)
        self.add_parts(["ort-tensorrt10"])
        build.assemble(self.root, self.output, self.version, self.commit, False)
        # The stable 38, plus archive, checksum and manifest for three ORT packs.
        self.assertEqual(len(list(self.output.iterdir())), 47)

    def test_stable_ships_every_platforms_cpu_packs_and_imports_the_linux_ort_packs(self):
        stable = build.assembled_components(True)
        for platform in build.ORT_CPU_PLATFORMS:
            self.assertIn(f"ort-cpu-{platform}", stable)
        for platform in build.LLAMA_CPU_PLATFORMS:
            self.assertIn(f"llama-cpu-{platform}", stable)
        # A stable build imports the linux-x86_64 ORT packs, so built ones are
        # refused there.
        for name in ["ort-cpu"] + [f"ort-{profile}" for profile in build.ORT_GPU_PROFILES]:
            self.assertNotIn(name, stable)
        next(self.root.glob("build-cuda-llama-cpu-macos-aarch64-*")).rename(
            self.root.parent / "missing-macos-pack")
        with self.assertRaisesRegex(ValueError, "component set"):
            self.assemble()

    def test_missing_component_fails_without_moving_existing_outputs(self):
        next(self.root.iterdir()).rename(self.root.parent / "missing-component")
        with self.assertRaisesRegex(ValueError, "component set"):
            self.assemble()
        self.assertFalse(self.output.exists())

    def test_wrong_commit_cannot_be_substituted(self):
        with self.assertRaisesRegex(ValueError, "component set"):
            build.assemble(self.root, self.output, self.version, "b" * 40, True)

    def test_checksum_tampering_is_rejected_before_any_move(self):
        next(self.root.glob("*/*.tar.gz")).write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            self.assemble()
        self.assertFalse(self.output.exists())

    def test_missing_backend_manifest_is_rejected(self):
        next(self.root.glob("*/*.manifest.json")).unlink()
        with self.assertRaisesRegex(ValueError, "Missing backend manifest"):
            self.assemble()

    def test_duplicate_output_and_symlinks_are_rejected(self):
        directories = list(self.root.iterdir())
        original = next(directories[0].glob("*.tar.gz"))
        duplicate = directories[1] / original.name
        duplicate.write_bytes(original.read_bytes())
        with self.assertRaises(ValueError):
            self.assemble()
        duplicate.unlink()
        target = self.root.parent / "outside"
        original.replace(target)
        original.symlink_to(target)
        with self.assertRaisesRegex(ValueError, "non-regular"):
            self.assemble()

    def add_container_pack(self, profile="cpu", **container):
        """The pack that runs transformers/<profile> in its image, as
        package-managed-adapter-pack.py writes it."""
        directory = self.root / f"build-cuda-transformers-{profile}-{self.commit}"
        archive = directory / f"kapsl-backend-transformers-{profile}-container-{self.version}-linux-x86_64.tar.gz"
        archive.write_bytes(b"container pack")
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        archive.with_name(archive.name + ".sha256").write_text(f"{digest}  {archive.name}\n")
        template = {"backend": "transformers", "profile": f"{profile}-container",
                    "container": {"image_record": f"transformers/{profile}", **container}}
        archive.with_name(archive.name + ".manifest.json").write_text(json.dumps(template))
        return archive.name

    def add_record(self, profile="cpu", **fields):
        images = self.root.parent / "images"
        images.mkdir(exist_ok=True)
        record = {"tag": f"ghcr.io/kapsl-runtime/kapsl-backend:{self.version}-transformers-{profile}",
                  "image": "ghcr.io/kapsl-runtime/kapsl-backend@sha256:" + "4" * 64,
                  "staged": "ghcr.io/kapsl-runtime/kapsl-backend-staging@sha256:" + "4" * 64,
                  "backend": "transformers", "profile": profile, "image_bytes": 1234, **fields}
        name = f"kapsl-backend-transformers-{profile}-{self.version}-linux-x86_64.tar.gz.image.json"
        (images / name).write_text(json.dumps(record))
        return images

    def test_a_container_pack_gets_the_image_of_its_record(self):
        archive = self.add_container_pack()
        images = self.add_record()
        left_out = build.assemble(self.root, self.output, self.version, self.commit, True, images)
        self.assertEqual(left_out, [])
        template = json.loads((self.output / (archive + ".manifest.json")).read_text())
        self.assertEqual(template["container"], {
            "image": "ghcr.io/kapsl-runtime/kapsl-backend@sha256:" + "4" * 64, "image_bytes": 1234})
        self.assertTrue((self.output / archive).is_file())
        self.assertEqual(len(list(self.output.iterdir())), 41)

    def test_a_container_pack_keeps_the_size_of_its_shared_memory(self):
        archive = self.add_container_pack(shm_bytes=2 << 30)
        build.assemble(self.root, self.output, self.version, self.commit, True, self.add_record())
        template = json.loads((self.output / (archive + ".manifest.json")).read_text())
        self.assertEqual(template["container"], {
            "image": "ghcr.io/kapsl-runtime/kapsl-backend@sha256:" + "4" * 64, "image_bytes": 1234,
            "shm_bytes": 2 << 30})

    def test_a_container_pack_without_an_image_stays_out_of_the_release(self):
        # backend-images failed for transformers-cu130 only: its container
        # pack stays out, the rest of the release goes on.
        cpu, cu130 = self.add_container_pack("cpu"), self.add_container_pack("cu130")
        images = self.add_record("cpu")
        left_out = build.assemble(self.root, self.output, self.version, self.commit, True, images)
        self.assertEqual(left_out, [cu130])
        self.assertTrue((self.output / cpu).is_file())
        for name in (cu130, cu130 + ".sha256", cu130 + ".manifest.json"):
            self.assertFalse((self.output / name).exists(), name)
        # The 38 of the release and the three files of the cpu container pack.
        self.assertEqual(len(list(self.output.iterdir())), 41)

    def test_no_records_at_all_leaves_out_every_container_pack(self):
        archive = self.add_container_pack()
        left_out = build.assemble(self.root, self.output, self.version, self.commit, True,
                                  self.root.parent / "no-records")
        self.assertEqual(left_out, [archive])
        self.assertEqual(len(list(self.output.iterdir())), 38)

    def test_a_record_without_a_staged_image_or_a_second_record_is_refused(self):
        self.add_container_pack()
        images = self.add_record(image=None)
        with self.assertRaisesRegex(ValueError, "names no staged image"):
            build.assemble(self.root, self.output, self.version, self.commit, True, images)
        self.assertFalse(self.output.exists())
        self.add_record()
        (images / "second.image.json").write_text(next(images.glob("*.image.json")).read_text())
        with self.assertRaisesRegex(ValueError, "Two image records for transformers/cpu"):
            build.assemble(self.root, self.output, self.version, self.commit, True, images)

    def test_a_template_that_names_its_image_itself_is_refused(self):
        archive = self.add_container_pack()
        manifest = next(self.root.glob(f"*/{archive}.manifest.json"))
        manifest.write_text(json.dumps({"container": {
            "image": "ghcr.io/example/other@sha256:" + "5" * 64, "image_bytes": 1}}))
        with self.assertRaisesRegex(ValueError, "names its container image before the release does"):
            build.assemble(self.root, self.output, self.version, self.commit, True, self.add_record())
        manifest.write_text(json.dumps({"container": {"image_record": "transformers/cpu", "network": "host"}}))
        with self.assertRaisesRegex(ValueError, "names its container image before the release does"):
            build.assemble(self.root, self.output, self.version, self.commit, True, self.add_record())


class NativeCacheTests(TestCase):
    PACKAGER = ".github/scripts/package-llama-cpp-backend-packs.sh"
    SYS_LOCK = ('version = 4\n\n[[package]]\nname = "kapsl-llama-cpp-2"\nversion = "0.1.146-kapsl.3"\n\n'
                '[[package]]\nname = "kapsl-llama-cpp-sys-2"\nversion = "0.1.146-kapsl.2"\n'
                'source = "registry+https://github.com/rust-lang/crates.io-index"\n')

    def fixture(self, root, lock, stubs):
        """A packager repo beside an exact, clean kapsl-integrations checkout."""
        repo = root / "repo"
        for relative in (".github/scripts", ".github/licenses"):
            (repo / relative).mkdir(parents=True, exist_ok=True)
        for relative in (self.PACKAGER, ".github/scripts/check-linux-abi-ceiling.py",
                         ".github/licenses/LLAMA-CPP-LICENSE", "LICENSE", "NOTICE"):
            shutil.copyfile(ROOT / relative, repo / relative)
        verifier = ".github/scripts/verify-llama-cpp-integration-checkout.sh"
        shutil.copyfile(ROOT / verifier, repo / verifier)
        (repo / verifier).chmod(0o755)
        integrations = repo / "kapsl-integrations-llama"
        integrations.mkdir()
        (integrations / "rust-toolchain.toml").write_text('[toolchain]\nchannel = "1.92.0"\n')
        if lock is not None:
            (integrations / "Cargo.lock").write_text(lock)
        git = ["git", "-C", str(integrations), "-c", "user.name=Kapsl test",
               "-c", "user.email=test@example.invalid"]
        subprocess.run(git + ["init", "-q"], check=True)
        subprocess.run(git + ["add", "."], check=True)
        subprocess.run(git + ["commit", "-qm", "fixture"], check=True)
        integrations_ref = subprocess.run(git + ["rev-parse", "HEAD"], check=True,
                                          capture_output=True, text=True).stdout.strip()
        binary = root / "bin"
        binary.mkdir()
        for name, body in stubs.items():
            stub = binary / name
            stub.write_text(f"#!/bin/sh\n{body}\nexit 0\n")
            stub.chmod(0o755)
        cargo = binary / "cargo"
        cargo.write_text(f"#!{sys.executable}\n" + '''import json, os, pathlib, sys
target = pathlib.Path(sys.argv[sys.argv.index("--target-dir") + 1])
(target / "release").mkdir(parents=True, exist_ok=True)
for name in ("libkapsl_backend_llama_cpp.so", "libkapsl_backend_llama_cpp.dylib"):
    (target / "release" / name).write_bytes(b"fixture KAPSL_LLAMA_CPP_KV_MODE=native")
with open(os.environ["CARGO_FIXTURE_LOG"], "a") as stream:
    stream.write(json.dumps({"args": sys.argv[1:], "pic": os.environ.get("CMAKE_POSITION_INDEPENDENT_CODE"),
                             "toolchain": os.environ.get("RUSTUP_TOOLCHAIN"),
                             "macos": os.environ.get("MACOSX_DEPLOYMENT_TARGET")}) + "\\n")
''')
        cargo.chmod(0o755)
        scratch = root / "scratch"
        scratch.mkdir()
        log = root / "cargo.jsonl"
        values = os.environ | {
            "PATH": str(binary) + os.pathsep + os.environ["PATH"],
            "RUNNER_OS": "Linux", "RUNNER_ARCH": "X64", "RUNNER_TEMP": str(scratch),
            "KAPSL_VERSION": "0.2.7", "CARGO_FIXTURE_LOG": str(log),
            "KAPSL_LLAMA_CPU_LIBRARY": "", "KAPSL_LLAMA_CUDA_LIBRARY": "",
            "KAPSL_LLAMA_INTEGRATIONS_REF": integrations_ref,
        }
        values.pop("KAPSL_LLAMA_PACK_VERSION", None)
        return repo, integrations_ref, values, log, scratch

    def package(self, repo, environment):
        return subprocess.run(["bash", self.PACKAGER], cwd=repo, env=environment,
                              capture_output=True, text=True, check=False)

    def test_cpu_and_cuda_build_targets_survive_packaging_cleanup(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stubs = dict.fromkeys(("file", "ldd", "nm", "patchelf", "sha256sum", "tar"), "")
            repo, _, values, log, scratch = self.fixture(root, self.SYS_LOCK, stubs)
            cache = root / "cache"
            values |= {"KAPSL_LLAMA_BUILD_ONLY": "true", "KAPSL_LLAMA_TARGET_ROOT": str(cache)}
            unpinned = values.copy()
            del unpinned["KAPSL_LLAMA_INTEGRATIONS_REF"]
            for environment in (unpinned, values | {"KAPSL_LLAMA_INTEGRATIONS_REF": "0" * 40}):
                result = self.package(repo, environment | {"KAPSL_LLAMA_PACK_PROFILE": "cpu"})
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(log.exists())
            for profile in ("cpu", "cuda12"):
                result = self.package(repo, values | {"KAPSL_LLAMA_PACK_PROFILE": profile})
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertTrue((cache / profile / "release/libkapsl_backend_llama_cpp.so").is_file())
                self.assertEqual(list(scratch.iterdir()), [])
            calls = [json.loads(line) for line in log.read_text().splitlines()]
            self.assertEqual(len(calls), 2)
            for call in calls:
                self.assertIn("--locked", call["args"])
                self.assertEqual(call["pic"], "ON")
                self.assertEqual(call["toolchain"], "1.92.0")
                manifest = call["args"][call["args"].index("--manifest-path") + 1]
                self.assertEqual(manifest, "kapsl-integrations-llama/Cargo.toml")
            self.assertIn("cuda12-shared-pool", calls[1]["args"])
            self.assertEqual(list((repo / "dist").iterdir()), [])

    def test_pack_version_names_the_locked_llama_cpp_and_the_pinned_commit(self):
        # Stand in for the ELF tools only; tar and sha256sum are the real ones.
        stubs = {
            "file": "echo 'fixture: ELF 64-bit LSB shared object, x86-64'",
            "nm": "echo '0000000000002000 T kapsl_backend_v1'",
            "ldd": "", "patchelf": "",
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repo, integrations_ref, values, log, _ = self.fixture(root, self.SYS_LOCK, stubs)
            values |= {"KAPSL_LLAMA_PACK_PROFILE": "cpu"}
            # A build from the pinned checkout cannot be given another label.
            result = self.package(repo, values | {"KAPSL_LLAMA_PACK_VERSION": "llama.cpp-9.9.9"})
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("KAPSL_LLAMA_PACK_VERSION must not override", result.stderr)
            self.assertFalse(log.exists())
            result = self.package(repo, values)
            self.assertEqual(result.returncode, 0, result.stderr)
            expected = f"llama.cpp-0.1.146-kapsl.2+{integrations_ref[:12]}"
            archive = repo / "dist/kapsl-backend-llama-cpp-cpu-0.2.7-linux-x86_64.tar.gz"
            template = json.loads(Path(str(archive) + ".manifest.json").read_text())
            self.assertEqual(template["pack_version"], expected)
            with tarfile.open(archive, "r:gz") as bundle:
                payload = json.loads(bundle.extractfile("./backend-pack.json").read())
            self.assertEqual(payload["pack_version"], expected)
            # The engine stores the label as one cache path component.
            self.assertRegex(expected, r"^[A-Za-z0-9._+-]+$")
        packager = (ROOT / self.PACKAGER).read_text()
        self.assertNotRegex(packager, r'"pack_version":\s*"llama\.cpp-')

    def test_arm64_linux_packages_only_the_cpu_pack(self):
        stubs = {
            "file": "echo 'fixture: ELF 64-bit LSB shared object, ARM aarch64'",
            "nm": "echo '0000000000002000 T kapsl_backend_v1'",
            "ldd": "", "patchelf": "",
        }
        with tempfile.TemporaryDirectory() as directory:
            repo, _, values, log, _ = self.fixture(Path(directory), self.SYS_LOCK, stubs)
            values |= {"RUNNER_ARCH": "ARM64"}
            result = self.package(repo, values | {"KAPSL_LLAMA_PACK_PROFILE": "cuda12"})
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("cuda12 pack is published only for linux-x86_64", result.stderr)
            # Only macOS packs are re-signed.
            hook = values | {"KAPSL_LLAMA_PACK_MACOS_SIGNING_HOOK": "/bin/true"}
            result = self.package(repo, hook)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("applies to macOS packs only", result.stderr)
            self.assertFalse(log.exists())
            result = self.package(repo, values)
            self.assertEqual(result.returncode, 0, result.stderr)
            archive = repo / "dist/kapsl-backend-llama-cpp-cpu-0.2.7-linux-aarch64.tar.gz"
            self.assertEqual(sorted(path.name for path in (repo / "dist").iterdir()),
                             [archive.name, archive.name + ".manifest.json", archive.name + ".sha256"])
            self.assertEqual(len(log.read_text().splitlines()), 1)
            template = json.loads(Path(str(archive) + ".manifest.json").read_text())
            self.assertEqual((template["platform"], template["architecture"]),
                             ("linux-aarch64", "aarch64"))
            self.assertEqual(template["entrypoint"], "lib/libkapsl_backend_llama_cpp.so")
            with tarfile.open(archive, "r:gz") as bundle:
                payload = json.loads(bundle.extractfile("./backend-pack.json").read())
            self.assertEqual(payload["platform"], "linux-aarch64")
            digest = hashlib.sha256(archive.read_bytes()).hexdigest()
            self.assertEqual(Path(str(archive) + ".sha256").read_text(),
                             f"{digest}  dist/{archive.name}\n")

    MACOS_LIBRARY = "@rpath/libkapsl_backend_llama_cpp.dylib"

    def macos_stubs(self, dependency="/usr/lib/libc++.1.dylib", minos="13.4", install_name=MACOS_LIBRARY):
        """Stand-ins for the Mach-O tools, in their output formats; tar is the real one."""
        return {
            "file": "echo 'fixture: Mach-O 64-bit dynamically linked shared library arm64'",
            "nm": "echo '0000000000002000 T _kapsl_backend_v1'",
            "otool": f'''case "$1" in
  -D) echo "$2:"; echo '{install_name}' ;;
  -l) printf '      cmd LC_BUILD_VERSION\\n  cmdsize 32\\n platform 1\\n    minos {minos}\\n      sdk 15.2\\n' ;;
  -L) echo "$2:"
      printf '\\t%s (compatibility version 1.0.0, current version 1.0.0)\\n' '{install_name}' \\
        /System/Library/Frameworks/Accelerate.framework/Versions/A/Accelerate \\
        '{dependency}' /usr/lib/libSystem.B.dylib ;;
esac''',
            "codesign": 'echo "$@" >> "$CODESIGN_FIXTURE_LOG"',
        }

    def test_macos_packages_a_signed_cpu_pack_without_metal(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repo, _, values, log, _ = self.fixture(root, self.SYS_LOCK, self.macos_stubs())
            codesign_log = root / "codesign.log"
            hook = root / "sign-hook"
            # Stands in for the Developer ID signature, which changes the bytes.
            hook.write_text('#!/bin/sh\nprintf signed >> "$1"\necho "$1" >> "$HOOK_FIXTURE_LOG"\n')
            hook.chmod(0o755)
            hook_log = root / "hook.log"
            values |= {"RUNNER_OS": "macOS", "RUNNER_ARCH": "ARM64",
                       "CODESIGN_FIXTURE_LOG": str(codesign_log), "HOOK_FIXTURE_LOG": str(hook_log),
                       "MACOSX_DEPLOYMENT_TARGET": "15.0"}
            result = self.package(repo, values | {"KAPSL_LLAMA_PACK_PROFILE": "cuda12"})
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("cuda12 pack is published only for linux-x86_64", result.stderr)
            self.assertFalse(log.exists())
            result = self.package(repo, values | {"KAPSL_LLAMA_PACK_MACOS_SIGNING_HOOK": str(hook)})
            self.assertEqual(result.returncode, 0, result.stderr)
            # The build targets the release's macOS floor, whatever the caller had set.
            self.assertEqual([json.loads(line)["macos"] for line in log.read_text().splitlines()], ["13.4"])
            archive = repo / "dist/kapsl-backend-llama-cpp-cpu-0.2.7-macos-aarch64.tar.gz"
            self.assertEqual(sorted(path.name for path in (repo / "dist").iterdir()),
                             [archive.name, archive.name + ".manifest.json", archive.name + ".sha256"])
            template = json.loads(Path(str(archive) + ".manifest.json").read_text())
            self.assertEqual((template["platform"], template["architecture"], template["entrypoint"]),
                             ("macos-aarch64", "aarch64", "lib/libkapsl_backend_llama_cpp.dylib"))
            self.assertEqual(template["adapter_abi"], "kapsl-backend-v1")
            with tarfile.open(archive, "r:gz") as bundle:
                members = {member.name: member for member in bundle.getmembers()}
                library = bundle.extractfile("./lib/libkapsl_backend_llama_cpp.dylib").read()
            # No AppleDouble files or extended attributes beside the signed file set.
            self.assertFalse([name for name in members if Path(name).name.startswith("._")])
            self.assertFalse([name for name, member in members.items() if member.pax_headers])
            self.assertEqual({name[2:] for name, member in members.items() if member.isfile()},
                             set(template["files"]))
            # The manifest records the library as the hook signed it.
            self.assertEqual(library, b"fixture KAPSL_LLAMA_CPP_KV_MODE=nativesigned")
            self.assertEqual(template["files"]["lib/libkapsl_backend_llama_cpp.dylib"],
                             hashlib.sha256(library).hexdigest())
            staged = hook_log.read_text().split()
            self.assertEqual(len(staged), 1)
            self.assertTrue(staged[0].endswith("/lib/libkapsl_backend_llama_cpp.dylib"))
            self.assertEqual(codesign_log.read_text().split(), ["--verify", "--strict", staged[0]])

    def test_macos_refuses_metal_foreign_libraries_a_newer_macos_and_a_build_path_name(self):
        cases = (
            ({"dependency": "/System/Library/Frameworks/Metal.framework/Versions/A/Metal"},
             "The llama.cpp CPU pack links Metal"),
            ({"dependency": "/opt/homebrew/opt/libomp/lib/libomp.dylib"}, "which is not part of macOS"),
            ({"minos": "14.0"}, "requires macOS 14.0; packs may require at most macOS 13.4"),
            ({"install_name": "/Users/runner/work/target/release/deps/libkapsl_backend_llama_cpp.dylib"},
             "expected @rpath/libkapsl_backend_llama_cpp.dylib"),
        )
        for stub_options, message in cases:
            with self.subTest(message=message), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                repo, _, values, _, _ = self.fixture(root, self.SYS_LOCK, self.macos_stubs(**stub_options))
                values |= {"RUNNER_OS": "macOS", "RUNNER_ARCH": "ARM64",
                           "CODESIGN_FIXTURE_LOG": str(root / "codesign.log")}
                result = self.package(repo, values | {"KAPSL_LLAMA_PACK_PROFILE": "cpu"})
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(message, result.stderr)
                self.assertFalse((root / "codesign.log").exists())
                self.assertFalse(list((repo / "dist").glob("*.tar.gz")))

    def test_a_checkout_that_does_not_lock_one_llama_cpp_fails_before_the_build(self):
        ambiguous = self.SYS_LOCK + '\n[[package]]\nname = "kapsl-llama-cpp-sys-2"\nversion = "0.1.147"\n'
        absent = 'version = 4\n\n[[package]]\nname = "kapsl-llama-cpp-2"\nversion = "0.1.146-kapsl.3"\n'
        for lock, message in ((None, "has no Cargo.lock"), (absent, "found: none"),
                              (ambiguous, "exactly one kapsl-llama-cpp-sys-2 version")):
            with self.subTest(message=message), tempfile.TemporaryDirectory() as directory:
                repo, _, values, log, _ = self.fixture(Path(directory), lock, {"patchelf": ""})
                result = self.package(repo, values | {"KAPSL_LLAMA_PACK_PROFILE": "cpu"})
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(message, result.stderr)
                self.assertFalse(log.exists())

    def test_a_caller_supplied_library_needs_a_stated_label(self):
        stubs = {"file": "", "ldd": "", "nm": "", "patchelf": ""}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repo, _, values, log, _ = self.fixture(root, self.SYS_LOCK, stubs)
            library = root / "libsupplied.so"
            library.write_bytes(b"fixture")
            values |= {"KAPSL_LLAMA_PACK_PROFILE": "cpu", "KAPSL_LLAMA_CPU_LIBRARY": str(library)}
            for environment, message in (
                    (values, "KAPSL_LLAMA_PACK_VERSION is required"),
                    (values | {"KAPSL_LLAMA_PACK_VERSION": "../escape"}, "Invalid llama.cpp pack version label")):
                result = self.package(repo, environment)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(message, result.stderr)
            self.assertFalse(log.exists())


class WorkflowTests(TestCase):
    def test_one_per_crate_sdk_contract_runs_on_prs_and_before_release_builds(self):
        check = "python3 .github/scripts/verify_published_sdk.py --lockfile kapsl-runtime/Cargo.lock"
        readiness = job(workflow("release-preflight"), "ort-release-preflight")
        self.assertIn(check, readiness)
        self.assertNotIn("cargo build", readiness)
        prepare = job(workflow("release-runtime-installers"), "prepare-version")
        self.assertIn(check, prepare)
        for source in (readiness, prepare):
            self.assertIn('python-version: "3.12"', source)
            self.assertNotIn("cargo metadata", source)  # Cheap lockfile parsing, no dependency downloads.
    def test_sglang_ships_on_stable_and_its_gpu_check_serves_only_the_given_pack(self):
        self.assertIn("sglang", [item["component"] for item in build.components(True)])
        script = (ROOT / ".github/scripts/certify-managed-sglang-pack.sh").read_text()
        launch = script.index('setsid "$binary" run')
        # Nothing but the given pack may serve, and launches are not serialized.
        for line in ("unset KAPSL_SGLANG_PYTHON KAPSL_SGLANG_BUNDLE", "unset CUDA_LAUNCH_BLOCKING"):
            self.assertLess(script.index(line), launch)
        self.assertIn("--offline", script[launch:launch + 200])

    def test_all_expensive_stable_builds_wait_for_the_configuration_checks(self):
        source = workflow("release-runtime-installers")
        for name in ("build-runtime-installers", "build-cuda-runtime", "stable-release-cpu-conformance"):
            self.assertIn("    needs: prepare-version\n", job(source, name))
        gate = job(source, "release-conformance-gate")
        self.assertIn("if: always()", gate)
        self.assertIn('"$CPU_CONFORMANCE_RESULT" != "success"', gate)

    def test_releases_need_no_gpu_host_or_cloud_login(self):
        # GPU tests are run by hand on a beta of the same commit before the stable tag.
        for name in ("release-runtime-installers", "beta-runtime-installers", "release-preflight",
                     "build-linux-accelerators"):
            source = workflow(name)
            for forbidden in ("GCP_", "gcloud", "id-token: write", "self-hosted"):
                self.assertNotIn(forbidden, source, name)

    def test_live_signing_preflight_is_main_only(self):
        source = workflow("release-preflight")
        block = job(source, "live-signing-preflight")
        self.assertIn("github.ref == 'refs/heads/main'", block)
        self.assertIn("github.event_name == 'push' || github.event_name == 'workflow_dispatch'", block)
        self.assertNotIn("secrets.", job(source, "ort-release-preflight"))

    def test_parallel_builds_are_host_only_and_preserve_retryable_artifacts(self):
        source = workflow("build-linux-accelerators")
        block = job(source, "components")
        self.assertIn("needs: prepare", block)
        self.assertIn("matrix: ${{ fromJSON(needs.prepare.outputs.matrix) }}", block)
        self.assertIn("fail-fast: false", block)
        self.assertNotIn("cargo clean", source)
        self.assertNotIn("id-token: write", source)
        self.assertIn("build-cuda-${{ matrix.component }}-${{ github.sha }}", block)
        assemble_job = job(source, "assemble")
        self.assertIn("needs: [prepare, components, ort-gpu, cpu-packs, backend-images]", assemble_job)
        self.assertIn("pattern: build-cuda-*-${{ github.sha }}", assemble_job)
        self.assertIn("merge-multiple: false", assemble_job)
        self.assertIn("name: runtime-cuda-linux-x86_64", assemble_job)
        for caller in ("release-runtime-installers", "beta-runtime-installers"):
            caller_source = workflow(caller)
            self.assertIn("uses: ./.github/workflows/build-linux-accelerators.yml", job(caller_source, "build-cuda-runtime"))
            self.assertNotIn("cache_only:", job(caller_source, "build-cuda-runtime"))
            self.assertIn("preflight_release_environment.py --signing --vllm-integration",
                          job(caller_source, "prepare-version"))
            self.assertEqual(caller_source.count("pattern: runtime-*"),
                             caller_source.count("name: Download installer artifacts"))

    def test_betas_build_the_ort_gpu_packs_on_the_host_and_stable_imports_them(self):
        source = workflow("build-linux-accelerators")
        block = job(source, "ort-gpu")
        self.assertIn("needs: prepare", block)
        self.assertIn("if: '!inputs.cache_only && !inputs.stable_release'", block)
        # Docker collects the pinned CUDA runtime image, so no container here.
        self.assertIn("runs-on: ubuntu-22.04", block)
        self.assertNotIn("container:", block)
        profiles = re.search(r"profile: \[([^\]]*)\]", block)[1]
        self.assertEqual(tuple(p.strip() for p in profiles.split(",")), build.ORT_GPU_PROFILES)
        self.assertIn("KAPSL_ORT_PACK_PROFILE: ${{ matrix.profile }}", block)
        self.assertIn("run: .github/scripts/package-linux-ort-accelerator-backends.sh", block)
        self.assertIn("name: build-cuda-ort-${{ matrix.profile }}-${{ github.sha }}", block)
        self.assertNotIn("KAPSL_BACKEND_SIGNING_KEY", block)
        condition = " ".join(job(source, "assemble").split("runs-on:")[0].split())
        self.assertIn("needs.components.result == 'success'", condition)
        self.assertIn("&& needs.cpu-packs.result == 'success' "
                      "&& (needs.ort-gpu.result == 'success' "
                      "|| (inputs.stable_release && needs.ort-gpu.result == 'skipped'))", condition)
        self.assertIn("if: inputs.stable_release",
                      step(source, "Import immutable signed ORT backend packs"))
        self.assertNotIn("collect-linux-tensorrt-runtime", source)

    def test_every_release_builds_each_platforms_cpu_packs_natively(self):
        source = workflow("build-linux-accelerators")
        block = job(source, "cpu-packs")
        self.assertIn("needs: prepare", block)
        self.assertIn("if: '!inputs.cache_only'\n", block)
        self.assertNotIn("container:", block)
        rows = re.findall(r"- platform: (\S+)\n\s+runner: (\S+)\n\s+llama: (true|false)", block)
        runners = {platform: runner for platform, runner, _ in rows}
        self.assertEqual(tuple(runners), build.ORT_CPU_PLATFORMS)
        self.assertEqual(tuple(platform for platform, _, llama in rows if llama == "true"),
                         build.LLAMA_CPU_PLATFORMS)
        # The arm64 pack promises glibc 2.35, like the x86_64 one.
        self.assertEqual(runners["linux-aarch64"], "ubuntu-22.04-arm")
        self.assertEqual(runners["windows-x86_64"], "windows-latest")
        self.assertEqual(runners["macos-aarch64"], "macos-latest")
        self.assertIn("name: build-cuda-ort-cpu-${{ matrix.platform }}-${{ github.sha }}", block)
        self.assertIn("path: dist/kapsl-backend-onnx-cpu-*", block)
        self.assertNotIn("KAPSL_BACKEND_SIGNING_KEY", block)
        llama = step(source, "Package the llama.cpp CPU pack")
        self.assertIn("if: matrix.llama", llama)
        self.assertIn("KAPSL_LLAMA_PACK_PROFILE: cpu", llama)
        self.assertIn(".github/scripts/package-llama-cpp-backend-packs.sh", llama)
        # The macOS pack is signed by the team that signs kapsl, as the ORT one is.
        self.assertIn('KAPSL_LLAMA_PACK_MACOS_SIGNING_HOOK="$PWD/.github/scripts/sign-macos-pack-libraries.sh"',
                      llama)
        upload = step(source, "Upload the llama.cpp CPU pack")
        self.assertIn("name: build-cuda-llama-cpu-${{ matrix.platform }}-${{ github.sha }}", upload)
        self.assertIn("path: dist/kapsl-backend-llama-cpp-cpu-*", upload)
        self.assertIn("verify-llama-cpp-integration-checkout.sh kapsl-integrations-llama", block)
        # Set before the checkouts, or Git Bash and the clean-tree checks break.
        self.assertLess(block.index("core.autocrlf false"), block.index("uses: actions/checkout"))
        package = step(source, "Package the ONNX Runtime CPU pack")
        self.assertIn(".github/scripts/package-ort-cpu-backend.sh", package)
        self.assertIn('KAPSL_ORT_PACK_MACOS_SIGNING_HOOK="$PWD/.github/scripts/sign-macos-pack-libraries.sh"',
                      package)
        self.assertIn("uses: ./.github/actions/import-apple-signing", block)
        header = source.split("\njobs:", 1)[0]
        for secret in ("APPLE_CERTIFICATE", "APPLE_CERTIFICATE_PASSWORD", "APPLE_TEAM_ID"):
            with self.subTest(secret=secret):
                self.assertRegex(header, rf"\n      {secret}:\n        required: false\n")
                for caller in ("release-runtime-installers", "beta-runtime-installers"):
                    self.assertIn(f"{secret}: ${{{{ secrets.{secret} }}}}",
                                  job(workflow(caller), "build-cuda-runtime"))
        beta = workflow("beta-runtime-installers")
        self.assertIn("ubuntu-22.04-arm", job(beta, "build-runtime-installers"))
        self.assertEqual(beta.count("--platform linux-aarch64"), 2)

    def test_reusable_build_callers_grant_the_requested_permissions(self):
        # GitHub rejects the whole workflow before jobs start if a reusable
        # workflow asks for a permission omitted by its caller. actionlint's
        # syntax checks alone do not catch this cross-workflow contract.
        levels = {"none": 0, "read": 1, "write": 2}
        for reusable, requested, callers in (
            ("build-linux-accelerators", {"contents": "read", "actions": "read", "packages": "write"}, (
                ("beta-runtime-installers", "build-cuda-runtime"),
                ("release-runtime-installers", "build-cuda-runtime"),
                ("release-build-cache", "warm"),
            )),
            ("publish-backend-images", {"contents": "read", "actions": "read", "packages": "write"}, (
                ("beta-runtime-installers", "publish-backend-images"),
                ("release-runtime-installers", "publish-backend-images"),
            )),
        ):
            # What the workflow asks for, and what any of its jobs asks for.
            head, jobs = workflow(reusable).split("\njobs:", 1)
            required = dict(re.findall(r"^  ([\w-]+): (read|write|none)$", head, re.MULTILINE))
            for block in re.findall(r"(?m)^    permissions:\n((?:      [\w-]+: \w+\n)+)", jobs):
                for scope, permission in re.findall(r"([\w-]+): (read|write|none)", block):
                    if levels[permission] > levels[required.get(scope, "none")]:
                        required[scope] = permission
            self.assertEqual(required, requested)
            self.check_callers_grant(reusable, required, callers, levels)

    def check_callers_grant(self, reusable, required, callers, levels):
        for caller, name in callers:
            source = workflow(caller)
            block = job(source, name)
            self.assertIn(f"uses: ./.github/workflows/{reusable}.yml", block)
            if "    permissions:\n" in block:
                grants = dict(re.findall(r"^      ([\w-]+): (read|write|none)$", block, re.MULTILINE))
            else:
                grants = dict(re.findall(r"^  ([\w-]+): (read|write|none)$",
                                         source.split("\njobs:", 1)[0], re.MULTILINE))
            for scope, permission in required.items():
                with self.subTest(caller=caller, scope=scope):
                    self.assertGreaterEqual(levels[grants.get(scope, "none")], levels[permission])

    def test_cache_warming_does_not_publish_or_qualify(self):
        block = job(workflow("release-build-cache"), "warm")
        self.assertIn("github.ref == 'refs/heads/main'", block)
        self.assertIn("cache_only: true", block)
        self.assertNotIn("KAPSL_BACKEND_SIGNING_KEY", block)
        cache = (ROOT / ".github/actions/cache-rust-build/action.yml").read_text()
        self.assertIn("default: kapsl-runtime -> target", cache)
        self.assertIn("save-if: ${{ github.event_name != 'pull_request' || inputs.save-pr-cache == 'true' }}", cache)
        self.assertIn("cache-on-failure: ${{ github.event_name == 'pull_request' && inputs.save-pr-cache == 'true' }}", cache)
        self.assertRegex(cache, r'save-pr-cache:\n    required: false\n    default: "false"')
        self.assertNotIn("PRIVATE_KEY", cache)

    def test_beta_packaging_requires_deliberate_dispatch_on_develop_or_a_release_branch(self):
        source = workflow("beta-runtime-installers")
        trigger = source.split("\non:\n", 1)[1].split("\npermissions:", 1)[0]
        self.assertEqual(re.findall(r"^  ([a-z_]+):", trigger, re.MULTILINE),
                         ["workflow_dispatch"])
        self.assertIn("      github.event_name == 'workflow_dispatch'\n"
                      "      && (github.ref == 'refs/heads/develop' || "
                      "startsWith(github.ref, 'refs/heads/release/'))\n",
                      job(source, "prepare-version"))


class CpuSmokeWorkflowTests(TestCase):
    def setUp(self):
        self.source = workflow("ort-cpu-conformance")
        trigger = self.source.split("  pull_request:\n", 1)[1].split("  workflow_call:", 1)[0]
        self.patterns = re.findall(r'^      - "([^"]+)"', trigger, re.MULTILINE)

    def matches(self, path):
        return any(fnmatch.fnmatchcase(path, pattern) for pattern in self.patterns)

    def test_runtime_and_real_pack_inputs_still_run_correctness_smoke(self):
        for path in (
            "rust-toolchain.toml", ".cargo/config.toml", "kapsl-runtime/Cargo.lock",
            "kapsl-runtime/Cargo.toml", "kapsl-runtime/crates/kapsl-cli/Cargo.toml",
            "kapsl-runtime/crates/kapsl-backend-host/src/native.rs",
            "kapsl-runtime/crates/kapsl-backend-host/src/resolver.rs",
            "kapsl-runtime/crates/kapsl-engine-core/src/runtime/model/lifecycle.rs",
            "kapsl-runtime/crates/kapsl-backends/src/onnx.rs",
            ".github/ort-integration.lock", ".github/ort-cpu-parity.lock.json",
            ".github/licenses/ONNX-RUNTIME-LICENSE",
            ".github/scripts/certify-ort-cpu-parity.sh",
            ".github/scripts/smoke-pack-placement.py",
            ".github/scripts/generate-backend-index.py",
            ".github/scripts/package-ort-cpu-backend.sh",
            ".github/scripts/verify-ort-integration-checkout.sh",
        ):
            with self.subTest(path=path):
                self.assertTrue(self.matches(path))

    def test_the_pr_smoke_also_serves_the_model_from_a_process_of_its_own(self):
        certifier = (ROOT / ".github/scripts/certify-ort-cpu-parity.sh").read_text()
        smoke_mode = certifier.rindex('if [ "$conformance_mode" = "smoke" ]; then')
        placement = certifier.index('"$repo_root/.github/scripts/smoke-pack-placement.py"')
        # Only on pull requests, after the parity harness, with its configuration.
        self.assertLess(certifier.index('"$parity_harness" certify'), smoke_mode)
        self.assertLess(smoke_mode, placement)
        self.assertIn('    --config "$config_path" \\\n    --output-dir "$evidence_dir" || placement_status=$?',
                      certifier[placement:])
        # A failed parity check is not replaced by a passing placement check.
        self.assertIn('  if [ "$certification_status" = 0 ]; then\n    certification_status=$placement_status\n  fi',
                      certifier[placement:])
        smoke = (ROOT / ".github/scripts/smoke-pack-placement.py").read_text()
        self.assertIn('("default", None, "native", 0),', smoke)
        self.assertIn('("process", "process", "process", 1),', smoke)
        triggers, steps = workflow("installer-smoke").split("\njobs:\n", 1)
        for path in ("smoke-pack-placement.py", "test_smoke_pack_placement.py"):
            self.assertIn(f'      - ".github/scripts/{path}"', triggers)
            self.assertIn(f"python3 -m py_compile .github/scripts/{path}", steps)
        self.assertIn("run: python3 .github/scripts/test_smoke_pack_placement.py", steps)

    def test_ci_authentication_and_test_only_changes_do_not_compile_ort(self):
        for path in (
            ".github/workflows/ort-cpu-conformance.yml",
            ".github/workflows/release-runtime-installers.yml",
            ".github/actions/cache-rust-build/action.yml",
            ".github/scripts/preflight_release_environment.py",
            ".github/scripts/verify_published_sdk.py",
            ".github/scripts/validate_stable_gpu_release.py",
            ".github/scripts/test-generate-backend-index.sh",
            ".github/scripts/test-onnx-backend-release-contract.sh",
            ".github/scripts/test-package-ort-cpu-backend.sh",
            ".github/scripts/test-verify-ort-integration-checkout.sh",
            ".github/scripts/test_release_pipeline.py", "docs/architecture.md",
        ):
            with self.subTest(path=path):
                self.assertFalse(self.matches(path))

    def test_removed_triggers_remain_covered_by_lightweight_checks(self):
        installer = workflow("installer-smoke")
        triggers, steps = installer.split("\njobs:\n", 1)
        for path in (
            ".github/scripts/test-generate-backend-index.sh",
            ".github/scripts/test-onnx-backend-release-contract.sh",
            ".github/scripts/test-package-ort-cpu-backend.sh",
            ".github/scripts/test-verify-ort-integration-checkout.sh",
            ".github/scripts/validate_stable_gpu_release.py",
            ".github/workflows/ort-cpu-conformance.yml",
        ):
            with self.subTest(path=path):
                self.assertIn(f'      - "{path}"', triggers)
                if path.endswith(".sh"):
                    self.assertIn(f"run: {path}", steps)
        self.assertIn("python3 .github/scripts/test_release_pipeline.py", steps)
        self.assertNotIn("run: .github/scripts/certify-ort-cpu-parity.sh", steps)

    def test_cache_covers_actual_engine_and_adapter_targets_but_no_packs_or_keys(self):
        block = job(self.source, "ort-cpu-release-handoff")
        cache = block.split("      - name: Cache engine", 1)[1].split("      - name:", 1)[0]
        self.assertIn("uses: ./.github/actions/cache-rust-build", cache)
        self.assertIn("ort-cpu-${{ matrix.cache }}-${{ steps.release-inputs.outputs.integrations_ref }}", cache)
        self.assertIn('save-pr-cache: "true"', cache)
        mappings = re.findall(r'^            ([\w-]+) -> (.+)$', cache, re.MULTILINE)
        targets = {root: (ROOT / root / target).resolve() for root, target in mappings}
        self.assertEqual(targets["kapsl-runtime"], ROOT / "kapsl-runtime/target")
        build_root = re.search(r'KAPSL_ORT_PACK_BUILD_DIR: \$\{\{ github.workspace \}\}/(.+)', block)
        self.assertIsNotNone(build_root)
        self.assertEqual(targets["kapsl-integrations-ort"], ROOT / build_root[1] / "target")
        self.assertFalse(targets["kapsl-integrations-ort"].is_relative_to(ROOT / "kapsl-integrations-ort"))
        self.assertLess(block.index("Cache engine"), block.index("Build and validate release handoff"))
        self.assertLess(block.index("Install exact ORT packaging toolchain"), block.index("Cache engine"))
        for forbidden in ("dist/", ".pem", "evidence", "cache-all-crates: true"):
            self.assertNotIn(forbidden, "\n".join(line for line in cache.splitlines() if not line.lstrip().startswith("#")))
        # All other callers retain the default read-only behavior on PRs.
        for path in WORKFLOWS.glob("*.yml"):
            if path.name != "ort-cpu-conformance.yml":
                self.assertNotIn("save-pr-cache:", path.read_text(), path.name)

    def test_pull_requests_smoke_the_pack_on_every_platform(self):
        block = job(self.source, "ort-cpu-release-handoff")
        pull_request, other = re.search(
            r"fromJSON\(github\.event_name == 'pull_request' && '([^']+)' \|\| '([^']+)'\)", block
        ).groups()
        runners = {item["platform"]: item["runner"] for item in json.loads(pull_request)["include"]}
        self.assertEqual(runners, {"linux-x86_64": "ubuntu-22.04", "linux-aarch64": "ubuntu-22.04-arm",
                                   "macos-aarch64": "macos-latest", "windows-x86_64": "windows-latest"})
        # Performance parity, for the stable gate and dispatches, stays on linux-x86_64,
        # with the cache key it always had.
        self.assertEqual(json.loads(other)["include"],
                         [item for item in json.loads(pull_request)["include"]
                          if item["platform"] == "linux-x86_64"])
        self.assertEqual(json.loads(other)["include"][0]["cache"], "ubuntu22.04")
        self.assertLess(block.index("core.autocrlf false"), block.index("uses: actions/checkout"))
        # The harness's own tests run on Linux only; elsewhere the locked file is used.
        self.assertIn("        if: runner.os == 'Linux'\n"
                      "        uses: ./kapsl-integrations-ort/integrations/ort/conformance", block)
        self.assertIn("steps.ort-parity-harness.outputs.harness_path || format('{0}/kapsl-integrations-ort/{1}', "
                      "github.workspace, steps.release-inputs.outputs.conformance_path)", block)
        certifier = (ROOT / ".github/scripts/certify-ort-cpu-parity.sh").read_text()
        self.assertIn('--target "$platform-cpu"', certifier)
        self.assertIn("ORT CPU performance parity is certified only on Linux x86_64.", certifier)
        self.assertIn(r'r"\\.\pipe\kapsl-ort-cpu-conformance" if sys.platform == "win32"', certifier)
        self.assertNotIn("sha256sum", certifier)
        # `kapsl build` asks for missing metadata when stdin is a terminal.
        self.assertIn("--version 1.0.0 </dev/null", certifier)
        # Git Bash would rewrite a test key starting with / or +/ as a Windows path.
        self.assertIn('while [[ "$public_key" =~ ^\\+*/ ]]; do', self.source)
        # Windows runners ship OpenSSL 4; only versions before 3 lack -rawin.
        self.assertIn("(( BASH_REMATCH[1] < 3 ))", self.source)
        self.assertNotIn('!= "OpenSSL 3"*', self.source)

    def test_modes_and_unconditional_evidence_remain_intact(self):
        self.assertIn("name: ORT CPU Smoke and Release Parity", self.source)
        self.assertIn("correctness smoke (PR)", self.source)
        self.assertIn('if [[ "$GITHUB_EVENT_NAME" == "pull_request" ]]; then\n            mode=smoke', self.source)
        self.assertIn('elif [[ "$GITHUB_EVENT_NAME" == "workflow_dispatch" ]]; then\n            mode=performance', self.source)
        self.assertIn("python3 .github/scripts/validate_stable_gpu_release.py", self.source)
        self.assertIn("if: always()", self.source)
        self.assertIn("cancel-in-progress: ${{ github.event_name == 'pull_request' }}", self.source)
        self.assertNotIn("self-hosted", self.source)
        self.assertNotIn("secrets.", self.source)


def github_path_filter(patterns):
    """Match paths the way GitHub's `paths` filter does: patterns apply in
    order, a later `!pattern` excludes, `**/` may match zero directories and
    `*` does not cross `/`."""
    compiled = []
    for pattern in patterns:
        negated = pattern.startswith("!")
        body = pattern[1:] if negated else pattern
        regex = re.escape(body)
        regex = regex.replace(r"\*\*/", "(?:.*/)?").replace(r"\*\*", ".*").replace(r"\*", "[^/]*")
        compiled.append((negated, re.compile(regex + r"\Z")))

    def matches(path):
        included = False
        for negated, regex in compiled:
            if regex.match(path):
                included = not negated
        return included

    return matches


class LlamaCppCpuSmokeWorkflowTests(TestCase):
    def setUp(self):
        self.source = workflow("llama-cpp-cpu-conformance")
        self.lock = json.loads((ROOT / ".github/llama-cpp-cpu-parity.lock.json").read_text())

    def test_the_smoke_runs_on_every_platform_with_a_llama_cpp_cpu_pack(self):
        block = job(self.source, "llama-cpp-cpu-smoke")
        rows = re.findall(r"- platform: (\S+)\n\s+runner: (\S+)", block)
        self.assertEqual(dict(rows), {"linux-x86_64": "ubuntu-22.04",
                                      "linux-aarch64": "ubuntu-22.04-arm",
                                      "macos-aarch64": "macos-latest",
                                      "windows-x86_64": "windows-latest"})
        self.assertEqual(tuple(platform for platform, _ in rows if platform != "linux-x86_64"),
                         build.LLAMA_CPU_PLATFORMS)
        self.assertLess(block.index("core.autocrlf false"), block.index("uses: actions/checkout"))
        certifier = (ROOT / ".github/scripts/certify-llama-cpp-cpu-parity.sh").read_text()
        self.assertIn('--target "$platform-cpu"', certifier)
        self.assertIn(r"socket='\\.\pipe\kapsl-llama-cpu-'", certifier)
        # `kapsl build` asks for missing metadata when stdin is a terminal.
        self.assertIn("--version 1.0.0 </dev/null", certifier)
        self.assertNotIn("sha256sum", certifier)
        # Git Bash would rewrite a test key starting with / or +/ as a Windows path.
        self.assertIn('while [[ "$public_key" =~ ^\\+*/ ]]; do', self.source)
        # Windows runners ship OpenSSL 4; only versions before 3 lack -rawin.
        self.assertIn("(( BASH_REMATCH[1] < 3 ))", self.source)
        self.assertNotIn('!= "OpenSSL 3"*', self.source)
        # macOS's own openssl is LibreSSL.
        self.assertIn('echo "$(brew --prefix openssl@3)/bin" >> "$GITHUB_PATH"', block)

    def test_linux_builds_and_serves_on_the_oldest_supported_linux(self):
        # Rocky Linux 9, where the release builds its llama.cpp packs (#574).
        block = job(self.source, "llama-cpp-cpu-smoke")
        rows = re.findall(r"- platform: (\S+)\n\s+runner: \S+\n(?:\s+container: (\S+)\n)?", block)
        self.assertEqual(dict(rows), {"linux-x86_64": "rockylinux:9", "linux-aarch64": "rockylinux:9",
                                      "macos-aarch64": "", "windows-x86_64": ""})
        self.assertIn("    container: ${{ matrix.container }}\n", block)
        self.assertNotIn("apt-get", block)
        self.assertLess(block.index("dnf -y install git-core"), block.index("uses: actions/checkout"))
        deps = block.index("name: Install Rocky Linux 9 build dependencies")
        self.assertLess(block.index("uses: actions/checkout"), deps)
        self.assertLess(deps, block.index("Resolve exact parity inputs"))
        step = block[deps:block.index("\n\n", deps)]
        self.assertIn(".github/scripts/install-rocky-linux-9-build-deps.sh", step)
        # The image names no PATH: without these, the first GITHUB_PATH entry
        # (rustup's) would be the job's whole PATH.
        self.assertIn("/usr/local/bin /usr/local/sbin >> \"$GITHUB_PATH\"", step)
        python = block[block.index("name: Set up Python"):]
        self.assertIn("if: runner.os != 'Linux'", python[:python.index("\n\n")])

    def trigger(self, event):
        block = self.source.split(f"  {event}:\n", 1)[1]
        block = re.split(r"\n  [a-z_]+:\n", block, maxsplit=1)[0]
        return github_path_filter(re.findall(r'^      - "([^"]+)"', block, re.MULTILINE))

    def test_runtime_and_real_pack_inputs_run_the_parity_smoke(self):
        for event in ("pull_request",):
            matches = self.trigger(event)
            for path in (
                "rust-toolchain.toml", ".cargo/config.toml", "kapsl-runtime/Cargo.lock",
                "kapsl-runtime/Cargo.toml", "kapsl-runtime/crates/kapsl-cli/Cargo.toml",
                "kapsl-runtime/crates/kapsl-backend-host/src/native/host.rs",
                "kapsl-runtime/crates/kapsl-engine-core/src/runtime/model/backend.rs",
                ".github/llama-cpp-integration.lock",
                ".github/scripts/verify-llama-cpp-integration-checkout.sh",
                ".github/llama-cpp-cpu-parity.lock.json", ".github/licenses/LLAMA-CPP-LICENSE",
                ".github/scripts/certify-llama-cpp-cpu-parity.sh",
                ".github/scripts/llama_cpp_cpu_parity.py",
                ".github/scripts/generate-backend-index.py",
                ".github/scripts/package-llama-cpp-backend-packs.sh",
                ".github/scripts/check-linux-abi-ceiling.py",
                ".github/scripts/install-rocky-linux-9-build-deps.sh",
                ".github/backend-contract-integration.lock",
                ".github/scripts/certify-backend-neutrality.sh",
                ".github/scripts/backend_neutrality.py",
            ):
                with self.subTest(event=event, path=path):
                    self.assertTrue(matches(path))

    def test_documentation_and_test_only_changes_do_not_compile(self):
        matches = self.trigger("pull_request")
        for path in (
            "kapsl-runtime/README.md", "kapsl-runtime/docs/configuration.md",
            "kapsl-runtime/crates/kapsl-cli/README.md",
            ".github/workflows/llama-cpp-cpu-conformance.yml",
            ".github/scripts/test_llama_cpp_cpu_parity.py",
            ".github/scripts/test_release_pipeline.py", "docs/architecture.md",
        ):
            with self.subTest(path=path):
                self.assertFalse(matches(path))

    def test_the_smoke_runs_cold_and_adds_no_actions_caches(self):
        # The repository's Actions cache is over its limit; this non-required
        # smoke must not save build or model caches that evict CI's caches.
        triggers = self.source.split("\njobs:\n", 1)[0]
        self.assertNotIn("\n  push:", triggers)
        self.assertIn("\n  workflow_dispatch:", triggers)
        for forbidden in ("cache-rust-build", "actions/cache", "Swatinem/rust-cache", "save-pr-cache"):
            self.assertNotIn(forbidden, self.source)

    def test_skipped_triggers_remain_covered_by_lightweight_checks(self):
        triggers, steps = workflow("installer-smoke").split("\njobs:\n", 1)
        for path in (
            ".github/llama-cpp-cpu-parity.lock.json",
            ".github/scripts/certify-llama-cpp-cpu-parity.sh",
            ".github/scripts/llama_cpp_cpu_parity.py",
            ".github/scripts/test_llama_cpp_cpu_parity.py",
            ".github/backend-contract-integration.lock",
            ".github/scripts/certify-backend-neutrality.sh",
            ".github/scripts/backend_neutrality.py",
            ".github/workflows/llama-cpp-cpu-conformance.yml",
            ".github/scripts/check-linux-abi-ceiling.py",
            ".github/scripts/test_check_linux_abi_ceiling.py",
            ".github/scripts/install-rocky-linux-9-build-deps.sh",
            ".github/scripts/package-llama-cpp-pack-on-rocky-linux-9.sh",
        ):
            with self.subTest(path=path):
                self.assertIn(f'      - "{path}"', triggers)
        self.assertIn("run: python3 .github/scripts/test_llama_cpp_cpu_parity.py", steps)
        self.assertIn("run: python3 .github/scripts/test_check_linux_abi_ceiling.py", steps)
        self.assertIn("bash -n .github/scripts/install-rocky-linux-9-build-deps.sh", steps)
        self.assertIn("bash -n .github/scripts/package-llama-cpp-pack-on-rocky-linux-9.sh", steps)
        self.assertIn("python3 -m py_compile .github/scripts/check-linux-abi-ceiling.py", steps)
        self.assertIn("bash -n .github/scripts/certify-backend-neutrality.sh", steps)
        self.assertIn("python3 -m py_compile .github/scripts/backend_neutrality.py", steps)

    def test_the_smoke_serves_the_backend_contract_fakes_with_the_same_engine(self):
        # The neutrality check runs in this job, on every platform, with the
        # engine binary the parity step built.
        block = job(self.source, "llama-cpp-cpu-smoke")
        self.assertLess(block.index(".github/scripts/certify-llama-cpp-cpu-parity.sh"),
                        block.index(".github/scripts/certify-backend-neutrality.sh"))
        self.assertIn('KAPSL_NEUTRALITY_ENGINE_BINARY="$engine"', block)
        self.assertIn("ref: ${{ steps.contract-integrations.outputs.ref }}", block)
        lock = (ROOT / ".github/backend-contract-integration.lock").read_text()
        self.assertRegex(lock, r"\A[0-9a-f]{40}\n\Z")
        certifier = (ROOT / ".github/scripts/certify-backend-neutrality.sh").read_text()
        # Nothing but the engine binary handles the packs once they are signed.
        self.assertIn('"$engine_binary" build ', certifier)
        self.assertIn('"$engine_binary" backend-plan ', certifier)
        self.assertIn('"$engine_binary" bundle ', certifier)
        self.assertIn('"$engine_binary" backend ensure "$bundle_path" --offline', certifier)
        self.assertIn('"$engine_binary" run "$bundle_path"', certifier)
        self.assertIn('--target "$platform-cpu"', certifier)
        self.assertIn(r"socket='\\.\pipe\kapsl-backend-neutrality'", certifier)
        # The packs are named by ID alone: in the package, and in a load
        # request that also carries the pack's settings.
        self.assertIn('--serving-backend "$backend" </dev/null', certifier)
        self.assertIn("--serving-backend fake-managed", certifier)
        self.assertIn("--request-backend fake-managed", certifier)
        # The engine lists each model on the pack that serves it.
        self.assertIn("--model neutrality-fake-managed=fake-managed", certifier)
        self.assertNotIn("--metadata-json", certifier)
        # `kapsl build` asks for missing metadata when stdin is a terminal.
        self.assertIn("</dev/null", certifier)
        self.assertNotIn("sha256sum", certifier)
        # Git Bash would rewrite a test key starting with / or +/ as a Windows path.
        self.assertIn('while [[ "$public_key" =~ ^\\+*/ ]]; do', certifier)

    def test_the_model_is_pinned_and_verified_before_use(self):
        model = self.lock["model"]
        self.assertEqual(self.lock["schema_version"], 1)
        self.assertRegex(model["commit"], r"\A[0-9a-f]{40}\Z")
        self.assertRegex(model["sha256"], r"\A[0-9a-f]{64}\Z")
        self.assertRegex(model["path"], r"\A[\w.-]+\.gguf\Z")
        self.assertIn("/resolve/$MODEL_COMMIT/$MODEL_PATH", self.source)
        self.assertLess(self.source.index("Verify pinned parity model"),
                        self.source.index("Run installed versus bundled llama.cpp CPU pack parity"))
        certify = (ROOT / ".github/scripts/certify-llama-cpp-cpu-parity.sh").read_text()
        self.assertIn('parity_model="$(native_path "$KAPSL_LLAMA_PARITY_MODEL")"', certify)
        self.assertIn('actual_model_sha256="$(sha256_of "$parity_model")"', certify)

    def test_both_routes_run_offline_and_are_proven_by_their_logs(self):
        certify = (ROOT / ".github/scripts/certify-llama-cpp-cpu-parity.sh").read_text()
        self.assertIn(
            'run_case installed "$reference_port" "$model_package" "KAPSL_LAZY_BACKENDS=0"', certify
        )
        self.assertIn('run_case bundle "$candidate_port" "$bundle_path"', certify)
        self.assertIn("--offline", certify)
        self.assertIn("on backend pack llama-cpp/cpu version", certify)
        self.assertIn("Downloading Kapsl backend", certify)
        # The default feature set is the one portable installers ship.
        build = certify.split("cargo build", 1)[1].split("\n\n", 1)[0]
        self.assertNotIn("--features", build)
        self.assertNotIn("--no-default-features", build)

    def test_evidence_is_unconditional_and_the_job_is_host_only(self):
        self.assertIn("if: always()", self.source)
        self.assertIn("path: dist/llama-cpp-cpu-smoke", self.source)
        self.assertIn("cancel-in-progress: ${{ github.event_name == 'pull_request' }}", self.source)
        self.assertNotIn("self-hosted", self.source)
        self.assertNotIn("secrets.", self.source)


class GithubPathFilterTests(TestCase):
    def test_later_negations_exclude_and_double_star_spans_zero_directories(self):
        matches = github_path_filter(["kapsl-runtime/**", "!kapsl-runtime/**/*.md"])
        self.assertTrue(matches("kapsl-runtime/src/main.rs"))
        self.assertFalse(matches("kapsl-runtime/README.md"))
        self.assertFalse(matches("kapsl-runtime/docs/a/b.md"))
        self.assertFalse(matches("docs/README.md"))
        self.assertFalse(github_path_filter(["*.md"])("docs/README.md"))


class InstallerAssetTests(TestCase):
    """Every channel packages, and checks, the assets its installers request."""

    PLATFORMS = {"ubuntu-22.04": "linux-x86_64", "ubuntu-22.04-arm": "linux-aarch64",
                 "macos-latest": "macos-aarch64", "windows-latest": "windows-x86_64"}
    CHANNELS = (("release-runtime-installers", "upload-r2"),
                ("beta-runtime-installers", "publish-beta-release"))
    VERIFIER = ROOT / ".github/scripts/verify-installer-assets.sh"

    def verify(self, *arguments, environment=None):
        return subprocess.run(["bash", str(self.VERIFIER), "--version", "1.2.3", *arguments],
                              env=environment, capture_output=True, text=True, check=False)

    def listed(self, *platforms):
        arguments = [argument for platform in platforms for argument in ("--platform", platform)]
        result = self.verify("--list", *arguments)
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout.split()

    def test_every_channel_packages_the_portable_runtime_with_the_shared_scripts(self):
        for name, _ in self.CHANNELS:
            with self.subTest(workflow=name):
                build = job(workflow(name), "build-runtime-installers")
                unix = step(build, "Package raw binary (Unix)")
                self.assertIn("if: runner.os != 'Windows'", unix)
                self.assertIn("run: .github/scripts/package-portable-runtime.sh", unix)
                windows = step(build, "Package raw binary (Windows)")
                self.assertIn("if: runner.os == 'Windows'", windows)
                self.assertIn("run: .github/scripts/package-windows-portable-runtime.ps1", windows)
                # The Windows bundle takes kapsl.exe from the files staged for the MSI.
                self.assertLess(build.index("package-windows-runtime.ps1"),
                                build.index("Package raw binary (Windows)"))
                self.assertLess(build.index("Package raw binary (Windows)"),
                                build.index("Upload installer artifacts"))
                # One implementation: no channel keeps its own copy of the packaging.
                self.assertNotIn("bin_name=", build)
                self.assertNotIn("Compress-Archive", build)

    def test_every_channel_checks_its_installer_assets_before_and_after_publication(self):
        for name, publisher in self.CHANNELS:
            with self.subTest(workflow=name):
                source = workflow(name)
                build = job(source, "build-runtime-installers")
                runners = re.search(r"^        os: \[([^\]]+)\]$", build, re.MULTILINE)[1].split(", ")
                platforms = [self.PLATFORMS[runner] for runner in runners]
                publish = job(source, publisher)
                calls = re.findall(r"verify-installer-assets\.sh \\\n((?: +--[^\n]+\n)+)", publish)
                targets = ("--assets-dir release-assets", '--public-root "$public_root"')
                self.assertEqual(len(calls), len(targets))
                for call, target in zip(calls, targets):
                    arguments = [line.strip().rstrip("\\").strip() for line in call.splitlines()]
                    self.assertEqual(arguments, [
                        '--version "${{ needs.prepare-version.outputs.version }}"',
                        *[f"--platform {platform}" for platform in platforms], target])
                local, public = (publish.index(target) for target in targets)
                self.assertLess(publish.index("Download installer artifacts"), local)
                # Nothing leaves the runner before the assembled assets pass.
                for publication in ("softprops/action-gh-release", "aws s3 "):
                    if publication in publish:
                        self.assertLess(local, publish.index(publication))
                self.assertLess(publish.index("aws s3 cp release-assets/"), public)

    def test_the_asset_list_is_what_each_platform_installer_requests(self):
        self.assertEqual(self.listed("linux-x86_64"), [
            "kapsl-1.2.3-linux-x86_64.tar.gz", "kapsl-1.2.3-linux-x86_64",
            "kapsl-1.2.3-linux-x86_64-cuda12.tar.gz"])
        for platform in ("linux-aarch64", "macos-aarch64", "macos-x86_64"):
            self.assertEqual(self.listed(platform),
                             [f"kapsl-1.2.3-{platform}.tar.gz", f"kapsl-1.2.3-{platform}"])
        self.assertEqual(self.listed("windows-x86_64"), [
            "kapsl-1.2.3-windows-x86_64.zip", "kapsl-1.2.3-windows-x86_64.exe"])
        # Since 0.3.2 no release publishes provider packs.
        for platform in ("linux-x86_64", "windows-x86_64"):
            self.assertFalse([name for name in self.listed(platform) if "provider" in name])
        self.assertNotEqual(self.verify("--list", "--platform", "solaris-sparc").returncode, 0)
        # The installers still build their download names this way.
        shell = (ROOT / "installers/install.sh").read_text()
        for literal in ('BUNDLE_FILE="${BIN_NAME}-${VERSION}-${PLATFORM}.tar.gz"',
                        'BUNDLE_FILE="${BIN_NAME}-${VERSION}-${PLATFORM}-cuda12.tar.gz"',
                        'BIN_FILE="${BIN_NAME}-${VERSION}-${PLATFORM}"',
                        # Every backend prefetch goes through the runtime.
                        '"$kapsl_bin" backend install "$backend"'):
            self.assertIn(literal, shell)
        self.assertNotIn("kapsl-backend-vllm-", shell)
        powershell = (ROOT / "installers/install.ps1").read_text()
        for literal in ('$BundleFile = "$BinName-$Version-$Platform.zip"',
                        '$BinFile = "$BinName-$Version-$Platform.exe"',
                        '& $Exe backend install $Backend --target "$Platform-cpu"'):
            self.assertIn(literal, powershell)
        # Provider packs are fetched only for releases that carry built-in engines.
        self.assertIn('install_provider_pack "tensorrt" "10"', shell)
        self.assertLess(shell.index('[ -f "${INSTALLED_BUNDLE_DIR}/kapsl-provider-cuda12.json" ]'),
                        shell.index('install_provider_pack "tensorrt" "10"'))
        self.assertNotIn('install_provider_pack "cuda"', shell)
        self.assertLess(powershell.index('"onnxruntime_providers_shared.dll"'),
                        powershell.index('Install-ProviderPack -Provider "cuda"'))
        packager = (ROOT / ".github/scripts/package-windows-portable-runtime.ps1").read_text()
        for literal in ('$binName = "kapsl-$Version-windows-$arch.exe"',
                        '$bundleName = "kapsl-$Version-windows-$arch.zip"'):
            self.assertIn(literal, packager)

    def test_a_release_without_a_requested_asset_is_refused(self):
        platforms = ("--platform", "linux-x86_64", "--platform", "macos-aarch64",
                     "--platform", "windows-x86_64")
        with tempfile.TemporaryDirectory() as directory:
            assets = Path(directory)
            for name in self.listed("linux-x86_64", "macos-aarch64", "windows-x86_64"):
                (assets / name).write_bytes(b"fixture")
            result = self.verify(*platforms, "--assets-dir", str(assets))
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("All 7 installer assets are present", result.stdout)
            # A release with only the CUDA archive and the installers' packages.
            (assets / "kapsl-1.2.3-linux-x86_64.tar.gz").unlink()
            (assets / "kapsl-1.2.3-linux-x86_64").unlink()
            (assets / "kapsl-1.2.3-windows-x86_64.zip").write_bytes(b"")
            result = self.verify(*platforms, "--assets-dir", str(assets))
            self.assertNotEqual(result.returncode, 0)
            for name in ("kapsl-1.2.3-linux-x86_64.tar.gz", "kapsl-1.2.3-linux-x86_64 ",
                         "kapsl-1.2.3-windows-x86_64.zip"):
                self.assertIn("Missing installer asset: " + name, result.stderr)
            self.assertIn("3 asset(s)", result.stderr)
            self.assertNotEqual(self.verify(*platforms, "--assets-dir", str(assets / "absent")).returncode, 0)
        # A check with nothing to check against is a usage error, not a pass.
        self.assertEqual(self.verify(*platforms).returncode, 2)

    def test_the_public_check_requires_every_asset_on_the_download_host(self):
        class Quiet(SimpleHTTPRequestHandler):
            def log_message(self, *_):
                pass

        with tempfile.TemporaryDirectory() as directory:
            release = Path(directory) / "runtime/beta/v1.2.3"
            release.mkdir(parents=True)
            for name in self.listed("linux-x86_64"):
                (release / name).write_bytes(b"fixture")
            server = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=directory))
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                public = f"http://127.0.0.1:{server.server_address[1]}/runtime/beta/v1.2.3/"
                environment = os.environ | {"KAPSL_INSTALLER_ASSET_ATTEMPTS": "2",
                                            "KAPSL_INSTALLER_ASSET_RETRY_SECONDS": "0"}
                arguments = ("--platform", "linux-x86_64", "--public-root", public)
                result = self.verify(*arguments, environment=environment)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("All 3 installer assets are public", result.stdout)
                (release / "kapsl-1.2.3-linux-x86_64.tar.gz").unlink()
                result = self.verify(*arguments, environment=environment)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("Installer asset is not public: " + public
                              + "kapsl-1.2.3-linux-x86_64.tar.gz (HTTP 404)", result.stderr)
            finally:
                server.shutdown()
                server.server_close()
                thread.join()

    def test_the_portable_packager_writes_the_names_install_sh_requests(self):
        packager = str(ROOT / ".github/scripts/package-portable-runtime.sh")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            binary = root / "kapsl"
            binary.write_text("#!/bin/sh\necho fixture\n")
            values = os.environ | {"KAPSL_VERSION": "1.2.3", "KAPSL_PORTABLE_BINARY": str(binary)}
            for runner_os, runner_arch, platform in (("Linux", "X64", "linux-x86_64"),
                                                     ("Linux", "ARM64", "linux-aarch64"),
                                                     ("macOS", "ARM64", "macos-aarch64")):
                with self.subTest(platform=platform):
                    dist = root / ("dist-" + platform)
                    result = subprocess.run(
                        ["bash", packager], capture_output=True, text=True, check=False,
                        env=values | {"RUNNER_OS": runner_os, "RUNNER_ARCH": runner_arch,
                                      "KAPSL_PORTABLE_OUTPUT_DIR": str(dist)})
                    self.assertEqual(result.returncode, 0, result.stderr)
                    stem = "kapsl-1.2.3-" + platform
                    # Exactly the CPU install's two downloads, each with a checksum.
                    self.assertEqual(self.listed(platform)[:2], [stem + ".tar.gz", stem])
                    self.assertEqual(sorted(path.name for path in dist.iterdir()),
                                     sorted([stem, stem + ".sha256", stem + ".tar.gz",
                                             stem + ".tar.gz.sha256"]))
                    self.assertEqual((dist / stem).read_bytes(), binary.read_bytes())
                    self.assertTrue(os.access(dist / stem, os.X_OK))
                    for name in (stem, stem + ".tar.gz"):
                        digest = hashlib.sha256((dist / name).read_bytes()).hexdigest()
                        self.assertTrue((dist / (name + ".sha256")).read_text().startswith(digest + "  "))
                    with tarfile.open(dist / (stem + ".tar.gz"), "r:gz") as bundle:
                        self.assertEqual(sorted(bundle.getnames()), [".", "./kapsl"])
                        self.assertTrue(bundle.getmember("./kapsl").mode & 0o100)
                    if platform != "linux-x86_64":
                        # A CPU-only platform passes the publication check as packaged.
                        check = self.verify("--platform", platform, "--assets-dir", str(dist))
                        self.assertEqual(check.returncode, 0, check.stderr)
            for change in ({"RUNNER_OS": "Windows", "RUNNER_ARCH": "X64"},
                           {"RUNNER_OS": "Linux", "RUNNER_ARCH": "X64",
                            "KAPSL_PORTABLE_BINARY": str(root / "absent")}):
                result = subprocess.run(
                    ["bash", packager], capture_output=True, text=True, check=False,
                    env=values | change | {"KAPSL_PORTABLE_OUTPUT_DIR": str(root / "refused")})
                self.assertNotEqual(result.returncode, 0)
            self.assertFalse((root / "refused").exists())

    def test_the_installer_smoke_job_runs_for_and_checks_the_shared_scripts(self):
        triggers, steps = workflow("installer-smoke").split("\njobs:\n", 1)
        matches = github_path_filter(re.findall(r'^      - "([^"]+)"', triggers, re.MULTILINE))
        for path in (".github/scripts/package-portable-runtime.sh",
                     ".github/scripts/package-windows-portable-runtime.ps1",
                     ".github/scripts/verify-installer-assets.sh"):
            self.assertTrue(matches(path), path)
        for script in ("package-portable-runtime.sh", "verify-installer-assets.sh"):
            self.assertIn("bash -n .github/scripts/" + script, steps)
        # The installer test fails when install.sh downloads an unlisted asset.
        smoke = (ROOT / ".github/scripts/test-install-script.sh").read_text()
        self.assertIn("verify-installer-assets.sh", smoke)


class VllmIntegrationPinTests(TestCase):
    """Release paths take the vLLM connector only from .github/vllm-integration.lock."""

    RESOLVE = "Resolve certified vLLM integrations commit"

    def test_lock_is_one_exact_commit_line(self):
        content = (ROOT / ".github/vllm-integration.lock").read_bytes().decode()
        self.assertRegex(content, r"\A[0-9a-f]{40}\r?\n\Z")

    def test_no_release_path_reads_the_retired_sdk_ref(self):
        sources = list(WORKFLOWS.glob("*.yml")) + [
            path for path in (ROOT / ".github/scripts").iterdir()
            if path.is_file() and not path.name.startswith(("test_", "test-"))
        ]
        for path in sources:
            text = path.read_text(encoding="utf-8", errors="replace")
            for retired in ("KAPSL_VLLM_SDK_REF", "KAPSL_VLLM_SDK_DIR", "sdk_ref", "sdk-ref",
                            "sdk-vllm", "verify-managed-vllm-sdk-checkout"):
                with self.subTest(path=path.name, retired=retired):
                    self.assertNotIn(retired, text)

    def test_build_resolves_the_lock_then_checks_out_verifies_and_packages(self):
        source = workflow("build-linux-accelerators")
        block = job(source, "components")
        names = [self.RESOLVE, "Checkout certified vLLM connector",
                 "Verify certified vLLM integrations checkout",
                 "Package certified managed-vLLM backend"]
        positions = [block.index(f"      - name: {name}\n") for name in names]
        self.assertEqual(positions, sorted(positions))
        for name in names:
            self.assertIn("if: matrix.component == 'vllm'", step(block, name))
        checkout = step(block, names[1])
        self.assertIn("repository: kapsl-runtime/kapsl-integrations", checkout)
        self.assertIn("ref: ${{ steps.vllm-integrations.outputs.ref }}", checkout)
        self.assertIn(
            'verify-vllm-integration-checkout.sh kapsl-integrations-vllm "$KAPSL_VLLM_INTEGRATIONS_REF"',
            step(block, names[2]))
        self.assertIn("KAPSL_VLLM_INTEGRATIONS_DIR: kapsl-integrations-vllm", step(block, names[3]))
        prepare = job(source, "prepare")
        self.assertIn("preflight_release_environment.py --vllm-integration", prepare)
        self.assertLess(prepare.index("release_build_inputs.py"), prepare.index("--vllm-integration"))

    def resolve(self, content):
        """Run the build's real resolve step against one lock file."""
        block = job(workflow("build-linux-accelerators"), "components")
        script = textwrap.dedent(step(block, self.RESOLVE).split("        run: |\n", 1)[1])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / ".github").mkdir()
            (root / ".github/vllm-integration.lock").write_bytes(content.encode())
            values = os.environ | {"GITHUB_ENV": "github-env", "GITHUB_OUTPUT": "github-output"}
            result = subprocess.run(["bash", "-c", script], cwd=root, env=values,
                                    capture_output=True, text=True, check=False)
            written = {name: (root / name).read_text() if (root / name).exists() else ""
                       for name in ("github-env", "github-output")}
            return result, written

    def test_resolve_step_exports_the_pinned_commit_and_rejects_anything_else(self):
        ref = "c" * 40
        for content in (ref + "\n", ref + "\r\n"):
            with self.subTest(content=content):
                result, written = self.resolve(content)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(written["github-env"], f"KAPSL_VLLM_INTEGRATIONS_REF={ref}\n")
                self.assertEqual(written["github-output"], f"ref={ref}\n")
        for content in ("main\n", ref[:39] + "\n", ref.upper() + "\n", ""):
            with self.subTest(rejected=content):
                result, written = self.resolve(content)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(written["github-env"] + written["github-output"], "")


class PublicationGateTests(TestCase):
    def test_publication_follows_the_gate_result_only(self):
        source = workflow("release-runtime-installers")
        for name, required in {
            "upload-release-assets": ("build-runtime-installers", "build-cuda-runtime", "release-conformance-gate",
                                      "publish-backend-images"),
            "upload-r2": ("build-runtime-installers", "build-cuda-runtime", "release-conformance-gate",
                          "publish-backend-images"),
            "publish-docker": ("upload-release-assets", "upload-r2"),
            # The images the signed index names go public before the release.
            "publish-backend-images": ("build-runtime-installers", "build-cuda-runtime", "release-conformance-gate"),
        }.items():
            with self.subTest(name):
                block = job(source, name)
                condition = re.search(r"(?m)^    if: >-\n((?:      .*\n)+)", block)[1]
                self.assertTrue(condition.lstrip().startswith("!cancelled() &&"), condition)
                needs = re.search(r"(?m)^    needs: \[(.*)\]$", block)[1].split(", ")
                for dependency in required:
                    self.assertIn(dependency, needs)
                    self.assertIn(f"needs.{dependency}.result == 'success'", condition)
                self.assertNotIn("always()", block)
                self.assertNotIn("success() ||", block)
        self.assertIn("startsWith(github.ref, 'refs/tags/v') &&", job(source, "upload-release-assets"))
        self.assertIn("needs.prepare-version.outputs.is_release == 'true' &&", job(source, "publish-docker"))


if __name__ == "__main__":
    main()
