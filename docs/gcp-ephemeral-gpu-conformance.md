# Ephemeral GCP GPU conformance runners

The stable release GPU conformance job runs on a fresh Google Compute Engine VM
that exists for one GitHub Actions job and is deleted afterwards. No permanent
self-hosted runner is needed.

```text
official vMAJOR.MINOR.PATCH release tag
  -> release-runtime-installers.yml calls gpu-device-pool-integration.yml
  -> GitHub OIDC authenticates to a narrow GCP provisioner account
  -> a GitHub App creates a repository-scoped JIT runner registration
  -> one g2-standard-12 VM (one NVIDIA L4, 24 GiB) starts
  -> the VM checks driver 580+, Docker, CUDA 13 and the pinned runner
  -> the uniquely labelled runner takes exactly one job
     (vllm-shared-pool-conformance.yml)
  -> the JIT runner deregisters and the VM powers off
  -> an always-run hosted cleanup job deletes the VM and its boot disk
```

Two independent backstops limit cost if GitHub is cancelled or unavailable:

- GCE deletes the VM after a hard five-hour maximum runtime.
- `gpu-device-pool-integration.yml` also runs every six hours on a schedule
  and deletes any expired VM carrying the exact Kapsl ownership, purpose,
  repository and expiry labels.

The VM has no Google service account, never receives the GitHub App key or a
token, and needs no inbound firewall rule. Only the single-use JIT
configuration goes into VM metadata. The runner's unique label omits the
generic `gpu` label, so an older queued job cannot claim it. Each reusable
workflow checks the stable-release tag again before selecting a GPU runner.

## 1. Create the GCP project and quota

Pick a zone with L4 capacity (the examples use `us-central1-a`) and quota for
one NVIDIA L4 GPU, twelve G2 vCPUs and one 200 GiB balanced persistent disk.
The L4 quota is per region. Enable the APIs:

```bash
export GCP_GPU_PROJECT_ID=your-gcp-project
export GCP_GPU_ZONE=us-central1-a

gcloud services enable \
  compute.googleapis.com \
  iamcredentials.googleapis.com \
  sts.googleapis.com \
  --project "$GCP_GPU_PROJECT_ID"
```

Release conformance always uses the `STANDARD` provisioning model, so a Spot
preemption cannot invalidate release evidence.

## 2. Pin an immutable NVIDIA 580 image

The startup script expects Ubuntu 24.04 with a working NVIDIA 580-or-newer
driver. Resolve the Google Deep Learning VM family once, review it, and store
the immutable image name, not the family:

```bash
image_name=$(gcloud compute images describe-from-family \
  common-cu129-ubuntu-2404-nvidia-580 \
  --project deeplearning-platform-release \
  --format='value(name)')
export GCP_GPU_RUNNER_IMAGE="projects/deeplearning-platform-release/global/images/$image_name"
printf '%s\n' "$GCP_GPU_RUNNER_IMAGE"
```

At boot the VM installs Docker and the NVIDIA Container Toolkit, downloads
GitHub Actions Runner `2.337.0` with its pinned SHA-256 digest, pre-pulls the
digest-pinned CUDA 13 image the conformance job uses, and refuses to register
if any GPU check fails.

## 3. Choose networking

The simplest setup uses the default VPC with an ephemeral external address
(`GCP_GPU_SUBNET` empty, `GCP_GPU_EXTERNAL_IP=true`). Project SSH keys are
blocked on the VM, and it only makes outbound HTTPS requests to GitHub,
package repositories, Hugging Face and container registries.

For a runner without a public address, create a subnet with Cloud NAT:

```bash
export GCP_GPU_REGION=${GCP_GPU_ZONE%-*}

gcloud compute networks create kapsl-ci \
  --project "$GCP_GPU_PROJECT_ID" --subnet-mode custom
gcloud compute networks subnets create kapsl-gpu-runners \
  --project "$GCP_GPU_PROJECT_ID" --network kapsl-ci \
  --region "$GCP_GPU_REGION" --range 10.88.0.0/24
gcloud compute routers create kapsl-ci-nat-router \
  --project "$GCP_GPU_PROJECT_ID" --network kapsl-ci --region "$GCP_GPU_REGION"
gcloud compute routers nats create kapsl-ci-nat \
  --project "$GCP_GPU_PROJECT_ID" --router kapsl-ci-nat-router \
  --router-region "$GCP_GPU_REGION" \
  --nat-all-subnet-ip-ranges --auto-allocate-nat-external-ips
```

Then set `GCP_GPU_SUBNET=projects/PROJECT_ID/regions/REGION/subnetworks/kapsl-gpu-runners`
and `GCP_GPU_EXTERNAL_IP=false`.

## 4. Create the GCP provisioner identity

Create a keyless service account. Only the hosted provisioning, cleanup and
sweeper jobs use it; it is never attached to the GPU VM.

```bash
export GCP_GPU_PROVISIONER_NAME=kapsl-gpu-provisioner
export GCP_GPU_PROVISIONER_SERVICE_ACCOUNT="${GCP_GPU_PROVISIONER_NAME}@${GCP_GPU_PROJECT_ID}.iam.gserviceaccount.com"

gcloud iam service-accounts create "$GCP_GPU_PROVISIONER_NAME" \
  --project "$GCP_GPU_PROJECT_ID" \
  --display-name 'Kapsl ephemeral GPU runner provisioner'
gcloud projects add-iam-policy-binding "$GCP_GPU_PROJECT_ID" \
  --member "serviceAccount:$GCP_GPU_PROVISIONER_SERVICE_ACCOUNT" \
  --role roles/compute.instanceAdmin.v1
```

For stricter IAM, replace `roles/compute.instanceAdmin.v1` with a custom role
limited to instance create/get/list/delete, disk create/delete, subnetwork use
and image read.

## 5. Configure GitHub OIDC to GCP

Create one Workload Identity pool and provider restricted to this repository's
`gcp-gpu-conformance` environment. This uses short-lived OIDC credentials; do
not create or upload a service-account key.

```bash
export GCP_PROJECT_NUMBER=$(gcloud projects describe "$GCP_GPU_PROJECT_ID" --format='value(projectNumber)')
export GCP_WIF_POOL=github-actions
export GCP_WIF_PROVIDER=kapsl-engine

gcloud iam workload-identity-pools create "$GCP_WIF_POOL" \
  --project "$GCP_GPU_PROJECT_ID" \
  --location global \
  --display-name 'GitHub Actions'
gcloud iam workload-identity-pools providers create-oidc "$GCP_WIF_PROVIDER" \
  --project "$GCP_GPU_PROJECT_ID" \
  --location global \
  --workload-identity-pool "$GCP_WIF_POOL" \
  --issuer-uri https://token.actions.githubusercontent.com \
  --attribute-mapping 'google.subject=assertion.sub,attribute.repository=assertion.repository' \
  --attribute-condition "assertion.repository == 'kapsl-runtime/kapsl-engine' && assertion.sub == 'repo:kapsl-runtime/kapsl-engine:environment:gcp-gpu-conformance'"

export GCP_WORKLOAD_IDENTITY_PROVIDER=$(gcloud iam workload-identity-pools providers describe \
  "$GCP_WIF_PROVIDER" \
  --project "$GCP_GPU_PROJECT_ID" \
  --location global \
  --workload-identity-pool "$GCP_WIF_POOL" \
  --format='value(name)')

gcloud iam service-accounts add-iam-policy-binding \
  "$GCP_GPU_PROVISIONER_SERVICE_ACCOUNT" \
  --project "$GCP_GPU_PROJECT_ID" \
  --role roles/iam.workloadIdentityUser \
  --member "principalSet://iam.googleapis.com/projects/$GCP_PROJECT_NUMBER/locations/global/workloadIdentityPools/$GCP_WIF_POOL/attribute.repository/kapsl-runtime/kapsl-engine"
```

## 6. Create the GitHub runner App

The built-in `GITHUB_TOKEN` cannot create JIT runner registrations, which need
repository Administration write, so create a private GitHub App owned by
`kapsl-runtime` with:

- repository permission **Administration: Read and write**;
- no organization permissions;
- webhooks disabled;
- installation limited to `kapsl-engine`.

Generate one private key. Only the hosted provisioner and cleanup jobs mint
App tokens; the VM gets the single-use JIT configuration.

## 7. Configure the protected GitHub environment

Create the environment `gcp-gpu-conformance` with deployment policies that
allow the `main` branch (for the scheduled sweeper) and `v*` tags (for
conformance). Do not add required reviewers if cleanup must run unattended:
GitHub evaluates environment protection for every job, including the
always-run deletion job and the sweeper. The workflow itself accepts only an
exact stable `vMAJOR.MINOR.PATCH` tag and rejects branches, manual dispatches,
beta tags and release candidates before provisioning.

Environment variables:

| Variable | Value |
| --- | --- |
| `GCP_GPU_PROJECT_ID` | GCP project ID |
| `GCP_GPU_ZONE` | L4 zone, such as `us-central1-a` |
| `GCP_GPU_ZONES` | Optional comma-separated fallback zones, tried in order after `GCP_GPU_ZONE`; see [When GCP has no L4 capacity](#when-gcp-has-no-l4-capacity) |
| `GCP_GPU_RUNNER_IMAGE` | Exact `projects/.../global/images/...` value from step 2 |
| `GCP_WORKLOAD_IDENTITY_PROVIDER` | Full provider name from step 5 |
| `GCP_GPU_PROVISIONER_SERVICE_ACCOUNT` | Provisioner service-account email |
| `GPU_RUNNER_GITHUB_APP_ID` | Numeric GitHub App ID |
| `GCP_GPU_RUNNER_GROUP_ID` | Repository runner group ID (default `1`) |
| `GCP_GPU_SUBNET` | Empty for the default VPC, or the full subnet resource path |
| `GCP_GPU_SUBNET_MAP` | Optional JSON `{"region": "projects/P/regions/R/subnetworks/N"}` for fallback zones outside the region of `GCP_GPU_SUBNET` |
| `GCP_GPU_EXTERNAL_IP` | `true` for an ephemeral address, or `false` with Cloud NAT (default `true`) |

Environment secret:

| Secret | Value |
| --- | --- |
| `GPU_RUNNER_GITHUB_APP_PRIVATE_KEY` | The App's entire PEM private key |

With the App key saved as `github-app-private-key.pem` and the variables from
the steps above exported:

```bash
export GPU_RUNNER_GITHUB_APP_ID=123456
env_args=(--repo kapsl-runtime/kapsl-engine --env gcp-gpu-conformance)

gh api --method PUT \
  repos/kapsl-runtime/kapsl-engine/environments/gcp-gpu-conformance >/dev/null
for name in GCP_GPU_PROJECT_ID GCP_GPU_ZONE GCP_GPU_RUNNER_IMAGE \
    GCP_WORKLOAD_IDENTITY_PROVIDER GCP_GPU_PROVISIONER_SERVICE_ACCOUNT \
    GPU_RUNNER_GITHUB_APP_ID; do
  gh variable set "$name" "${env_args[@]}" --body "${!name}"
done
gh variable set GCP_GPU_RUNNER_GROUP_ID "${env_args[@]}" --body 1
gh variable set GCP_GPU_EXTERNAL_IP "${env_args[@]}" --body true
gh secret set GPU_RUNNER_GITHUB_APP_PRIVATE_KEY "${env_args[@]}" < github-app-private-key.pem
```

For the private subnet, also set `GCP_GPU_SUBNET` and set
`GCP_GPU_EXTERNAL_IP` to `false`.

The vLLM connector that a release packages and this job certifies is not a
repository setting: `.github/vllm-integration.lock` holds the exact
40-character `kapsl-integrations` commit it is built from. Promote a new
connector with a pull request that changes that file together with the
connector version the engine pins; branch names and floating tags are
rejected.

## 8. Run conformance

There is no manual GPU trigger. After the `develop` to `main` release pull
request is merged, pushing the stable `vMAJOR.MINOR.PATCH` tag starts
`release-runtime-installers.yml`, which calls the GPU workflow once. The beta
installer workflow does not. Before the release builds,
`release-infrastructure-preflight.yml` checks the GitHub App, the zones, the
image and the subnet read-only.

The preparation job waits until the exact runner is online before releasing
the conformance job, so the job never waits silently in the self-hosted
runner queue. If you do configure environment reviewers, approve every pending
lifecycle job promptly, including cleanup.

The job qualifies the release's `runtime-cuda-linux-x86_64` artifact: the
managed vLLM shared pool, llama.cpp next to vLLM, and the signed ORT CUDA 12,
ORT TensorRT 10 and managed-SGLang packs.

## Diagnostics and cleanup

The workflow uploads the VM serial log before deletion: bootstrap failures as
`gcp-gpu-runner-bootstrap-*`, completed runs as `gcp-gpu-runner-*`.
Conformance evidence is in the artifacts of `vllm-shared-pool-conformance.yml`.

List managed instances without deleting anything:

```bash
gcloud compute instances list \
  --project "$GCP_GPU_PROJECT_ID" \
  --filter='labels.managed-by=kapsl-gha AND labels.purpose=vllm-conformance'
```

Run the sweeper by hand after authenticating as the provisioner identity:

```bash
python3 .github/scripts/gcp_ephemeral_gpu_runner.py sweep \
  --project "$GCP_GPU_PROJECT_ID" \
  --repository kapsl-runtime/kapsl-engine
```

It deletes an instance only when every ownership label matches, the expiry has
passed, and the instance name and zone pass strict validation. The normal
cleanup path deletes only the instance of the current run.

## When GCP has no L4 capacity

Provisioning fails with `ZONE_RESOURCE_POOL_EXHAUSTED` (`STOCKOUT`) when a
zone has no L4 machine. Nothing was built wrong, and the run keeps its signed
artifacts.

The provisioner tries `GCP_GPU_ZONE` and then each zone in `GCP_GPU_ZONES`, and
only a capacity error moves on; quota and permission errors stop the run.
Verification, serial-log capture and teardown use the zone the VM was created
in. When any private subnet is configured, a zone in a region without one
(from `GCP_GPU_SUBNET` or `GCP_GPU_SUBNET_MAP`) is skipped; it never falls back
to the default network.

A zone in another region needs a subnet there first, plus its own router and
NAT with `GCP_GPU_EXTERNAL_IP=false` (Cloud NAT is regional), and L4 quota in
that region. For example:

```bash
gcloud compute networks subnets create kapsl-gpu-runners --project "$GCP_GPU_PROJECT_ID" \
  --network kapsl-ci --region europe-west1 --range 10.89.0.0/24
gh variable set GCP_GPU_SUBNET_MAP --repo kapsl-runtime/kapsl-engine --env gcp-gpu-conformance \
  --body '{"europe-west1": "projects/'"$GCP_GPU_PROJECT_ID"'/regions/europe-west1/subnetworks/kapsl-gpu-runners"}'
gh variable set GCP_GPU_ZONES --repo kapsl-runtime/kapsl-engine --env gcp-gpu-conformance \
  --body 'us-central1-c,us-central1-a,europe-west1-b,europe-west1-c'
```

If every zone is exhausted, in order of preference:

1. Add or change zones as above, then re-run only the failed jobs; the run
   reuses its artifacts.
2. Wait and re-run the failed jobs later.
3. Qualify that run's CUDA artifact by hand and waive the automated job for
   that run only.

### Waiving the GCP job for one run

1. Download the run's `runtime-cuda-linux-x86_64` artifact on a GPU host and
   cover what the automated job covers (see
   [Run conformance](#8-run-conformance)). Record the artifact digest the
   artifacts API reports
   (`gh api repos/kapsl-runtime/kapsl-engine/actions/runs/<run>/artifacts --jq '.artifacts[] | {name, digest}'`)
   and check that the downloaded zip has the same SHA-256.
2. Post the results in this repository (an issue or pull request comment).
3. Merge `.github/stable-gpu-gate-waiver.json` into `main`:

   ```json
   {
     "schema_version": 1,
     "release_tag": "v1.2.3",
     "run_id": 46080324165,
     "candidate": {
       "artifact": "runtime-cuda-linux-x86_64",
       "digest": "sha256:<64 hex digits>"
     },
     "reason": "Why the automated job could not run.",
     "manual_qualification": {
       "performed_on": "2026-11-28",
       "hardware": "1x RTX 3090 24 GB, driver 595",
       "evidence": "https://github.com/kapsl-runtime/kapsl-engine/..."
     }
   }
   ```

4. Re-run the failed jobs of that release run. The GCP job is tried again. If
   it still fails, `release-conformance-gate` reads the waiver from `main`, and
   `stable_gpu_gate_waiver.py` accepts it only when the tag, the run ID and the
   digest of that run's CUDA artifact all match. The run then publishes the
   qualified artifacts.

- The waiver is read when the gate runs, not from the tag, so no rebuild is
  needed, and it can only publish the exact artifact that was qualified.
- Only the GPU job can be waived; the infrastructure preflight and CPU parity
  must still pass.
- Anything malformed or mismatched keeps publication blocked.
- The run still ends as failed, because the GCP job failed. The gate's warning
  names the waiver, so the record stays in the run.

## References

- [GitHub JIT runner REST API](https://docs.github.com/en/rest/actions/self-hosted-runners)
- [GitHub ephemeral runner guidance](https://docs.github.com/en/actions/reference/runners/self-hosted-runners)
- [Google GitHub OIDC authentication](https://github.com/google-github-actions/auth)
- [GCE maximum VM runtime](https://cloud.google.com/compute/docs/instances/limit-vm-runtime)
- [Google Deep Learning VM images](https://cloud.google.com/deep-learning-vm/docs/images)
