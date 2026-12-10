# CI

This CI implements heavy-duty workflows that run on self-hosted runners. Typically the purpose of these workflows is to
cover hardware configurations that are not available from Github-hosted runners and/or require more computational
resource than normally available.

It is a good practice, before publishing changes to execute the full CI locally on your machine. For example:

```bash
mkdir tmp

# CPU-only build
bash ./ci/run.sh ./tmp/results ./tmp/mnt

# with CUDA support
GG_BUILD_CUDA=1 bash ./ci/run.sh ./tmp/results ./tmp/mnt

# with SYCL support
source /opt/intel/oneapi/setvars.sh
GG_BUILD_SYCL=1 bash ./ci/run.sh ./tmp/results ./tmp/mnt

# with MUSA support
GG_BUILD_MUSA=1 bash ./ci/run.sh ./tmp/results ./tmp/mnt

# etc.
```

# HRX packages

The HRX workflow builds Debug and Release on a standard Ubuntu 24.04 x64 runner.
PR and `master` runs publish a one-day artifact named with the workflow SHA and
run attempt. Both GPU jobs download that run's artifact by ID and run the existing
CI suite with `GG_TEST_ONLY=1`; model conversion and tests remain on the GPU host.
`GG_BUILD_ONLY=1` builds both configurations without tests or model downloads.

The archive includes `build-ci-debug/bin`, `build-ci-release/bin`, CTest metadata,
and `hrx-runtime/lib` with the SDK libraries and GCC OpenMP runtime. It requires a checkout of the recorded source SHA, Python
3.12 or later, CTest, and an Ubuntu 24.04-compatible Linux x64 runtime. The unpacker
relocates CTest paths and rejects a different source revision. The source checkout
provides test scripts and vocabulary fixtures; model downloads use the existing
CI cache. Set `LD_LIBRARY_PATH` to the extracted `hrx-runtime/lib` when running tests.

To validate a branch in a fork without using upstream GPU runners or opening an
upstream PR, dispatch the existing workflow with GPU tests disabled:

```bash
gh workflow run ci-self-hosted-hrx.yml --repo OWNER/llama.cpp \
    --ref BRANCH -f run_gpu_tests=false
```

This builds the real package and checks its test metadata and runtime dependencies
in a separate checkout. It does not establish GPU correctness. A fork needs its own
matching self-hosted runners to run the GPU jobs; repository-level runners in other
repositories are not available to it. Normal PR and push runs keep the GPU jobs enabled.

# Adding self-hosted runners

- Add a self-hosted `ggml-ci` workflow to [[.github/workflows/build.yml]] with an appropriate label
- Request a runner token from `ggml-org` (for example, via a comment in the PR or email)
- Set-up a machine using the received token ([docs](https://docs.github.com/en/actions/how-tos/manage-runners/self-hosted-runners/add-runners))
- Optionally update [ci/run.sh](https://github.com/ggml-org/llama.cpp/blob/master/ci/run.sh) to build and run on the target platform by gating the implementation with a `GG_BUILD_...` env
