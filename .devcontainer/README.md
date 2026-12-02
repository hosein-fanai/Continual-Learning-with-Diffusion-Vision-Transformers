# TensorFlow 2.20 development container

The configuration builds on the official TensorFlow 2.20 GPU Jupyter image and
installs the same `requirements.txt` used by local and hosted environments. The
GPU base image supplies CUDA libraries, and the shared file also requests
`tensorflow[and-cuda]` on Linux x86_64. Notebook startup omits that extra for
Colab/Kaggle managed CUDA and Binder CPU. The shared file pins TensorFlow/Keras and
allows compatible supporting packages, including notebook tools.
The recipe also supplies the Cairo dependency missing from the base image's
PyGObject installation and runs `pip check` before completing the build.
Protobuf 5.29.6 matches the major version of TensorFlow 2.20's generated
bindings (5.28.3), avoiding the older-gencode warning without suppressing it.
This follows the [protobuf runtime compatibility rules](https://protobuf.dev/support/cross-version-runtime-guarantee/).
GPU access requires a compatible NVIDIA driver and container runtime.

## Open and test

Open the repository in VS Code and choose **Dev Containers: Reopen in Container**.
For notebooks, select the configured TensorFlow kernel. The project is mounted at
`/workspace`; the configured interpreter is `/usr/bin/python`. These container
conventions are independent of the host checkout location.

With the Dev Containers CLI, run from the repository root:

```sh
devcontainer up --workspace-folder .
devcontainer exec --workspace-folder . /usr/bin/python -m pip check
devcontainer exec --workspace-folder . /usr/bin/python -m unittest discover -s common/tests -t .
devcontainer exec --workspace-folder . /usr/bin/python -m unittest discover -s semantic_consolidation/tests
devcontainer exec --workspace-folder . /usr/bin/python common/test.py
```

Run tests in a separate process because they reset Keras and random state.
`common/test.py` checks source contracts and class registration, runs the
registered embedded checks, then discovers the maintained test directories.
Start with a focused module when debugging. Verify installed versions with
`python -c "import tensorflow as tf, keras; print(tf.__version__, keras.__version__)"`.

To validate the recipe separately while preserving an existing notebook
container, build a new image from the repository root:

```sh
docker build --pull=false -f .devcontainer/Dockerfile.tf220 -t continual-learning-validation .
docker run --rm --entrypoint /usr/bin/python continual-learning-validation -m pip check
```

Image builds require access to the Ubuntu package repositories and Python package
index. An index timeout does not establish that a pinned release is unavailable.

To apply dependency corrections to a previously built local image, pass its
tag as `BASE_IMAGE`. Verify that it already contains TensorFlow 2.20 and the
project dependencies. Docker then reuses those layers and pip installs only
missing or changed packages:

```sh
docker image inspect continual-learning-validation
docker build --pull=false --build-arg BASE_IMAGE=continual-learning-validation \
  -f .devcontainer/Dockerfile.tf220 -t continual-learning-updated .
docker run --rm --pull=never --entrypoint /usr/bin/python \
  continual-learning-updated -m pip check
```

The base tag must exist locally for a build that cannot download image layers.
Keep it until the corrected image has built successfully; do not prune the
shared layer cache during an incremental update. Replace a running container
only after preserving its configuration and checking the new image. Reuse its
workspace and dataset mounts; a container replacement restarts notebook kernels.

If `devcontainer` is unavailable, the VS Code Dev Containers extension includes
`dist/spec-node/devContainersSpecCLI.js`. Run that installed file with Node.js
and the same CLI arguments. Locate the extension on the current installation
instead of copying another user's absolute path.

## Runtime and persistence

GPU memory growth is enabled through `TF_FORCE_GPU_ALLOW_GROWTH=true`. The
notebook initializer does not impose a fixed cap. Configure logical-device
limits explicitly before the first GPU operation if needed; memory growth and
virtual-device limits cannot be configured together on one physical device.

Changes under `/workspace` persist in the checkout. Manually installed packages
survive restarts, but a rebuild replaces the container's writable layer. Preserve
active notebook sessions and packages when testing. Reuse a matching container;
rebuild only when intentionally applying an environment change. The configured
container stops when its last editor window closes.

Verify an existing container's checkout/config labels and workspace bind mount
before testing. For a manually created container without those labels, verify
the exact mount, installed packages, and image identity independently, and record
that difference in the execution evidence.

See the [repository validation commands](../README.md#validation),
[TensorFlow Docker documentation](https://www.tensorflow.org/install/docker),
and [Dev Containers CLI documentation](https://code.visualstudio.com/docs/devcontainers/devcontainer-cli).
