# Release

When asked to "make release", run `.\Package\Make-Release.ps1` from this folder.
It builds a Windows x64 standalone executable and ZIP in `release`, bundles
FFmpeg and the offline speech model, and runs isolated GPU/CPU smoke tests.
Keep earlier releases; do not overwrite or delete them.

The build requires the separate `.release-venv` environment and a cached
speech model. If the build environment is missing, create it with Python 3.13
and install `release-requirements.txt` using the PyTorch CUDA 12.8 index:
`python -m pip install -r Package\release-requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128`.

The active release implementation and its supporting files are in `Package`;
`Package\Make-Release.cmd` is available for interactive builds.
