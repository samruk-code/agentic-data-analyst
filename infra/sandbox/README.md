# Python sandbox

The image that `python_executor` runs code in. `tools/sandbox.py` builds it on first use and starts the containers.

- `requirements.txt` holds the library versions of `uv.lock`. Update it with
  `uv export --frozen --only-group sandbox --no-annotate --no-header -o infra/sandbox/requirements.txt`
- `seccomp.json` is Docker's default profile ([moby/profiles](https://github.com/moby/profiles) at `8c7b0d2`, Apache License 2.0) with one change: new processes are refused. `fork` and `vfork` are gone, and `clone` may only create threads.
