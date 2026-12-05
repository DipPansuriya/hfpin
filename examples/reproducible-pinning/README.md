# Keep a sentiment experiment's input revisions stable

A researcher shares a training script with a teammate. Both run the same code,
but unpinned model and dataset names can resolve to different Hub commits later.
This example shows the revision-drift problem and the exact change `hfpin` makes.

## Run

From the hfpin checkout, with Python 3.10+:

```sh
python examples/reproducible-pinning/run.py
```

No installation, credentials, GPU, model downloads, or external network access
are needed. The script runs the checkout's real CLI, starts a temporary server on
`127.0.0.1` with an OS-assigned port, and works only on temporary copies. It stops
the server and removes those copies on exit.

## What you can verify

1. `check` finds three unpinned/mutable download calls and exits **1**, offline.
2. `pin --dry-run` previews the changes without modifying the file.
3. `pin` inserts exact revisions; `check` then exits **0**.
4. The fake Hub's `main` branches advance. Pinning a fresh copy now chooses new
   revisions, but the previously pinned copy stays byte-for-byte unchanged.

The script asserts these outcomes and exits nonzero if any is wrong. It prints
the real before/after diff, followed by:

```text
After simulated main-branch drift: fresh source selects new revisions; pinned source stays unchanged.
PASS: dry-run is read-only, pins are explicit, and existing pins do not silently advance.
```

## Scope and applying it to your work

The `example-org` repositories and repeated-letter commit hashes are **synthetic
fixtures**, not real Hugging Face artifacts. Do not execute `train.py`; it is
input for static analysis, and its optional ML dependencies are not installed.
The demonstration verifies request resolution and source rewriting, not training
results or actual artifact availability.

In your real project, use:

```sh
hfpin check path/to/train.py
hfpin pin --dry-run path/to/train.py
hfpin pin path/to/train.py
hfpin check path/to/train.py
```

Real `pin` calls contact the Hub. Commit the reviewed revision changes alongside
your experiment. Pin Python dependencies and record seeds, hardware and data
processing separately: a pinned model/dataset revision alone does not guarantee
identical results, trustworthy code, or future access to deleted artifacts.
