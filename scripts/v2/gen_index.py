#!/usr/bin/env python3
"""Shim over `campaign_toolkit.gen_index` with truthful CI-gate boilerplate per descriptor.

Kept at this path, with the same CLI, so the campaign's docs, CI and habits do not
change when the shared tooling is updated. It lives under `scripts/v2/` because it
drives the timing-v2 contract this campaign records under, and because the tree it
writes (`data/v2-results/`, `result-v2/`) is the v2 tree.

`.github/workflows/ci.yml` runs `gen_index.py --check` only for the descriptors listed
in `CI_CHECKED_DESCRIPTORS` (currently `cpueinsum`); the other descriptors carry no
recorded publications yet so `--check` fails by design until a run exists (`AGENTS.md`).
For those descriptors this shim rewrites the toolkit's default "CI checks that this file
is what the generator produces" boilerplate so the committed `INDEX.md` and `HISTORY.md`
pages never claim a CI check that does not run.
"""
import pathlib
import sys

from campaign_toolkit import descriptor, gen_index

# Descriptor `id`s whose `gen_index.py --check` is enforced by `.github/workflows/ci.yml`.
# Add a descriptor here in the same change that adds its first recorded run and enables its
# per-descriptor `gen_index.py --check` in `.github/workflows/ci.yml`.
CI_CHECKED_DESCRIPTORS = frozenset({"cpueinsum"})

_TOOLKIT_CI_CLAIM = (
    "**Do not edit by hand**; CI checks that\n"
    "this file is what the generator produces."
)
_UNCHECKED_NOTE = (
    "**Do not edit by hand**; per-descriptor `gen_index.py --check` is not yet\n"
    "enabled in CI for this descriptor (no recorded run yet; see `AGENTS.md`)."
)


def _rewrite_boilerplate(text: str) -> str:
    if descriptor.current().data.get("id") in CI_CHECKED_DESCRIPTORS:
        return text
    if _TOOLKIT_CI_CLAIM not in text:
        raise RuntimeError(
            "campaign_toolkit.gen_index boilerplate changed; update scripts/v2/gen_index.py"
        )
    return text.replace(_TOOLKIT_CI_CLAIM, _UNCHECKED_NOTE, 1)


_orig_render = gen_index.render
_orig_render_history = gen_index.render_history


def _render(*args, **kwargs) -> str:
    return _rewrite_boilerplate(_orig_render(*args, **kwargs))


def _render_history(*args, **kwargs) -> str:
    return _rewrite_boilerplate(_orig_render_history(*args, **kwargs))


def main(argv=None, root=None) -> int:
    gen_index.render = _render
    gen_index.render_history = _render_history
    try:
        return gen_index.main(argv=argv, root=root)
    finally:
        gen_index.render = _orig_render
        gen_index.render_history = _orig_render_history


if __name__ == "__main__":
    sys.exit(main(root=pathlib.Path(__file__).resolve().parents[2]))
