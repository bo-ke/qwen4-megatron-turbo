"""Patch registry: what each monkey-patch actually bound.

A patch that silently no-ops (mcore moved the symbol, import failed) is worse than one
that crashes, so every module here reports its outcome and recipes assert on it.
"""

from __future__ import annotations

from typing import Iterable


_RECORDS: dict[str, dict] = {}


def record(name: str, bound: Iterable[str] = (), skipped: str = "", native: bool = False) -> None:
    """Report a patch outcome. `bound` lists the symbols rebound; `native` means the tree
    already provides the behavior; `skipped` says why neither holds."""
    _RECORDS[name] = {"bound": tuple(bound), "skipped": skipped, "native": native}


def installed(name: str) -> bool:
    """True only if the patch rebound at least one symbol."""
    rec = _RECORDS.get(name)
    return bool(rec and rec["bound"])


def satisfied(name: str) -> bool:
    """True when the behavior is in place — rebound by us, or native to the tree."""
    rec = _RECORDS.get(name)
    return bool(rec and (rec["bound"] or rec["native"]))


def stats(name: str | None = None) -> dict:
    if name is None:
        return {k: dict(v) for k, v in _RECORDS.items()}
    return dict(_RECORDS.get(name, {}))


def summary() -> str:
    """One line per patch, for logging at startup."""
    if not _RECORDS:
        return "no patch reported (qwen4_turbo patches did not run)"
    lines = []
    for name in sorted(_RECORDS):
        rec = _RECORDS[name]
        if rec["bound"]:
            lines.append(f"  {name}: bound {', '.join(rec['bound'])}")
        elif rec["native"]:
            lines.append(f"  {name}: native ({rec['skipped'] or 'no patch needed'})")
        else:
            lines.append(f"  {name}: NOT APPLIED ({rec['skipped'] or 'no reason given'})")
    return "\n".join(lines)


def require(*names: str) -> None:
    """Fail fast when a recipe depends on a behavior that is neither patched in nor native."""
    missing = []
    for name in names:
        if satisfied(name):
            continue
        rec = _RECORDS.get(name)
        if rec is None:
            missing.append(f"{name}: never reported (not applied via apply_qwen4_turbo()?)")
        else:
            missing.append(f"{name}: not applied ({rec['skipped'] or 'bound nothing'})")
    if missing:
        raise RuntimeError("required mcore patch(es) did not apply:\n  " + "\n  ".join(missing))
