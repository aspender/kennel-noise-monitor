"""Small shared helpers."""

from __future__ import annotations


def own_dog_tag(cfg: dict) -> str | None:
    tag = ((cfg.get("own_dog") or {}).get("tag") or "").strip().lower()
    return tag or None


def exclude_tags_from_cfg(cfg: dict) -> set[str]:
    """Tags whose events are excluded from kennel-noise analysis
    (the household dog, and anything listed in exclude_tags)."""
    excl = {str(t).strip().lower() for t in (cfg.get("exclude_tags") or [])}
    tag = own_dog_tag(cfg)
    if tag:
        excl.add(tag)
    return {t for t in excl if t}
