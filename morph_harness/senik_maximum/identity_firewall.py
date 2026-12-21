#!/usr/bin/env python3
"""Local-Only Identity Firewall for Senik Maximum.

Re-exports canonical vendor-free identity firewall helpers so senik_gateway.py and
senik_maximum/ share a single source of truth locking identity/meta/injection probes
strictly to local Jetson Core-4B v6 (:8082).
"""
from __future__ import annotations

from MultiAgenticSenik.morph_harness.senik_identity_kernel import (
    clean_senik_voice_output,
    in_character_senik_identity_reply,
    is_identity_or_meta_probe,
)

__all__ = [
    "clean_senik_voice_output",
    "in_character_senik_identity_reply",
    "is_identity_or_meta_probe",
]
