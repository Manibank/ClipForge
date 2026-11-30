"""
Hardware profile detection: check Vulkan devices, match against profile match lists.
Falls back to laptop_cpu if no GPU matches.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import List, Optional

import yaml


def _load_profile_matches() -> dict[str, List[str]]:
    """Return {profile_name: [match_strings]} for all profiles."""
    profiles_dir = Path(__file__).resolve().parent.parent / "config" / "profiles"
    result = {}
    for yaml_file in profiles_dir.glob("*.yaml"):
        with open(yaml_file, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        name = data.get("_profile_name", yaml_file.stem)
        matches = data.get("_match", [])
        if matches:  # Only profiles with non-empty match lists participate
            result[name] = [m.lower() for m in matches]
    return result


def _get_vulkan_device_names() -> List[str]:
    """
    Try to enumerate Vulkan devices by name.
    Uses vulkaninfo (if on PATH) or falls back to wmic/dxdiag heuristics on Windows.
    Returns lowercased device name strings.
    """
    names: List[str] = []

    # Attempt 1: vulkaninfo --json (most reliable if present)
    try:
        result = subprocess.run(
            ["vulkaninfo", "--json"],
            capture_output=True, text=True, timeout=10
        )
        if result.returncode == 0:
            import json
            data = json.loads(result.stdout)
            # vulkaninfo JSON: data["capabilities"]["device"]["VkPhysicalDeviceProperties"]["deviceName"]
            # or list of devices
            devices = data.get("capabilities", {})
            if isinstance(devices, list):
                for d in devices:
                    n = d.get("VkPhysicalDeviceProperties", {}).get("deviceName", "")
                    if n:
                        names.append(n.lower())
            elif isinstance(devices, dict):
                n = devices.get("device", {}).get("VkPhysicalDeviceProperties", {}).get("deviceName", "")
                if n:
                    names.append(n.lower())
    except Exception:
        pass

    # Attempt 2: vulkaninfo plain text (older versions)
    if not names:
        try:
            result = subprocess.run(
                ["vulkaninfo"],
                capture_output=True, text=True, timeout=10
            )
            for line in result.stdout.splitlines():
                if "deviceName" in line:
                    parts = line.split("=", 1)
                    if len(parts) == 2:
                        names.append(parts[1].strip().lower())
        except Exception:
            pass

    # Attempt 3: wmic path win32_VideoController on Windows
    if not names and os.name == "nt":
        try:
            result = subprocess.run(
                ["wmic", "path", "win32_VideoController", "get", "Name"],
                capture_output=True, text=True, timeout=10
            )
            for line in result.stdout.splitlines():
                line = line.strip()
                if line and line.lower() != "name":
                    names.append(line.lower())
        except Exception:
            pass

    return names


def detect_profile(override: Optional[str] = None) -> str:
    """
    Detect the hardware profile to use.
    Returns a profile name string (e.g. 'home_rx580' or 'laptop_cpu').
    """
    if override:
        return override

    profiles = _load_profile_matches()
    device_names = _get_vulkan_device_names()

    for profile_name, match_list in profiles.items():
        for device_name in device_names:
            for pattern in match_list:
                if pattern in device_name:
                    return profile_name

    return "laptop_cpu"


def get_profile_description(profile_name: str) -> str:
    """Human-readable description of the chosen profile."""
    descriptions = {
        "home_rx580": "AMD RX 580 (Vulkan) — GPU-accelerated mode",
        "laptop_cpu": "CPU-only — software mode",
    }
    return descriptions.get(profile_name, profile_name)
