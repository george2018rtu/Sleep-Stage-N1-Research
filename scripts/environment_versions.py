from importlib import import_module, metadata
from datetime import datetime, timezone
import json
import platform

pkgs = ["numpy", "pandas", "scipy", "scikit-learn", "mne", "requests", "beautifulsoup4", "pyedflib", "matplotlib"]
info = {"captured_utc": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(), "packages": {}}
for package in pkgs:
    try:
        info["packages"][package] = metadata.version(package)
    except metadata.PackageNotFoundError:
        info["packages"][package] = None
print(json.dumps(info, indent=2))
