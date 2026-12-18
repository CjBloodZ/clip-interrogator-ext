import importlib.metadata
import importlib.util

import launch

CI_VERSION = "0.6.0"

# Installed with --no-deps so Forge Neo's pinned torch/transformers/Pillow/numpy are preserved
REQUIRED_NO_DEPS = (
    ("wcwidth", "wcwidth", None),
    ("regex", "regex", None),
    ("ftfy", "ftfy", None),
    ("tiktoken", "tiktoken", None),
    ("timm", "timm", None),
    ("open_clip", "open-clip-torch", None),
    ("clip_interrogator", f"clip-interrogator=={CI_VERSION}", ("clip-interrogator", CI_VERSION)),
)


def _needs_install(mod: str, version_check: tuple[str, str] | None) -> bool:
    if importlib.util.find_spec(mod) is None:
        return True
    if version_check is None:
        return False
    dist_name, expected = version_check
    try:
        return importlib.metadata.version(dist_name) != expected
    except importlib.metadata.PackageNotFoundError:
        return True


if importlib.util.find_spec("requests") is None:
    launch.run_pip("install requests", "requests for CLIP Interrogator")

missing = [pkg for mod, pkg, ver in REQUIRED_NO_DEPS if _needs_install(mod, ver)]
if missing:
    launch.run_pip(f"install --no-deps {' '.join(missing)}", "requirements for CLIP Interrogator")
