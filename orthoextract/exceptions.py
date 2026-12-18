"""Project-specific exceptions with user-facing messages."""


class OrthoExtractError(Exception):
    """Base class for all expected (user-facing) errors."""


class ConfigError(OrthoExtractError):
    """Invalid or inconsistent configuration."""


class RasterError(OrthoExtractError):
    """The input raster cannot be read or is not usable (e.g. missing CRS)."""


class ModelError(OrthoExtractError):
    """A model backend could not be loaded or produced invalid output."""


class DependencyError(OrthoExtractError):
    """An optional dependency required for the requested operation is missing."""

    def __init__(self, package: str, purpose: str, install_hint: str | None = None):
        hint = install_hint or f"pip install {package}"
        super().__init__(
            f"The package '{package}' is required for {purpose} but is not installed. "
            f"Install it with: {hint}"
        )
        self.package = package


def require(module_name: str, purpose: str, install_hint: str | None = None):
    """Import and return a module, raising a clear DependencyError if missing."""
    import importlib

    try:
        return importlib.import_module(module_name)
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise DependencyError(module_name.split(".")[0], purpose, install_hint) from exc
