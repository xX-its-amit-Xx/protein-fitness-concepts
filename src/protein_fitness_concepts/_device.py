"""Device resolution that understands TPUs (via ``torch_xla``) as well as
CUDA and CPU.

Everything else in the package stays device-agnostic; this is the one place
that knows about ``torch_xla``. On a Kaggle / Colab TPU VM with ``torch_xla``
installed, ``resolve_device("auto")`` returns an XLA device and
:func:`xla_step` materialises the lazily-built XLA graph after each optimiser
step. On CPU/GPU boxes both are cheap no-ops, so the training code is identical.
"""

from __future__ import annotations

from typing import Any


def xla_available() -> bool:
    try:
        import torch_xla.core.xla_model  # noqa: F401

        return True
    except Exception:
        return False


def resolve_device(preference: str | None = None):
    """Return a torch device.

    ``preference``: ``None``/``"auto"`` picks XLA > CUDA > CPU. ``"xla"`` /
    ``"tpu"`` force a TPU device (raising if ``torch_xla`` is missing). Any
    other string (``"cpu"``, ``"cuda"``, ``"cuda:0"``) is passed through.
    """
    import torch

    if preference and preference not in ("auto", "tpu", "xla"):
        return torch.device(preference)

    if preference in ("tpu", "xla"):
        import torch_xla.core.xla_model as xm

        return xm.xla_device()

    # auto
    if xla_available():
        import torch_xla.core.xla_model as xm

        return xm.xla_device()
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def is_xla(device: Any) -> bool:
    return getattr(device, "type", str(device)) == "xla" or str(device).startswith("xla")


def xla_step(optimizer=None) -> None:
    """Materialise the XLA graph. No-op when not on a TPU.

    If ``optimizer`` is given, uses ``xm.optimizer_step`` (step + mark_step in
    one); otherwise calls ``xm.mark_step`` to flush pending ops.
    """
    try:
        import torch_xla.core.xla_model as xm
    except Exception:
        return
    if optimizer is not None:
        xm.optimizer_step(optimizer, barrier=True)
    else:
        xm.mark_step()


def device_summary() -> str:
    import torch

    if xla_available():
        try:
            import torch_xla.core.xla_model as xm

            return f"xla:{xm.xla_device()} (world_size={xm.xrt_world_size()})"
        except Exception as e:  # pragma: no cover
            return f"xla (introspection failed: {e})"
    if torch.cuda.is_available():
        return f"cuda:{torch.cuda.get_device_name(0)}"
    return "cpu"
