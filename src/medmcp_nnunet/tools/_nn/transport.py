"""Send CPU tensors between processes through pipes instead of /dev/shm.

On ``import torch``, torch registers a multiprocessing reducer that moves every
tensor put on a queue (or handed to a pool) into shared memory and sends only a
handle. nnU-Net relies on that twice: its augmentation workers queue whole batches
(``NonDetMultiThreadedAugmenter``), and the end-of-training validation hands each
case's logits to a spawn pool for export. Under docker's default 64 MB
``/dev/shm`` the first forces training down to few or no workers and the second
fails outright for real-sized volumes -- only at the end, after every validation
case has been predicted.

:func:`install` re-registers the reducer for plain strided CPU tensors so they are
pickled by value (as a numpy array) through the queue's or pool's pipe. Every
other tensor (CUDA, sparse, quantized, conjugated, ``Parameter`` and subclasses)
keeps torch's reducer. The registration is process-wide and inherited by forked
children (the augmentation workers); spawn children only *receive*, which needs
nothing but this module to be importable. Cost: about two extra copies of each
transferred tensor in RAM instead of one in ``/dev/shm``.

Excluded from pyright: torch ships no stubs for these internals.
"""

from multiprocessing.reduction import ForkingPickler

import torch
from torch.multiprocessing import reductions as _torch_reductions


def _rebuild(array, dtype: str, requires_grad: bool) -> torch.Tensor:
    t = torch.from_numpy(array)
    if dtype == "bfloat16":
        t = t.view(torch.bfloat16)
    if requires_grad:
        t.requires_grad_(True)
    return t


def _reduce(t: torch.Tensor):
    if t.device.type != "cpu" or t.layout != torch.strided or t.is_quantized:
        return _torch_reductions.reduce_tensor(t)
    d = t.detach()
    dtype = ""
    if d.dtype == torch.bfloat16:  # numpy has no bfloat16; ship the bits
        d, dtype = d.view(torch.int16), "bfloat16"
    try:
        array = d.numpy()
    except (TypeError, RuntimeError):  # e.g. a conjugate or negative bit is set
        return _torch_reductions.reduce_tensor(t)
    return _rebuild, (array, dtype, t.requires_grad)


def install() -> None:
    """Pickle plain CPU tensors by value in every multiprocessing transfer from now on."""
    ForkingPickler.register(torch.Tensor, _reduce)
