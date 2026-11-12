# SPDX-License-Identifier: GPL-3.0-only
"""SmaugLab's nnU-Net trainer, where nnU-Net's trainer lookup can find it.

nnU-Net resolves a trainer by class name in its own package, then in the folders
listed in ``nnUNet_extTrainer``, importing each module there. When SmaugLab (the
optional ``[smauglab]`` extra) is installed, the stack adds this folder to that
variable (``medmcp_nnunet.tools._proc.child_env``), so ``-tr nnUNetTrainerDAExtGPU``
works for training and for predicting with a model trained that way.

This module only re-exports SmaugLab's class. Because it imports SmaugLab, which
is licensed GPL-3.0, this file is too; the rest of medmcp-nnunet does not
import it.
"""

from smauglab.trainers.nnUNetTrainerDAExt import nnUNetTrainerDAExtGPU

__all__ = ["nnUNetTrainerDAExtGPU"]
