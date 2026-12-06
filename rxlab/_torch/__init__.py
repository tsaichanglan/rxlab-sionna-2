# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""The PyTorch / Sionna 2.2 implementation of the receivers rxlab runs.

A file-by-file port of ``rxlab/_tf`` of the TF repo (itself a copy of
``legacy/mdx_alan/utils``): same classes, arguments and op order, so each file
can be reviewed against its TF original. See
docs/sionna2-migration-plan.md for the API mapping.

Submodules are imported lazily (``from rxlab._torch.parameters import
Parameters``) so that importing the package stays cheap.
"""

from . import paths  # noqa: F401
