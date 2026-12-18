# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# Import modules to ensure configs are registered with DiscriminatedModel
from . import bendr as _bendr
from . import common as _common
from . import conformer as _conformer
from . import conv_transformer as _conv_transformer
from . import diffusion_prior as _diffusion_prior
from . import fmri_mlp as _fmri_mlp
from . import freqbandnet as _freqbandnet
from . import green as _green
from . import labram as _labram
from . import linear as _linear
from . import luna as _luna
from . import preprocessor as _preprocessor
from . import reve as _reve
from . import simpleconv as _simpleconv
from . import simplerconv as _simplerconv
from . import sit as _sit
from . import transformer as _transformer
from .base import BaseModelConfig as BaseModelConfig
from .simpleconv import SimpleConvTimeAgg as SimpleConvTimeAgg
