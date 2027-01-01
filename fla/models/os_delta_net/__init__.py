# Copyright (c) 2023-2027, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

from fla.models.os_delta_net.configuration_os_delta_net import OSDNConfig
from fla.models.os_delta_net.modeling_os_delta_net import OSDNForCausalLM, OSDNModel

AutoConfig.register(OSDNConfig.model_type, OSDNConfig, exist_ok=True)
AutoModel.register(OSDNConfig, OSDNModel, exist_ok=True)
AutoModelForCausalLM.register(OSDNConfig, OSDNForCausalLM, exist_ok=True)

__all__ = ['OSDNConfig', 'OSDNForCausalLM', 'OSDNModel']
