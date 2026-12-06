from transformers import AutoConfig, AutoModelForCausalLM

from .configuration_ns import NSConfig, engram_moduli
from .modeling_ns import NSForCausalLM, NSModel, count_parameters

AutoConfig.register("nslm", NSConfig, exist_ok=True)
AutoModelForCausalLM.register(NSConfig, NSForCausalLM, exist_ok=True)
