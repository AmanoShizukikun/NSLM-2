"""NS（長門櫻）架構。註冊到 transformers 的 Auto 類別後，可用 AutoModelForCausalLM 載入。"""

from transformers import AutoConfig, AutoModelForCausalLM

from .configuration_ns import NSConfig, engram_moduli  # noqa: F401
from .modeling_ns import NSForCausalLM, NSModel, count_parameters  # noqa: F401

AutoConfig.register("nslm", NSConfig, exist_ok=True)
AutoModelForCausalLM.register(NSConfig, NSForCausalLM, exist_ok=True)
