from functools import lru_cache
from pathlib import Path

from .device import SimDevice
from .fetch import WebFetch
from .kb import KnowledgeBase
from .memfiles import MemoryFiles
from .tools import default_registry
from .web import WebSearch


TOOLS = ("web_search", "web_fetch", "kb_search", "calc", "current_time", "mem_write", "mem_read", "mem_edit",
         "mem_delete", "remind_add", "remind_list", "remind_cancel", "device_status", "volume_set", "flashlight_set")


@lru_cache(maxsize=1)
def specs():
    registry = default_registry(device=SimDevice(), kb=KnowledgeBase(), web=WebSearch(), fetch=WebFetch(),
                                memfiles=MemoryFiles(Path(".")))
    return {spec.name: spec for spec in registry.exposed(TOOLS, 4)}


def capabilities():
    return {"tool_protocol": 4, "tools": list(TOOLS), "tool_think": True}
