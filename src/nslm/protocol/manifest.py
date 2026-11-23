"""Capability manifest：分清「訓練時有什麼」「部署允許什麼」「這次請求開什麼」。

三層判定（任何一層不成立就明確報錯，不默默忽略）：
    trained（權重真的學過）  ⊇  deployment（營運設定允許）  ⊇  request（本次請求）
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from .special_tokens import CONTROL_TOKENS, PROTOCOL_VERSION, TOKEN_TO_ID


class CapabilityError(ValueError):
    def __init__(self, code: str, capability: str, detail: str = ""):
        self.code, self.capability, self.detail = code, capability, detail
        super().__init__(f"{code}: {capability}{(' — ' + detail) if detail else ''}")


@dataclass
class TrainedCapabilities:
    chat: bool = True
    thinking: bool = False
    actions: bool = False
    tools: bool = False  # nslm-chat/1.1：工具呼叫（含記憶庫 mem_search／mem_save）
    # 2026-11-23：訓練資料的 [模式] 有「推理強度」那一行（自適應思考）。舊模型是 False：執行端就不渲染那一行（和訓練時一致）
    think_effort: bool = False
    modalities: List[str] = field(default_factory=lambda: ["text"])
    languages: Dict[str, str] = field(default_factory=lambda: {"zh-Hant-TW": "primary"})
    actions_schema_version: Optional[str] = None


@dataclass
class DeploymentPolicy:
    thinking: bool = False
    actions: bool = False
    tools: bool = False
    # 思考的硬上限（安全網，不是長度目標）：65536 上下文的 1/16。思考要多長由模型依推理強度與題目自己決定（2026-11-23 使用者）
    max_think_tokens: int = 4096
    max_action_tokens: int = 32
    max_context: int = 2048


@dataclass
class CapabilityManifest:
    model_id: str
    variant: str  # chat_only / chat_thinking / chat_actions / chat_thinking_actions
    trained: TrainedCapabilities
    protocol_version: str = PROTOCOL_VERSION
    tokenizer_sha256: str = ""
    special_token_ids: Dict[str, int] = field(default_factory=lambda: dict(TOKEN_TO_ID))
    limits: Dict[str, int] = field(default_factory=lambda: {"max_context": 2048})

    @staticmethod
    def variant_of(thinking: bool, actions: bool) -> str:
        return {(False, False): "chat_only", (True, False): "chat_thinking",
                (False, True): "chat_actions", (True, True): "chat_thinking_actions"}[(thinking, actions)]

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)

    @classmethod
    def from_json(cls, text: str) -> "CapabilityManifest":
        d = json.loads(text)
        d["trained"] = TrainedCapabilities(**d["trained"])
        return cls(**d)


@dataclass
class EffectiveModes:
    thinking: bool
    actions: bool
    max_think_tokens: int
    tools: bool = False


def resolve_request(manifest: CapabilityManifest, policy: DeploymentPolicy, enable_thinking: bool = False,
                    enable_actions: bool = False, modalities: Optional[List[str]] = None,
                    tools: Optional[list] = None, protocol_version: Optional[str] = None) -> EffectiveModes:
    if protocol_version and protocol_version.split(".")[0] != manifest.protocol_version.split(".")[0]:
        raise CapabilityError("protocol_mismatch", "protocol", f"request {protocol_version} vs model {manifest.protocol_version}")
    for name, wanted, trained, allowed in (
        ("thinking", enable_thinking, manifest.trained.thinking, policy.thinking),
        ("actions", enable_actions, manifest.trained.actions, policy.actions),
        ("tools", bool(tools), manifest.trained.tools, policy.tools),
    ):
        if wanted and not trained:
            raise CapabilityError("unsupported_capability", name, "此模型權重未訓練此能力")
        if wanted and not allowed:
            raise CapabilityError("disabled_by_policy", name, "此部署未開放此能力")
    for m in modalities or []:
        if m not in manifest.trained.modalities:
            raise CapabilityError("unsupported_modality", m)
    return EffectiveModes(enable_thinking, enable_actions, policy.max_think_tokens, bool(tools))


def verify_tokenizer(manifest: CapabilityManifest, tokenizer) -> List[str]:
    """回傳不一致清單（空清單 = 一致）。檢查控制 token ID、canonical 規劃與 tokenizer 雜湊。"""
    problems: List[str] = []
    for tok, want in manifest.special_token_ids.items():
        got = tokenizer.convert_tokens_to_ids(tok)
        if got != want:
            problems.append(f"{tok}: tokenizer={got} manifest={want}")
        if TOKEN_TO_ID.get(tok) != want:
            problems.append(f"{tok}: manifest={want} 與協定 canonical={TOKEN_TO_ID.get(tok)} 不同")
    for i, tok in enumerate(CONTROL_TOKENS):
        if tok not in manifest.special_token_ids:
            problems.append(f"manifest 缺少 {tok}（id {i}）")
    if manifest.tokenizer_sha256 and hasattr(tokenizer, "backend_tokenizer"):
        digest = hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode("utf-8")).hexdigest()
        if digest != manifest.tokenizer_sha256:
            problems.append(f"tokenizer sha256 {digest[:12]} != manifest {manifest.tokenizer_sha256[:12]}")
    return problems


def write_manifest(manifest: CapabilityManifest, out_dir: Path) -> Path:
    path = Path(out_dir) / "capability_manifest.json"
    path.write_text(manifest.to_json(), encoding="utf-8")
    return path
