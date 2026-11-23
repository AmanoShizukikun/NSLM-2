"""測試共用：建一個極小的 BBPE tokenizer（控制 token 固定在 ID 0–63），不依賴下載或大型資料，也不需要 pytest。"""

import functools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers  # noqa: E402
from transformers import PreTrainedTokenizerFast  # noqa: E402

from nslm.protocol import CONTROL_TOKENS, build_chat_template  # noqa: E402

QWEN2_REGEX = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*"
               r"|\s*[\r\n]+|\s+(?!\S)|\s+")
CORPUS = [
    "你好，我是你的陪伴角色。今天過得怎麼樣？", "我坐下囉。好喔，我們來聊天吧！", "主人，早安～",
    "[角色]\n名稱：\n自稱：\n稱呼使用者：\n語氣：\n背景：\n[使用者]\n暱稱：\n[模式]\n思考：開\n動作：關\n[可用動作]\n",
    "sit(target=chair_1) wave() pick_up(target=cup_2) none", "system user assistant memory event scene",
    "The quick brown fox jumps over the lazy dog.", "椅子 杯子 拿 坐 看 想一下 使用者 好像 有點 累",
] * 20


@functools.lru_cache(maxsize=None)
def build_tokenizer(trained_thinking=True, trained_actions=True, modalities=("text",), trained_tools=True):
    tok = Tokenizer(models.BPE())
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(QWEN2_REGEX), behavior="isolated", invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=600, special_tokens=CONTROL_TOKENS,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tok.train_from_iterator(CORPUS, trainer=trainer)
    hf = PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<|pad|>", eos_token="<|im_end|>",
                                 additional_special_tokens=CONTROL_TOKENS[1:])
    hf.chat_template = build_chat_template(trained_thinking, trained_actions, modalities, trained_tools)
    return hf
