"""Generate the Qwen3-TTS golden fixtures for the parity tests.

Runs the reference (`qwen_tts` 0.1.1, HuggingFace `transformers`) and writes
under the Qwen3-TTS data dir (`SVOD_QWEN3_TTS` env var or `data/qwen3_tts`
relative to the workspace root). `--sections tokenizer` needs no model weights or GPU.

tokenizer.json
  texts / ids          ordinary encodings (no special tokens) of a mixed Chinese /
                       English / punctuation corpus, ~5000 strings
  prompts / instructs  `<|im_start|>assistant\\n{text}<|im_end|>\\n<|im_start|>assistant\\n`
                       and `<|im_start|>user\\n{text}<|im_end|>\\n` ids, special
                       tokens included
  im_start, im_end, assistant, newline, text_ids_a, text_ids_b, instruct_ids_b
                       the pieces of the prompts below

decoder.safetensors      (speech tokenizer decoder, f32 on the CPU)
  codes                 [16, T] int64   talker codes of a sampled generation, T = --long-frames
  wav_short             [137*1920] f32  `decoder.forward(codes[:, :137])`
  wav_long_full         [T*1920]   f32  `decoder.forward(codes)` (no chunking)
  wav_long_chunked      [T*1920]   f32  `decoder.chunked_decode(codes)` (300 / 25), the
                                        reference `decode()` path
  wav_long_chunked_bf16 [T*1920]   f32  the same on CUDA in bf16 (upcast); the 16-bit
                                        yardstick. Needs a CUDA device

talker.safetensors      (talker, f32 on the CPU, greedy: `do_sample=False` and
                        `subtalker_dosample=False`); batch is 1, so it is dropped
                        from the stored shapes; tensors prefixed `b_` belong to
                        prompt B, the others to prompt A
  text_ids / b_text_ids / b_instruct_ids  the prompts' ids
  speaker / language   int64 scalar  codec ids fed as speaker / language (`-1` = none)
  input_embeds         [L, 2048] f32    the talker's prefill input
  attention_mask       [L] int64
  position_ids         [L] int64        `get_rope_index` of the reference
  logits               [L, 3072] f32    prefill logits
  past_hidden          [1, 2048] f32
  cache_k / cache_v    [28, 1, 8, L, 128] f32   K/V cache after the prefill (the
                                                reference's `[B, H, T, D]` layout)
  max_new_tokens       int64 scalar  the frame budget the chain ran under: a chain
                                     cut by it has `max_new_tokens - 1` frames
  codes                [S, 16] int64    the greedy talker codes (prompt A)
  step_code0           [S] int64        codebook-0 id fed to talker step s
  step_logits          [S, 3072] f32    logits of talker step s (code0[s+1] is sampled from them)
  step_past_hidden     [S, 1, 2048] f32
  step_argmax          [S] int64        argmax of `step_logits` after the reference's
                                       processors (penalty, suppression, min length)
  cache_k_final / cache_v_final  [28, 1, 8, L+S, 128] f32   after the last step
  sub_in_embeds        [S, 2, 2048] f32     sub-talker prefill input of frame s
  sub_step_codes       [S, 14] int64        ids fed to its 14 steps
  sub_logits           [S, 15, 2048] f32    last-row logits of its 15 forwards
  sub_cache_k / sub_cache_v  [S, 5, 1, 8, 2, 128] f32   its cache after the prefill
  wav                  [S*1920] f32         the speech tokenizer's `decode()` of `codes`

talker_bf16.safetensors prompt A and its greedy chain on CUDA in bf16 (upcast to
                        f32): the keys above, minus wav. Needs a CUDA device.

Usage (an environment with `qwen_tts`, `torch` and `transformers`, e.g. the
`chinese-tts` project's venv):
    python scripts/generate_qwen3_tts_golden.py [--sections tokenizer,decoder,talker,gpu]
    python scripts/generate_qwen3_tts_golden.py --steps 48 --long-frames 700
"""

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import safetensors.numpy as st
import torch
from transformers.utils import cached_file

from qwen_tts import Qwen3TTSModel, Qwen3TTSTokenizer
from qwen_tts.core.models import Qwen3TTSForConditionalGeneration, Qwen3TTSProcessor

REPO = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"

TEXT_A = "我叫通义千问，是阿里云的开源大模型。很高兴认识你，今天天气不错，我们一起去公园散步吧。"
SPEAKER_A = "Serena"
LANGUAGE_A = "Auto"
TEXT_B = "晚安，好梦。"
SPEAKER_B = "Ryan"
LANGUAGE_B = "Chinese"
INSTRUCT_B = "用温柔的语气说"

# Long enough that a sampled generation runs past 700 frames (56 s) before EOS.
TEXT_LONG = (
    "在很久很久以前，有一座被云雾环绕的小山村。村子里住着一位老爷爷，他每天清晨都会挑着水桶，"
    "沿着弯弯曲曲的石板路去山泉边打水。山泉的水清凉甘甜，老爷爷总是先喝上一口，再慢慢把水桶装满。"
    "回家的路上，他会经过一片竹林，风吹过的时候，竹叶沙沙作响，像是在跟他打招呼。"
    "村子里的孩子们最喜欢听老爷爷讲故事，每到傍晚，大家就围坐在大槐树下，听他讲那些关于山、关于云、"
    "关于远方城市的故事。有一天，一个从城里来的年轻人路过村子，他被这里的风景迷住了，决定住下来。"
    "他教孩子们读书写字，孩子们教他辨认山里的野果和草药。慢慢地，村子里有了小学堂，有了图书馆，"
    "也有了第一条通往外界的公路。老爷爷常常说，山还是那座山，水还是那道水，可日子却一天比一天好。"
    "夕阳西下，炊烟袅袅升起，整个村子都沐浴在金色的余晖里，安静而美好。"
)

CORPUS_POOL = "我叫通义千问是阿里云的开源大模型 HelloWorld 0123456789 .,!?'\"()[]{}# \n\t你好世界测试语音合成—…“”"
CURATED = [
    "我叫通义千问，是阿里云的开源大模型。",
    "Hello, world! This is a test.",
    "The quick brown fox jumps over 123,456.78 lazy dogs' bones — isn't it? It's Bob's; they're I'll we've",
    "今天天气怎么样？我们去医院看看吧。",
    "混合中英文text with numbers 42 and symbols #$%&*()",
    "한국어 텍스트 テキスト 日本語",
    "    leading spaces and\n\nnewlines\t\ttabs",
    "emoji 😀🎉 test",
    "用温柔的语气说“晚安，好梦。”",
    "a   b", "a    b", "  x", "a       b", "#include <stdio.h>", "## heading", "#### ", "  \n",
    "a  \n  b", "      ", "\n\n\n", "a \n  b", "x      y", "#define A 1", "  a  b  ", "###", "   ",
    "assistant", "user", "\n", "", " ", "  ",
]


def load_processor(repo: str) -> Qwen3TTSProcessor:
    # Keep the canonical Qwen2 split for Hub and directory loads alike. The wrapper
    # forces fix_mistral_regex=True, which Transformers 4.57.3 applies only locally.
    processor = Qwen3TTSProcessor.from_pretrained(repo, fix_mistral_regex=False)
    assert processor.tokenizer("iPhone")["input_ids"] == [44740], "expected the Qwen2 pre-tokenizer"
    return processor


def load_model(repo: str, processor, device_map: str, dtype: torch.dtype) -> Qwen3TTSModel:
    model = Qwen3TTSForConditionalGeneration.from_pretrained(repo, device_map=device_map, dtype=dtype)
    return Qwen3TTSModel(model, processor, generate_defaults=model.generate_config)


def assistant_prompt(text: str) -> str:
    return f"<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n"


def instruct_prompt(text: str) -> str:
    return f"<|im_start|>user\n{text}<|im_end|>\n"


def talker_argmax(logits: np.ndarray, generated: list, vocab: int, eos: int) -> int:
    """Argmax of `logits` after the reference `generate()` processors: repetition
    penalty over the generated codebook-0 ids, the suppressed ids, EOS blocked
    while fewer than two codes were generated. Greedy decoding takes this argmax,
    so it must equal the reference's next code (`check_greedy` asserts it)."""
    out = logits.astype(np.float64).copy()
    for token in set(generated):
        out[token] = out[token] / 1.05 if out[token] > 0 else out[token] * 1.05
    for token in range(vocab - 1024, vocab):
        if token != eos:
            out[token] = -np.inf
    if len(generated) < 2:
        out[eos] = -np.inf
    return int(out.argmax())


class Capture:
    """Forward hooks recording the talker's prefill and steps and, inside each
    step, the sub-talker's prefill and steps. Calls are classified by the
    models' own criterion: `inputs_embeds` longer than one is a prefill."""

    def __init__(self, talker):
        self.data = {}
        self.frame = None
        self.handles = [
            talker.register_forward_pre_hook(self.talker_pre, with_kwargs=True),
            talker.register_forward_hook(self.talker_post, with_kwargs=True),
            talker.code_predictor.register_forward_pre_hook(self.sub_pre, with_kwargs=True),
            talker.code_predictor.register_forward_hook(self.sub_post, with_kwargs=True),
        ]

    def remove(self):
        for handle in self.handles:
            handle.remove()

    @staticmethod
    def prefill(kwargs):
        embeds = kwargs.get("inputs_embeds")
        return embeds is not None and embeds.shape[1] > 1

    @staticmethod
    def stack(cache):
        return (torch.stack([layer.keys for layer in cache.layers]).float().cpu().numpy(),
                torch.stack([layer.values for layer in cache.layers]).float().cpu().numpy())

    def talker_pre(self, module, args, kwargs):
        if self.prefill(kwargs):
            mask = kwargs["attention_mask"]
            positions = (mask.cumsum(-1) - 1).masked_fill(mask == 0, 1)
            self.data.update(input_embeds=kwargs["inputs_embeds"][0].float().cpu().numpy(),
                             attention_mask=mask.cpu().numpy(), position_ids=positions.cpu().numpy())
            self.frame = None
        else:
            self.frame = {"step_code0": int(kwargs["input_ids"][0, 0]), "sub_step_codes": [], "sub_logits": []}
            self.data.setdefault("frames", []).append(self.frame)

    def talker_post(self, module, args, kwargs, output):
        if self.frame is None:
            k, v = self.stack(output.past_key_values)
            self.data.update(logits=output.logits[0].float().cpu().numpy(),
                             past_hidden=output.past_hidden[0].float().cpu().numpy(), cache_k=k, cache_v=v)
        else:
            # Only the last cache is exported. Copying every growing prefix is quadratic.
            self.data["final_cache"] = output.past_key_values
            self.frame.update(step_logits=output.logits[0, -1].float().cpu().numpy(),
                              step_past_hidden=output.past_hidden[0].float().cpu().numpy())

    def sub_pre(self, module, args, kwargs):
        if self.prefill(kwargs):
            self.frame["sub_in_embeds"] = kwargs["inputs_embeds"][0].float().cpu().numpy()
        else:
            self.frame["sub_step_codes"].append(int(kwargs["input_ids"][0, 0]))

    def sub_post(self, module, args, kwargs, output):
        self.frame["sub_logits"].append(output.logits[0, -1].float().cpu().numpy())
        if self.prefill(kwargs):
            self.frame["sub_cache"] = self.stack(output.past_key_values)


def run_prompt(model, text, speaker, language, instruct, steps):
    """The reference `generate()` of one prompt, greedy, under `Capture`."""
    wrapper = model
    talker_ids = wrapper._tokenize_texts([assistant_prompt(text)])
    instruct_ids = [wrapper._tokenize_texts([instruct_prompt(instruct)])[0]] if instruct else [None]
    capture = Capture(wrapper.model.talker)
    try:
        codes, _ = wrapper.model.generate(
            input_ids=talker_ids, instruct_ids=instruct_ids, languages=[language], speakers=[speaker],
            non_streaming_mode=True, do_sample=False, subtalker_dosample=False, max_new_tokens=steps,
        )
    finally:
        capture.remove()
    return capture.data, codes[0].cpu().numpy()


def flatten(data: dict, prefix: str = "") -> dict:
    out = {prefix + key: data[key] for key in ("input_embeds", "attention_mask", "position_ids", "logits",
                                               "past_hidden", "cache_k", "cache_v")}
    frames = data.get("frames", [])
    if frames:
        for key in ("step_code0", "sub_step_codes"):
            out[prefix + key] = np.array([f[key] for f in frames], dtype=np.int64)
        for key in ("step_logits", "step_past_hidden", "sub_in_embeds", "sub_logits"):
            out[prefix + key] = np.stack([f[key] for f in frames])
        out[prefix + "sub_cache_k"] = np.stack([f["sub_cache"][0] for f in frames])
        out[prefix + "sub_cache_v"] = np.stack([f["sub_cache"][1] for f in frames])
        # The caller may have trimmed terminal steps from the captured frames.
        length = len(data["input_embeds"]) + len(frames)
        k, v = Capture.stack(data["final_cache"])
        out[prefix + "cache_k_final"] = k[..., :length, :]
        out[prefix + "cache_v_final"] = v[..., :length, :]
    return out


def check_greedy(data: dict, codes: np.ndarray, vocab: int, eos: int) -> np.ndarray:
    """`step_argmax`: the reference's processors applied to each step's logits."""
    frames = data["frames"]
    first = talker_argmax(data["logits"][-1], [], vocab, eos)
    assert first == codes[0, 0], ("prefill", first, codes[0, 0])
    argmax = []
    for step, frame in enumerate(frames):
        nxt = talker_argmax(frame["step_logits"], list(codes[: step + 1, 0]), vocab, eos)
        if step + 1 < len(codes):
            assert nxt == codes[step + 1, 0], ("step", step, nxt, codes[step + 1, 0])
        argmax.append(nxt)
        sub = np.stack(frame["sub_logits"]).argmax(-1)
        assert (sub == codes[step, 1:]).all(), ("sub", step, sub, codes[step, 1:])
    return np.array(argmax, dtype=np.int64)


# ─── sections ──────────────────────────────────────────────────────────────


def section_tokenizer(tok, out_dir: Path, seed: int):
    rng = random.Random(seed)
    texts = CURATED + ["".join(rng.choice(CORPUS_POOL) for _ in range(rng.randint(1, 80))) for _ in range(5000)]
    prompt_texts = CURATED + ["".join(rng.choice(CORPUS_POOL) for _ in range(rng.randint(0, 40))) for _ in range(300)]
    data = {
        "texts": texts,
        "ids": [tok(t, add_special_tokens=False)["input_ids"] for t in texts],
        "prompts": [{"text": t, "ids": tok(assistant_prompt(t))["input_ids"]} for t in prompt_texts],
        "instructs": [{"text": t, "ids": tok(instruct_prompt(t))["input_ids"]} for t in prompt_texts],
        "pretokenizer_regex": str(tok.backend_tokenizer.pre_tokenizer),
        "im_start": tok.convert_tokens_to_ids("<|im_start|>"),
        "im_end": tok.convert_tokens_to_ids("<|im_end|>"),
        "assistant": tok("assistant", add_special_tokens=False)["input_ids"],
        "newline": tok("\n", add_special_tokens=False)["input_ids"],
        "text_ids_a": tok(assistant_prompt(TEXT_A))["input_ids"],
        "text_ids_b": tok(assistant_prompt(TEXT_B))["input_ids"],
        "instruct_ids_b": tok(instruct_prompt(INSTRUCT_B))["input_ids"],
    }
    (out_dir / "tokenizer.json").write_text(json.dumps(data, ensure_ascii=False))
    print(f"[tokenizer] {len(texts)} texts, {len(prompt_texts)} prompts -> {out_dir / 'tokenizer.json'}")
    print(f"[tokenizer] pre-tokenizer: {data['pretokenizer_regex'][:160]}")
    assert data["text_ids_a"][:3] == [data["im_start"], data["assistant"][0], data["newline"][0]], data["text_ids_a"][:3]
    assert data["text_ids_a"][-5:] == [data["im_end"], data["newline"][0], data["im_start"], data["assistant"][0],
                                       data["newline"][0]], data["text_ids_a"][-5:]


def section_decoder(model, out_dir: Path, speech_dir: str, long_frames: int, short_frames: int, seed: int):
    torch.manual_seed(seed)
    codes, _ = model.model.generate(
        input_ids=model._tokenize_texts([assistant_prompt(TEXT_LONG)]), instruct_ids=[None], languages=["Auto"],
        speakers=["Vivian"], non_streaming_mode=True, max_new_tokens=long_frames + 60,
    )
    codes = codes[0].cpu().numpy().T[:, :long_frames].astype(np.int64)  # [16, T]
    print(f"[decoder] {codes.shape[1]} frames of codes")

    def load(device, dtype):
        return Qwen3TTSTokenizer.from_pretrained(speech_dir, device_map=device, dtype=dtype)

    def decode(tok, codes_t, chunked):
        with torch.inference_mode():
            wav = tok.model.decoder.chunked_decode(codes_t) if chunked else tok.model.decoder(codes_t)
        return wav[0, 0].float().cpu().numpy()

    out = {"codes": codes}
    cpu = load("cpu", torch.float32)
    full = torch.from_numpy(codes).unsqueeze(0)
    out["wav_short"] = decode(cpu, full[:, :, :short_frames], chunked=False)
    out["wav_long_full"] = decode(cpu, full, chunked=False)
    out["wav_long_chunked"] = decode(cpu, full, chunked=True)
    reference, _ = cpu.decode([{"audio_codes": torch.from_numpy(codes.T)}])
    assert np.array_equal(reference[0], out["wav_long_chunked"]), "chunked_decode != decode()"
    del cpu
    if torch.cuda.is_available():
        cuda = load("cuda:0", torch.bfloat16)
        out["wav_long_chunked_bf16"] = decode(cuda, full.to("cuda:0"), chunked=True)
        del cuda
        torch.cuda.empty_cache()
    st.save_file({k: np.ascontiguousarray(v) for k, v in out.items()}, str(out_dir / "decoder.safetensors"))
    print(f"[decoder] -> {out_dir / 'decoder.safetensors'}", {k: v.shape for k, v in out.items()})


def section_talker(model, out_dir: Path, speech_dir: str, steps_budget: int, name: str):
    cfg = model.model.config.talker_config
    vocab, eos = cfg.vocab_size, cfg.codec_eos_token_id
    tok = model.processor.tokenizer

    data, codes = run_prompt(model, TEXT_A, SPEAKER_A, LANGUAGE_A, None, steps_budget)
    data["frames"] = data["frames"][: len(codes)]
    out = flatten(data)
    out["codes"] = codes
    out["max_new_tokens"] = np.array(steps_budget, dtype=np.int64)
    out["step_argmax"] = check_greedy(data, codes, vocab, eos)
    out["text_ids"] = np.array(tok(assistant_prompt(TEXT_A))["input_ids"], dtype=np.int64)
    out["speaker"] = np.array(cfg.spk_id[SPEAKER_A.lower()], dtype=np.int64)
    out["language"] = np.array(-1, dtype=np.int64)

    data_b, _ = run_prompt(model, TEXT_B, SPEAKER_B, LANGUAGE_B, INSTRUCT_B, steps=8)
    out.update(flatten(data_b, prefix="b_"))
    out["b_text_ids"] = np.array(tok(assistant_prompt(TEXT_B))["input_ids"], dtype=np.int64)
    out["b_instruct_ids"] = np.array(tok(instruct_prompt(INSTRUCT_B))["input_ids"], dtype=np.int64)
    out["b_speaker"] = np.array(cfg.spk_id[SPEAKER_B.lower()], dtype=np.int64)
    out["b_language"] = np.array(cfg.codec_language_id[LANGUAGE_B.lower()], dtype=np.int64)

    if name == "":
        speech = Qwen3TTSTokenizer.from_pretrained(speech_dir, device_map="cpu", dtype=torch.float32)
        wav, _ = speech.decode([{"audio_codes": torch.from_numpy(codes)}])
        out["wav"] = wav[0]
    st.save_file({k: np.ascontiguousarray(v) for k, v in out.items()}, str(out_dir / f"talker{name}.safetensors"))
    print(f"[talker{name}] {len(codes)} steps, L={out['input_embeds'].shape[1]} -> {out_dir / f'talker{name}.safetensors'}")
    for key in sorted(out):
        print(f"    {key}: {out[key].shape} {out[key].dtype}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", default=REPO)
    parser.add_argument("--out", default=os.environ.get("SVOD_QWEN3_TTS", str(Path(__file__).parent.parent.parent / "data/qwen3_tts")))
    parser.add_argument("--sections", default="tokenizer,decoder,talker,gpu")
    parser.add_argument("--steps", type=int, default=200, help="frame budget of the captured greedy chain")
    parser.add_argument("--long-frames", type=int, default=700, help="frames of the decoder fixture's codes")
    parser.add_argument("--short-frames", type=int, default=137)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    sections = set(filter(None, args.sections.split(",")))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    processor = load_processor(args.repo)
    if "tokenizer" in sections:
        section_tokenizer(processor.tokenizer, out_dir, args.seed)
    if not sections & {"decoder", "gpu", "talker"}:
        return

    speech_dir = os.path.dirname(cached_file(args.repo, "speech_tokenizer/config.json"))
    if sections & {"decoder", "gpu"}:
        if not torch.cuda.is_available():
            raise SystemExit("the decoder/gpu sections need a CUDA device (the bf16 reference)")
        gpu_model = load_model(args.repo, processor, device_map="cuda:0", dtype=torch.bfloat16)
        if "decoder" in sections:
            section_decoder(gpu_model, out_dir, speech_dir, args.long_frames, args.short_frames, args.seed)
        if "gpu" in sections:
            section_talker(gpu_model, out_dir, speech_dir, args.steps, name="_bf16")
        del gpu_model
        torch.cuda.empty_cache()
    if "talker" in sections:
        cpu_model = load_model(args.repo, processor, device_map="cpu", dtype=torch.float32)
        section_talker(cpu_model, out_dir, speech_dir, args.steps, name="")
    print("[done]")


if __name__ == "__main__":
    main()
