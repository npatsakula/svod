"""Generate GigaAM parity goldens from the upstream implementation.

Produces, under the GigaAM data dir (`SVOD_GIGAAM` or `data/gigaam` at the repo
root), `golden_<model>_<tag>.safetensors` with a `.json` sidecar of the same
stem. `<tag>` is `f32cpu` or `f16cuda`: the encoder in f32 on the CPU, or
upstream's own f16 path (the encoder halved, an fp16 autocast around it, heads
and language conditioning in f32) on a CUDA device.

The reference is the `modeling_gigaam.py` the checkpoint ships on the Hub, built
directly (`GigaAMDualASR` + the safetensors state dict): `transformers`'
`from_pretrained` breaks on this model under 5.x, which is why upstream pins
`transformers<5`. The module only has to be importable.

Tensors (batch 1; `T` mel frames, `E` the encoder width, `L` encoder frames):

  samples            (N,)        float32  the clip, 16 kHz mono: what `mel` was computed from
  mel                (1, 64, T)  float32  upstream's log-mel front end (`center=False`)
  frontend           (1, L, E)            the conv frontend's output, after its Linear
  stack<i>           (1, L/d, E*d)        stack `i`'s output (frames at its downsampling `d`)
  stack<i>_layer<j>  (1, L/d, dim)        a layer's output, with `--layers` only
  encoded            (1, E, L)            the encoder module's output: past the FiLM layers, before the late
                                           fusion, which the heads' outputs below are taken past
  log_probs_<h>      (1, L, V)   float32  CTC head `h` (`e2e`, `raw`)
  joint_enc_<h>      (1, L, J)   float32  RNN-T head `h`: the joint's encoder projection
  tokens_<h>         (K,)        int64    RNN-T head `h`: upstream's greedy tokens
  frames_<h>         (K,)        int64    RNN-T head `h`: the frame each token was emitted at

On `f16cuda` the encoder taps (`frontend` … `encoded`) are f16, as upstream
computed them; the heads always run in f32. For the Multilingual model the
encoder-side taps are computed once per `--languages` entry and keyed with a
`_<language>` suffix (`stack1_ru`, `encoded_auto`, …); `embedding_<language>`
holds each language vector. The sidecar carries the lengths, every tap's shape,
and the text each head decoded.

Usage:
    <python with torch, torchaudio, transformers, huggingface-hub, omegaconf, soundfile, sentencepiece> \\
        scripts/generate_gigaam_golden.py                       # v4-rnnt, f32, CPU
    ... scripts/generate_gigaam_golden.py --model v4-ctc --device cuda --dtype f16
    ... scripts/generate_gigaam_golden.py --model multilingual-v2 --languages auto ru en
    ... scripts/generate_gigaam_golden.py --layers               # with every layer's output
    ... scripts/generate_gigaam_golden.py --audio ../clip.wav --out-dir /tmp/golden

or, from this directory, `uv run --with torchaudio --with huggingface-hub --with
omegaconf --with soundfile --with sentencepiece scripts/generate_gigaam_golden.py`.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import omegaconf
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file, save_file

SAMPLE_RATE = 16000

# name -> (repo, the commit the parity tests pin, its language conditioning).
MODELS = {
    "v4-rnnt": ("ai-sage/GigaAM-v4", "9fe3ebf50c9e0cce5eed60d546938632238b6a96", False),
    "v4-ctc": ("ai-sage/GigaAM-v4", "5b81216afa29c8b5a1a3e64c424c8416e18c1e5b", False),
    "multilingual-v2": ("ai-sage/GigaAM-Multilingual-v2", "c21483b5e185ff32f6fb2e2c801f92f4e7fbfee8", True),
}
BASE_FILES = ("model.safetensors", "modeling_gigaam.py")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=sorted(MODELS), default="v4-rnnt")
    parser.add_argument("--audio", default=None, help="clip to transcribe (any format ffmpeg decodes); default ../audio_1_short.wav")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=("f32", "f16"), default="f32", help="the encoder's; f16 needs cuda")
    parser.add_argument("--languages", nargs="*", default=None, help="language tags for the Multilingual model")
    parser.add_argument("--layers", action="store_true", help="add every layer's output")
    parser.add_argument("--out-dir", default=None)
    return parser.parse_args()


def load_audio(path: Path) -> torch.Tensor:
    cmd = [
        "ffmpeg", "-nostdin", "-i", str(path), "-f", "f32le", "-ac", "1", "-acodec", "pcm_f32le", "-ar", str(SAMPLE_RATE), "-",
    ]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return torch.frombuffer(bytearray(raw), dtype=torch.float32)


def snapshot(repo: str, revision: str) -> Path:
    """Fetch the base files and only the tokenizers declared by this config."""
    config_path = Path(hf_hub_download(repo, "config.json", revision=revision))
    snap = config_path.parent
    for filename in BASE_FILES:
        hf_hub_download(repo, filename, revision=revision)
    cfg = json.loads(config_path.read_text())["cfg"]
    for decoding in cfg["decodings"].values():
        model_path = decoding.get("model_path")
        if model_path:
            hf_hub_download(repo, Path(model_path).name, revision=revision)
    return snap


def load_module(snap: Path):
    spec = importlib.util.spec_from_file_location("modeling_gigaam", snap / "modeling_gigaam.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["modeling_gigaam"] = module
    spec.loader.exec_module(module)
    return module


def build(snap: Path, device: str, dtype: torch.dtype):
    """`GigaAMDualASR` with the snapshot's weights, as upstream loads it on `device`."""
    module = load_module(snap)
    cfg = omegaconf.OmegaConf.create(json.loads((snap / "config.json").read_text())["cfg"])
    for decoding in cfg.decodings.values():
        if decoding.get("model_path"):
            decoding.model_path = str(snap / Path(decoding.model_path).name)
    model = module.GigaAMDualASR(cfg)
    state = {
        key[len("model.") :]: value
        for key, value in load_file(str(snap / "model.safetensors")).items()
        if key.startswith("model.") and not key.startswith("model.preprocessor.")
    }
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert not unexpected, unexpected[:5]
    assert not [key for key in missing if "preprocessor" not in key], missing[:5]
    model.eval().to(device)
    # Upstream halves the encoder alone; the heads, the front end and the language conditioning stay f32.
    if device != "cpu":
        model.encoder.to(dtype=dtype)
    return model


def tap(module, name: str, into: dict):
    """Remember `module`'s first tensor output under `name` whenever it runs."""
    def hook(_module, _inputs, output):
        first = output[0] if isinstance(output, (tuple, list)) else output
        if torch.is_tensor(first):
            into[name] = first.detach().to("cpu", copy=True)
    return module.register_forward_hook(hook)


def encoder_taps(model, layers: bool, into: dict) -> list:
    """Hooks on the frontend, every stack (every layer with `layers`) and the encoder's output."""
    encoder = model.encoder
    handles = [tap(encoder.encoder_embed, "frontend", into), tap(encoder, "encoded", into)]
    for s, stack in enumerate(encoder.encoder.encoders):
        handles.append(tap(stack, f"stack{s}", into))
        if layers:
            handles += [tap(layer, f"stack{s}_layer{l}", into) for l, layer in enumerate(stack.layers)]
    return handles


def run(model, wav: torch.Tensor, device: str, language: str | None, layers: bool) -> tuple[dict, tuple[int, int]]:
    """One forward: the taps it produced, and the encoder's output and length."""
    taps: dict = {}
    handles = encoder_taps(model, layers, taps)
    if language is not None:
        handles.append(tap(model.language_embedding, "embedding", taps))
    try:
        with torch.inference_mode():
            encoded, lengths = model(wav[None].to(device), torch.tensor([wav.numel()], device=device), language=language)
    finally:
        for handle in handles:
            handle.remove()
    return taps, (encoded, int(lengths[0]))


def decode(model, encoded: torch.Tensor, length: int, suffix: str, tensors: dict, heads: dict) -> None:
    """Each head's output and text over the encoder's f32 output."""
    encoded = encoded.float()
    with torch.inference_mode():
        for name, head in model.heads.items():
            if hasattr(head, "decoder_layers"):
                tensors[f"log_probs_{name}{suffix}"] = head(encoded)[0].cpu()
            else:
                tensors[f"joint_enc_{name}{suffix}"] = head.joint.enc(encoded.transpose(1, 2))[0].cpu()
            text, tokens, frames = model.decodings[name].decode(head, encoded, torch.tensor([length]))[0]
            heads[name + suffix] = {"text": text, "tokens": len(tokens)}
            for what, values in (("tokens", tokens), ("frames", frames)):
                if values:
                    tensors[f"{what}_{name}{suffix}"] = torch.tensor(values, dtype=torch.int64)


def main() -> None:
    args = parse_args()
    repo, pinned, multilingual = MODELS[args.model]
    dtype = torch.float16 if args.dtype == "f16" else torch.float32
    if dtype == torch.float16 and args.device == "cpu":
        sys.exit("f16 needs --device cuda: upstream halves the encoder on CUDA only")
    languages = (args.languages or ["auto"]) if multilingual else []
    if languages and not multilingual:
        sys.exit(f"{args.model} has no language conditioning")
    audio = Path(args.audio or Path(__file__).resolve().parents[2] / "audio_1_short.wav")
    out_dir = Path(args.out_dir or os.environ.get("SVOD_GIGAAM") or Path(__file__).resolve().parents[2] / "data" / "gigaam")
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / f"golden_{args.model.replace('-', '_')}_{args.dtype}{args.device}"

    snap = snapshot(repo, pinned)
    model = build(snap, args.device, dtype)
    wav = load_audio(audio)
    tensors: dict = {"samples": wav}
    heads: dict = {}
    with torch.inference_mode():
        features, feature_lengths = model.preprocessor(wav[None].to(args.device), torch.tensor([wav.numel()], device=args.device))
    tensors["mel"] = features.cpu()
    mel_frames = int(feature_lengths[0])

    for language in languages or [None]:
        suffix = f"_{language}" if language is not None else ""
        taps, (encoded, length) = run(model, wav, args.device, language, args.layers)
        # The frontend runs before any language conditioning: language-independent, stored once.
        tensors.update({key + ("" if key == "frontend" else suffix): value for key, value in taps.items()})
        decode(model, encoded, length, suffix, tensors, heads)

    save_file({key: value.contiguous() for key, value in tensors.items()}, str(stem) + ".safetensors")
    sidecar = {
        "repo": repo,
        "revision": pinned,
        "device": args.device,
        "dtype": args.dtype,
        "torch": torch.__version__,
        "audio": audio.name,
        "samples": wav.numel(),
        "sample_rate": SAMPLE_RATE,
        "mel_frames": mel_frames,
        "languages": languages,
        "heads": heads,
        "shapes": {key: list(value.shape) for key, value in tensors.items()},
    }
    Path(str(stem) + ".json").write_text(json.dumps(sidecar, indent=1, ensure_ascii=False) + "\n")
    print(f"{stem}.safetensors: {len(tensors)} tensors, {mel_frames} mel frames")
    for name, head in heads.items():
        print(f"  [{name}] {head['text']}")


if __name__ == "__main__":
    main()
