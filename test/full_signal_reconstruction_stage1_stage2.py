"""Full-signal reconstruction through stage1 tokenizer, BERT, and stage1 decoder.

Pipeline:
    raw signal -> stage1 VQ tokenizer -> BERT over every token position
    -> BERT argmax token sequence -> stage1 codebook + CNN decoder -> signal

This differs from masked_reconstruction_stage1_stage2.py:
    - no random mask is applied
    - every output token is taken from BERT logits
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import BertForMaskedLM


TEST_DIR = Path(__file__).resolve().parent
if str(TEST_DIR) not in sys.path:
    sys.path.insert(0, str(TEST_DIR))

from masked_reconstruction_stage1_stage2 import (
    BWAV_VOCAB_OFFSET,
    build_stage1_model,
    decode_codebook_ids,
    default_plot_path,
    normalize_signal_array,
    save_signal_comparison_plot,
    tokenize_signal,
)


def run_full_bert_reconstruction(
    bert: BertForMaskedLM,
    codebook_ids: np.ndarray,
    *,
    device: torch.device,
    codebook_size: int,
    max_length: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run BERT on all token positions and return predicted codebook ids."""

    predicted_codebook_windows: list[np.ndarray] = []
    input_vocab_windows: list[np.ndarray] = []
    predicted_vocab_windows: list[np.ndarray] = []

    for start in range(0, len(codebook_ids), max_length):
        window = codebook_ids[start : start + max_length]
        input_ids = torch.from_numpy(window + BWAV_VOCAB_OFFSET).long().unsqueeze(0).to(device)
        attention_mask = torch.ones_like(input_ids)

        with torch.no_grad():
            logits = bert(input_ids=input_ids, attention_mask=attention_mask).logits

        # Force predictions to be valid stage1 waveform tokens only.
        logits[..., :BWAV_VOCAB_OFFSET] = -float("inf")
        logits[..., BWAV_VOCAB_OFFSET + codebook_size :] = -float("inf")
        predicted_vocab_ids = logits.argmax(dim=-1)
        predicted_codebook_ids = predicted_vocab_ids.squeeze(0).detach().cpu().numpy() - BWAV_VOCAB_OFFSET

        predicted_codebook_windows.append(predicted_codebook_ids.astype(np.int64, copy=False))
        input_vocab_windows.append(input_ids.squeeze(0).detach().cpu().numpy().astype(np.int64, copy=False))
        predicted_vocab_windows.append(predicted_vocab_ids.squeeze(0).detach().cpu().numpy().astype(np.int64, copy=False))

    return (
        np.concatenate(predicted_codebook_windows, axis=0),
        np.concatenate(input_vocab_windows, axis=0),
        np.concatenate(predicted_vocab_windows, axis=0),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Full signal -> stage1 tokenizer -> BERT -> stage1 decoder.")
    parser.add_argument("--stage1-ckpt", required=True, help="Stage1 Accelerate checkpoint directory.")
    parser.add_argument("--stage2-bert", required=True, help="Stage2 BertForMaskedLM checkpoint directory.")
    parser.add_argument("--input-npy", required=True, help="Input .npy file containing one 1D signal.")
    parser.add_argument("--output-npz", required=True, help="Output .npz with tokens and reconstructed signals.")
    parser.add_argument("--output-plot", default=None, help="Output comparison image. Defaults to output-npz with .png.")
    parser.add_argument("--device", default=None, help="cpu, cuda, cuda:0, etc. Defaults to CUDA when available.")
    parser.add_argument("--max-length", type=int, default=None, help="BERT window length. Defaults to BERT max positions.")
    parser.add_argument("--token-batch-size", type=int, default=8000, help="Stage1 chunk token count.")
    parser.add_argument("--plot-start", type=int, default=0, help="Start sample index for the comparison figure.")
    parser.add_argument(
        "--plot-num-samples",
        type=int,
        default=5000,
        help="Number of samples to draw. Use <=0 to draw all remaining samples.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    signal = normalize_signal_array(np.load(args.input_npy))
    stage1 = build_stage1_model(args.stage1_ckpt, device)
    bert = BertForMaskedLM.from_pretrained(args.stage2_bert).to(device).eval()

    required_vocab_size = BWAV_VOCAB_OFFSET + int(stage1.codebook_size)
    if bert.config.vocab_size < required_vocab_size:
        raise ValueError(
            f"Stage2 BERT vocab_size={bert.config.vocab_size} is smaller than "
            f"129 + stage1 codebook_size={required_vocab_size}."
        )
    max_length = int(args.max_length or bert.config.max_position_embeddings)

    codebook_ids = tokenize_signal(
        stage1,
        signal,
        device=device,
        token_batch_size=args.token_batch_size,
    )
    if codebook_ids.size == 0:
        raise RuntimeError("Stage1 produced no tokens. Check signal length and checkpoint configuration.")

    predicted_codebook_ids, input_vocab_ids, predicted_vocab_ids = run_full_bert_reconstruction(
        bert,
        codebook_ids,
        device=device,
        codebook_size=int(stage1.codebook_size),
        max_length=max_length,
    )

    baseline_signal = decode_codebook_ids(stage1, codebook_ids, target_signal_len=len(signal), device=device)
    bert_reconstructed_signal = decode_codebook_ids(
        stage1,
        predicted_codebook_ids,
        target_signal_len=len(signal),
        device=device,
    )

    token_accuracy = float((predicted_codebook_ids == codebook_ids).mean())
    stage1_baseline_mse = float(np.mean((baseline_signal - signal) ** 2))
    bert_signal_mse = float(np.mean((bert_reconstructed_signal - signal) ** 2))

    np.savez_compressed(
        args.output_npz,
        original_signal=signal,
        baseline_stage1_signal=baseline_signal,
        bert_reconstructed_signal=bert_reconstructed_signal,
        original_codebook_ids=codebook_ids,
        predicted_codebook_ids=predicted_codebook_ids,
        input_bert_vocab_ids=input_vocab_ids,
        predicted_bert_vocab_ids=predicted_vocab_ids,
        token_accuracy=np.asarray(token_accuracy, dtype=np.float32),
        stage1_baseline_mse=np.asarray(stage1_baseline_mse, dtype=np.float32),
        bert_signal_mse=np.asarray(bert_signal_mse, dtype=np.float32),
    )

    output_plot = args.output_plot or default_plot_path(args.output_npz)
    output_plot = save_signal_comparison_plot(
        original_signal=signal,
        reconstructed_signal=bert_reconstructed_signal,
        baseline_signal=baseline_signal,
        output_path=output_plot,
        title="Full-signal BERT reconstruction",
        plot_start=args.plot_start,
        plot_num_samples=args.plot_num_samples,
    )

    print(f"Saved reconstruction artifact: {os.path.abspath(args.output_npz)}")
    print(f"Saved comparison plot: {os.path.abspath(output_plot)}")
    print(f"tokens={len(codebook_ids)}, full_token_acc={token_accuracy:.6f}")
    print(f"stage1_baseline_mse={stage1_baseline_mse:.6f}")
    print(f"bert_signal_mse={bert_signal_mse:.6f}")


if __name__ == "__main__":
    main()
