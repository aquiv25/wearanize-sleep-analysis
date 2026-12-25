"""Reproduce one frozen UBM Small EEG embedding from the attached Wearanize+ file.

From an empty Python 3.12 conda environment on Linux x86_64:
    python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0
    python -m pip install universal-brain==0.1.1 mne==1.13.2
    python run_ubm_small.py sub-010_task-sleep_eeg.edf --out result

Use --checkpoint DIR to load a local copy of config.json and model.safetensors.
The processor uses the continuous single EEG channel as filter and scaler
context. Only epoch 0 is encoded. PSG codes never enter the processor.
"""
import argparse
import hashlib
import json
import platform
import shutil
import sys
import time
from importlib.metadata import version
from pathlib import Path

import mne
import numpy as np
import torch
from universal_brain import load_encoder, load_processor

REPO = "facebook/universal-brain-small"
REV = "90f6896c6c56d9d16cb2cfd56fc1cf49bdf2c872"
SHA256 = {
    "model.safetensors": "ad0119b9829333d20a0f6679ffac7dc887fb1924359e020f0d91031762672351",
    "config.json": "58dcf746269195ad181af1ae387fb6576a8205ff67982d54a1454dd8cd67a100",
}
EDF_DIGEST = "84a01e6d3e26132237e2f74e6fb51ab58c5005ef5529e7b940a0f500a8b0f965"
CHANNEL = "Zmax_EEGL"
MONTAGE = "colin27_1020"
SCORES = ("PSG_Manual_Scor1", "PSG_Manual_Scor2", "PSG_USleep_score")
STARTS = [0, 7, 15, 22]
DURATION = 8
STEM = "sub-010_Zmax-EEGL_epoch-0000_ubm-small"


def require(valid, message):
    if not valid:
        raise ValueError(message)


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def get_checkpoint(path):
    if path is None:
        from huggingface_hub import snapshot_download
        path = Path(snapshot_download(REPO, revision=REV, allow_patterns=list(SHA256)))
    for name, expected in SHA256.items():
        require(sha256(path / name) == expected, f"Wrong UBM Small revision or corrupt {name}")
    return path


def inspect_edf(path):
    """Read EDF+C metadata, native per-record timestamps and scores without upsampling."""
    require(sha256(path) == EDF_DIGEST, "This script is for the supplied sub-010 EDF only")
    with path.open("rb") as f:
        h = f.read(256)
        require(h[192:197] == b"EDF+C", "Expected continuous EDF+")
        offset, count, seconds, nch = map(int, (h[184:192], h[236:244], h[244:252], h[252:]))
        fields = [[f.read(w).decode("latin1").strip() for _ in range(nch)]
                  for w in (16, 80, 8, 8, 8, 8, 8, 80, 8, 32)]
        require(f.tell() == offset and seconds == 30, "Invalid header or record length")
    names, sensors, units = fields[:3]
    ns = list(map(int, fields[8]))
    width = sum(ns)
    require(path.stat().st_size == offset + 2 * count * width, "EDF size mismatch")
    records = np.memmap(path, mode="r", dtype="<i2", offset=offset, shape=(count, width))

    def data(i):
        first = sum(ns[:i])
        return records[:, first:first + ns[i]]

    def physical(i, digital):
        a, b, c, d = (float(fields[k][i]) for k in range(3, 7))
        return (digital.astype(np.float64) - c) * (b - a) / (d - c) + a

    idx = names.index(CHANNEL)
    require(ns[idx] == 7680 and units[idx] == "uV" and sensors[idx] == "EEG",
            "Unexpected EEG channel properties")
    annot = data(names.index("EDF Annotations"))
    times = np.array([float(r.tobytes().split(b"\x14", 1)[0]) for r in annot])
    require(np.array_equal(times, np.arange(count) * seconds), "Timing gap or displaced onset")
    codes = {}
    for name in SCORES:
        i = names.index(name)
        require(ns[i] == 1, f"{name} does not have one code per epoch")
        v = physical(i, data(i)[:, 0])
        require(np.allclose(v, np.rint(v), atol=1e-4), "Unexpected score format")
        codes[name] = int(round(v[0]))
    first_uv = physical(idx, data(idx)[0])
    require(np.isfinite(first_uv).all() and first_uv.std() > 0, "Bad EEG epoch")
    info = dict(file=path.name, sha256=EDF_DIGEST, format="EDF+C", channel=CHANNEL,
                available_zmax_eeg=[s for s in names if s.startswith("Zmax_EEG")],
                edf_signal_labels=names, units=units[idx], frequency_hz=ns[idx] / seconds,
                duration_s=count * seconds, samples_per_epoch=ns[idx], samples=count * ns[idx],
                epoch0_uv_std=float(first_uv.std()), epoch0_uv_range=[first_uv.min(), first_uv.max()])
    sync = dict(record_count=count, record_duration_s=seconds, onsets_verified=len(times),
                first_onset_s=float(times[0]), last_onset_s=float(times[-1]),
                max_abs_deviation_from_grid_s=float(np.max(abs(times - np.arange(count) * seconds))),
                labels_per_record_per_track=1, epoch0_codes=codes, psg_used_as_input=False,
                scope="EDF+C record-level alignment only. No independent device clock validation.")
    return info, sync, first_uv


def inputs_for_first_epoch(path, processor, info, first_uv):
    raw = mne.io.read_raw_edf(path, include=[CHANNEL], preload=False, verbose="ERROR")
    require(raw.ch_names == [CHANNEL] and raw.get_channel_types() == ["eeg"], "Unexpected picks")
    require(raw.info["sfreq"] == info["frequency_hz"] and raw.n_times == info["samples"],
            "EEG sampling grid differs from EDF header")
    np.testing.assert_allclose(raw.get_data(stop=len(first_uv), units="uV")[0], first_uv,
                               atol=1e-7, rtol=1e-7)
    # Hypnodyne specifies F7-Fpz for EEG Left. UBM requests only the active electrode.
    montage = mne.channels.make_standard_montage(MONTAGE)
    raw.rename_channels({CHANNEL: "F7"}).set_montage(montage, on_missing="raise")
    template = montage.get_positions()["ch_pos"]["F7"]
    spec = processor.neuro
    require(spec.frequency == 200 and list(spec.filter) == [0.1, 75.0]
            and list(spec.notch_filter) == [50, 60] and spec.scaler == "RobustScaler"
            and spec.clamp == 20 and spec.reference is None and spec.filter_method == "fir",
            "Unexpected EEG preprocessing")
    require(processor.positions.coord_frame == "mni" and not processor.positions.include_ref_eeg,
            "Unexpected electrode representation")
    before = time.perf_counter()
    inputs = processor(raw, starts=STARTS, duration=DURATION)
    elapsed = time.perf_counter() - before
    raw.close()
    x, pos = inputs["x"], inputs["channel_positions"]
    require(tuple(x.shape) == (4, 1, 1600) and tuple(pos.shape) == (4, 1, 3), "Bad input shapes")
    require(torch.isfinite(x).all() and x.abs().max() <= spec.clamp
            and (x.std(dim=-1) > 0).all(), "Invalid EEG input")
    require(torch.isfinite(pos).all() and (pos.norm(dim=-1) > 0).all(), "Missing position")
    # MNE colin27 coordinates are in the fsaverage MRI frame, in metres.
    np.testing.assert_allclose(pos.numpy(), np.broadcast_to(template, (4, 1, 3)), atol=1e-6, rtol=0)
    for a, b in ((0, 1), (2, 3)):
        torch.testing.assert_close(x[a, :, -200:], x[b, :, :200], atol=0, rtol=0)
    # NeuralSet 0.5.0 includes in-band harmonics before resampling 256 Hz EEG.
    # Report the frequencies only. All signal processing is inside processor().
    require(version("neuralset") == "0.5.0", "Unexpected NeuralSet release")
    prep = dict(frequency_hz=spec.frequency, bandpass_hz=list(spec.filter),
                notch_fundamentals_hz=list(spec.notch_filter),
                notch_applied_hz=[50, 60, 100, 120], filter_method=spec.filter_method,
                scaler=spec.scaler, clip_abs=spec.clamp, external_filtering=False,
                context="Continuous Zmax_EEGL recording only, processor called once",
                epoch_index_zero_based=0, epoch_interval_s=[0, 30], window_starts_s=STARTS,
                window_duration_s=DURATION, intervals_after_resampling_samples=[
                    [s * 200, (s + DURATION) * 200] for s in STARTS],
                one_second_overlaps_verified=True, processor_elapsed_s=elapsed,
                input_shape=list(x.shape), input_dtype=str(x.dtype), input_finite=True,
                position_shape=list(pos.shape), montage=MONTAGE, derivation="F7-Fpz",
                active_electrode="F7", coordinate_frame="MNI305", position_m=pos[0, 0].tolist(),
                source="MNE 10-20 template", individual_digitization=False,
                reference_electrode_supplied_as_input=False, position_verified=True)
    return inputs, prep


def encode(encoder, inputs):
    encoder.to("cpu").requires_grad_(False).eval()
    require(not encoder.training and not any(p.requires_grad for p in encoder.parameters()),
            "Encoder must be frozen and in eval mode")
    with torch.inference_mode():
        t = time.perf_counter_ns()
        tokens = encoder(**inputs)
        elapsed_ms = (time.perf_counter_ns() - t) / 1e6
        require(tuple(tokens.shape) == (4, 16, 384), f"Unexpected output {tokens.shape}")
        require(torch.isfinite(tokens).all(), "Non-finite tokens")
        pooled = tokens.mean(dim=1).mean(dim=0)
        vec = pooled.cpu().numpy().copy()
        require(vec.shape == (384,) and np.isfinite(vec).all() and vec.std() > 0, "Invalid vector")
        np.testing.assert_allclose(vec, tokens.numpy().mean(axis=(0, 1), dtype=np.float64),
                                   atol=1e-6, rtol=1e-5)
    run = dict(repo=REPO, revision=REV, sha256=SHA256, modality="eeg", device="cpu",
               eval=True, inference_mode=True, trainable_parameters=0,
               loaded_parameter_count=sum(p.numel() for p in encoder.parameters()),
               token_shape=list(tokens.shape), tokens_finite=True, inference_ms=elapsed_ms,
               timing="First forward pass, 4 windows in one batch. Excludes loading, processing and pooling.",
               pooling="tokens.mean(dim=1).mean(dim=0)", mlp_applied=False, training=False)
    return vec, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("edf", type=Path)
    parser.add_argument("--out", type=Path, default=Path("result"))
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    npy, meta = out / (STEM + ".npy"), out / (STEM + ".json")
    require(not npy.exists() and not meta.exists(), "Choose an unused output directory")
    source, alignment, first_uv = inspect_edf(args.edf)
    ckpt = get_checkpoint(args.checkpoint)
    processor = load_processor(ckpt, device="eeg")
    encoder = load_encoder(ckpt, device="eeg").eval().requires_grad_(False)
    print("Checkpoint and EDF verified. Processing continuous left EEG...", flush=True)
    inputs, prep = inputs_for_first_epoch(args.edf, processor, source, first_uv)
    print("Encoder input", prep["input_shape"], "MNI305 (m)", prep["position_m"], flush=True)
    vec, run = encode(encoder, inputs)
    require(sha256(args.edf) == EDF_DIGEST, "EDF changed during execution")
    source["sha256_verified_after_run"] = True
    with npy.open("xb") as f:
        np.save(f, vec, allow_pickle=False)
    v = np.load(npy, allow_pickle=False)
    np.testing.assert_array_equal(v, vec)
    summary = dict(filename=npy.name, sha256=sha256(npy), shape=list(v.shape), dtype=str(v.dtype),
                   first_10=v[:10].tolist(), mean=float(v.mean(dtype=np.float64)),
                   std=float(v.std(dtype=np.float64, ddof=0)), std_ddof=0,
                   min=float(v.min()), max=float(v.max()), all_finite=bool(np.isfinite(v).all()),
                   nan_count=int(np.isnan(v).sum()), inf_count=int(np.isinf(v).sum()))
    cpu = platform.processor()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        cpu = next((line.partition(":")[2].strip() for line in cpuinfo.read_text().splitlines()
                    if line.startswith("model name")), cpu)
    env = dict(python=platform.python_version(), platform=platform.system(), arch=platform.machine(),
               environment=Path(sys.prefix).name, cpu=cpu, torch_threads=torch.get_num_threads(),
               packages={name: version(name) for name in ("torch", "torchvision", "torchaudio",
               "universal-brain", "mne", "numpy", "scipy", "scikit-learn", "neuralset",
               "neuraltrain", "neuralfetch", "neuralbench", "safetensors", "torchtitan")},
               nvidia_smi_available=shutil.which("nvidia-smi") is not None,
               cuda_available=torch.cuda.is_available(), cuda_device_count=torch.cuda.device_count(),
               torch_cuda_build=torch.version.cuda)
    refs = ["https://huggingface.co/" + REPO + "/tree/" + REV,
            "https://pypi.org/project/universal-brain/0.1.1/",
            "https://github.com/facebookresearch/universal-brain",
            "https://www.hypnodynecorp.com/zmax.php",
            "https://mne.tools/stable/generated/mne.channels.make_standard_montage.html",
            "https://pmc.ncbi.nlm.nih.gov/articles/PMC12888818/"]
    payload = dict(environment=env, edf=source, psg_alignment=alignment,
                   preprocessing=prep, encoder=run, embedding=summary, references=refs)
    with meta.open("x", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write("\n")
    print("Forward time (ms)", run["inference_ms"], "tokens", run["token_shape"])
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
