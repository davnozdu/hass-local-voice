#!/usr/bin/env python3
"""
Export Silero v5_6_ru.pt into a compact mmap-friendly weight-only INT8 binary
(silero_v56_q8.bin, ~22 MB) for xrealtts on XREAL One Pro (Cortex-A53).

Also saves reference intermediate tensors & WAV for numerical verification.
"""
import os
import struct
import sys
import numpy as np
import torch

MAGIC = b"XTTS"
VERSION = 1
DTYPE_F32 = 0
DTYPE_Q8 = 1  # int8[rows * cols] + float32[rows] (per-row symmetric scale)

QUANT_MIN_ELEMS = 4096


def align64(n: int) -> int:
    return (n + 63) & ~63


def pack_tensor(arr: np.ndarray, quantize: bool):
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    if quantize and arr.ndim >= 2 and arr.size >= QUANT_MIN_ELEMS:
        rows = arr.shape[0]
        flat = arr.reshape(rows, -1)
        maxv = np.max(np.abs(flat), axis=1)
        scale = np.where(maxv > 1e-8, maxv / 127.0, 1.0).astype(np.float32)
        q = np.clip(np.round(flat / scale[:, None]), -127, 127).astype(np.int8)
        payload = q.tobytes() + scale.tobytes()
        return DTYPE_Q8, arr.shape, payload
    else:
        return DTYPE_F32, arr.shape, arr.tobytes()


def add_transformer(tensors, prefix, tf_mod, max_pe):
    # pos_encoder
    pe = tf_mod.pos_encoder.pe.detach().cpu().numpy()[:max_pe, 0, :]  # (max_pe, D)
    tensors[f"{prefix}.pe"] = (pe, False)
    tensors[f"{prefix}.pe_scale"] = (np.array([tf_mod.pos_encoder.scale.item()], dtype=np.float32), False)
    # norm
    tensors[f"{prefix}.norm.w"] = (tf_mod.norm.weight.detach().cpu().numpy(), False)
    tensors[f"{prefix}.norm.b"] = (tf_mod.norm.bias.detach().cpu().numpy(), False)


def add_tf_layer(tensors, prefix, layer, quant=True):
    sa = layer.self_attn
    tensors[f"{prefix}.in_w"] = (sa.in_proj_weight.detach().cpu().numpy(), quant)
    tensors[f"{prefix}.in_b"] = (sa.in_proj_bias.detach().cpu().numpy(), False)
    tensors[f"{prefix}.out_w"] = (sa.out_proj.weight.detach().cpu().numpy(), quant)
    tensors[f"{prefix}.out_b"] = (sa.out_proj.bias.detach().cpu().numpy(), False)
    tensors[f"{prefix}.n1_w"] = (layer.norm1.weight.detach().cpu().numpy(), False)
    tensors[f"{prefix}.n1_b"] = (layer.norm1.bias.detach().cpu().numpy(), False)
    tensors[f"{prefix}.c1_w"] = (layer.conv1.weight.detach().cpu().numpy(), quant)
    tensors[f"{prefix}.c1_b"] = (layer.conv1.bias.detach().cpu().numpy(), False)
    tensors[f"{prefix}.c2_w"] = (layer.conv2.weight.detach().cpu().numpy(), quant)
    tensors[f"{prefix}.c2_b"] = (layer.conv2.bias.detach().cpu().numpy(), False)
    tensors[f"{prefix}.n2_w"] = (layer.norm2.weight.detach().cpu().numpy(), False)
    tensors[f"{prefix}.n2_b"] = (layer.norm2.bias.detach().cpu().numpy(), False)


def main():
    pt_path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/silero_test/v5_6_ru.pt"
    out_path = sys.argv[2] if len(sys.argv) > 2 else "silero_v56_q8.bin"
    ref_dir = sys.argv[3] if len(sys.argv) > 3 else None

    imp = torch.package.PackageImporter(pt_path)
    big = imp.load_pickle("tts_models", "model")
    pk = big.packages[0]
    m = pk.models[0].eval()

    tensors = {}

    # 1. dur_predictor
    dp = m.dur_predictor.dur_pred
    tensors["dp.emb"] = (dp.embedding.weight.detach().cpu().numpy(), False)
    tensors["dp.spk"] = (dp.speaker_embedding.weight.detach().cpu().numpy(), False)
    tensors["dp.type"] = (dp.type_embedding.weight.detach().cpu().numpy(), False)
    tensors["dp.focus"] = (dp.focus_embedding.weight.detach().cpu().numpy(), False)
    add_transformer(tensors, "dp", dp.transformer, max_pe=1024)
    for i in range(4):
        add_tf_layer(tensors, f"dp.l{i}", getattr(dp.transformer.layers, str(i)), quant=False)
    tensors["dp.lin_w"] = (dp.lin.weight.detach().cpu().numpy(), False)
    tensors["dp.lin_b"] = (dp.lin.bias.detach().cpu().numpy(), False)

    # 2. pitch_predictor
    pp = m.pitch_predictor.pitch_pred
    tensors["pp.emb"] = (pp.embedding.weight.detach().cpu().numpy(), False)
    tensors["pp.spk"] = (pp.speaker_embedding.weight.detach().cpu().numpy(), False)
    tensors["pp.type"] = (pp.type_embedding.weight.detach().cpu().numpy(), False)
    tensors["pp.focus"] = (pp.focus_embedding.weight.detach().cpu().numpy(), False)
    add_transformer(tensors, "pp", pp.transformer, max_pe=1024)
    for i in range(4):
        add_tf_layer(tensors, f"pp.l{i}", getattr(pp.transformer.layers, str(i)), quant=False)
    tensors["pp.lin_w"] = (pp.lin.weight.detach().cpu().numpy(), False)
    tensors["pp.lin_b"] = (pp.lin.bias.detach().cpu().numpy(), False)

    # 3. tacotron encoder & decoder
    tac = m.tacotron
    tensors["tac.emb"] = (tac.embedding.weight.detach().cpu().numpy(), False)
    tensors["tac.spk"] = (tac.speaker_embedding.weight.detach().cpu().numpy(), False)
    tensors["tac.pproj_w"] = (tac.pitch_proj.weight.detach().cpu().numpy(), False)
    tensors["tac.pproj_b"] = (tac.pitch_proj.bias.detach().cpu().numpy(), False)
    add_transformer(tensors, "enc", tac.encoder, max_pe=1024)
    for i in range(4):
        add_tf_layer(tensors, f"enc.l{i}", getattr(tac.encoder.layers, str(i)))

    dec = tac.decoder
    add_transformer(tensors, "dec", dec, max_pe=2048)
    add_tf_layer(tensors, "dec.pre0", getattr(dec.pre_vanilla_layers, "0"))
    # Note: in Silero v5.6 TorchScript decoder.forward, shorten_layers.0 output is unused;
    # shorten_layers.1 takes `downsampled` directly!
    add_tf_layer(tensors, "dec.sh1", getattr(dec.shorten_layers, "1"))
    tensors["dec.up_w"] = (dec.upsample.proj.weight.detach().cpu().numpy(), True)
    tensors["dec.up_b"] = (dec.upsample.proj.bias.detach().cpu().numpy(), False)
    add_tf_layer(tensors, "dec.post0", getattr(dec.post_vanilla_layers, "0"))
    tensors["tac.lin_w"] = (tac.lin.weight.detach().cpu().numpy(), True)
    tensors["tac.lin_b"] = (tac.lin.bias.detach().cpu().numpy(), False)

    # 4. vocoder backbone (Vocos ConvNeXt)
    bb = m.vocoder.backbone
    tensors["voc.emb_w"] = (bb.embed.weight.detach().cpu().numpy(), True)
    tensors["voc.emb_b"] = (bb.embed.bias.detach().cpu().numpy(), False)
    tensors["voc.n0_w"] = (bb.norm.weight.detach().cpu().numpy(), False)
    tensors["voc.n0_b"] = (bb.norm.bias.detach().cpu().numpy(), False)
    for i in range(8):
        b = getattr(bb.convnext, str(i))
        tensors[f"voc.b{i}.dw_w"] = (b.dwconv.weight.detach().cpu().numpy(), False)  # (512, 1, 7)
        tensors[f"voc.b{i}.dw_b"] = (b.dwconv.bias.detach().cpu().numpy(), False)
        tensors[f"voc.b{i}.n_w"] = (b.norm.weight.detach().cpu().numpy(), False)
        tensors[f"voc.b{i}.n_b"] = (b.norm.bias.detach().cpu().numpy(), False)
        tensors[f"voc.b{i}.pw1_w"] = (b.pwconv1.weight.detach().cpu().numpy(), True)
        tensors[f"voc.b{i}.pw1_b"] = (b.pwconv1.bias.detach().cpu().numpy(), False)
        tensors[f"voc.b{i}.pw2_w"] = (b.pwconv2.weight.detach().cpu().numpy(), True)
        tensors[f"voc.b{i}.pw2_b"] = (b.pwconv2.bias.detach().cpu().numpy(), False)
        tensors[f"voc.b{i}.gam"] = (b.gamma.detach().cpu().numpy(), False)
    tensors["voc.fn_w"] = (bb.final_layer_norm.weight.detach().cpu().numpy(), False)
    tensors["voc.fn_b"] = (bb.final_layer_norm.bias.detach().cpu().numpy(), False)

    # 5. vocoder head
    hd = m.vocoder.head
    tensors["voc.hd_w"] = (hd.out.weight.detach().cpu().numpy(), True)
    tensors["voc.hd_b"] = (hd.out.bias.detach().cpu().numpy(), False)
    tensors["voc.win"] = (hd.istft.window.detach().cpu().numpy(), False)

    # 6. Silero built-in neural accentor (FastText EmbeddingBag + 4-layer MLP, ~3.5 MB)
    acc = pk.accentor.accentor.model
    nd = acc.embedding.ngram_dict
    emb_w = acc.embedding.weight.detach().cpu().numpy().astype(np.float32)  # (N, 16)
    sorted_items = sorted(nd.items(), key=lambda kv: kv[0].encode("utf-8"))
    ng_data = bytearray()
    ng_offs = np.zeros(len(sorted_items) + 1, dtype=np.uint32)
    reordered_emb = np.zeros_like(emb_w)
    unk_sorted_id = 0
    for idx, (gram, old_id) in enumerate(sorted_items):
        if gram == "UNK":
            unk_sorted_id = idx
        b = gram.encode("utf-8")
        ng_offs[idx] = len(ng_data)
        ng_data.extend(b)
        reordered_emb[idx] = emb_w[old_id]
    ng_offs[len(sorted_items)] = len(ng_data)

    # Quantize accentor embedding to global symmetric int8 (126523 x 16 = 2.0 MB!)
    emb_scale = float(np.max(np.abs(reordered_emb)) / 127.0)
    emb_q8 = np.clip(np.round(reordered_emb / emb_scale), -127, 127).astype(np.int8)

    # Store raw byte arrays as uint32/int8 packed in F32-typed blobs (raw bytes accessed directly)
    tensors["acc.ng_offs"] = (ng_offs.view(np.float32), False)
    pad_len = (4 - (len(ng_data) % 4)) % 4
    ng_data.extend(b"\x00" * pad_len)
    tensors["acc.ng_data"] = (np.frombuffer(bytes(ng_data), dtype=np.float32), False)
    tensors["acc.emb_q8"] = (np.frombuffer(emb_q8.tobytes(), dtype=np.float32), False)
    tensors["acc.meta"] = (np.array([len(sorted_items), unk_sorted_id, emb_scale], dtype=np.float32), False)
    for li, layer_idx in enumerate([0, 2, 4, 6]):
        lin = getattr(acc.stress_clf, str(layer_idx))
        tensors[f"acc.w{li}"] = (lin.weight.detach().cpu().numpy(), False)
        tensors[f"acc.b{li}"] = (lin.bias.detach().cpu().numpy(), False)

    # Pack binary file
    items = []
    q8_bytes = 0
    f32_bytes = 0
    for name, (arr, quant) in tensors.items():
        assert len(name.encode("ascii")) < 56, f"name too long: {name}"
        dt, shape, payload = pack_tensor(arr, quant)
        if dt == DTYPE_Q8:
            q8_bytes += len(payload)
        else:
            f32_bytes += len(payload)
        items.append((name, dt, shape, payload))

    header_size = 16 + len(items) * 96
    cur_off = align64(header_size)
    table = bytearray()
    blobs = bytearray()
    blobs.extend(b"\x00" * (cur_off - header_size))

    for name, dt, shape, payload in items:
        name_b = name.encode("ascii").ljust(56, b"\x00")
        sh4 = list(shape) + [0] * (4 - len(shape))
        table.extend(struct.pack("<56sII4IQQ", name_b, dt, len(shape), *sh4, cur_off, len(payload)))
        blobs.extend(payload)
        next_off = align64(cur_off + len(payload))
        blobs.extend(b"\x00" * (next_off - (cur_off + len(payload))))
        cur_off = next_off

    with open(out_path, "wb") as f:
        f.write(struct.pack("<4sIII", MAGIC, VERSION, len(items), 0))
        f.write(table)
        f.write(blobs)

    total_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"Exported {len(items)} tensors -> {out_path} ({total_mb:.2f} MiB: Q8={q8_bytes/1e6:.2f} MB, F32={f32_bytes/1e6:.2f} MB)")

    if ref_dir:
        os.makedirs(ref_dir, exist_ok=True)
        txt = "прив+ет, м+ир! как дел+а?"
        seq, _ = pk.preprocess_tacotron(txt)
        seq = seq.unsqueeze(0)
        n = seq.shape[1]
        sp = torch.LongTensor([4])  # xenia
        ones = torch.ones(1, n)
        zeros = torch.zeros(1, n, dtype=torch.long)
        with torch.no_grad():
            audio, dur = m(seq, sp, 48000, None, ones, ones, None, None, "cpu", -1, False, zeros, zeros, None)
        audio_np = audio[0].cpu().numpy()
        np.save(os.path.join(ref_dir, "ref_audio.npy"), audio_np)
        np.save(os.path.join(ref_dir, "ref_dur.npy"), dur[0].cpu().numpy())
        print(f"Saved reference audio: {audio_np.shape} ({len(audio_np)/48000:.2f}s) to {ref_dir}")


if __name__ == "__main__":
    main()
