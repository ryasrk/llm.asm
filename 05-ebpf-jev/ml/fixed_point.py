"""Little-endian v1 model codec and integer inference (one row or batches)."""
from functools import lru_cache
import numpy as np

DT = np.dtype([("magic","<u4"),("model_gen","<u4"),("shift1","u1"),("shift2","u1"),
               ("thresh_deny","u1"),("max_uncertainty","u1"),("emb_shift","u1"),("reserved","u1",3),
               ("emb","i1",(1024,16)),("W1","i1",(64,64)),("b1","<i4",64),
               ("W2","i1",(4,64)),("b2","<i4",4),("sigmoid_lut","u1",256)])
MAGIC = 0x4A455631


@lru_cache(16384)
def grams(name):
    data = (name.encode() if isinstance(name,str) else name)[:64].split(b"\0")[0]
    result = []
    for i in range(len(data)-2):
        h = 2166136261
        for byte in data[i:i+3]:
            h = ((h ^ byte)*16777619) & 0xffffffff
        result.append(h & 1023)
    return tuple(result)


def embed(w, name):
    ids = grams(name)
    if not ids:
        return np.zeros(16,np.int8)
    return np.clip(w["emb"][list(ids)].sum(0,dtype=np.int32) >> w["emb_shift"],-128,127).astype(np.int8)


def forward(w,x,h):
    v = np.concatenate((x,h),axis=-1).astype(np.int32)
    a = v @ w["W1"].astype(np.int32).T + w["b1"]
    hidden = np.clip(a >> w["shift1"],0,127).astype(np.int8)
    b = hidden.astype(np.int32) @ w["W2"].astype(np.int32).T + w["b2"]
    logits = np.clip(b >> w["shift2"],-128,127)
    return hidden[...,:32].copy(),logits,w["sigmoid_lut"][logits+128]


def load(path):
    data = path.read_bytes()
    if len(data) != DT.itemsize:
        raise ValueError("unexpected model size")
    w = np.frombuffer(data,DT)[0]
    if w["magic"] != MAGIC or max(w[k] for k in ("shift1","shift2","emb_shift")) > 30:
        raise ValueError("invalid model metadata")
    return w


def export(w,folder,stem="ebpf_jev_model"):
    path = folder/(stem+".bin")
    path.write_bytes(w.tobytes())
    assert np.array_equal(load(path),w)
    if stem != "ebpf_jev_model":
        return
    decl = """
#include <stdint.h>
#ifndef JEV_WEIGHTS_STRUCT_DEFINED
#define JEV_WEIGHTS_STRUCT_DEFINED
struct jev_model_weights {
    uint32_t magic, model_gen;
    uint8_t shift1, shift2, thresh_deny, max_uncertainty, emb_shift, reserved[3];
    int8_t emb[1024][16], W1[64][64];
    int32_t b1[64];
    int8_t W2[4][64];
    int32_t b2[4];
    uint8_t sigmoid_lut[256];
};
#endif
"""
    def initializer(a):
        return str(int(a)) if np.ndim(a)==0 else "{"+",".join(initializer(v) for v in a)+"}"
    (folder/"ebpf_jev_weights.h").write_text("#pragma once\n"+decl+
        f'_Static_assert(sizeof(struct jev_model_weights)=={DT.itemsize},"ABI");\n'+
        "static const struct jev_model_weights jev_weights={\n"+
        ",\n".join("."+k+"="+initializer(w[k]) for k in DT.names)+"\n};\n")
