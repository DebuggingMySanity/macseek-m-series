#!/usr/bin/env python3
"""Default location of a DeepSeek-V4.1-Flash GGUF (split 00001); same rules as src/core/model_path.hpp.

  MACSEEK_MODEL      full path to split 00001 (wins if set)
  MACSEEK_MODEL_DIR  directory holding *-00001-of-*.gguf
  otherwise checks the Hugging Face hub cache ($HF_HUB_CACHE, $HF_HOME/hub, ~/.cache/huggingface/hub)
  and ~/.omlx/models for unsloth/DeepSeek-V4.1-Flash-1214-GGUF,
  AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF, then Unsloth 1017 UD-IQ1_S.

Run it directly to print the resolved path (used by the shell tools).
"""
import glob
import os

REPO_UNSLOTH_1214 = "models--unsloth--DeepSeek-V4.1-Flash-1214-GGUF"
SUBS_UNSLOTH_1214 = ("UD-IQ1_S", "UD-IQ1_M", "UD-IQ2_XXS")
REPO_1214 = "models--AtomicChat--DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF"
SUBS_1214 = ("IQ2_XXS-Engram-Q3_K", "IQ2_XS-Engram-Q2_K", "IQ2_XS", "Q2_K-Fast")
REPO_1017 = "models--unsloth--DeepSeek-V4.1-Flash-1017-GGUF"
PINNED_1017 = "8a6ec9cf118e785a362ea94ee123c61c70553be6"
SPLIT1_1017 = "DeepSeek-V4.1-Flash-1017-UD-IQ1_S-00001-of-00005.gguf"


def hf_hub_dir():
    if os.environ.get("HF_HUB_CACHE"):
        return os.environ["HF_HUB_CACHE"]
    if os.environ.get("HF_HOME"):
        return os.path.join(os.environ["HF_HOME"], "hub")
    return os.path.expanduser("~/.cache/huggingface/hub")


def find_split1(directory):
    if not os.path.isdir(directory):
        return ""
    s1 = sorted(glob.glob(os.path.join(directory, "*-00001-of-*.gguf")))
    if s1:
        return s1[0]
    any_g = sorted(
        p for p in glob.glob(os.path.join(directory, "*.gguf"))
        if not any(k in os.path.basename(p).lower() for k in ("mmproj", "dspark"))
    )
    return any_g[0] if any_g else ""


def default_model():
    if os.environ.get("MACSEEK_MODEL"):
        return os.environ["MACSEEK_MODEL"]
    if os.environ.get("MACSEEK_MODEL_DIR"):
        return find_split1(os.environ["MACSEEK_MODEL_DIR"]) or os.path.join(os.environ["MACSEEK_MODEL_DIR"], SPLIT1_1017)
    hub = hf_hub_dir()
    for snap in sorted(glob.glob(os.path.join(hub, REPO_UNSLOTH_1214, "snapshots", "*"))):
        for sub in SUBS_UNSLOTH_1214:
            f = find_split1(os.path.join(snap, sub))
            if f:
                return f
    omlx_unsloth_1214 = os.path.expanduser("~/.omlx/models/unsloth/DeepSeek-V4.1-Flash-1214-GGUF")
    for sub in SUBS_UNSLOTH_1214:
        f = find_split1(os.path.join(omlx_unsloth_1214, sub))
        if f:
            return f
    for snap in sorted(glob.glob(os.path.join(hub, REPO_1214, "snapshots", "*"))):
        for sub in SUBS_1214:
            f = find_split1(os.path.join(snap, sub))
            if f:
                return f
    omlx_root = os.path.expanduser("~/.omlx/models/AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF")
    for sub in SUBS_1214:
        f = find_split1(os.path.join(omlx_root, sub))
        if f:
            return f
    snaps = os.path.join(hub, REPO_1017, "snapshots")
    pinned = os.path.join(snaps, PINNED_1017, "UD-IQ1_S")
    f = find_split1(pinned)
    if f:
        return f
    for d in sorted(glob.glob(os.path.join(snaps, "*", "UD-IQ1_S"))):
        f = find_split1(d)
        if f:
            return f
    return os.path.join(pinned, SPLIT1_1017)


def default_model_dir():
    return os.path.dirname(default_model())


if __name__ == "__main__":
    print(default_model())
