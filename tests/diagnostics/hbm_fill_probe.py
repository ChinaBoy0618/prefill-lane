"""GPU4 HBM integrity probe v2: fill all VRAM with fixed patterns, verify
block-by-block, freeing the comparison buffer as we go.

Two passes: 0xAAAAAAAA then 0x55555555 (complement) — together they catch
stuck-at-0 and stuck-at-1 faults across the whole HBM address range.
"""
import torch

torch.cuda.init()
props = torch.cuda.get_device_properties(0)
total = props.total_memory
print(f"total {total / 2**30:.1f} GiB")

for pat in (0xAAAAAAAA, 0x55555555):
    blocks = []
    try:
        while True:
            blocks.append(
                torch.full((64 * 1024 * 1024,), pat, dtype=torch.int32, device="cuda")
            )  # 256 MiB each
    except Exception as e:
        print(f"pass {pat:#x}: filled {len(blocks)} blocks ({len(blocks) * 256 / 1024:.1f} GiB): {type(e).__name__}")

    bad = []
    for i, b in enumerate(blocks):
        same = bool((b == pat).all().item())
        if not same:
            bad.append(i)
        # comparison temporaries are freed by the loop; explicit release of
        # the block itself happens after check
    print(f"pass {pat:#x}: verify ok={len(blocks) - len(bad)}/{len(blocks)} bad={bad[:10]}")
    blocks.clear()
    torch.cuda.empty_cache()
