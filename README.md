# ComfyUI-SageAttention3
An experimental node

Strict **Sage 3 (Blackwell)** attention for ComfyUI official flows.

- Hot-patches `torch.nn.functional.scaled_dot_product_attention` to `sageattn3.api.sageattn3_blackwell`
- Prints which backend is active (toggleable)

## Install
1. Copy `ComfyUI-SageAttention3` into `ComfyUI/custom_nodes/`
2. `sageattn3` is not published on PyPI, so `pip install sageattn3` will fail. Compile it from the upstream repo instead:

```
git clone https://github.com/thu-ml/SageAttention
cd SageAttention/sageattention3_blackwell
python setup.py install
```

   Upstream requirements: `python>=3.13`, `torch>=2.8.0`, `CUDA>=12.8` (Blackwell GPUs).

## Use
Add **Attention: Sage 3 (Blackwell)** before samplers, pass `MODEL` through, set `enable=True`.
