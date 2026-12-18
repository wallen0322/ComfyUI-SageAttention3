# ComfyUI-SageAttention3
An experimental node

Strict **Sage 3 (Blackwell)** attention for ComfyUI official flows.

- Hot-patches `torch.nn.functional.scaled_dot_product_attention` to `sageattn3.api.sageattn3_blackwell`
- Prints which backend is active (toggleable)

## Install
Copy `ComfyUI-SageAttention3` into `ComfyUI/custom_nodes/`.

**Install `sageattn3` separately before enabling the node.** It is unavailable on PyPI, so this node leaves it out of `requirements.txt`. ComfyUI Manager won't build it for you.

Use ComfyUI's Python interpreter for both Python commands below. For Windows portable, replace `python` with the full path to `python_embeded\python.exe`.

The [upstream build instructions](https://github.com/thu-ml/SageAttention/tree/main/sageattention3_blackwell#installation) list Python >= 3.13, PyTorch >= 2.8.0 and CUDA Toolkit >= 12.8 (`nvcc`). The backend also imports Triton. On a machine with a supported Blackwell GPU, run these commands outside `custom_nodes`.

```sh
git clone https://github.com/thu-ml/SageAttention
cd SageAttention/sageattention3_blackwell
python setup.py install
```

Return to the ComfyUI directory and check that the backend imports successfully. Restart ComfyUI once the check passes.

```sh
python -c "from sageattn3.api import sageattn3_blackwell"
```

## Use
Add **Attention: Sage 3 (Blackwell)** before samplers, pass `MODEL` through, set `enable=True`.
