# ComfyUI Ramanujan Transform

A custom ComfyUI node that applies the **Ramanujan-Fourier Transform** to images.

Images are byte maps in RAM — tensors `[B, H, W, C]`. Each row and column is treated as a discrete arithmetic signal and decomposed into **Ramanujan sum components**, capturing multiplicative periodicities that standard Fourier (DFT) misses.

## Math

The Ramanujan sum is defined as:

```
c_q(n) = Σ_{d | gcd(n,q)}  d · μ(q/d)
       = Σ_{k=1, gcd(k,q)=1}^{q}  e^(2πi k n/q)   (always real-valued)
```

**Forward RFT:**  `â(q) = (1/N) Σ_n  x[n] · c_q(n)`

**Inverse (adjoint):**  `x[n] ≈ Σ_q  â(q) · c_q(n) / ‖c_q‖²`

Unlike DFT, the RFT captures structure tied to **divisibility and prime factorization** of pixel positions — natural for textures with arithmetic regularity (fences, grids, brickwork, fabric).

## Modes

| Mode | Description |
|------|-------------|
| `filter` | Bandpass in Ramanujan domain `[q_min, q_max]`, reconstruct signal |
| `spectrum` | Heatmap of coefficient magnitudes per Ramanujan order |
| `features` | RGB feature map with per-q normalisation — useful as ControlNet conditioning |

## Results

### Ramanujan features → ControlNet → generated image

The `features` mode output fed into a ControlNet (xinsir-openpose-sdxl) conditions the generation on the **multiplicative periodicity structure** of the input scene — without segmentation or object detection.

| Input | Ramanujan features | Generated (seed 1337) | Generated (seed 308862) |
|-------|-------------------|----------------------|------------------------|
| SUV + grocery bags | arithmetic signature of bags/car/floor | SUV, bags, garage reproduced | Same structure, white car variant |
| Kids playing basketball | fence grid captured as dominant periodicity | Chain-link fence + court reconstructed | — |

The ControlNet sees only the Ramanujan coefficient map — no colour, no edges, no segmentation. The scene layout is recovered from the arithmetic structure alone.

## Installation

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/0x83k/comfyui-ramanujan-transform
```

Restart ComfyUI. The node appears under **`image/transform → Ramanujan Transform`**.

No extra dependencies — uses only `torch`, `numpy` and Python stdlib (`math`, `functools`).

## Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `mode` | `filter` | `filter` / `spectrum` / `features` |
| `components` | 32 | Q — number of Ramanujan orders to compute (4–128) |
| `q_min` | 1 | Low cut-off order (filter mode) |
| `q_max` | 16 | High cut-off order (filter mode) |
| `axis` | `horizontal` | `horizontal` / `vertical` / `both` |
| `normalize` | `true` | Remap output to [0, 1] |

## Performance

Ramanujan sums are cached with `lru_cache` — the basis matrix for each `(N, Q)` pair is built once per session. Subsequent calls on the same image size are fast.

For large images (>512px) with many components (Q>64), the first run may take a few seconds to populate the cache.

## License

MIT
