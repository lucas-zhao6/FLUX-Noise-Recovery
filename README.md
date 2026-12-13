# How Much Noise Can FLUX Undo?

This project tests how much of an image’s original content survives a round trip through noise and denoising. We add Gaussian noise to a real image’s latent representation, ask FLUX.1-dev to reconstruct it, and compare the result with the original. The goal is to see when the subject stops being recognizable, even if the reconstruction still looks like a plausible image.

[Read the experiment and try the interactive demo](https://www.lucas-zhao.com/blog/phase-transitions)

| Original | Reconstruction, σ = 0.2 | Reconstruction, σ = 0.8 |
| :---: | :---: | :---: |
| ![Original image](demonstration/original/img_000005_original.png) | ![Reconstruction at low noise](demonstration/reconstructed/img_000005_s0.20_recon.png) | ![Reconstruction at high noise](demonstration/reconstructed/img_000005_s0.80_recon.png) |

## How the experiment works

1. **Corrupt.** Encode a Mini-ImageNet image as a latent and mix it with Gaussian noise: `z_sigma = (1 - sigma) * z_0 + sigma * noise`. A coefficient of 0 leaves the latent unchanged; 1 replaces it with noise.
2. **Reconstruct.** Run FLUX.1-dev’s denoising schedule from a point determined by the noise coefficient, then decode the result into an image.
3. **Measure.** Compare the original and reconstructed images using ConvNeXt-Base. Check whether its top prediction changes and measure cosine similarity between internal activations at different layers.
4. **Plot.** Sweep the noise coefficient to see how quickly feature similarity drops. Classifier agreement is a proxy for content preservation, not proof that the same instance or fine details survived.

## Run a small example

Use an NVIDIA GPU and enough disk space for the weights. The pinned environment targets CUDA 12.8. If you use the Hugging Face model ID below, make sure your account has access to FLUX.1-dev; alternatively, pass a local model directory to `--model_path`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt datasets
python download_mini_imagenet.py --split test --output_dir ./mini_imagenet

python flux_forward_backward.py \
  --data_dir ./mini_imagenet \
  --output_dir ./results/sanity \
  --model_path black-forest-labs/FLUX.1-dev \
  --num_classes 1 --num_per_class 1 --stats_num_images 32 \
  --sigma_values 0.0 0.4 0.5 0.6 1.0 --phase all
```

This is a pipeline check, not a full experiment. For a larger run, increase the number of classes and images per class and use a denser set of noise coefficients. You can run `stats`, `generate`, `evaluate`, and `plot` separately via `--phase` using the same output directory.

## Repository layout

| Path | What it contains |
|---|---|
| [`flux_forward_backward.py`](flux_forward_backward.py) | Reconstruction, ConvNeXt evaluation, and plots |
| [`download_mini_imagenet.py`](download_mini_imagenet.py) | Dataset downloader and class-folder setup |
| [`demonstration/`](demonstration/) | Saved originals, noisy examples, and reconstructions |
| [`forward-backward-diffusion/`](forward-backward-diffusion/) | Reference code for the earlier ImageNet diffusion study |

A full run saves reconstructions, classifier logits, layerwise similarities, and plots under the chosen output directory.

## Reference

This experiment adapts the forward-backward protocol from Sclocchi, Favero, and Wyart, [*A Phase Transition in Diffusion Models Reveals the Hierarchical Nature of Data*](https://arxiv.org/abs/2402.16991), to FLUX.1-dev.
