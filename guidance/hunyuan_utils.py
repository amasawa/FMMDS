"""
HunyuanImage-2.1 guidance for LucidDreamer.

Adapts the 17B flow-matching DiT model for SDS-based text-to-3D generation.

Key differences from Stable Diffusion:
  - Scheduler: FlowMatchEulerDiscreteScheduler (not DDPM/DDIM)
  - VAE: 16-channel latents with 32x spatial compression (vs SD's 4-channel, 8x)
  - Text encoders: Qwen2.5-VL-7B + ByT5 dual encoder (vs CLIP)
  - Model: DiT transformer (vs U-Net)

Flow matching SDS loss:
  Forward process:  z_t = (1 - σ) * z_0 + σ * ε
  Target velocity:  v_target = ε - z_0
  SDS gradient:     w(σ) * (v_guided - v_target)
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from pathlib import Path
from torchvision.utils import save_image

from .sd_utils import SpecifyGradient


class HunyuanGuidance(nn.Module):
    """
    SDS guidance using HunyuanImage-2.1 (flow matching).

    Supports two modes:
      use_distilled=False (default): Base model + external CFG (two forward passes)
      use_distilled=True:            Distilled model with embedded guidance (one forward pass)
    """

    def __init__(self, device, fp16, vram_O, t_range=[0.02, 0.98], max_t_range=0.98,
                 num_train_timesteps=None, guidance_opt=None):
        super().__init__()

        self.device = device
        # bf16 is strongly preferred for Hunyuan (17B DiT): fp16 causes NaN via overflow.
        # Priority: bf16 > fp16 > fp32
        bf16 = getattr(guidance_opt, 'bf16', False)
        if bf16:
            self.precision_t = torch.bfloat16
        elif fp16:
            self.precision_t = torch.float16
        else:
            self.precision_t = torch.float32
        self.use_distilled = getattr(guidance_opt, 'use_distilled', False)

        print('[INFO] loading HunyuanImage-2.1...')

        try:
            from diffusers import HunyuanImagePipeline
        except ImportError:
            raise ImportError(
                "HunyuanImagePipeline not found. Please install: "
                "pip install diffusers>=0.36.0 transformers>=4.56.0"
            )

        model_key = guidance_opt.model_key
        assert model_key is not None, "model_key must be set to the Hunyuan model path/name"

        pipe = HunyuanImagePipeline.from_pretrained(
            model_key,
            torch_dtype=self.precision_t,
        )

        if vram_O:
            # CPU offloading: moves modules to CPU when not in use
            pipe.enable_model_cpu_offload()
        else:
            pipe = pipe.to(device)

        self.pipe = pipe
        self.vae = pipe.vae
        self.transformer = pipe.transformer
        self.scheduler = pipe.scheduler

        # --- Timestep setup for flow matching ---
        # Set up 1000 timesteps for full coverage during SDS training
        n_steps = num_train_timesteps if num_train_timesteps is not None else 1000
        self.num_train_timesteps = n_steps
        self.scheduler.set_timesteps(n_steps, device=device)

        # scheduler.timesteps is descending (high→low noise), flip to ascending
        self.timesteps = torch.flip(self.scheduler.timesteps, dims=(0,))

        # scheduler.sigmas has shape [n_steps + 1], last element = 0
        # Flip and trim so sigmas[i] corresponds to timesteps[i] (ascending)
        all_sigmas = self.scheduler.sigmas.to(device)
        self.sigmas = torch.flip(all_sigmas[:-1], dims=(0,))

        self.min_step = int(self.num_train_timesteps * t_range[0])
        self.max_step = int(self.num_train_timesteps * t_range[1])
        self.warmup_step = int(self.num_train_timesteps * (max_t_range - t_range[1]))

        self.noise_gen = torch.Generator(device)
        self.noise_gen.manual_seed(guidance_opt.noise_seed)

        # VAE properties for Hunyuan
        # AutoencoderKLHunyuanImage: latent_channels=64, spatial_compression_ratio=32
        self.latent_channels = self.vae.config.latent_channels  # 64
        self.vae_scale_factor = getattr(self.vae.config, 'spatial_compression_ratio', 32)  # 32

        print(f'[INFO] loaded HunyuanImage-2.1! '
              f'(use_distilled={self.use_distilled}, '
              f'precision={self.precision_t}, '
              f'latent_channels={self.latent_channels}, '
              f'vae_scale={self.vae_scale_factor}x)')

    # ------------------------------------------------------------------
    # Utility methods
    # ------------------------------------------------------------------

    def augmentation(self, *tensors):
        """Random horizontal flip applied consistently to all input tensors."""
        augs = T.Compose([T.RandomHorizontalFlip(p=0.5)])
        channels = [ten.shape[1] for ten in tensors]
        tensors_concat = torch.concat(tensors, dim=1)
        tensors_concat = augs(tensors_concat)
        results = []
        cur_c = 0
        for c in channels:
            results.append(tensors_concat[:, cur_c:cur_c + c, ...])
            cur_c += c
        return (ten for ten in results)

    def _to_device(self, tensor, dtype=None):
        """Move tensor to self.device with optional dtype cast."""
        if tensor is None:
            return None
        d = dtype or (self.precision_t if tensor.dtype.is_floating_point else tensor.dtype)
        return tensor.to(self.device, dtype=d)

    def _prepare_embeds_batch(self, embeds_dict, batch_size):
        """Expand embedding dict tensors to match batch_size."""
        result = {}
        for k, v in embeds_dict.items():
            if v is not None and isinstance(v, torch.Tensor):
                if v.shape[0] == 1 and batch_size > 1:
                    v = v.expand(batch_size, *v.shape[1:])
                v = self._to_device(v)
            result[k] = v
        return result

    # ------------------------------------------------------------------
    # Text encoding
    # ------------------------------------------------------------------

    @torch.no_grad()
    def get_text_embeds(self, prompts, resolution=None):
        """
        Encode text with Hunyuan's dual text encoder (Qwen2.5-VL + ByT5).

        Returns a dict with keys:
          prompt_embeds          - Qwen embedding  (1, seq_len, 4096)
          prompt_attention_mask  - Qwen mask       (1, seq_len)
          prompt_embeds_2        - ByT5 embedding  (1, 128, d_model) or None
          prompt_attention_mask_2- ByT5 mask       (1, 128) or None
        """
        if isinstance(prompts, (list, tuple)):
            prompt = prompts[0] if len(prompts) == 1 else prompts
        else:
            prompt = prompts

        if not isinstance(prompt, list):
            prompt = [prompt]

        result = self.pipe.encode_prompt(
            prompt=prompt,
            device=self.device,
            num_images_per_prompt=1,
        )

        # Handle various return shapes from diffusers versions
        if isinstance(result, (tuple, list)):
            n = len(result)
            prompt_embeds          = result[0] if n > 0 else None
            prompt_attention_mask  = result[1] if n > 1 else None
            prompt_embeds_2        = result[2] if n > 2 else None
            prompt_attention_mask_2 = result[3] if n > 3 else None
        else:
            prompt_embeds = result
            prompt_attention_mask = prompt_embeds_2 = prompt_attention_mask_2 = None

        return {
            'prompt_embeds':           prompt_embeds,
            'prompt_attention_mask':   prompt_attention_mask,
            'prompt_embeds_2':         prompt_embeds_2,
            'prompt_attention_mask_2': prompt_attention_mask_2,
        }

    # ------------------------------------------------------------------
    # VAE encoding / decoding  (16-channel)
    # ------------------------------------------------------------------

    def encode_imgs(self, imgs):
        """
        Encode RGB images [B, 3, H, W] to 16-channel latents [B, 16, H/32, W/32].
        """
        imgs = 2 * imgs - 1  # [0,1] → [-1,1]
        posterior = self.vae.encode(imgs.to(self.vae.dtype)).latent_dist
        kl_div = posterior.kl()
        latents = posterior.sample() * self.vae.config.scaling_factor
        return latents.to(imgs.dtype), kl_div

    def decode_latents(self, latents):
        """Decode 16-channel latents to RGB images [0, 1]."""
        target_dtype = latents.dtype
        latents = latents / self.vae.config.scaling_factor
        imgs = self.vae.decode(latents.to(self.vae.dtype)).sample
        imgs = (imgs / 2 + 0.5).clamp(0, 1)
        return imgs.to(target_dtype)

    # ------------------------------------------------------------------
    # Transformer forward
    # ------------------------------------------------------------------

    def _run_transformer(self, latents_noisy, t_expanded, embeds, guidance_tensor):
        """Single transformer forward pass."""
        return self.transformer(
            hidden_states=latents_noisy.to(self.precision_t),
            timestep=t_expanded,
            encoder_hidden_states=self._to_device(embeds.get('prompt_embeds')),
            encoder_attention_mask=self._to_device(embeds.get('prompt_attention_mask')),
            encoder_hidden_states_2=self._to_device(embeds.get('prompt_embeds_2')),
            encoder_attention_mask_2=self._to_device(embeds.get('prompt_attention_mask_2')),
            guidance=guidance_tensor,
            return_dict=False,
        )[0]

    @torch.no_grad()
    def _get_velocity(self, latents_noisy, t, cond_embeds, uncond_embeds,
                      guidance_scale, B):
        """
        Get the CFG-guided velocity prediction.

        use_distilled=False: two forward passes + external CFG
        use_distilled=True:  single forward pass with guidance embedded
        """
        t_expanded = t.reshape(1).expand(B).to(device=self.device, dtype=self.precision_t)

        # guidance tensor encodes guidance scale for the transformer's embedding
        # convention: guidance_scale * 1000 (matches Hunyuan training)
        guidance_tensor = torch.tensor(
            [guidance_scale * 1000.0],
            device=self.device, dtype=self.precision_t
        ).expand(B)

        if self.use_distilled:
            # Distilled model: guidance baked in, single forward with cond only
            v_guided = self._run_transformer(
                latents_noisy, t_expanded,
                self._prepare_embeds_batch(cond_embeds, B),
                guidance_tensor,
            )
            v_cond = v_uncond = v_guided  # no separate passes for distilled
        else:
            # Base model: two passes + external CFG.
            # HunyuanImagePipeline ALWAYS passes guidance_scale*1000 to the transformer,
            # even for the base model.  Passing guidance=1.0 (wrong) causes both cond and
            # uncond to give identical degenerate outputs → zero gradient.
            v_cond = self._run_transformer(
                latents_noisy, t_expanded,
                self._prepare_embeds_batch(cond_embeds, B),
                guidance_tensor,          # guidance_scale * 1000  (FIX: was torch.ones)
            )
            v_uncond = self._run_transformer(
                latents_noisy, t_expanded,
                self._prepare_embeds_batch(uncond_embeds, B),
                guidance_tensor,          # same value for both passes
            )
            v_guided = v_uncond + guidance_scale * (v_cond - v_uncond)

        return v_guided, v_cond, v_uncond

    # ------------------------------------------------------------------
    # SDS training step
    # ------------------------------------------------------------------

    def train_step(self, text_embeddings, pred_rgb, pred_depth=None, pred_alpha=None,
                   grad_scale=1, use_control_net=False,
                   save_folder=None, iteration=0, warm_up_rate=0,
                   resolution=(512, 512), guidance_opt=None,
                   as_latent=False, embedding_inverse=None):
        """
        Image-space SDS loss for HunyuanImage-2.1 (flow matching).

        Approach: decode x0_pred to image space; apply gradient directly to pred_rgb.
          - Gradient = w(σ) * (pred_rgb - x0_pred_img)  [pushes render toward model's prediction]
          - No encoder backward: gradient flows pred_rgb → renderer → Gaussians directly
          - Sharper per-pixel gradient (no 32x latent downsampling smearing)
          - Consistent with how SD-based SDS works in LucidDreamer

        Flow matching reconstruction:
            x0_pred_latents = z_t - σ * v_guided    (flow matching: z_0 = z_t - σ*v)
            x0_pred_img     = decode(x0_pred_latents)
        """
        pred_rgb, pred_depth, pred_alpha = self.augmentation(pred_rgb, pred_depth, pred_alpha)

        uncond_embeds, cond_embeds = text_embeddings
        B = pred_rgb.shape[0]
        guidance_scale = guidance_opt.guidance_scale if guidance_opt else 3.5

        with torch.no_grad():
            # ---- Encode to latents (detached: no encoder backward) ----
            src = pred_depth.repeat(1, 3, 1, 1) if as_latent else pred_rgb
            latents, _ = self.encode_imgs(src.to(self.precision_t))

            # ---- Sample noise ----
            noise = (
                torch.randn(latents.shape, dtype=latents.dtype, device=latents.device,
                            generator=self.noise_gen)
                + 0.1 * torch.randn(
                    (1, latents.shape[1], 1, 1), device=latents.device
                ).repeat(latents.shape[0], 1, 1, 1)
            )

            # ---- Sample timestep ----
            max_t_idx = self.max_step + int(self.warmup_step * warm_up_rate)
            max_t_idx = min(max_t_idx, self.num_train_timesteps - 1)
            ind_t = torch.randint(
                self.min_step, max_t_idx + 1,
                (1,), dtype=torch.long, generator=self.noise_gen, device=self.device
            )[0]

            t = self.timesteps[ind_t]
            sigma = self.sigmas[ind_t]

            # ---- Flow matching forward: z_t = (1-σ)*z_0 + σ*ε ----
            latents_noisy = (1.0 - sigma) * latents + sigma * noise

            # ---- Get CFG-guided velocity ----
            v_guided, v_cond, v_uncond = self._get_velocity(
                latents_noisy, t, cond_embeds, uncond_embeds, guidance_scale, B
            )

            # ---- Reconstruct x0 in latent space, decode to image space ----
            # flow matching: z_0 = z_t - σ * v  →  x0_pred = latents_noisy - σ * v_guided
            x0_pred_latents = latents_noisy - sigma * v_guided
            x0_pred_img = self.decode_latents(
                x0_pred_latents.to(self.precision_t)
            ).to(pred_rgb.dtype)

            # ---- Image-space SDS gradient ----
            # grad = w * (pred_rgb - x0_pred_img): pushes render toward model's prediction
            # (same convention as SD's grad = w*(noise_pred - noise) but in image/x0 space)
            grad_img = torch.nan_to_num(
                grad_scale * (pred_rgb.detach() - x0_pred_img),
                nan=0.0, posinf=0.0, neginf=0.0
            )

            # ---- Visualization ----
            vis_interval = getattr(guidance_opt, 'vis_interval', 100) if guidance_opt else 100
            if save_folder is not None and iteration % vis_interval == 0:
                try:
                    delta_v = (v_cond - v_uncond).abs().mean().item()
                    grad_mag = grad_img.abs().mean().item()
                    print(f"[VIS iter={iteration} σ={sigma.item():.2f}] "
                          f"|v_cond-v_uncond|={delta_v:.4f}  "
                          f"|v_guided|={v_guided.abs().mean().item():.4f}  "
                          f"|x0_pred_img|={x0_pred_img.abs().mean().item():.4f}  "
                          f"|grad_img|={grad_mag:.4f}")

                    # Normalized image-space gradient map for display
                    norm_grad = grad_img.abs().mean(dim=1, keepdim=True)
                    norm_grad = (norm_grad / norm_grad.max().clamp(min=1e-8)).repeat(1, 3, 1, 1)
                    viz = torch.cat([
                        pred_rgb[:1].detach(),
                        x0_pred_img[:1],
                        pred_depth[:1].repeat(1, 3, 1, 1),
                        pred_alpha[:1].repeat(1, 3, 1, 1),
                        norm_grad[:1],
                    ], dim=0).clamp(0, 1)
                    save_image(viz, os.path.join(
                        save_folder,
                        f"iter_{iteration}_t{int(t.item())}_s{sigma.item():.2f}_g{grad_mag:.4f}.jpg"
                    ))
                except Exception as e:
                    print(f"[VIS] visualization error: {e}")

        # Inject gradient into pred_rgb; backward flows through renderer → Gaussian parameters
        loss = SpecifyGradient.apply(pred_rgb, grad_img)
        return loss

    def train_step_perpneg(self, text_embeddings, pred_rgb, pred_depth=None, pred_alpha=None,
                           grad_scale=1, use_control_net=False,
                           save_folder=None, iteration=0, warm_up_rate=0, weights=0,
                           resolution=(512, 512), guidance_opt=None,
                           as_latent=False, embedding_inverse=None):
        """
        perpneg is not supported for HunyuanImage-2.1 (Qwen embeddings are variable-length
        and cannot be linearly interpolated). Falls back to standard train_step.
        """
        return self.train_step(
            text_embeddings, pred_rgb,
            pred_depth=pred_depth, pred_alpha=pred_alpha,
            grad_scale=grad_scale, use_control_net=use_control_net,
            save_folder=save_folder, iteration=iteration, warm_up_rate=warm_up_rate,
            resolution=resolution, guidance_opt=guidance_opt,
            as_latent=as_latent, embedding_inverse=embedding_inverse,
        )
