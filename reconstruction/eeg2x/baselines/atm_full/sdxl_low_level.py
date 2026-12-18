from typing import Union, List, Optional, Callable, Dict, Any, Tuple
from diffusers.pipelines.stable_diffusion_xl.pipeline_stable_diffusion_xl import *
import PIL
from eeg2x import roots

class StableDiffusionXL_lowlevel(StableDiffusionXLPipeline):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def prepare_latents_img2img(
        self,
        image,
        batch_size,
        num_channels_latents,
        height,
        width,
        dtype,
        device,
        generator,
    ):

        image = image.to(device=device, dtype=dtype)
        
        latents = self.vae.encode(image).latent_dist.sample(generator=generator)
        print("latents", latents.shape)
        latents = latents * self.vae.config.scaling_factor

        noise = torch.randn(latents.shape, generator=generator, device=device, dtype=dtype)
        print("noise", noise.shape)
        latents = latents + noise

        return latents    
    
    def prepare_latents_latent2img(
        self,
        latents,
        batch_size,
        num_channels_latents,
        height,
        width,
        dtype,
        device,
        generator,
    ):        
        
        print("latents", latents.shape)
        latents = latents.to(device, dtype=dtype) * self.vae.config.scaling_factor


        noise = torch.randn(latents.shape, generator=generator, device=device, dtype=dtype)
        print("noise", noise.shape)
        latents = latents + noise

        return latents  
    
StableDiffusionXLPipeline.prepare_latents_img2img = StableDiffusionXL_lowlevel.prepare_latents_img2img
StableDiffusionXLPipeline.prepare_latents_latent2img = StableDiffusionXL_lowlevel.prepare_latents_latent2img

@torch.no_grad()
@replace_example_docstring(EXAMPLE_DOC_STRING)
def generate_ip_adapter_embeds(
    self,
    prompt: Union[str, List[str]] = None,
    prompt_2: Optional[Union[str, List[str]]] = None,
    height: Optional[int] = None,
    width: Optional[int] = None,
    num_inference_steps: int = 50,
    timesteps: List[int] = None,
    denoising_end: Optional[float] = None,
    guidance_scale: float = 5.0,
    img2img_strength: float = 0.85,
    low_level_image: Optional[PipelineImageInput] = None,
    negative_prompt: Optional[Union[str, List[str]]] = None,
    negative_prompt_2: Optional[Union[str, List[str]]] = None,
    num_images_per_prompt: Optional[int] = 1,
    eta: float = 0.0,
    generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
    low_level_latent: Optional[torch.FloatTensor] = None,
    prompt_embeds: Optional[torch.FloatTensor] = None,
    negative_prompt_embeds: Optional[torch.FloatTensor] = None,
    pooled_prompt_embeds: Optional[torch.FloatTensor] = None,
    negative_pooled_prompt_embeds: Optional[torch.FloatTensor] = None,
    ip_adapter_image: Optional[PipelineImageInput] = None,
    ip_adapter_embeds: Optional[torch.FloatTensor] = None,
    output_type: Optional[str] = "pil",
    return_dict: bool = True,
    cross_attention_kwargs: Optional[Dict[str, Any]] = None,
    guidance_rescale: float = 0.0,
    original_size: Optional[Tuple[int, int]] = None,
    crops_coords_top_left: Tuple[int, int] = (0, 0),
    target_size: Optional[Tuple[int, int]] = None,
    negative_original_size: Optional[Tuple[int, int]] = None,
    negative_crops_coords_top_left: Tuple[int, int] = (0, 0),
    negative_target_size: Optional[Tuple[int, int]] = None,
    clip_skip: Optional[int] = None,
    callback_on_step_end: Optional[Callable[[int, int, Dict], None]] = None,
    callback_on_step_end_tensor_inputs: List[str] = ["latents"],
    **kwargs,
):
    r"""Run SDXL denoising conditioned on IP-Adapter image embeddings.

    Args:
        prompt (`str` or `List[str]`, *optional*):
            Text prompt guiding image generation; `prompt_embeds` is used when omitted.
        prompt_2 (`str` or `List[str]`, *optional*):
            Prompt sent to `tokenizer_2` and `text_encoder_2`; falls back to `prompt`.
        height (`int`, *optional*):
            Output image height in pixels; defaults to the UNet sample size times the VAE scale factor.
        width (`int`, *optional*):
            Output image width in pixels; defaults to the UNet sample size times the VAE scale factor.
        num_inference_steps (`int`, *optional*):
            Number of denoising steps.
        timesteps (`List[int]`, *optional*):
            Custom timesteps, in descending order, for schedulers that accept a `timesteps` argument.
        denoising_end (`float`, *optional*):
            Fraction of the denoising process to complete, for multi-pipeline setups.
        guidance_scale (`float`, *optional*):
            Classifier-free guidance weight.
        img2img_strength (`float`, *optional*):
            Fraction of the schedule applied to the low-level image or latent.
        low_level_image (`PipelineImageInput`, *optional*):
            Low-level image encoded by the VAE and noised as the img2img start point.
        negative_prompt (`str` or `List[str]`, *optional*):
            Prompt used for the unconditional branch.
        negative_prompt_2 (`str` or `List[str]`, *optional*):
            Negative prompt sent to `tokenizer_2` and `text_encoder_2`.
        num_images_per_prompt (`int`, *optional*):
            Number of images generated per prompt.
        eta (`float`, *optional*):
            DDIM noise parameter, consumed by `DDIMScheduler`.
        generator (`torch.Generator` or `List[torch.Generator]`, *optional*):
            Random generator(s) for reproducible sampling.
        low_level_latent (`torch.FloatTensor`, *optional*):
            Pre-computed low-level latent noised as the img2img start point.
        prompt_embeds (`torch.FloatTensor`, *optional*):
            Pre-computed text embeddings.
        negative_prompt_embeds (`torch.FloatTensor`, *optional*):
            Pre-computed negative text embeddings.
        pooled_prompt_embeds (`torch.FloatTensor`, *optional*):
            Pre-computed pooled text embeddings.
        negative_pooled_prompt_embeds (`torch.FloatTensor`, *optional*):
            Pre-computed negative pooled text embeddings.
        ip_adapter_image (`PipelineImageInput`, *optional*):
            Image input for the IP Adapter.
        ip_adapter_embeds (`torch.FloatTensor`, *optional*):
            Pre-computed image embeddings for the IP Adapter.
        output_type (`str`, *optional*):
            Output format of the generated image: `"pil"` or `"np"`.
        return_dict (`bool`, *optional*):
            Return a `StableDiffusionXLPipelineOutput` when true, and a plain tuple when false.
        cross_attention_kwargs (`dict`, *optional*):
            Extra kwargs forwarded to the attention processor.
        guidance_rescale (`float`, *optional*):
            Rescale factor that corrects overexposure with zero terminal SNR.
        original_size (`Tuple[int, int]`, *optional*):
            Micro-conditioning original size; defaults to `(height, width)`.
        crops_coords_top_left (`Tuple[int, int]`, *optional*):
            Micro-conditioning crop offset.
        target_size (`Tuple[int, int]`, *optional*):
            Micro-conditioning target size; defaults to `(height, width)`.
        negative_original_size (`Tuple[int, int]`, *optional*):
            Negative-branch original size.
        negative_crops_coords_top_left (`Tuple[int, int]`, *optional*):
            Negative-branch crop offset.
        negative_target_size (`Tuple[int, int]`, *optional*):
            Negative-branch target size.
        clip_skip (`int`, *optional*):
            Number of CLIP layers skipped when computing text embeddings.
        callback_on_step_end (`Callable`, *optional*):
            Called as `callback(self, step, timestep, callback_kwargs)` after each denoising step.
        callback_on_step_end_tensor_inputs (`List[str]`, *optional*):
            Tensors passed to `callback_kwargs`.

    Returns:
        `StableDiffusionXLPipelineOutput` or `tuple`: the generated images, wrapped
        in a tuple when `return_dict` is False.
    """

    callback = kwargs.pop("callback", None)
    callback_steps = kwargs.pop("callback_steps", None)

    if callback is not None:
        deprecate(
            "callback",
            "1.0.0",
            "Passing `callback` as an input argument to `__call__` is deprecated, consider use `callback_on_step_end`",
        )
    if callback_steps is not None:
        deprecate(
            "callback_steps",
            "1.0.0",
            "Passing `callback_steps` as an input argument to `__call__` is deprecated, consider use `callback_on_step_end`",
        )
        

        

    height = height or self.default_sample_size * self.vae_scale_factor
    width = width or self.default_sample_size * self.vae_scale_factor

    original_size = original_size or (height, width)
    target_size = target_size or (height, width)


    self.check_inputs(
        prompt,
        prompt_2,
        height,
        width,
        callback_steps,
        negative_prompt,
        negative_prompt_2,
        prompt_embeds,
        negative_prompt_embeds,
        pooled_prompt_embeds,
        negative_pooled_prompt_embeds,
        callback_on_step_end_tensor_inputs,
    )

    self._guidance_scale = guidance_scale
    self._guidance_rescale = guidance_rescale
    self._clip_skip = clip_skip
    self._cross_attention_kwargs = cross_attention_kwargs
    self._denoising_end = denoising_end


    if prompt is not None and isinstance(prompt, str):
        batch_size = 1
    elif prompt is not None and isinstance(prompt, list):
        batch_size = len(prompt)
    else:
        batch_size = prompt_embeds.shape[0]

    device = self._execution_device



    if low_level_image is not None:

        if isinstance(low_level_image, PIL.Image.Image):
            low_level_image = self.image_processor.preprocess(low_level_image)
        elif isinstance(low_level_image, torch.Tensor):
            low_level_image = low_level_image.to(device)
        else:
            raise ValueError("low_level_image should be a PIL image or a torch tensor.")
        

    lora_scale = (
        self.cross_attention_kwargs.get("scale", None) if self.cross_attention_kwargs is not None else None
    )

    (
        prompt_embeds,
        negative_prompt_embeds,
        pooled_prompt_embeds,
        negative_pooled_prompt_embeds,
    ) = self.encode_prompt(
        prompt=prompt,
        prompt_2=prompt_2,
        device=device,
        num_images_per_prompt=num_images_per_prompt,
        do_classifier_free_guidance=self.do_classifier_free_guidance,
        negative_prompt=negative_prompt,
        negative_prompt_2=negative_prompt_2,
        prompt_embeds=prompt_embeds,
        negative_prompt_embeds=negative_prompt_embeds,
        pooled_prompt_embeds=pooled_prompt_embeds,
        negative_pooled_prompt_embeds=negative_pooled_prompt_embeds,
        lora_scale=lora_scale,
        clip_skip=self.clip_skip,
    )


    timesteps, num_inference_steps = retrieve_timesteps(self.scheduler, num_inference_steps, device, timesteps)
    

    if low_level_image is not None:

        init_timestep = min(int(num_inference_steps * img2img_strength), num_inference_steps)
        t_start = max(num_inference_steps - init_timestep, 0)
        timesteps = timesteps[t_start:]
    else:
        t_start = 0
        

    num_channels_latents = self.unet.config.in_channels









    

    if low_level_image is not None and low_level_latent is None:

        latents = self.prepare_latents_img2img(
            low_level_image,
            batch_size * num_images_per_prompt,
            num_channels_latents,
            height,
            width,
            prompt_embeds.dtype,
            device,
            generator,
        )
    elif low_level_latent is not None:        
        latents = self.prepare_latents_latent2img(
            low_level_latent,
            batch_size * num_images_per_prompt,
            num_channels_latents,
            height,
            width,
            prompt_embeds.dtype,
            device,
            generator,
        )        
        
    else:

        latents = self.prepare_latents(
            batch_size * num_images_per_prompt,
            num_channels_latents,
            height,
            width,
            prompt_embeds.dtype,
            device,
            generator,
        )
        

    extra_step_kwargs = self.prepare_extra_step_kwargs(generator, eta)


    add_text_embeds = pooled_prompt_embeds
    if self.text_encoder_2 is None:
        text_encoder_projection_dim = int(pooled_prompt_embeds.shape[-1])
    else:
        text_encoder_projection_dim = self.text_encoder_2.config.projection_dim

    add_time_ids = self._get_add_time_ids(
        original_size,
        crops_coords_top_left,
        target_size,
        dtype=prompt_embeds.dtype,
        text_encoder_projection_dim=text_encoder_projection_dim,
    )
    if negative_original_size is not None and negative_target_size is not None:
        negative_add_time_ids = self._get_add_time_ids(
            negative_original_size,
            negative_crops_coords_top_left,
            negative_target_size,
            dtype=prompt_embeds.dtype,
            text_encoder_projection_dim=text_encoder_projection_dim,
        )
    else:
        negative_add_time_ids = add_time_ids

    if self.do_classifier_free_guidance:
        prompt_embeds = torch.cat([negative_prompt_embeds, prompt_embeds], dim=0)
        add_text_embeds = torch.cat([negative_pooled_prompt_embeds, add_text_embeds], dim=0)
        add_time_ids = torch.cat([negative_add_time_ids, add_time_ids], dim=0)

    prompt_embeds = prompt_embeds.to(device)
    add_text_embeds = add_text_embeds.to(device)
    add_time_ids = add_time_ids.to(device).repeat(batch_size * num_images_per_prompt, 1)

    if ip_adapter_image is not None:
        image_embeds, negative_image_embeds = self.encode_image(ip_adapter_image, device, num_images_per_prompt)
        if self.do_classifier_free_guidance:
            image_embeds = torch.cat([negative_image_embeds, image_embeds])
            image_embeds = image_embeds.to(device)
    
    if ip_adapter_embeds is not None:
        image_embeds = ip_adapter_embeds.to(device=device, dtype=prompt_embeds.dtype)
        if self.do_classifier_free_guidance:
            negative_image_embeds = torch.zeros_like(image_embeds)
            image_embeds = torch.cat([negative_image_embeds, image_embeds])
            image_embeds = image_embeds.to(device)


    num_warmup_steps = max(len(timesteps) - num_inference_steps * self.scheduler.order, 0)


    if (
        self.denoising_end is not None
        and isinstance(self.denoising_end, float)
        and self.denoising_end > 0
        and self.denoising_end < 1
    ):
        discrete_timestep_cutoff = int(
            round(
                self.scheduler.config.num_train_timesteps
                - (self.denoising_end * self.scheduler.config.num_train_timesteps)
            )
        )
        num_inference_steps = len(list(filter(lambda ts: ts >= discrete_timestep_cutoff, timesteps)))
        timesteps = timesteps[:num_inference_steps]


    timestep_cond = None
    if self.unet.config.time_cond_proj_dim is not None:
        guidance_scale_tensor = torch.tensor(self.guidance_scale - 1).repeat(batch_size * num_images_per_prompt)
        timestep_cond = self.get_guidance_scale_embedding(
            guidance_scale_tensor, embedding_dim=self.unet.config.time_cond_proj_dim
        ).to(device=device, dtype=latents.dtype)

    self._num_timesteps = len(timesteps)
    with self.progress_bar(total=num_inference_steps) as progress_bar:
        for i, t in enumerate(timesteps):

            latent_model_input = torch.cat([latents] * 2) if self.do_classifier_free_guidance else latents

            latent_model_input = self.scheduler.scale_model_input(latent_model_input, t)


            added_cond_kwargs = {"text_embeds": add_text_embeds, "time_ids": add_time_ids}
            if ip_adapter_image is not None or ip_adapter_embeds is not None:
                added_cond_kwargs["image_embeds"] = image_embeds
            noise_pred = self.unet(
                latent_model_input,
                t,
                encoder_hidden_states=prompt_embeds,
                timestep_cond=timestep_cond,
                cross_attention_kwargs=self.cross_attention_kwargs,
                added_cond_kwargs=added_cond_kwargs,
                return_dict=False,
            )[0]


            if self.do_classifier_free_guidance:
                noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
                noise_pred = noise_pred_uncond + self.guidance_scale * (noise_pred_text - noise_pred_uncond)

            if self.do_classifier_free_guidance and self.guidance_rescale > 0.0:

                noise_pred = rescale_noise_cfg(noise_pred, noise_pred_text, guidance_rescale=self.guidance_rescale)


            latents = self.scheduler.step(noise_pred, t, latents, **extra_step_kwargs, return_dict=False)[0]

            if callback_on_step_end is not None:
                callback_kwargs = {}
                for k in callback_on_step_end_tensor_inputs:
                    callback_kwargs[k] = locals()[k]
                callback_outputs = callback_on_step_end(self, i, t, callback_kwargs)

                latents = callback_outputs.pop("latents", latents)
                prompt_embeds = callback_outputs.pop("prompt_embeds", prompt_embeds)
                negative_prompt_embeds = callback_outputs.pop("negative_prompt_embeds", negative_prompt_embeds)
                add_text_embeds = callback_outputs.pop("add_text_embeds", add_text_embeds)
                negative_pooled_prompt_embeds = callback_outputs.pop(
                    "negative_pooled_prompt_embeds", negative_pooled_prompt_embeds
                )
                add_time_ids = callback_outputs.pop("add_time_ids", add_time_ids)
                negative_add_time_ids = callback_outputs.pop("negative_add_time_ids", negative_add_time_ids)


            if i == len(timesteps) - 1 or ((i + 1) > num_warmup_steps and (i + 1) % self.scheduler.order == 0):
                progress_bar.update()
                if callback is not None and i % callback_steps == 0:
                    step_idx = i // getattr(self.scheduler, "order", 1)
                    callback(step_idx, t, latents)

            if XLA_AVAILABLE:
                xm.mark_step()

    if not output_type == "latent":

        needs_upcasting = self.vae.dtype == torch.bfloat16 and self.vae.config.force_upcast

        if needs_upcasting:
            self.upcast_vae()
            latents = latents.to(next(iter(self.vae.post_quant_conv.parameters())).dtype)

        image = self.vae.decode(latents / self.vae.config.scaling_factor, return_dict=False)[0]


        if needs_upcasting:
            self.vae.to(dtype=torch.bfloat16)
    else:
        image = latents

    if not output_type == "latent":

        if self.watermark is not None:
            image = self.watermark.apply_watermark(image)

        image = self.image_processor.postprocess(image, output_type=output_type)


    self.maybe_free_model_hooks()

    if not return_dict:
        return (image,)

    return StableDiffusionXLPipelineOutput(images=image)

def encode_image(image, image_encoder, feature_extractor, num_images_per_prompt=1, device='cuda'):
    dtype = next(image_encoder.parameters()).dtype

    if not isinstance(image, torch.Tensor):
        image = feature_extractor(image, return_tensors="pt").pixel_values
    
    image = image.to(device=device, dtype=dtype)
    image_embeds = image_encoder(image).image_embeds
    image_embeds = image_embeds.repeat_interleave(num_images_per_prompt, dim=0)

    return image_embeds

class Generator4Embeds:

    def __init__(self, num_inference_steps=4, device='cuda',
                 img2img_strength=0.5, low_level_image=None,
                 low_level_latent=None, *, cache_dir=None,
                 local_files_only=True) -> None:

    




        cache_dir = cache_dir or str(roots.hf_cache() / "hub")
        self.num_inference_steps = num_inference_steps
        self.dtype = torch.bfloat16
        self.device = device
        self.img2img_strength = img2img_strength
        self.low_level_image = low_level_image
        self.low_level_latent = low_level_latent


        pipe = DiffusionPipeline.from_pretrained(
            "stabilityai/sdxl-turbo", torch_dtype=torch.bfloat16,
            variant="fp16", cache_dir=cache_dir,
            local_files_only=local_files_only)

        pipe.to(device)
        pipe.generate_ip_adapter_embeds = generate_ip_adapter_embeds.__get__(pipe)

        pipe.load_ip_adapter(
            "h94/IP-Adapter", subfolder="sdxl_models", 
            weight_name="ip-adapter_sdxl_vit-h.safetensors",
            torch_dtype=torch.bfloat16, cache_dir=cache_dir,
            local_files_only=local_files_only)

        pipe.set_ip_adapter_scale(1)
        self.pipe = pipe

    def generate(self, image_embeds, text_prompt='', generator=None):
        image_embeds = image_embeds.to(device=self.device, dtype=self.dtype)
        pipe = self.pipe


        image = pipe.generate_ip_adapter_embeds(
            prompt=text_prompt, 
            ip_adapter_embeds=image_embeds, 
            num_inference_steps=self.num_inference_steps,
            guidance_scale=0.0,
            generator=generator,
            img2img_strength=self.img2img_strength, 
            low_level_image=self.low_level_image,
            low_level_latent=self.low_level_latent,
        ).images[0]

        return image
        
        

if __name__ == "__main__":
    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = "1"








































































    from IPython.display import Image, display
    generator = Generator4Embeds(num_inference_steps=4)












    import open_clip
    image_encoder, _, feature_extractor = open_clip.create_model_and_transforms(
        'ViT-H-14', pretrained='laion2b_s32b_b79k', precision='fp16', device='cuda')

    from diffusers.utils import load_image
    image_prompt = load_image("apple.jpg")


    display(image_prompt)



    image_embeds = image_encoder.encode_image(feature_extractor(image_prompt)[None, ...].to("cuda", dtype=torch.bfloat16))

    image = generator.generate(image_embeds)
    display(image)
