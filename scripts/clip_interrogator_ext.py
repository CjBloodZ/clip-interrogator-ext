import base64
import csv
import gc
import json
import os
from io import BytesIO

import clip_interrogator
import gradio as gr
import open_clip
import torch
from clip_interrogator import Config, Interrogator
from clip_interrogator.clip_interrogator import CAPTION_MODELS, LabelTable
from fastapi import FastAPI
from fastapi.exceptions import HTTPException
from huggingface_hub import constants as hf_constants
from huggingface_hub import try_to_load_from_cache
from PIL import Image
from pydantic import BaseModel, Field

from backend import memory_management
from modules import devices, infotext_utils, paths_internal, script_callbacks, shared

__version__ = "0.3.1-forge-neo"

ci: Interrogator | None = None
low_vram = False

DOWNLOADED_PREFIX = "● "

CAPTION_MODEL_CHOICES = ["blip-large", "blip-base", "git-large-coco", "blip2-2.7b", "None (Tags only)"]

BATCH_OUTPUT_MODES = [
    "Text file for each image",
    "Single text file with all prompts",
    "csv file with columns for filenames and prompts",
]


class BatchWriter:
    def __init__(self, folder: str, mode: str):
        self.folder = folder
        self.mode = mode
        self.csv, self.file = None, None
        if mode == BATCH_OUTPUT_MODES[1]:
            self.file = open(os.path.join(folder, "batch.txt"), "w", encoding="utf-8")
        elif mode == BATCH_OUTPUT_MODES[2]:
            self.file = open(os.path.join(folder, "batch.csv"), "w", encoding="utf-8", newline="")
            self.csv = csv.writer(self.file, quoting=csv.QUOTE_MINIMAL)
            self.csv.writerow(["filename", "prompt"])

    def add(self, file: str, prompt: str):
        if self.mode == BATCH_OUTPUT_MODES[0]:
            txt_file = os.path.splitext(file)[0] + ".txt"
            with open(os.path.join(self.folder, txt_file), "w", encoding="utf-8") as f:
                f.write(prompt)
        elif self.mode == BATCH_OUTPUT_MODES[1]:
            self.file.write(f"{prompt}\n")
        elif self.mode == BATCH_OUTPUT_MODES[2]:
            self.csv.writerow([file, prompt])

    def close(self):
        if self.file is not None:
            self.file.close()


def _device_str() -> str:
    dev_type = getattr(devices.get_optimal_device(), "type", "")
    if dev_type in ("cuda", "mps"):
        return dev_type
    return "cpu"


def _normalize_caption_choice(caption_model_name: str | None) -> str | None:
    if not caption_model_name or caption_model_name.startswith("None"):
        return None
    return caption_model_name if caption_model_name in CAPTION_MODELS else "blip-large"


def _free_forge_vram() -> None:
    try:
        memory_management.unload_all_models()
    except Exception:
        pass
    gc.collect()
    try:
        memory_management.soft_empty_cache()
    except Exception:
        devices.torch_gc()


def load(clip_model_name: str, caption_model_name: str | None = "blip-large") -> None:
    global ci
    cap_name = _normalize_caption_choice(caption_model_name)
    _free_forge_vram()

    cache_dir = os.path.join(paths_internal.models_path, "clip-interrogator")
    os.makedirs(cache_dir, exist_ok=True)

    if ci is None:
        print(f"Loading CLIP Interrogator {clip_interrogator.__version__} (clip={clip_model_name}, caption={cap_name})...")
        config = Config(
            device=_device_str(),
            cache_path=cache_dir,
            clip_model_name=clip_model_name,
            caption_model_name=cap_name,
        )
        if low_vram:
            config.apply_low_vram_defaults()
            config.caption_model_name = cap_name
        ci = Interrogator(config)
        ci.caption_offloaded = bool(ci.config.caption_offload)
        return

    if cap_name != ci.config.caption_model_name:
        ci.config.caption_model_name = cap_name
        ci.config.caption_model = None
        ci.caption_model = None
        ci.caption_processor = None
        ci.caption_offloaded = True
        _free_forge_vram()
        if cap_name is not None:
            ci.load_caption_model()
            ci.caption_offloaded = bool(ci.config.caption_offload)

    if clip_model_name != ci.config.clip_model_name:
        ci.config.clip_model_name = clip_model_name
        ci.config.clip_model = None
        ci.clip_model = None
        ci.clip_preprocess = None
        ci.clip_offloaded = True
        if getattr(ci, "caption_model", None) is not None and not ci.caption_offloaded:
            ci.caption_model = ci.caption_model.to(devices.cpu)
            ci.caption_offloaded = True
        _free_forge_vram()
        ci.load_clip_model()


def unload() -> str:
    global ci
    if ci is not None:
        print("Offloading CLIP Interrogator...")
        if getattr(ci, "caption_model", None) is not None:
            ci.caption_model = ci.caption_model.to(devices.cpu)
        if getattr(ci, "clip_model", None) is not None:
            ci.clip_model = ci.clip_model.to(devices.cpu)
        ci.caption_offloaded = True
        ci.clip_offloaded = True
    gc.collect()
    try:
        memory_management.soft_empty_cache()
    except Exception:
        devices.torch_gc()
    return "CLIP Interrogator unloaded from VRAM."


def image_analysis(image: Image.Image | None, clip_model_name: str):
    if image is None:
        return {}, {}, {}, {}, {}

    load(clip_model_name, caption_model_name=None)
    rgb = image.convert("RGB")
    image_features = ci.image_to_features(rgb)

    categories = (
        ci.mediums,
        ci.artists,
        ci.movements,
        ci.trendings,
        ci.flavors,
    )
    results = []
    for table in categories:
        top_items = table.rank(image_features, 5)
        sims = ci.similarities(image_features, top_items)
        results.append({item: float(sim) for item, sim in zip(top_items, sims)})
    return tuple(results)


def _merge_ci_tables(interrogator: Interrogator) -> LabelTable:
    merged = LabelTable([], None, interrogator)
    for table in (
        interrogator.artists,
        interrogator.flavors,
        interrogator.mediums,
        interrogator.movements,
        interrogator.trendings,
    ):
        merged.labels.extend(table.labels)
        merged.embeds.extend(table.embeds)
    return merged


def _truncate_prompt(text: str, tokenize) -> str:
    parts = text.split(", ")
    out = parts[0]
    for part in parts[1:]:
        candidate = f"{out}, {part}"
        if tokenize([candidate])[0][-1] != 0:
            break
        out = candidate
    return out


def _interrogate_classic_tags(image_features: torch.Tensor) -> str:
    assert ci is not None
    medium = ci.mediums.rank(image_features, 1)[0]
    artist = ci.artists.rank(image_features, 1)[0]
    trending = ci.trendings.rank(image_features, 1)[0]
    movement = ci.movements.rank(image_features, 1)[0]
    flavors = ", ".join(ci.flavors.rank(image_features, 3))
    return _truncate_prompt(f"{medium} {artist}, {trending}, {movement}, {flavors}", ci.tokenize)


def _interrogate_fast_tags(image_features: torch.Tensor, max_flavors: int = 32) -> str:
    assert ci is not None
    tops = _merge_ci_tables(ci).rank(image_features, max_flavors)
    return _truncate_prompt(", ".join(tops), ci.tokenize)


def _interrogate_best_tags(image_features: torch.Tensor, min_flavors: int = 8, max_flavors: int = 32) -> str:
    assert ci is not None
    flaves = _merge_ci_tables(ci).rank(image_features, ci.config.flavor_intermediate_count)
    best_prompt = ci.chain(image_features, flaves, min_count=min_flavors, max_count=max_flavors, desc="Flavor chain")
    candidates = [
        _interrogate_classic_tags(image_features),
        _interrogate_fast_tags(image_features, max_flavors),
        best_prompt,
    ]
    sims = ci.similarities(image_features, candidates)
    return candidates[max(range(len(candidates)), key=sims.__getitem__)]


def interrogate(image: Image.Image, mode: str, caption: str | None = None) -> str:
    assert ci is not None
    if mode == "negative":
        return ci.interrogate_negative(image)

    if mode == "caption":
        if caption:
            return caption
        if getattr(ci, "caption_model", None) is None:
            raise ValueError("Caption mode requires a caption model (select one or switch Mode).")
        return ci.generate_caption(image)

    if mode not in ("best", "classic", "fast"):
        raise ValueError(f"Unknown mode {mode}")

    if getattr(ci, "caption_model", None) is None and not caption:
        image_features = ci.image_to_features(image)
        if mode == "classic":
            return _interrogate_classic_tags(image_features)
        if mode == "fast":
            return _interrogate_fast_tags(image_features)
        return _interrogate_best_tags(image_features)

    resolved_caption = caption if caption else None
    if mode == "best":
        return ci.interrogate(image, caption=resolved_caption)
    if mode == "classic":
        return ci.interrogate_classic(image, caption=resolved_caption)
    return ci.interrogate_fast(image, caption=resolved_caption)


def image_to_prompt(image: Image.Image | None, mode: str, clip_model_name: str, caption_model_name: str = "blip-large") -> str:
    if image is None:
        return "Upload an image first."

    shared.state.begin(job="interrogate")
    try:
        load(clip_model_name, caption_model_name=caption_model_name)
        rgb = image.convert("RGB")
        prompt = interrogate(rgb, mode)
    except torch.cuda.OutOfMemoryError as e:
        prompt = f"Ran out of VRAM: {e}"
        print(e)
    except Exception as e:
        prompt = f"Error ({type(e).__name__}): {e}"
        print(e)
    finally:
        shared.state.end()
    return prompt


def get_models() -> list[str]:
    return [f"{m}/{p}" for m, p in open_clip.list_pretrained() if "/" not in m and "/" not in p]


def _hf_cache_dirs() -> list[str]:
    candidates: list[str] = []
    for env_key in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        val = os.environ.get(env_key)
        if val:
            candidates.append(val)
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        candidates.extend((hf_home, os.path.join(hf_home, "hub")))
    try:
        from modules_forge.shared import diffusers_dir

        if diffusers_dir:
            candidates.append(diffusers_dir)
    except Exception:
        pass
    if hf_constants.HF_HUB_CACHE:
        candidates.append(hf_constants.HF_HUB_CACHE)

    seen: set[str] = set()
    unique: list[str] = []
    for path in candidates:
        norm = os.path.normcase(os.path.abspath(path))
        if norm not in seen and os.path.isdir(path):
            seen.add(norm)
            unique.append(path)
    return unique


def _cached_hf_file(repo_id: str, filename: str, cache_dirs: list[str]) -> str | None:
    for cdir in cache_dirs:
        try:
            hit = try_to_load_from_cache(repo_id=repo_id, filename=filename, cache_dir=cdir)
        except Exception:
            continue
        if isinstance(hit, str) and os.path.isfile(hit):
            return hit
    return None


def _weight_filename_candidates(filename: str) -> tuple[str, ...]:
    if not filename or filename == "open_clip_pytorch_model.bin":
        return ("open_clip_model.safetensors", "open_clip_pytorch_model.bin")
    if filename.endswith((".bin", ".pth")):
        return (f"{filename[:-4]}.safetensors", filename)
    return (filename,)


def _is_clip_downloaded(model_spec: str, cache_dirs: list[str]) -> bool:
    try:
        model_name, pretrained = model_spec.split("/", 1)
        cfg = open_clip.get_pretrained_cfg(model_name, pretrained) or {}
    except Exception:
        return False

    local_file = cfg.get("file")
    if local_file and os.path.isfile(local_file):
        return True

    hf_hub = cfg.get("hf_hub", "")
    if hf_hub:
        repo_id, filename = os.path.split(hf_hub)
        return any(_cached_hf_file(repo_id, cand, cache_dirs) for cand in _weight_filename_candidates(filename))

    url = cfg.get("url", "")
    if url:
        clip_cache = os.path.expanduser("~/.cache/clip")
        return os.path.isfile(os.path.join(clip_cache, os.path.basename(url.split("?")[0])))
    return False


def _is_caption_downloaded(caption_model_name: str, cache_dirs: list[str]) -> bool:
    repo_id = CAPTION_MODELS.get(caption_model_name)
    if not repo_id:
        return False
    if not _cached_hf_file(repo_id, "config.json", cache_dirs):
        return False
    for single_file in ("model.safetensors", "pytorch_model.bin"):
        if _cached_hf_file(repo_id, single_file, cache_dirs):
            return True
    for index_file in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        index_path = _cached_hf_file(repo_id, index_file, cache_dirs)
        if not index_path:
            continue
        try:
            with open(index_path, "r", encoding="utf-8") as f:
                shards = set(json.load(f).get("weight_map", {}).values())
        except Exception:
            continue
        if shards and all(_cached_hf_file(repo_id, shard, cache_dirs) for shard in shards):
            return True
    return False


def get_clip_dropdown_choices() -> list[tuple[str, str]]:
    cache_dirs = _hf_cache_dirs()
    downloaded: list[tuple[str, str]] = []
    remote: list[tuple[str, str]] = []
    for model_spec in get_models():
        if _is_clip_downloaded(model_spec, cache_dirs):
            downloaded.append((f"{DOWNLOADED_PREFIX}{model_spec}", model_spec))
        else:
            remote.append((model_spec, model_spec))
    return downloaded + remote


def get_caption_dropdown_choices() -> list[tuple[str, str]]:
    cache_dirs = _hf_cache_dirs()
    downloaded: list[tuple[str, str]] = []
    remote: list[tuple[str, str]] = []
    special: list[tuple[str, str]] = []
    for choice in CAPTION_MODEL_CHOICES:
        if choice.startswith("None"):
            special.append((choice, choice))
        elif _is_caption_downloaded(choice, cache_dirs):
            downloaded.append((f"{DOWNLOADED_PREFIX}{choice}", choice))
        else:
            remote.append((choice, choice))
    return downloaded + remote + special


def refresh_model_dropdowns(p_clip: str, p_cap: str, a_clip: str, b_clip: str, b_cap: str):
    clip_choices = get_clip_dropdown_choices()
    caption_choices = get_caption_dropdown_choices()
    return (
        gr.update(choices=clip_choices, value=p_clip),
        gr.update(choices=caption_choices, value=p_cap),
        gr.update(choices=clip_choices, value=a_clip),
        gr.update(choices=clip_choices, value=b_clip),
        gr.update(choices=caption_choices, value=b_cap),
    )


def about_tab():
    gr.Markdown("## CLIP Interrogator (Forge Neo Edition)")
    gr.Markdown("*Analyze images with CLIP + BLIP embeddings for style/artist/tag matching, ideal for SD1.5 / SDXL art styles.*")
    gr.Markdown(
        "### Recommended CLIP Models\n"
        "* **Stable Diffusion 1.x:** `ViT-L-14/openai`\n"
        "* **Stable Diffusion 2.x:** `ViT-H-14/laion2b_s32b_b79k`\n"
        "* **Stable Diffusion XL:** `ViT-L-14/openai` or `ViT-bigG-14/laion2b_s39b_b160k`\n\n"
        "*Click **Unload** when finished to free GPU VRAM before generating images.*"
    )
    gr.Markdown(
        "### Credits\n"
        "* Original extension & library by **pharmapsychotic**: "
        "[clip-interrogator-ext](https://github.com/pharmapsychotic/clip-interrogator-ext) & "
        "[clip-interrogator](https://github.com/pharmapsychotic/clip-interrogator)\n"
        "* Adapted for **Stable Diffusion WebUI Forge - Neo**: "
        "[CjBloodZ/clip-interrogator-ext](https://github.com/CjBloodZ/clip-interrogator-ext)"
    )
    gr.Markdown(f"CLIP Interrogator `{clip_interrogator.__version__}` | Extension `{__version__}`")

    device = devices.get_optimal_device()
    if getattr(device, "type", "") == "cuda":
        vram_total_mb = torch.cuda.get_device_properties(device).total_memory / (1024**2)
        vram_info = f"GPU VRAM: **{vram_total_mb:.0f} MB**"
        if low_vram:
            vram_info += " (low VRAM mode enabled)"
        gr.Markdown(vram_info)


def analyze_tab():
    with gr.Column():
        with gr.Row():
            image = gr.Image(type="pil", label="Image")
            with gr.Column():
                model = gr.Dropdown(
                    get_clip_dropdown_choices(),
                    value="ViT-L-14/openai",
                    label="CLIP Model",
                    elem_classes=["ci-model-dropdown"],
                )
                with gr.Row():
                    button = gr.Button("Analyze", variant="primary")
                    unload_button = gr.Button("Unload")
        with gr.Row():
            medium = gr.Label(label="Medium", num_top_classes=5)
            artist = gr.Label(label="Artist", num_top_classes=5)
            movement = gr.Label(label="Movement", num_top_classes=5)
            trending = gr.Label(label="Trending", num_top_classes=5)
            flavor = gr.Label(label="Flavor", num_top_classes=5)
    click_evt = button.click(image_analysis, inputs=[image, model], outputs=[medium, artist, movement, trending, flavor])
    unload_button.click(unload, inputs=[], outputs=[])
    return model, click_evt


def batch_tab():
    def batch_process(folder: str, clip_model: str, caption_model: str, mode: str, output_mode: str):
        folder = (folder or "").strip().strip('"').strip("'")
        if not folder or not os.path.exists(folder):
            return f"Folder does not exist: {folder}"
        if not os.path.isdir(folder):
            return f"Not a directory: {folder}"
        if mode == "caption" and _normalize_caption_choice(caption_model) is None:
            return "Caption mode requires a caption model (select one or switch Prompt Mode)."

        files = sorted(f for f in os.listdir(folder) if f.lower().endswith((".png", ".jpg", ".jpeg", ".webp", ".bmp")))
        if not files:
            return "Folder has no supported images (.png, .jpg, .jpeg, .webp, .bmp)."

        shared.state.begin(job="batch-interrogate")
        processed = 0
        try:
            load(clip_model, caption_model_name=caption_model)
            ci.config.quiet = True

            captions = [""] * len(files)
            if mode != "negative" and getattr(ci, "caption_model", None) is not None:
                shared.total_tqdm.updateTotal(len(files))
                for idx, file in enumerate(files):
                    try:
                        if shared.state.interrupted:
                            break
                        img = Image.open(os.path.join(folder, file)).convert("RGB")
                        captions[idx] = ci.generate_caption(img)
                    except OSError as e:
                        print(f"{file}: {e}; continuing")
                    finally:
                        shared.total_tqdm.update()

            if not shared.state.interrupted:
                writer = BatchWriter(folder, output_mode)
                shared.total_tqdm.clear()
                shared.total_tqdm.updateTotal(len(files))
                try:
                    for idx, file in enumerate(files):
                        try:
                            if shared.state.interrupted:
                                break
                            img = Image.open(os.path.join(folder, file)).convert("RGB")
                            prompt = interrogate(img, mode, caption=captions[idx] or None)
                            writer.add(file, prompt)
                            processed += 1
                        except OSError as e:
                            print(f"{file}: {e}; continuing")
                        finally:
                            shared.total_tqdm.update()
                finally:
                    writer.close()
        except Exception as e:
            return f"Error ({type(e).__name__}): {e}"
        finally:
            if ci is not None:
                ci.config.quiet = False
                unload()
            shared.state.end()
            shared.total_tqdm.clear()

        status_prefix = "Interrupted" if shared.state.interrupted else "Done"
        return f"{status_prefix}: processed {processed}/{len(files)} images in {folder}"

    with gr.Column():
        with gr.Row():
            folder = gr.Textbox(label="Images folder", value="", interactive=True)
        with gr.Row():
            clip_model = gr.Dropdown(
                get_clip_dropdown_choices(),
                value="ViT-L-14/openai",
                label="CLIP Model",
                elem_classes=["ci-model-dropdown"],
            )
            caption_model = gr.Dropdown(
                get_caption_dropdown_choices(),
                value="blip-large",
                label="Caption Model",
                elem_classes=["ci-model-dropdown", "ci-caption-dropdown"],
            )
            mode = gr.Radio(["caption", "best", "fast", "classic", "negative"], label="Prompt Mode", value="fast")
            output_mode = gr.Dropdown(BATCH_OUTPUT_MODES, value=BATCH_OUTPUT_MODES[0], label="Output Mode")
        with gr.Row():
            button = gr.Button("Go!", variant="primary")
            interrupt = gr.Button("Interrupt")
        status = gr.Textbox(label="Status", value="", interactive=False)

    click_evt = button.click(batch_process, inputs=[folder, clip_model, caption_model, mode, output_mode], outputs=[status])
    interrupt.click(fn=lambda: shared.state.interrupt(), inputs=[], outputs=[])
    return clip_model, caption_model, click_evt


def prompt_tab():
    with gr.Column():
        with gr.Row():
            image = gr.Image(type="pil", label="Image")
            with gr.Column():
                mode = gr.Radio(["best", "fast", "classic", "negative"], label="Mode", value="best")
                clip_model = gr.Dropdown(
                    get_clip_dropdown_choices(),
                    value="ViT-L-14/openai",
                    label="CLIP Model",
                    elem_classes=["ci-model-dropdown"],
                )
                caption_model = gr.Dropdown(
                    get_caption_dropdown_choices(),
                    value="blip-large",
                    label="Caption Model (or None for fast tags)",
                    elem_classes=["ci-model-dropdown", "ci-caption-dropdown"],
                )
        prompt = gr.Textbox(label="Prompt", lines=4)
    with gr.Row():
        button = gr.Button("Generate", variant="primary")
        unload_button = gr.Button("Unload")
    with gr.Row():
        buttons = infotext_utils.create_buttons(["txt2img", "img2img", "inpaint", "extras"])

    click_evt = button.click(image_to_prompt, inputs=[image, mode, clip_model, caption_model], outputs=[prompt])
    unload_button.click(unload, inputs=[], outputs=[])

    for tabname, btn in buttons.items():
        infotext_utils.register_paste_params_button(
            infotext_utils.ParamBinding(
                paste_button=btn,
                tabname=tabname,
                source_text_component=prompt,
                source_image_component=image,
            )
        )
    return clip_model, caption_model, click_evt


def add_tab():
    global low_vram
    low_vram = bool(getattr(shared.cmd_opts, "lowvram", False) or getattr(shared.cmd_opts, "medvram", False))
    device = devices.get_optimal_device()
    if not low_vram and getattr(device, "type", "") == "cuda":
        vram_total = torch.cuda.get_device_properties(device).total_memory
        if vram_total <= 12 * 1024 * 1024 * 1024:
            low_vram = True

    with gr.Blocks(analytics_enabled=False) as ui:
        with gr.Tab("Prompt"):
            p_clip, p_cap, p_evt = prompt_tab()
        with gr.Tab("Analyze"):
            a_clip, a_evt = analyze_tab()
        with gr.Tab("Batch"):
            b_clip, b_cap, b_evt = batch_tab()
        with gr.Tab("About"):
            about_tab()

        dropdowns = [p_clip, p_cap, a_clip, b_clip, b_cap]
        for evt in (p_evt, a_evt, b_evt):
            evt.then(refresh_model_dropdowns, inputs=dropdowns, outputs=dropdowns, show_progress=False)

    return [(ui, "Interrogator", "interrogator")]


def decode_base64_to_image(encoding: str) -> Image.Image:
    if encoding.startswith("data:image/"):
        encoding = encoding.split(";", 1)[1].split(",", 1)[1]
    try:
        return Image.open(BytesIO(base64.b64decode(encoding)))
    except Exception as e:
        raise HTTPException(status_code=500, detail="Invalid encoded image") from e


class InterrogatorAnalyzeRequest(BaseModel):
    image: str = Field(default="", title="Image", description="Base64 encoded image.")
    clip_model_name: str = Field(default="ViT-L-14/openai", title="Model")


class InterrogatorPromptRequest(InterrogatorAnalyzeRequest):
    mode: str = Field(default="fast", title="Mode")
    caption_model_name: str = Field(default="blip-large", title="Caption Model")


def mount_interrogator_api(_: gr.Blocks, app: FastAPI):
    @app.get("/interrogator/models")
    async def api_get_models():
        return get_models()

    @app.post("/interrogator/prompt")
    async def api_get_prompt(analyzereq: InterrogatorPromptRequest):
        if not analyzereq.image:
            raise HTTPException(status_code=400, detail="Image not found")
        img = decode_base64_to_image(analyzereq.image)
        prompt = image_to_prompt(img, analyzereq.mode, analyzereq.clip_model_name, analyzereq.caption_model_name)
        return {"prompt": prompt}

    @app.post("/interrogator/analyze")
    async def api_analyze(analyzereq: InterrogatorAnalyzeRequest):
        if not analyzereq.image:
            raise HTTPException(status_code=400, detail="Image not found")
        img = decode_base64_to_image(analyzereq.image)
        medium_ranks, artist_ranks, movement_ranks, trending_ranks, flavor_ranks = image_analysis(
            img, analyzereq.clip_model_name
        )
        return {
            "medium": medium_ranks,
            "artist": artist_ranks,
            "movement": movement_ranks,
            "trending": trending_ranks,
            "flavor": flavor_ranks,
        }


script_callbacks.on_app_started(mount_interrogator_api)
script_callbacks.on_ui_tabs(add_tab)
