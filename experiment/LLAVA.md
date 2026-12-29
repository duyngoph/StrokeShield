# LLaVA with a sketch decoder

The model takes a damaged sketch and a user prompt and predicts a binary sketch suitable for Scribble ControlNet. Training uses pairs of damaged and intact human drawings from the 104,000-source QuickDraw cohort. The 80/10/10 allocation gives 83,200 training drawings, 10,400 validation drawings and 10,400 reserved test drawings, balanced across 20 categories. [Split verification](../data/quickdraw_80_10_10/reference_summary.json)

The subsequent [held-out comparison](TEST_COMPARISON.md) evaluates this saved decoder alongside direct conditioning, the pilot ViT, two published cleanup networks and a classical repair method.

## Completed DGX Spark run

Three epochs completed on the NVIDIA GB10. Each epoch used all 83,200 training drawings once and evaluated the same 10,400 validation drawings once. The optimizer made 7,800 updates across 249,600 training examples. Raw damaged inputs scored **0.5001** mean stroke F1. Epoch 2 earned the highest validation score, **0.7094**, and its decoder and threshold are saved together. The trainer records the checkpoint and per-corruption validation history in `runs/llava_repair_80_10_10/`.

| Epoch | Mean training loss | Validation stroke F1 | Selected stroke threshold |
|---|---:|---:|---:|
| 1 | 0.1970 | 0.7033 | 0.40 |
| 2 | 0.1470 | **0.7094** | 0.40 |
| 3 | 0.1383 | 0.7059 | 0.40 |

Paired LPIPS-Alex v0.1 to the intact validation sketches fell from **0.2058** for damaged inputs to **0.1020** for repaired sketches. The mean change was −0.1038 (95% paired source-bootstrap interval −0.1062 to −0.1013). All 10,400 comparisons use the same 256 × 256 drawing and corruption as the F1 evaluation. This is a sketch-to-sketch perceptual comparison.

At the selected checkpoint, the decoder removed **85.4% of added ink**, kept **93.5% of surviving correct ink** and restored **4.1% of missing ink** across all validation conditions, including warp. The benefit depended strongly on damage type. For the 800 examples with medium-severity extra strokes, F1 rose from 0.3859 to 0.8841. On medium erasures, F1 changed from 0.9227 to 0.9214. On medium warps it changed from 0.1261 to 0.1280. These results measure repair of sketches at the native 256 × 256 resolution. Visual quality of downstream ControlNet generations requires a separate comparison.

**Prompt sensitivity.** We rescored the saved checkpoint twice on every validation drawing, holding the damaged pixels, decoder and threshold fixed. Correct category prompts reproduced the training log's **0.7094 F1** exactly. Replacing each category with a different one using a fixed cyclic permutation gave **0.6985 F1**. The paired change from wrong to correct was **+0.0109** (95% source-bootstrap interval +0.0103 to +0.0116). The paired change from damaged input to correct-prompt repair was **+0.2093** (+0.2049 to +0.2140). These intervals describe variation across validation drawings at the selected checkpoint. Establishing an advantage over a separately trained image-only decoder would require a matched full-cohort control.

The visual panel shows one prespecified source for each corruption and severity. Each example displays the damaged sketch, the repair and the intact reference. [13 validation examples](../runs/llava_repair_80_10_10/validation_panel.png) · [Case selection and scores](../runs/llava_repair_80_10_10/validation_panel.json)

## Architecture

1. The pretrained LLaVA-OneVision Qwen2-0.5B backbone receives a single 112 × 112 view of the damaged drawing. Its SigLIP vision encoder produces an 8 × 8 grid of visual tokens with interpolated positional embeddings. The original multimodal projector maps those tokens into Qwen's embedding space.
2. Qwen processes the visual tokens, the text prompt and a final `<REPAIR>` query in one sequence. The query has a reserved tokenizer ID with its frozen input embedding tied to the existing word “Repair.” Its final 896-dimensional hidden state depends on both inputs. This single-view configuration makes full-cohort training practical on the DGX Spark. [Encoder implementation](llava_features.py) · [LLaVA-OneVision paper](https://arxiv.org/abs/2408.03326) · [Pretrained checkpoint](https://huggingface.co/llava-hf/llava-onevision-qwen2-0.5b-ov-hf)
3. In parallel, a convolutional encoder reads the full 256 × 256 damaged sketch. A learned projection of the query state scales and shifts 32 feature channels. A spatial decoder upsamples these features and combines them with higher-resolution encoder features through skip connections. It predicts a per-pixel logit correction to the input, so the result can add missing ink and remove stray ink. The encoder–decoder and conditioning projection have **99,921 trainable parameters**. All pretrained LLaVA weights are frozen. The special-token interface is inspired by LISA's mask decoder. [Sketch decoder](train_llava_repair.py) · [LISA paper](https://arxiv.org/abs/2308.00692)

## Training and model selection

Each epoch draws one whole-canvas training example per source. Within each category, examples are balanced across ten conditions comprising intact drawings and three severities of erasure, extra ink and mixed damage. The condition assignment rotates and damage is regenerated deterministically across epochs. Validation uses one fixed view per source, balanced over the ten conditions plus three severities of warp. Each of the 13 validation conditions has 800 independent drawings. The class-derived prompt is a short phrase such as “a photo of a bicycle.”

The loss combines pixel-weighted binary cross-entropy and soft Dice. Pixels changed by the corruption receive additional weight during training. The decoder receives only the damaged drawing and the LLaVA state. Validation compares the recovered sketch with the intact drawing and scores raw input on the same examples. Selection maximizes mean per-drawing stroke F1 over seven probability thresholds from 0.3 through 0.9 and over epochs. Missing-ink recall, added-ink removal and surviving-ink retention pool pixels across the selected cases. Validation results describe model selection performance. The subsequent test evaluation uses the frozen checkpoint and threshold selected here.

## Reproduce

From the project root, use the CUDA experiment environment with Transformers 4.56.2. The first command downloads the pinned public pretrained backbone. The two remaining commands verify the dataset and run three epochs, amounting to 7,800 optimizer updates at batch size 32. The trainer saves the model, optimizer and split cursor periodically, and resumes automatically when the same output directory is used.

```bash
.venv-experiment/bin/hf download llava-hf/llava-onevision-qwen2-0.5b-ov-hf \
  model.safetensors config.json tokenizer.json tokenizer_config.json added_tokens.json \
  chat_template.json preprocessor_config.json processor_config.json special_tokens_map.json merges.txt vocab.json \
  --revision 74dd0bf867a4cda7950c17663794267c60cf4b40 \
  --local-dir runs/weights/llava_onevision_0_5b
.venv-experiment/bin/python experiment/resplit_quickdraw.py
.venv-experiment/bin/python -u experiment/train_llava_repair.py \
  --batch-size 32 --workers 4 --vision-size 112 --device cuda --epochs 3
```

After training, run `.venv-experiment/bin/python experiment/llava_prompt_validation.py` to reproduce the prompt comparison and `.venv-experiment/bin/python experiment/llava_validation_panel.py` to render the selected examples. The command `.venv-experiment/bin/python experiment/llava_sketch_lpips.py` reproduces the perceptual scores with the project's cached LPIPS-Alex weights.

The SHA-256 digest of the pretrained safetensors file is `07b3362c3412de79baf2379e44e5b0b2a8f4b965ebebd11d7b5b3eb4450fe96e`. To use the model, load the trained decoder from `runs/llava_repair_80_10_10/best.pt` together with the local backbone.

## Repair a user sketch

```bash
.venv-experiment/bin/python experiment/repair_sketch.py my_sketch.png "a photo of a bicycle" \
  --model llava --output runs/my_llava_bicycle
```

The command expects dark ink on light paper by default. Use `--ink light` for light ink on black. It writes the native 256 × 256 white-ink ControlNet condition to `repaired.png`. Adding `--generate` renders a 512 × 512 image using the existing frozen Stable Diffusion 1.5 and Scribble ControlNet pipeline.

We verified this entry point with the panel's medium mixed-damage bird and prompt “a photo of a bird.” Its repaired sketch scored 0.8509 F1 against the intact drawing, matching its batch evaluation. The single diffusion output demonstrates compatibility. [Damaged input](../runs/llava_repair_80_10_10/example/damaged.png) · [Repaired ControlNet condition](../runs/llava_repair_80_10_10/example/repaired.png) · [Generated image](../runs/llava_repair_80_10_10/example/generated.png)
