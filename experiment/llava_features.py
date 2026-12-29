"""Extract a frozen repair-query hidden state from pretrained LLaVA-OneVision.

Use one downsampled square view of each damaged sketch. SigLIP positions are
interpolated to its patch grid. The pretrained projector and Qwen2 language
trunk contextualize a reserved <REPAIR> query tied to the embedding of "Repair".
"""
from functools import lru_cache
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import AutoTokenizer, LlavaOnevisionForConditionalGeneration


MODEL_ID = 'llava-hf/llava-onevision-qwen2-0.5b-ov-hf'
REVISION = '74dd0bf867a4cda7950c17663794267c60cf4b40'
WEIGHT_SHA256 = '07b3362c3412de79baf2379e44e5b0b2a8f4b965ebebd11d7b5b3eb4450fe96e'
DEFAULT_WEIGHTS = Path(__file__).resolve().parents[1] / 'runs/weights/llava_onevision_0_5b'


class FrozenLlavaEncoder:
    def __init__(self, weights=DEFAULT_WEIGHTS, device='cuda', vision_size=112):
        self.device = torch.device(device)
        self.dtype = torch.bfloat16 if self.device.type == 'cuda' else torch.float32
        checkpoint = LlavaOnevisionForConditionalGeneration.from_pretrained(
            weights, local_files_only=True, dtype=self.dtype, attn_implementation='sdpa')
        self.backbone = checkpoint.model.requires_grad_(False).eval().to(self.device)
        self.hidden_size = checkpoint.config.text_config.hidden_size
        self.vision_size = vision_size
        config = checkpoint.config
        if (vision_size < config.vision_config.patch_size or vision_size % config.vision_config.patch_size
                or config.vision_feature_layer != -1 or config.vision_feature_select_strategy != 'full'):
            raise ValueError('Expected a complete single-view patch grid and the final OneVision SigLIP layer')
        self.tokenizer = AutoTokenizer.from_pretrained(weights, local_files_only=True)
        self.tokenizer.add_special_tokens({'additional_special_tokens': ['<REPAIR>']},
                                          replace_additional_special_tokens=False)
        self.query_id = self.tokenizer.convert_tokens_to_ids('<REPAIR>')
        repair_token, = self.tokenizer.encode('Repair', add_special_tokens=False)
        self.query_embedding_id = repair_token
        self.prefix = self.tokenizer.encode('<|im_start|>user ', add_special_tokens=False)
        self.assistant = self.tokenizer.encode('<|im_end|><|im_start|>assistant\n<REPAIR>', add_special_tokens=False)

    @lru_cache(maxsize=1024)
    def prompt_suffix(self, prompt):
        tokens = self.tokenizer.encode('\n' + prompt, add_special_tokens=False, truncation=True, max_length=192)
        return tokens + self.assistant

    @torch.no_grad()
    def encode(self, images, prompts):
        """Return [B, hidden_size] for [B,1,H,W] uint8 sketches, white ink = 255."""
        if (images.dtype != torch.uint8 or images.ndim != 4 or images.shape[1] != 1
                or len(images) != len(prompts) or not len(prompts)):
            raise ValueError('Expected one nonempty uint8 single-channel batch with one prompt per sketch')
        # Ink is zero on white paper in the image presented to the language model.
        ink = F.interpolate(images.to(self.device, dtype=torch.float32), (self.vision_size, self.vision_size),
                            mode='area')
        pixels = (1.0 - ink / 127.5).expand(-1, 3, -1, -1).to(self.dtype).contiguous()
        # OneVision selects hidden_states[-1] *before* SigLIP's post_layernorm.
        # Calling the same embedding and encoder directly avoids storing every layer.
        tower = self.backbone.vision_tower.vision_model
        patches = tower.embeddings(pixels, interpolate_pos_encoding=True)
        visual = tower.encoder(inputs_embeds=patches).last_hidden_state
        projected = self.backbone.multi_modal_projector(visual)
        newline = self.backbone.image_newline.view(1, 1, -1).expand(len(images), -1, -1)

        suffixes = [self.prompt_suffix(str(prompt)) for prompt in prompts]
        lengths = [len(s) for s in suffixes]
        pad = self.tokenizer.pad_token_id
        padded = [s + [pad] * (max(lengths) - len(s)) for s in suffixes]
        embed = self.backbone.get_input_embeddings()
        token_ids = torch.tensor(padded, device=self.device)
        # <REPAIR> has its own tokenizer ID; tie its frozen input embedding to
        # the pretrained 'Repair' token. The LM vocabulary and weights stay fixed.
        suffix = embed(token_ids.masked_fill(token_ids == self.query_id, self.query_embedding_id))
        prefix = embed(torch.tensor(self.prefix, device=self.device)).expand(len(images), -1, -1)
        sequence = torch.cat((prefix, projected, newline, suffix), dim=1)
        # Causal attention prevents right-padding *after* the repair query from
        # affecting its representation. Avoiding a padding mask enables fused SDPA.
        last = self.backbone.language_model(inputs_embeds=sequence, use_cache=False).last_hidden_state
        query_positions = (len(self.prefix) + projected.shape[1] + torch.tensor(lengths, device=self.device))
        return last[torch.arange(len(images), device=self.device), query_positions]
