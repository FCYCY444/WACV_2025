"""Cross-domain multimodal few-shot detector described in FSLwLLM_IJCV.

The detector keeps Meta-DETR's query/support structure and uses the configured
ResNet-family visual backbone. A frozen CLIP text tower is used once, during
initialization, to build a compact bank of category-level rich-text features.
Consequently the CLIP text tower is not part of the training graph.
"""

import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from .attention import MultiModalAggregationAttention
from .meta_detr import MetaDETR
from util import box_ops


class SharedMultiModalAttention(nn.Module):
    """Paper A1 shared by query, support, and semantic feature streams."""

    def __init__(self, hidden_dim, num_heads=8, dropout=0.1):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, features, padding_mask=None, positions=None):
        query_and_key = features if positions is None else features + positions
        attended, _ = self.attention(
            query_and_key, query_and_key, features,
            key_padding_mask=padding_mask,
            need_weights=False,
        )
        return self.norm(features + self.dropout(attended))


class MultiModalPrototypeAggregator(nn.Module):
    """Use shared A1 on semantics and average paired visual/text prototypes."""

    def __init__(self, hidden_dim, text_dim, num_heads=8, dropout=0.1):
        super().__init__()
        if hidden_dim % num_heads:
            raise ValueError("hidden_dim must be divisible by text attention heads")
        self.text_projection = nn.Linear(text_dim, hidden_dim)
        self.shared_attention = SharedMultiModalAttention(
            hidden_dim, num_heads, dropout
        )

    def forward(self, vision_prototypes, semantic_prototypes, episode_size):
        if vision_prototypes.ndim != 2 or semantic_prototypes.ndim != 2:
            raise ValueError("prototype tensors must have shape [support, channels]")
        if vision_prototypes.shape[0] != semantic_prototypes.shape[0]:
            raise ValueError("vision and semantic support counts differ")
        if vision_prototypes.shape[0] % episode_size:
            raise ValueError("support count must be divisible by episode_size")

        episodes = vision_prototypes.shape[0] // episode_size
        # Meta-DETR stores its RoI prototype as a probability because the next
        # attention consumes both logit(S) and S.  Refine in logit space.
        vision = torch.logit(vision_prototypes.clamp(1e-5, 1 - 1e-5))
        semantic = self.text_projection(semantic_prototypes)
        vision = vision.view(episodes, episode_size, -1).transpose(0, 1)
        semantic = semantic.view(episodes, episode_size, -1).transpose(0, 1)

        # Vision feature maps have already passed through this exact A1 module
        # before RoIAlign.  Semantic category features use the same parameters.
        semantic = self.shared_attention(semantic.transpose(0, 1)).transpose(0, 1)

        # Concatenating each paired modality along a two-element modality axis
        # and averaging is exactly the elementwise mean below.
        fused = 0.5 * (vision + semantic)
        return fused.transpose(0, 1).reshape(-1, fused.shape[-1]).sigmoid()


class RectificationDecoderLayer(nn.Module):
    """Explicit masked semantic attention followed by visual A3 attention."""

    def __init__(self, hidden_dim, num_heads, dropout):
        super().__init__()
        self.semantic_attention = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.visual_attention = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.linear1 = nn.Linear(hidden_dim, hidden_dim * 4)
        self.linear2 = nn.Linear(hidden_dim * 4, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.norm3 = nn.LayerNorm(hidden_dim)

    def forward(self, semantic, visual_memory, causal_mask, padding_mask):
        attended, _ = self.semantic_attention(
            semantic, semantic, semantic,
            attn_mask=causal_mask,
            key_padding_mask=padding_mask,
            need_weights=False,
        )
        semantic = self.norm1(semantic + self.dropout(attended))
        attended, _ = self.visual_attention(
            semantic, visual_memory, visual_memory, need_weights=False
        )
        semantic = self.norm2(semantic + self.dropout(attended))
        transformed = self.linear2(
            self.dropout(F.gelu(self.linear1(semantic)))
        )
        return self.norm3(semantic + self.dropout(transformed))


class BidirectionalSemanticRectifier(nn.Module):
    """Paper A3 with left-to-right/right-to-left generation (Eq. 4--6)."""

    def __init__(self, hidden_dim, text_dim, vocab_size=49408, num_heads=8,
                 num_layers=2, dropout=0.1, padding_idx=0):
        super().__init__()
        self.padding_idx = padding_idx
        self.token_embedding = nn.Embedding(vocab_size, hidden_dim, padding_idx=padding_idx)
        self.context_projection = (
            nn.Identity() if text_dim == hidden_dim
            else nn.Linear(text_dim, hidden_dim)
        )
        self.forward_decoder = nn.ModuleList([
            RectificationDecoderLayer(hidden_dim, num_heads, dropout)
            for _ in range(num_layers)
        ])
        self.backward_decoder = nn.ModuleList([
            RectificationDecoderLayer(hidden_dim, num_heads, dropout)
            for _ in range(num_layers)
        ])
        self.output_projection = nn.Linear(hidden_dim, vocab_size, bias=False)
        self.output_projection.weight = self.token_embedding.weight
        self.memory_norm = nn.LayerNorm(hidden_dim)

    @staticmethod
    def _causal_mask(length, device):
        return torch.triu(
            torch.full((length, length), float("-inf"), device=device), diagonal=1
        )

    def _reverse_valid_tokens(self, token_ids, token_context):
        reversed_ids = token_ids.new_full(token_ids.shape, self.padding_idx)
        reversed_context = token_context.new_zeros(token_context.shape)
        lengths = token_ids.ne(self.padding_idx).sum(dim=1)
        for row, length in enumerate(lengths.tolist()):
            reversed_ids[row, :length] = token_ids[row, :length].flip(0)
            reversed_context[row, :length] = token_context[row, :length].flip(0)
        return reversed_ids, reversed_context

    def _direction_loss(self, decoder, token_ids, token_context, memory):
        decoder_ids = token_ids[:, :-1]
        target_ids = token_ids[:, 1:]
        decoder_context = token_context[:, :-1]
        semantic = (
            self.token_embedding(decoder_ids) + self.context_projection(decoder_context)
        )
        padding_mask = decoder_ids.eq(self.padding_idx)
        causal_mask = self._causal_mask(semantic.shape[1], semantic.device)
        visual_memory = self.memory_norm(memory).unsqueeze(1)
        for layer in decoder:
            semantic = layer(
                semantic, visual_memory, causal_mask, padding_mask
            )
        logits = self.output_projection(semantic)
        return F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            target_ids.reshape(-1),
            ignore_index=self.padding_idx,
        )

    def forward(self, hybrid_prototypes, token_ids, token_context):
        forward_loss = self._direction_loss(
            self.forward_decoder, token_ids, token_context, hybrid_prototypes
        )
        reverse_ids, reverse_context = self._reverse_valid_tokens(token_ids, token_context)
        backward_loss = self._direction_loss(
            self.backward_decoder, reverse_ids, reverse_context, hybrid_prototypes
        )
        return 0.5 * (forward_loss + backward_loss)


def load_rich_text_descriptions(path):
    """Load ``{category_id: text}`` from common JSON annotation layouts."""
    with Path(path).open("r") as handle:
        payload = json.load(handle)
    if isinstance(payload, dict) and "categories" in payload:
        payload = payload["categories"]
    if isinstance(payload, dict):
        descriptions = {}
        for key, value in payload.items():
            if isinstance(value, str):
                descriptions[int(key)] = value
            elif isinstance(value, dict):
                class_id = int(value.get("category_id", value.get("id", key)))
                text = value.get("text", value.get("description", value.get("rich_text")))
                if text is not None:
                    descriptions[class_id] = text
        return descriptions
    if isinstance(payload, list):
        descriptions = {}
        for item in payload:
            raw_id = item.get("category_id", item.get("id"))
            if raw_id is None:
                raise ValueError("each rich-text entry needs category_id or id")
            class_id = int(raw_id)
            text = item.get("text", item.get("description", item.get("rich_text")))
            if text is None:
                raise ValueError("each rich-text entry needs text, description, or rich_text")
            descriptions[class_id] = text
        return descriptions
    raise ValueError("rich-text JSON must be an object, a list, or contain categories")


class CDMM(MetaDETR):
    """Meta-DETR with rich-text aggregation and semantic rectification."""

    def __init__(self, args, *model_args, **model_kwargs):
        super().__init__(args, *model_args, **model_kwargs)
        text_dim = getattr(args, "text_embedding_dim", 512)
        text_heads = getattr(args, "text_attention_heads", args.nheads)
        self.multimodal_aggregator = MultiModalPrototypeAggregator(
            self.hidden_dim, text_dim, text_heads, args.dropout
        )
        self.semantic_rectifier = BidirectionalSemanticRectifier(
            self.hidden_dim,
            self.hidden_dim,
            vocab_size=getattr(args, "text_vocab_size", 49408),
            num_heads=text_heads,
            num_layers=getattr(args, "rectifier_layers", 2),
            dropout=args.dropout,
        )
        # A2 replaces only the first encoder layer, matching selective
        # meta-learning in Sec. 3.3 and leaving Meta-DETR otherwise intact.
        first_encoder_layer = self.transformer.encoder.layers[0]
        first_encoder_layer.siamese_attn = MultiModalAggregationAttention(
            self.hidden_dim
        )
        # Shared A1 above replaces (rather than precedes) the first encoder
        # layer's visual-only deformable self-attention.
        first_encoder_layer.skip_self_attention = True

        context_length = getattr(args, "text_context_length", 77)
        self.register_buffer(
            "rich_text_token_ids",
            torch.zeros(self.num_classes, context_length, dtype=torch.long),
        )
        self.register_buffer(
            "rich_text_token_features",
            torch.zeros(self.num_classes, context_length, text_dim),
        )
        self.register_buffer(
            "rich_text_prototypes", torch.zeros(self.num_classes, text_dim)
        )
        self.register_buffer(
            "rich_text_available", torch.zeros(self.num_classes, dtype=torch.bool)
        )
        self._last_visual_category_codes = None

    def _apply_shared_a1(self, features, masks, positions=None):
        refined = []
        if positions is None:
            positions = [None] * len(features)
        for feature, mask, position in zip(features, masks, positions):
            batch_size, channels, height, width = feature.shape
            tokens = feature.flatten(2).transpose(1, 2)
            position_tokens = (
                None if position is None
                else position.flatten(2).transpose(1, 2)
            )
            tokens = self.multimodal_aggregator.shared_attention(
                tokens, mask.flatten(1), position_tokens
            )
            refined.append(
                tokens.transpose(1, 2).reshape(
                    batch_size, channels, height, width
                )
            )
        return refined

    def refine_query_features(self, features, masks, positions=None):
        return self._apply_shared_a1(features, masks, positions)

    def refine_support_features(self, features, masks, positions=None):
        return self._apply_shared_a1(features, masks, positions)

    def build_task_prototypes(self, batch_size, device):
        # T has n + 1 sinusoidally initialized entries, including background.
        values = torch.zeros(
            self.args.episode_size + 1, self.hidden_dim, device=device
        )
        return self.task_positional_encoding(values).unsqueeze(0).expand(
            batch_size, -1, -1
        )

    def set_rich_text_features(self, class_ids, token_ids, token_features, prototypes):
        """Install precomputed frozen text features (also useful for tests)."""
        class_ids = torch.as_tensor(class_ids, dtype=torch.long, device=self.rich_text_available.device)
        if class_ids.numel() == 0:
            raise ValueError("no rich-text descriptions were provided")
        if class_ids.min() < 0 or class_ids.max() >= self.num_classes:
            raise ValueError("a rich-text category id is outside the detector class range")
        expected_tokens = self.rich_text_token_ids.shape[1:]
        expected_features = self.rich_text_token_features.shape[1:]
        if tuple(token_ids.shape[1:]) != tuple(expected_tokens):
            raise ValueError("token IDs do not match configured text_context_length")
        if tuple(token_features.shape[1:]) != tuple(expected_features):
            raise ValueError("CLIP token features do not match configured text dimensions")
        if prototypes.shape[1] != self.rich_text_prototypes.shape[1]:
            raise ValueError("CLIP prototypes do not match text_embedding_dim")
        self.rich_text_token_ids[class_ids] = token_ids.to(self.rich_text_token_ids)
        self.rich_text_token_features[class_ids] = token_features.to(self.rich_text_token_features)
        self.rich_text_prototypes[class_ids] = F.normalize(
            prototypes.to(self.rich_text_prototypes), dim=-1
        )
        self.rich_text_available[class_ids] = True

    @torch.no_grad()
    def initialize_rich_text(self, path, clip_model_name="RN101", device="cpu",
                             download_root=None):
        """Encode fixed descriptions with a frozen OpenAI CLIP text tower."""
        try:
            import clip
        except ImportError as error:
            raise RuntimeError(
                "CDMM rich-text initialization requires OpenAI CLIP "
                "(pip install git+https://github.com/openai/CLIP.git)"
            ) from error

        descriptions = load_rich_text_descriptions(path)
        class_ids = sorted(descriptions)
        texts = [descriptions[class_id] for class_id in class_ids]
        clip_model, _ = clip.load(clip_model_name, device=device, download_root=download_root)
        clip_model.eval()
        token_ids = clip.tokenize(
            texts, context_length=self.rich_text_token_ids.shape[1], truncate=True
        ).to(device)

        dtype = clip_model.dtype
        tokens = clip_model.token_embedding(token_ids).to(dtype)
        tokens = tokens + clip_model.positional_embedding[:tokens.shape[1]].to(dtype)
        tokens = clip_model.transformer(tokens.permute(1, 0, 2)).permute(1, 0, 2)
        token_features = clip_model.ln_final(tokens).float()
        eot_positions = token_ids.argmax(dim=-1)
        prototypes = token_features[torch.arange(len(texts), device=token_ids.device), eot_positions]
        prototypes = prototypes @ clip_model.text_projection.float()
        self.set_rich_text_features(
            class_ids, token_ids.cpu(), token_features.cpu(), prototypes.cpu()
        )
        del clip_model

    def _require_text_for(self, class_ids):
        class_ids = class_ids.long()
        if class_ids.min() < 0 or class_ids.max() >= self.num_classes:
            raise ValueError("support category id is outside the detector class range")
        missing = class_ids[~self.rich_text_available[class_ids]].unique().tolist()
        if missing:
            raise RuntimeError("missing rich-text features for category IDs: {}".format(missing))

    def compute_category_codes(self, supp_samples, supp_targets, supp_class_ids=None):
        if supp_class_ids is None:
            raise ValueError("CDMM needs supp_class_ids to select rich-text prototypes")
        self._require_text_for(supp_class_ids)
        vision_codes = super().compute_category_codes(
            supp_samples, supp_targets, supp_class_ids
        )
        self._last_visual_category_codes = vision_codes
        semantic = self.rich_text_prototypes[supp_class_ids.long()]
        return [
            self.multimodal_aggregator(code, semantic, self.args.episode_size)
            for code in vision_codes
        ]

    def compute_training_auxiliary_outputs(self, query_features, query_masks,
                                           supp_class_ids, category_codes,
                                           targets=None):
        if self._last_visual_category_codes is None:
            raise RuntimeError("visual support prototypes were not computed")
        if targets is None:
            raise RuntimeError("rectification requires query targets during training")
        query = query_features[0]
        visual = torch.logit(
            self._last_visual_category_codes[-1].clamp(1e-5, 1 - 1e-5)
        )
        height, width = query.shape[-2:]
        scale = query.new_tensor([width, height, width, height])
        hybrid_prototypes = []
        matched_class_ids = []

        # Build p only for categories actually present in each query.  RoIAlign
        # prevents unrelated foreground/background pixels from contaminating
        # the semantic reconstruction target.
        for batch_index, target in enumerate(targets):
            target_labels = target["labels"].long()
            target_boxes = box_ops.box_cxcywh_to_xyxy(target["boxes"]) * scale
            for support_index, class_id in enumerate(supp_class_ids.long()):
                matched = target_labels == class_id
                if not matched.any():
                    continue
                query_instances = torchvision.ops.roi_align(
                    query[batch_index:batch_index + 1],
                    [target_boxes[matched]],
                    output_size=(1, 1),
                    spatial_scale=1.0,
                    aligned=True,
                ).flatten(1).mean(0)
                hybrid_prototypes.append(
                    0.5 * (visual[support_index] + query_instances)
                )
                matched_class_ids.append(class_id)

        if not hybrid_prototypes:
            return {"loss_rectification": query.sum() * 0.0}

        hybrid = torch.stack(hybrid_prototypes)
        class_ids = torch.stack(matched_class_ids)
        token_ids = self.rich_text_token_ids[class_ids]
        token_features = self.multimodal_aggregator.text_projection(
            self.rich_text_token_features[class_ids]
        )
        # The same A1 parameters used on support and query visual maps refine
        # the complete rich-text token sequence before A3 decoding.
        token_features = self.multimodal_aggregator.shared_attention(
            token_features, token_ids.eq(self.semantic_rectifier.padding_idx)
        )
        loss = self.semantic_rectifier(
            hybrid,
            token_ids,
            token_features,
        )
        return {"loss_rectification": loss}
