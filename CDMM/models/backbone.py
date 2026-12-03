from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision.models._utils import IntermediateLayerGetter

from util.misc import NestedTensor, is_main_process

from .position_encoding import build_position_encoding

class FrozenBatchNorm2d(torch.nn.Module):
    """
    BatchNorm2d where the batch statistics and the affine parameters are fixed.

    Copy-paste from torchvision.misc.ops with added eps before rqsrt,
    without which any other models than torchvision.models.resnet[18,34,50,101]
    produce nans.
    """
    def __init__(self, n, eps=1e-5):
        super(FrozenBatchNorm2d, self).__init__()
        self.register_buffer("weight", torch.ones(n))
        self.register_buffer("bias", torch.zeros(n))
        self.register_buffer("running_mean", torch.zeros(n))
        self.register_buffer("running_var", torch.ones(n))
        self.eps = eps

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        num_batches_tracked_key = prefix + 'num_batches_tracked'
        if num_batches_tracked_key in state_dict:
            del state_dict[num_batches_tracked_key]

        super(FrozenBatchNorm2d, self)._load_from_state_dict(
            state_dict, prefix, local_metadata, strict,
            missing_keys, unexpected_keys, error_msgs)

    def forward(self, x):
        # move reshapes to the beginning to make it fuser-friendly
        w = self.weight.reshape(1, -1, 1, 1)
        b = self.bias.reshape(1, -1, 1, 1)
        rv = self.running_var.reshape(1, -1, 1, 1)
        rm = self.running_mean.reshape(1, -1, 1, 1)
        eps = self.eps
        scale = w * (rv + eps).rsqrt()
        bias = b - rm * scale
        return x * scale + bias


class BackboneBase(nn.Module):
    def __init__(self, backbone: nn.Module, train_backbone: bool, return_interm_layers: bool, args):
        super().__init__()
        self.args = args
        self.backbone = backbone

        # Settings for freezing backbone
        assert 0 <= args.freeze_backbone_at_layer <= 4
        for name, parameter in backbone.named_parameters(): parameter.requires_grad_(False)  # First freeze all
        if train_backbone:
            if args.freeze_backbone_at_layer == 0:
                for name, parameter in backbone.named_parameters():
                    if 'layer1' in name or 'layer2' in name or 'layer3' in name or 'layer4' in name:
                        parameter.requires_grad_(True)
            elif args.freeze_backbone_at_layer == 1:
                for name, parameter in backbone.named_parameters():
                    if 'layer2' in name or 'layer3' in name or 'layer4' in name:
                        parameter.requires_grad_(True)
            elif args.freeze_backbone_at_layer == 2:
                for name, parameter in backbone.named_parameters():
                    if 'layer3' in name or 'layer4' in name:
                        parameter.requires_grad_(True)
            elif args.freeze_backbone_at_layer == 3:
                for name, parameter in backbone.named_parameters():
                    if 'layer4' in name:
                        parameter.requires_grad_(True)
            elif args.freeze_backbone_at_layer == 4:
                pass
            else:
                raise RuntimeError

        if return_interm_layers:
            return_layers = {"layer2": "0", "layer3": "1", "layer4": "2"}
            self.strides = [8, 16, 32]
            self.num_channels = [512, 1024, 2048]
        else:
            return_layers = {'layer4': "0"}
            self.strides = [32]
            self.num_channels = [2048]
        self.body = IntermediateLayerGetter(backbone, return_layers=return_layers)

    def support_encoding_net(self, x, return_interm_layers=False):
        out: Dict[str, NestedTensor] = {}
        m = x.mask
        # x = self.meta_conv(x.tensors)
        x = self.backbone.conv1(x.tensors)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)
        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        if return_interm_layers:
            mask = F.interpolate(m[None].float(), size=x.shape[-2:]).to(torch.bool)[0]
            out['0'] = NestedTensor(x, mask)

        x = self.backbone.layer3(x)
        if return_interm_layers:
            mask = F.interpolate(m[None].float(), size=x.shape[-2:]).to(torch.bool)[0]
            out['1'] = NestedTensor(x, mask)

        x = self.backbone.layer4(x)
        if return_interm_layers:
            mask = F.interpolate(m[None].float(), size=x.shape[-2:]).to(torch.bool)[0]
            out['2'] = NestedTensor(x, mask)

        if return_interm_layers:
            return out
        else:
            mask = F.interpolate(m[None].float(), size=x.shape[-2:]).to(torch.bool)[0]
            out['0'] = NestedTensor(x, mask)
            return out

    def forward(self, tensor_list: NestedTensor):
        xs = self.body(tensor_list.tensors)
        out: Dict[str, NestedTensor] = {}
        for name, x in xs.items():
            m = tensor_list.mask
            assert m is not None
            mask = F.interpolate(m[None].float(), size=x.shape[-2:]).to(torch.bool)[0]
            out[name] = NestedTensor(x, mask)
        return out


class Backbone(BackboneBase):
    """ResNet backbone with frozen BatchNorm."""
    def __init__(self,
                 name: str,
                 train_backbone: bool,
                 return_interm_layers: bool,
                 args):
        self.args = args
        dilation = args.dilation
        norm_layer = FrozenBatchNorm2d
        backbone = getattr(torchvision.models, name)(
            replace_stride_with_dilation=[False, False, dilation],
            pretrained=is_main_process() and not bool(args.resume), norm_layer=norm_layer)
        assert name not in ('resnet18', 'resnet34'), "number of channels are hard coded, cannot use res18 & res34."
        super().__init__(backbone, train_backbone, return_interm_layers, args)
        if dilation:
            self.strides[-1] = self.strides[-1] // 2


class CLIPRN101Backbone(nn.Module):
    """Frozen CLIP RN101 visual tower with a DETR feature-map interface."""

    # Dataset transforms are inherited from Meta-DETR and use ImageNet stats.
    _imagenet_mean = (0.485, 0.456, 0.406)
    _imagenet_std = (0.229, 0.224, 0.225)
    _clip_mean = (0.48145466, 0.4578275, 0.40821073)
    _clip_std = (0.26862954, 0.26130258, 0.27577711)

    def __init__(self, visual, return_interm_layers=False):
        super().__init__()
        self.visual = visual
        self.return_interm_layers = return_interm_layers
        self.strides = [8, 16, 32] if return_interm_layers else [32]
        self.num_channels = [512, 1024, 2048] if return_interm_layers else [2048]
        self.register_buffer("imagenet_mean", torch.tensor(self._imagenet_mean).view(1, 3, 1, 1))
        self.register_buffer("imagenet_std", torch.tensor(self._imagenet_std).view(1, 3, 1, 1))
        self.register_buffer("clip_mean", torch.tensor(self._clip_mean).view(1, 3, 1, 1))
        self.register_buffer("clip_std", torch.tensor(self._clip_std).view(1, 3, 1, 1))
        for parameter in self.visual.parameters():
            parameter.requires_grad_(False)
        self.visual.eval()

    def train(self, mode=True):
        # CLIP is frozen in the paper, including its batch-normalization state.
        super().train(False)
        self.visual.eval()
        return self

    def _normalize_for_clip(self, tensors):
        pixels = tensors * self.imagenet_std + self.imagenet_mean
        return (pixels - self.clip_mean) / self.clip_std

    def _feature_maps(self, tensors):
        visual = self.visual
        x = self._normalize_for_clip(tensors).to(visual.conv1.weight.dtype)
        x = visual.relu1(visual.bn1(visual.conv1(x)))
        x = visual.relu2(visual.bn2(visual.conv2(x)))
        x = visual.relu3(visual.bn3(visual.conv3(x)))
        x = visual.avgpool(x)
        x = visual.layer1(x)
        layer2 = visual.layer2(x)
        layer3 = visual.layer3(layer2)
        layer4 = visual.layer4(layer3)
        if self.return_interm_layers:
            return {"0": layer2.float(), "1": layer3.float(), "2": layer4.float()}
        return {"0": layer4.float()}

    def forward(self, tensor_list):
        features = self._feature_maps(tensor_list.tensors)
        output = {}
        for name, feature in features.items():
            mask = F.interpolate(
                tensor_list.mask[None].float(), size=feature.shape[-2:]
            ).to(torch.bool)[0]
            output[name] = NestedTensor(feature, mask)
        return output

    def support_encoding_net(self, tensor_list, return_interm_layers=False):
        if return_interm_layers != self.return_interm_layers:
            # Meta-DETR asks for False in the supported one-level setup.
            if return_interm_layers:
                raise ValueError("CLIP backbone was not built for intermediate features")
        return self.forward(tensor_list)


class Joiner(nn.Sequential):
    def __init__(self, backbone, position_embedding):
        super().__init__(backbone, position_embedding)
        self.strides = backbone.strides
        self.num_channels = backbone.num_channels

    def forward(self, tensor_list: NestedTensor):
        xs = self[0](tensor_list)
        out: List[NestedTensor] = []
        pos = []
        for name, x in sorted(xs.items()):
            out.append(x)

        # position encoding
        for x in out:
            pos.append(self[1](x).to(x.tensors.dtype))

        return out, pos

    def forward_supp_branch(self, tensor_list: NestedTensor, return_interm_layers=False):
        xs = self[0].support_encoding_net(tensor_list, return_interm_layers=return_interm_layers)
        out: List[NestedTensor] = []
        pos = []
        for name, x in sorted(xs.items()):
            out.append(x)

        # position encoding
        for x in out:
            pos.append(self[1](x).to(x.tensors.dtype))

        return out, pos

def build_backbone(args):
    position_embedding = build_position_encoding(args)
    train_backbone = args.lr_backbone > 0
    return_interm_layers = (args.num_feature_levels > 1)  # default 1
    if args.backbone.lower() in ('clip_rn101', 'clip-rn101', 'clip'):
        try:
            import clip
        except ImportError as error:
            raise RuntimeError(
                "the CLIP RN101 backbone requires OpenAI CLIP; see README.md"
            ) from error
        clip_model, _ = clip.load(
            "RN101", device="cpu", download_root=getattr(args, "clip_download_root", None)
        )
        backbone = CLIPRN101Backbone(clip_model.visual, return_interm_layers)
        del clip_model
    else:
        backbone = Backbone(args.backbone, train_backbone, return_interm_layers, args)
    model = Joiner(backbone, position_embedding)
    return model
