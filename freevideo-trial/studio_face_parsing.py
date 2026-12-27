"""Face parsing for the face detailer (PR #106): facexlib's
BiSeNet, ported, so the detailer's blend follows the face.

The detailer (studio_face_detailer) blends each redrawn face
crop back through a rectangular feather mask: the redraw
overwrites everything in the box, hair and background
included, and the seam is a rectangle softened. The parsing
pipelines (facexlib / GFPGAN lineage) do better: a BiSeNet
segments the face into 19 part classes, and the blend mask
is the FACE -- skin and features -- so the redraw lands only
where a face actually is and the seam follows the jawline.

This module is the port of facexlib's parsing BiSeNet
(xinntao/facexlib, facexlib/parsing/bisenet.py, itself the
face-parsing.PyTorch BiSeNet: a ResNet-18 ContextPath with
attention refinement, a feature-fusion module, and three
output heads), plus the house-shaped surface around it:

  * mask_from_labels(label_image) -- the pure part: a PIL
    label map (pixel value = class id) -> a PIL 'L' face
    mask. PIL-only, testable in the bare CI posture.
  * ParsingMask(weights_path) -- the lazy torch part: a
    callable crop -> mask (or None when it cannot run), the
    shape studio_face_detailer.detail_faces consumes.
  * installed_parsing() -- resolves the managed component
    (catalog row 'face-parsing-bisenet', hash-pinned in
    image_models.json) through the Models hub; returns None
    when the component is not installed, so every caller
    keeps today's behavior byte-identically (side-by-side).

Checkpoint discipline: the weights load with
weights_only=True (the EVA rule from PR #92 -- a .pth is a
pickle container and arbitrary pickle execution is never
accepted) and load_state_dict(strict=True): a port whose
keys disagree with the pinned checkpoint fails NAMED at
first use, never silently half-loaded. The deploy canary
exercises exactly that load against the staged weights.
"""
from pathlib import Path

# The CelebAMask-HQ label set facexlib's BiSeNet is trained
# on, in checkpoint order. The face mask is skin + features
# + ears: what a redraw may touch. Hair, neck, cloth, hat
# and background are NOT face -- the redraw leaves them
# alone, which is the whole point of parsing the blend.
LABELS = ('background', 'skin', 'l_brow', 'r_brow', 'l_eye',
          'r_eye', 'eye_g', 'l_ear', 'r_ear', 'ear_r', 'nose',
          'mouth', 'u_lip', 'l_lip', 'neck', 'neck_l', 'cloth',
          'hair', 'hat')
FACE_CLASSES = frozenset(
    i for i, name in enumerate(LABELS)
    if name not in ('background', 'neck', 'neck_l', 'cloth',
                    'hair', 'hat'))
# The square the network consumes (facexlib's parsing runs
# at 512 on the aligned face; the detailer feeds it the
# expanded crop, resized -- parsing is a mask, not a
# measurement, so the crop's aspect rides along).
PARSING_SIZE = 512
COMPONENT_ID = 'face-parsing-bisenet'


def mask_from_labels(label_image):
    """A PIL label map (mode 'L', pixel value = class id)
    -> a PIL 'L' mask, 255 where the class is a face class,
    0 elsewhere. Pure PIL: the point table IS the class
    decision, reviewable at a glance."""
    table = [255 if i in FACE_CLASSES else 0 for i in range(256)]
    return label_image.point(table)


def build_bisenet(torch, num_classes=len(LABELS)):
    """The BiSeNet architecture, ported from facexlib's
    parsing module (the face-parsing.PyTorch design): a
    ResNet-18 ContextPath returning 1/8, 1/16 and 1/32
    features, attention refinement on the two deeper scales,
    a global-average context branch, a feature-fusion module
    joining the refined context to the 1/8 features, and
    three output heads (the fused head is the inference
    output; the two auxiliary heads are training-only in the
    original and are kept so the checkpoint's keys have
    exactly one home each)."""
    import torch.nn as nn
    import torch.nn.functional as F

    class ConvBNReLU(nn.Module):
        def __init__(self, in_chan, out_chan, ks=3, stride=1,
                     padding=1, bias=False):
            super().__init__()
            self.conv = nn.Conv2d(in_chan, out_chan,
                                  kernel_size=ks, stride=stride,
                                  padding=padding, bias=bias)
            self.bn = nn.BatchNorm2d(out_chan)
            self.relu = nn.ReLU(inplace=True)

        def forward(self, x):
            return self.relu(self.bn(self.conv(x)))

    class BiSeNetOutput(nn.Module):
        def __init__(self, in_chan, mid_chan, n_classes):
            super().__init__()
            self.conv = ConvBNReLU(in_chan, mid_chan, ks=3,
                                   stride=1, padding=1)
            self.conv_out = nn.Conv2d(mid_chan, n_classes,
                                      kernel_size=1, bias=False)

        def forward(self, x):
            return self.conv_out(self.conv(x))

    class AttentionRefinementModule(nn.Module):
        def __init__(self, in_chan, out_chan):
            super().__init__()
            self.conv = ConvBNReLU(in_chan, out_chan, ks=3,
                                   stride=1, padding=1)
            self.conv_atten = nn.Conv2d(out_chan, out_chan,
                                        kernel_size=1, bias=False)
            self.bn_atten = nn.BatchNorm2d(out_chan)
            self.sigmoid = nn.Sigmoid()

        def forward(self, x):
            feat = self.conv(x)
            atten = F.adaptive_avg_pool2d(feat, (1, 1))
            atten = self.conv_atten(atten)
            atten = self.bn_atten(atten)
            atten = self.sigmoid(atten)
            return feat * atten

    class BasicBlock(nn.Module):
        expansion = 1

        def __init__(self, in_chan, out_chan, stride=1):
            super().__init__()
            self.conv1 = nn.Conv2d(in_chan, out_chan,
                                   kernel_size=3, stride=stride,
                                   padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(out_chan)
            self.relu = nn.ReLU(inplace=True)
            self.conv2 = nn.Conv2d(out_chan, out_chan,
                                   kernel_size=3, stride=1,
                                   padding=1, bias=False)
            self.bn2 = nn.BatchNorm2d(out_chan)
            self.downsample = nn.Sequential()
            if stride != 1 or in_chan != out_chan:
                self.downsample = nn.Sequential(
                    nn.Conv2d(in_chan, out_chan, kernel_size=1,
                              stride=stride, bias=False),
                    nn.BatchNorm2d(out_chan))

        def forward(self, x):
            out = self.relu(self.bn1(self.conv1(x)))
            out = self.bn2(self.conv2(out))
            out += self.downsample(x)
            return self.relu(out)

    class Resnet18(nn.Module):
        """The backbone, returning (feat8, feat16, feat32):
        layer2's 128ch at 1/8, layer3's 256ch at 1/16,
        layer4's 512ch at 1/32."""

        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(3, 64, kernel_size=7,
                                   stride=2, padding=3,
                                   bias=False)
            self.bn1 = nn.BatchNorm2d(64)
            self.relu = nn.ReLU(inplace=True)
            self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2,
                                        padding=1)
            self.layer1 = self._layer(64, 64, 2, stride=1)
            self.layer2 = self._layer(64, 128, 2, stride=2)
            self.layer3 = self._layer(128, 256, 2, stride=2)
            self.layer4 = self._layer(256, 512, 2, stride=2)
            self.in_chan = 512

        def _layer(self, in_chan, out_chan, blocks, stride):
            layers = [BasicBlock(in_chan, out_chan, stride)]
            for _ in range(1, blocks):
                layers.append(BasicBlock(out_chan, out_chan))
            return nn.Sequential(*layers)

        def forward(self, x):
            x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
            x = self.layer1(x)
            feat8 = self.layer2(x)
            feat16 = self.layer3(feat8)
            feat32 = self.layer4(feat16)
            return feat8, feat16, feat32

    class ContextPath(nn.Module):
        def __init__(self):
            super().__init__()
            self.resnet = Resnet18()
            self.arm16 = AttentionRefinementModule(256, 128)
            self.arm32 = AttentionRefinementModule(512, 128)
            self.conv_head32 = ConvBNReLU(128, 128, ks=3,
                                          stride=1, padding=1)
            self.conv_head16 = ConvBNReLU(128, 128, ks=3,
                                          stride=1, padding=1)
            self.conv_avg = ConvBNReLU(512, 128, ks=1,
                                       stride=1, padding=0)

        def forward(self, x):
            feat8, feat16, feat32 = self.resnet(x)
            avg = F.adaptive_avg_pool2d(feat32, (1, 1))
            avg = self.conv_avg(avg)
            avg_up = F.interpolate(avg, size=feat32.size()[2:],
                                   mode='nearest')
            feat32_arm = self.arm32(feat32)
            feat32_sum = feat32_arm + avg_up
            feat32_up = F.interpolate(feat32_sum,
                                      size=feat16.size()[2:],
                                      mode='nearest')
            feat32_up = self.conv_head32(feat32_up)
            feat16_arm = self.arm16(feat16)
            feat16_sum = feat16_arm + feat32_up
            feat16_up = F.interpolate(feat16_sum,
                                      size=feat8.size()[2:],
                                      mode='nearest')
            feat16_up = self.conv_head16(feat16_up)
            return feat8, feat16_up, feat32_up

    class FeatureFusionModule(nn.Module):
        def __init__(self, in_chan, out_chan):
            super().__init__()
            self.convblk = ConvBNReLU(in_chan, out_chan, ks=1,
                                      stride=1, padding=0)
            self.conv1 = nn.Conv2d(out_chan, out_chan // 4,
                                   kernel_size=1, stride=1,
                                   padding=0, bias=False)
            self.conv2 = nn.Conv2d(out_chan // 4, out_chan,
                                   kernel_size=1, stride=1,
                                   padding=0, bias=False)
            self.relu = nn.ReLU(inplace=True)
            self.sigmoid = nn.Sigmoid()

        def forward(self, fsp, fcp):
            feat = self.convblk(torch.cat([fsp, fcp], dim=1))
            atten = F.adaptive_avg_pool2d(feat, (1, 1))
            atten = self.relu(self.conv1(atten))
            atten = self.sigmoid(self.conv2(atten))
            return feat * atten + feat

    class BiSeNet(nn.Module):
        def __init__(self, n_classes):
            super().__init__()
            self.cp = ContextPath()
            self.ffm = FeatureFusionModule(256, 256)
            self.conv_out = BiSeNetOutput(256, 256, n_classes)
            self.conv_out16 = BiSeNetOutput(128, 64, n_classes)
            self.conv_out32 = BiSeNetOutput(128, 64, n_classes)

        def forward(self, x):
            size = x.size()[2:]
            feat8, feat_cp8, feat_cp16 = self.cp(x)
            feat_fuse = self.ffm(feat8, feat_cp8)
            out = F.interpolate(self.conv_out(feat_fuse),
                                size=size, mode='bilinear',
                                align_corners=False)
            if not self.training:
                return out
            out16 = F.interpolate(self.conv_out16(feat_cp8),
                                  size=size, mode='bilinear',
                                  align_corners=False)
            out32 = F.interpolate(self.conv_out32(feat_cp16),
                                  size=size, mode='bilinear',
                                  align_corners=False)
            return out, out16, out32

    return BiSeNet(num_classes)


def load_parsing_net(weights_path, torch=None):
    """Build the net and load the pinned checkpoint into it,
    STRICT: weights_only (no pickle execution) and every key
    accounted for. Returns the eval-mode net on CPU -- the
    detailer is a post-pass; parsing a handful of crops is
    not worth a residency fight with the generator."""
    if torch is None:
        import torch
    net = build_bisenet(torch)
    state = torch.load(str(weights_path), map_location='cpu',
                       weights_only=True)
    if isinstance(state, dict) and 'state_dict' in state:
        state = state['state_dict']
    net.load_state_dict(state, strict=True)
    net.eval()
    return net


class ParsingMask:
    """crop -> PIL 'L' face mask at the crop's own size, or
    None when the net cannot run (the detailer then blends
    with its feather mask, exactly as today). The net loads
    lazily on first use and is kept for the process."""

    def __init__(self, weights_path):
        self.weights_path = Path(weights_path)
        self._net = None
        self._torch = None

    def _ensure(self):
        if self._net is None:
            import torch
            self._torch = torch
            self._net = load_parsing_net(self.weights_path,
                                         torch)
        return self._net

    def __call__(self, crop):
        torch = None
        try:
            net = self._ensure()
            torch = self._torch
            from PIL import Image
            import numpy as np
            small = crop.convert('RGB').resize(
                (PARSING_SIZE, PARSING_SIZE), Image.LANCZOS)
            array = np.asarray(small, dtype=np.float32) / 255.0
            tensor = torch.from_numpy(
                array.transpose(2, 0, 1)).unsqueeze(0)
            tensor = (tensor - 0.5) / 0.5
            with torch.no_grad():
                out = net(tensor)
            labels = out.argmax(dim=1)[0].numpy().astype('uint8')
            mask = mask_from_labels(
                Image.fromarray(labels, mode='L'))
            return mask.resize(crop.size, Image.NEAREST)
        except Exception:
            return None


def installed_parsing():
    """The house parsing callable when the managed component
    is installed, else None. Resolves through the Models hub
    at the config-resolved models root (studio_config.paths,
    the canary-root discipline): the row's presence AND its
    installed status both come from the hub's own read, so a
    component the Studio does not believe is installed is
    never half-used."""
    try:
        from studio_config import paths
        from studio_models import Models
        models = Models(paths().workspaces_root / 'models')
        row = next((r for r in models.image_optional()
                    if r['id'] == COMPONENT_ID), None)
        if not row or not row['installed']:
            return None
        return ParsingMask(models.optional_target(COMPONENT_ID))
    except Exception:
        return None
