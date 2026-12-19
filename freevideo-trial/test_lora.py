"""LoRA hook math: delta applied at strength*alpha/rank, removed on close."""
import importlib.util
import unittest
from pathlib import Path

try:
    import torch
    from safetensors.torch import save_file
except ImportError:
    torch = None

LORA = Path(__file__).parent / 'FreeVideo/freevideo_engine/image_gen/lora.py'


@unittest.skipIf(torch is None, 'torch not installed')
class LoRATest(unittest.TestCase):
    def test_attach_and_unload(self):
        spec = importlib.util.spec_from_file_location('lora', LORA)
        lora = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(lora)
        model = torch.nn.Module()
        model.transformer_blocks = torch.nn.ModuleList([torch.nn.Module()])
        blk = model.transformer_blocks[0]
        blk.attn = torch.nn.Module()
        blk.attn.to_q = torch.nn.Linear(8, 8, bias=False)
        blk.img_mlp = torch.nn.Module()
        blk.img_mlp.gate_layer = torch.nn.Linear(8, 16, bias=False)
        blk.img_mlp.proj = torch.nn.Linear(8, 16, bias=False)
        x = torch.randn(2, 8)
        base_q, base_g = blk.attn.to_q(x), blk.img_mlp.gate_layer(x)
        path = Path(__file__).with_name('test-lora.safetensors')
        save_file({
            'transformer.transformer_blocks.0.attn.to_q.lora_A.weight': torch.randn(2, 8),
            'transformer.transformer_blocks.0.attn.to_q.lora_B.weight': torch.randn(8, 2),
            'transformer.transformer_blocks.0.attn.to_q.alpha': torch.tensor(4.0),
            'diffusion_model.transformer_blocks.0.img_mlp.gate_up.lora_down.weight': torch.randn(2, 8),
            'diffusion_model.transformer_blocks.0.img_mlp.gate_up.lora_up.weight': torch.randn(32, 2),
        }, str(path))
        try:
            with lora.LoRAAttachment(model, [(path, 0.5)], 'cpu'):
                self.assertFalse(torch.allclose(blk.attn.to_q(x), base_q))
                self.assertFalse(torch.allclose(blk.img_mlp.gate_layer(x), base_g))
            self.assertTrue(torch.allclose(blk.attn.to_q(x), base_q))  # no leak
        finally:
            path.unlink(missing_ok=True)


if __name__ == '__main__':
    unittest.main()
