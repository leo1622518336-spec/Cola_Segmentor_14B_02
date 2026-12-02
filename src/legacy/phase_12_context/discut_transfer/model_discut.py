"""Keep DiscUT's pretrained head and frozen weights; train low-rank query/value updates."""
from contextlib import nullcontext
from paths_discut import SOURCE, protocol, source_lock
import torch
from torch import nn
from safetensors import safe_open
from transformers import XLMRobertaConfig, XLMRobertaForTokenClassification
from transformers.models.xlm_roberta.modeling_xlm_roberta import XLMRobertaLayer
from transformers.modeling_attn_mask_utils import _prepare_4d_attention_mask_for_sdpa


def configure(device='auto'):
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cuda':
        assert torch.cuda.is_available()
        # Cap this process's allocator below the explicitly allocated 12 GiB.
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(.95, 11.75 * 1024**3 / total))
    torch.set_num_threads(1)
    return torch.device(device)


def config():
    source_lock()
    c = XLMRobertaConfig.from_pretrained(SOURCE, local_files_only=True)
    c._attn_implementation = 'sdpa'
    assert c.num_hidden_layers == 24 and c.hidden_size == 1024 and c.num_labels == 2
    return c


def full_model():
    m = XLMRobertaForTokenClassification.from_pretrained(SOURCE, config=config(), local_files_only=True,
                                                        attn_implementation='sdpa')
    assert m.classifier.weight.shape == (2, 1024)
    return m.eval()


def prefix_model():
    source = full_model()
    m = source.roberta
    m.encoder.layer = nn.ModuleList(list(m.encoder.layer[:protocol()['prefix_layers']]))
    for p in m.parameters():
        p.requires_grad_(False)
    return m.eval()


class LowRank(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        cfg = protocol()['adapter']
        self.lora_a = nn.Parameter(torch.empty(cfg['rank'], base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, cfg['rank']))
        nn.init.normal_(self.lora_a, std=.02)
        self.scale = cfg['alpha'] / cfg['rank']
        self.dropout = nn.Dropout(cfg['dropout'])

    def forward(self, x):
        return self.base(x) + nn.functional.linear(nn.functional.linear(self.dropout(x), self.lora_a), self.lora_b) * self.scale


class Suffix(nn.Module):
    def __init__(self, variant):
        super().__init__()
        self.variant = variant
        c = config()
        self.start = protocol()['prefix_layers']
        self.tuned = 24 - protocol()['variants'][variant]['layers']
        self.layers = nn.ModuleList(XLMRobertaLayer(c, layer_idx=i) for i in range(self.start, 24))
        self.dropout = nn.Dropout(c.hidden_dropout_prob)
        self.classifier = nn.Linear(1024, 2)
        with safe_open(str(SOURCE / 'model.safetensors'), framework='pt', device='cpu') as raw:
            for i, layer in enumerate(self.layers, self.start):
                prefix = f'roberta.encoder.layer.{i}.'
                layer.load_state_dict({k[len(prefix):]: raw.get_tensor(k) for k in raw.keys() if k.startswith(prefix)}, strict=True)
            self.classifier.load_state_dict({k[len('classifier.'):]: raw.get_tensor(k) for k in raw.keys() if k.startswith('classifier.')}, strict=True)
        for p in self.parameters():
            p.requires_grad_(False)
        for i, layer in enumerate(self.layers, self.start):
            if i >= self.tuned:
                layer.attention.self.query = LowRank(layer.attention.self.query)
                layer.attention.self.value = LowRank(layer.attention.self.value)
        for p in self.classifier.parameters():
            p.requires_grad_(True)

    def train(self, mode=True):
        super().train(mode)
        for i, layer in enumerate(self.layers, self.start):
            if i < self.tuned:
                layer.eval()
        return self

    def forward(self, hidden, mask):
        attention = _prepare_4d_attention_mask_for_sdpa(mask, hidden.dtype)
        for layer in self.layers:
            hidden = layer(hidden, attention_mask=attention)[0]
        return self.classifier(self.dropout(hidden))

    def trainable(self):
        return {name: p for name, p in self.named_parameters() if p.requires_grad}

    def checkpoint(self):
        return {k: p.detach().cpu().clone() for k, p in self.trainable().items()}

    def restore(self, state):
        expected = self.trainable()
        assert set(expected) == set(state)
        with torch.no_grad():
            for name, parameter in expected.items():
                assert parameter.shape == state[name].shape
                parameter.copy_(state[name])


def amp(device):
    return torch.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else nullcontext()

