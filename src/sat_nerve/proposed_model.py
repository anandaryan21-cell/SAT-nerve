"""Joint signal/evidence model, preserving the original OpsSatNet interface."""
import torch
from torch import nn
from torch.nn import functional as F

from .evidence import FEATURE_NAMES
from .model import OpsSatNet


class ProposedOpsSatNet(OpsSatNet):
    """128 pooled signal values + 15 standardized evidence values -> one logit."""

    def __init__(self, dropout: float = 0.2):
        super().__init__('base', dropout=dropout)
        self.classifier1 = nn.Linear(128 + len(FEATURE_NAMES), 64)

    def forward(self, x, sensor_type, evidence, *, return_attention=False):
        if x.ndim != 3 or tuple(x.shape[1:]) != (1, 256):
            raise ValueError('x must have shape (batch, 1, 256)')
        if sensor_type.shape != (len(x),) or sensor_type.dtype != torch.long:
            raise ValueError('sensor_type must be a torch.long vector matching the batch')
        if torch.any((sensor_type < 0) | (sensor_type > 1)):
            raise ValueError('sensor_type must be 0 or 1')
        if evidence.shape != (len(x), len(FEATURE_NAMES)):
            raise ValueError('evidence must have shape (batch, 15)')
        if not torch.isfinite(evidence).all():
            raise ValueError('evidence must be finite')
        h = x
        for block in self.blocks:
            h = block(h, sensor_type)
        energy = self.attention2(torch.tanh(self.attention1(h)))
        attention = torch.softmax(energy, dim=-1)
        pooled = (h * attention).sum(dim=-1)
        combined = torch.cat((pooled, evidence), dim=1)
        logits = self.classifier2(self.dropout(F.relu(self.classifier1(combined)))).squeeze(-1)
        return (logits, attention.squeeze(1)) if return_attention else logits

    @torch.no_grad()
    def predict_proba(self, x, sensor_type, evidence):
        return torch.sigmoid(self.forward(x, sensor_type, evidence))


MODEL_CONFIG = dict(architecture='OpsSatNet-base+generic-evidence', dropout=0.2,
                    pooled_signal_values=128, evidence_values=15,
                    classifier_input=143, classifier_hidden=64, classifier_output=1,
                    trainable_parameters=258706)


def load_proposed_checkpoint(path, device='cpu'):
    """Restore strictly, including the feature scaler required for raw inference."""
    from .proposed_data import EvidenceScaler
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint['model_config'] != MODEL_CONFIG:
        raise ValueError('Unknown extended model configuration')
    scaler = EvidenceScaler.from_dict(checkpoint['feature_scaler'])
    model = ProposedOpsSatNet(dropout=checkpoint['model_config']['dropout'])
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    model.to(device).eval()
    return model, scaler, checkpoint
