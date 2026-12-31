import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from sat_nerve.evidence import FEATURE_NAMES
from sat_nerve.proposed_model import ProposedOpsSatNet, MODEL_CONFIG, load_proposed_checkpoint
from sat_nerve.proposed_data import EvidenceScaler, elapsed_seconds, raw_training_records


class ExtendedTests(unittest.TestCase):
    def test_shapes_parameter_count_evidence_and_gradients(self):
        torch.manual_seed(42)
        model=ProposedOpsSatNet().eval()
        self.assertEqual(sum(p.numel() for p in model.parameters()),258706)
        x=torch.randn(4,1,256); types=torch.tensor([0,1,0,1]); evidence=torch.randn(4,15,requires_grad=True)
        logits,attention=model(x,types,evidence,return_attention=True)
        self.assertEqual(tuple(logits.shape),(4,)); self.assertEqual(tuple(attention.shape),(4,256))
        self.assertTrue(torch.isfinite(logits).all())
        self.assertTrue(torch.allclose(attention.sum(-1),torch.ones(4),atol=1e-6))
        self.assertFalse(torch.allclose(logits,model(x,types,evidence+1)))
        loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,torch.tensor([0.,1.,0.,1.]))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
        self.assertGreater(model.blocks[0].conv1.weight.grad.abs().sum().item(),0)
        self.assertGreater(model.classifier1.weight.grad[:,128:].abs().sum().item(),0)
        self.assertGreater(evidence.grad.abs().sum().item(),0)

    def test_scaler_fit_only_floor_and_schema_order(self):
        fitting=np.tile(np.arange(15,dtype=float),(3,1)); fitting[1,0]+=1; fitting[2,0]+=2
        scaler=EvidenceScaler.fit(fitting,[('c',str(i)) for i in range(3)])
        self.assertEqual(list(scaler.scale[1:]),[1.]*14)
        before=scaler.to_dict(); transformed=scaler.transform(np.full((2,15),1e6))
        self.assertTrue(np.isfinite(transformed).all()); self.assertEqual(before,scaler.to_dict())
        restored=EvidenceScaler.from_dict(before)
        self.assertEqual(before,restored.to_dict())
        np.testing.assert_array_equal(scaler.transform(fitting),restored.transform(fitting))
        wrong=copy.deepcopy(before); wrong['feature_names'].reverse()
        with self.assertRaises(ValueError): EvidenceScaler.from_dict(wrong)

    def test_checkpoint_roundtrip_includes_scaler(self):
        torch.manual_seed(1); model=ProposedOpsSatNet().eval()
        raw=np.arange(60,dtype=float).reshape(4,15)
        scaler=EvidenceScaler.fit(raw,[('c',str(i)) for i in range(4)])
        x=torch.randn(4,1,256); types=torch.tensor([0,1,0,1]); evidence=torch.from_numpy(scaler.transform(raw))
        expected=model.predict_proba(x,types,evidence)
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'checkpoint.pt'
            torch.save(dict(model_config=MODEL_CONFIG,model_state_dict=model.state_dict(),feature_scaler=scaler.to_dict()),path)
            loaded,restored,_=load_proposed_checkpoint(path)
        torch.testing.assert_close(expected,loaded.predict_proba(x,types,torch.from_numpy(restored.transform(raw))),rtol=0,atol=0)

    def test_elapsed_seconds_and_raw_test_exclusion(self):
        np.testing.assert_array_equal(elapsed_seconds(['2022-01-01T00:00:00.000Z','2022-01-01T00:00:00.125Z']),[0,.125])
        with self.assertRaises(ValueError): elapsed_seconds(['2022-01-01T00:00:00Z']*2)
        with self.assertRaises(ValueError): elapsed_seconds(['2022-01-01','2022-01-02'])
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'fixture.csv'
            path.write_text('channel,segment,train,value,timestamp\nc,fit,1,2,2022-01-01T00:00:00Z\nc,test,0,INVALID,INVALID\n')
            records=raw_training_records(path,[('c','fit')])
            self.assertEqual(records[('c','fit')]['values'],[2.])
            with self.assertRaises(ValueError): raw_training_records(path,[('c','test')])

    def test_invalid_extended_inputs(self):
        model=ProposedOpsSatNet(); x=torch.zeros(2,1,256); types=torch.zeros(2,dtype=torch.long)
        for ev in [torch.zeros(2,14),torch.full((2,15),float('nan'))]:
            with self.assertRaises(ValueError): model(x,types,ev)


if __name__=='__main__': unittest.main()
