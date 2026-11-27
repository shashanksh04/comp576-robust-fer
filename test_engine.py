"""CPU smoke checks; no pretrained download and no real test images."""
import argparse
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from data import CLASSES, prepare
from engine import (build_model, configure_phase, train_mode, transform, corrupt,
                    train, evaluate, PROTOCOL, save_json)

torch.set_num_threads(1)

class EngineTests(unittest.TestCase):
    def test_mobilenet_freezing_and_transforms(self):
        model=build_model('B',pretrained=False)
        self.assertEqual(configure_phase(model,'B',0,1),'head')
        train_mode(model,'B','head')
        self.assertFalse(model.features.training)
        self.assertFalse(any(p.requires_grad for p in model.features.parameters()))
        self.assertTrue(all(p.requires_grad for p in model.classifier.parameters()))
        self.assertEqual(configure_phase(model,'B',1,1),'fine_tune')
        train_mode(model,'B','fine_tune')
        self.assertTrue(model.features[-1].training)
        self.assertFalse(model.features[0].training)
        image=Image.fromarray(np.random.default_rng(4).integers(0,255,(48,48,3),dtype=np.uint8))
        for robust in [False,True]:
            x=transform(96,training=True,robust=robust)(image)
            self.assertEqual(tuple(x.shape),(3,96,96))
            with torch.no_grad():out=model(x.unsqueeze(0))
            self.assertEqual(tuple(out.shape),(1,7))
        a=np.array(corrupt(image,'occlusion',2,'same'))
        b=np.array(corrupt(image,'occlusion',2,'same'))
        np.testing.assert_array_equal(a,b)
        self.assertFalse(np.array_equal(a,np.array(image)))

    def test_train_checkpoint_resume_and_evaluate(self):
        with tempfile.TemporaryDirectory() as temp:
            base=Path(temp);data=base/'data'
            for split in ['train','test']:
                for label,name in enumerate(CLASSES):
                    folder=data/split/name;folder.mkdir(parents=True)
                    for i in range(5 if split=='train' else 1):
                        seed=label*100+i+(10000 if split=='test' else 0)
                        x=np.random.default_rng(seed).integers(0,255,(48,48),dtype=np.uint8)
                        Image.fromarray(x).save(folder/f'{i}.png')
            prepare(data,base/'prepared')
            args=argparse.Namespace(command='train',data=str(data),manifest=str(base/'prepared/manifest.csv'),output=str(base/'runs'),
                model='A',seed=42,size=32,batch_size=7,epochs=2,head_epochs=1,patience=5,class_weights=True,limit=0,resume=False)
            import engine
            original_save=engine.atomic_torch_save
            def interrupt_after_checkpoint(path,value):
                original_save(path,value)
                if Path(path).name=='last.pt':
                    raise RuntimeError('simulated interrupted session')
            with patch('engine.atomic_torch_save', side_effect=interrupt_after_checkpoint):
                with self.assertRaisesRegex(RuntimeError, 'simulated interrupted'):
                    train(args)
            run=base/'runs/A_seed42'
            self.assertTrue((run/'best.pt').exists())
            args.resume=True;train(args)
            self.assertTrue((run/'learning_curves.png').exists())
            import csv
            with open(run/'history.csv') as f:
                self.assertEqual(len(list(csv.DictReader(f))),2)
            save_json(base/'protocol.json',PROTOCOL)
            evaluation=argparse.Namespace(data=str(data),manifest=args.manifest,run=str(run),protocol=str(base/'protocol.json'),split='val',final_test=False)
            evaluate(evaluation)
            self.assertTrue((run/'evaluation_val/summary.json').exists())
            self.assertTrue((run/'evaluation_val/robustness_curves.png').exists())
            evaluation.split='test'
            with self.assertRaises(ValueError):evaluate(evaluation)
if __name__=='__main__':unittest.main()
