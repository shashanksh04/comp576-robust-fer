"""Small tests of the split policy; does not require torch or a GPU."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image
from data import CLASSES, prepare, load_manifest

class DataTests(unittest.TestCase):
    def test_splits_are_disjoint_and_repeatable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'images'
            for split in ['train','test']:
                for label,name in enumerate(CLASSES):
                    folder=root/split/name;folder.mkdir(parents=True)
                    for i in range(6 if split=='train' else 2):
                        seed=label*100+i+(10000 if split=='test' else 0)
                        x=np.random.default_rng(seed).integers(0,256,(48,48),dtype=np.uint8)
                        Image.fromarray(x).save(folder/f'{i}.png')
            # Same-label train duplicate and train/test overlap must not leak.
            (root/'train/angry/duplicate.png').write_bytes((root/'train/angry/0.png').read_bytes())
            (root/'train/happy/test_copy.png').write_bytes((root/'test/happy/0.png').read_bytes())
            # A training hash with conflicting labels must be removed completely.
            (root/'train/sad/conflict.png').write_bytes((root/'train/neutral/0.png').read_bytes())
            (root/'train/fear/bad.png').write_bytes(b'not an image')
            a,b=Path(tmp)/'a',Path(tmp)/'b'
            report=prepare(root,a);prepare(root,b)
            self.assertEqual((a/'manifest.csv').read_bytes(),(b/'manifest.csv').read_bytes())
            rows=load_manifest(a/'manifest.csv')
            sets={s:{r['sha256'] for r in rows if r['split']==s} for s in ['train','val','test']}
            self.assertFalse(sets['train']&sets['val']);self.assertFalse(sets['train']&sets['test']);self.assertFalse(sets['val']&sets['test'])
            self.assertEqual(report['train_test_overlapping_hashes'],1)
            self.assertEqual(report['same_label_duplicates_removed']['train'],1)
            self.assertEqual(len(report['conflicting_label_files_excluded']['train']),2)
            self.assertEqual(len(report['corrupt_files']),1)
            for split in ['train','val','test']:
                self.assertEqual({int(r['label']) for r in rows if r['split']==split},set(range(7)))
            with self.assertRaises(FileExistsError):prepare(root,a)
if __name__=='__main__':unittest.main()
