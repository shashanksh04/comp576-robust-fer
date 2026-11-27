"""Training and frozen corruption evaluation for the COMP 576 FER study."""
import csv
import hashlib
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms as T
from PIL import Image, ImageEnhance, ImageFilter, ImageDraw
from sklearn.metrics import accuracy_score, f1_score, recall_score, confusion_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from data import CLASSES, load_manifest, save_json

MEAN, STD = [0.485,0.456,0.406], [0.229,0.224,0.225]
# Parameters are defined in source-image pixels/area before resizing.
# Test values are intentionally not identical to training ranges.
PROTOCOL = {'version':1, 'blur':[0.6,1.2,1.8], 'brightness':[0.75,0.50,0.30], 'occlusion':[0.10,0.20,0.30],
            'description':'Brightness multipliers darken images. Occlusion is a deterministic random gray square of given image area; three replicates per severity. Synthetic robustness only.'}

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True

def device():
    return torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')

class AugmentQuality:
    def __call__(self, image):
        if random.random() < .5:
            image=ImageEnhance.Brightness(image).enhance(random.uniform(.6,1.4))
        if random.random() < .5:
            image=image.filter(ImageFilter.GaussianBlur(random.uniform(.2,1.0)))
        return image

def transform(size, training=False, robust=False):
    ops=[]
    if training:
        ops += [T.RandomHorizontalFlip(),T.RandomAffine(degrees=8,translate=(.04,.04),fill=128)]
        if robust:ops += [AugmentQuality()]
    ops += [T.Resize((size,size)), T.ToTensor()]
    if training and robust:
        ops += [T.RandomErasing(p=.4,scale=(.02,.15),ratio=(.5,2),value=.5)]
    ops += [T.Normalize(MEAN,STD)]
    return T.Compose(ops)

def corrupt(image, kind, severity, key, replicate=0):
    if kind=='clean':return image
    value=PROTOCOL[kind][severity-1]
    if kind=='blur':return image.filter(ImageFilter.GaussianBlur(value))
    if kind=='brightness':return ImageEnhance.Brightness(image).enhance(value)
    # Hash-based location is independent of batching, traversal order, and Python hash randomization.
    digest=hashlib.sha256(f'{key}:{severity}:{replicate}:2026'.encode()).digest()
    rng=np.random.default_rng(int.from_bytes(digest[:8],'little'))
    image=image.copy(); w,h=image.size
    side=max(1,round((w*h*value)**.5)); side=min(side,w,h)
    x=int(rng.integers(0,w-side+1));y=int(rng.integers(0,h-side+1))
    ImageDraw.Draw(image).rectangle((x,y,x+side-1,y+side-1),fill=(128,128,128))
    return image

class Faces(Dataset):
    def __init__(self, root, rows, tfm, kind='clean', severity=0, replicate=0):
        self.root=Path(root);self.rows=rows;self.tfm=tfm
        self.kind=kind;self.severity=severity;self.replicate=replicate
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i]
        with Image.open(self.root/r['path']) as im:im=im.convert('RGB')
        im=corrupt(im,self.kind,self.severity,r['sha256'],self.replicate)
        return self.tfm(im),int(r['label'])

def build_model(kind, pretrained=False):
    if kind=='A':
        layers=[];channels=3
        for width in [32,64,128]:
            layers += [nn.Conv2d(channels,width,3,padding=1),nn.BatchNorm2d(width),nn.ReLU(),nn.MaxPool2d(2)]
            channels=width
        return nn.Sequential(*layers,nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Dropout(.3),nn.Linear(128,7))
    model=models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None)
    model.classifier=nn.Sequential(nn.Dropout(.2),nn.Linear(model.last_channel,7))
    return model

def configure_phase(model,kind,epoch,head_epochs):
    if kind=='A':return 'full'
    head=epoch<head_epochs
    for parameter in model.features.parameters():parameter.requires_grad=False
    if not head:
        for parameter in model.features[-4:].parameters():parameter.requires_grad=True
    return 'head' if head else 'fine_tune'

def train_mode(model, kind, phase):
    model.train()
    if kind!='A':
        # Keep frozen batch-normalization statistics frozen as well.
        model.features.eval()
        if phase=='fine_tune':model.features[-4:].train()

def score(y,pred):
    labels=list(range(7))
    return {'accuracy':float(accuracy_score(y,pred)),
            'macro_f1':float(f1_score(y,pred,labels=labels,average='macro',zero_division=0)),
            'per_class_recall':dict(zip(CLASSES,recall_score(y,pred,labels=labels,average=None,zero_division=0).tolist()))}

@torch.inference_mode()
def infer(model,loader,dev,loss_fn=None):
    model.eval();ys=[];ps=[];loss=0
    for x,y in loader:
        x,y=x.to(dev),y.to(dev);logits=model(x)
        if loss_fn is not None:loss+=float(loss_fn(logits,y))*len(y)
        ys.extend(y.cpu().tolist());ps.extend(logits.argmax(1).cpu().tolist())
    result=score(ys,ps)
    if loss_fn is not None:result['loss']=loss/len(ys)
    return result,ys,ps

def write_csv(path,rows):
    if not rows:return
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def train(args):
    seed_all(args.seed);dev=device()
    run=Path(args.output)/f'{args.model}_seed{args.seed}'
    run.mkdir(parents=True,exist_ok=True)
    if (run/'last.pt').exists() and not args.resume:
        raise FileExistsError(f'{run} already has a run. Use --resume or a new output/seed.')
    rows=load_manifest(args.manifest)
    manifest_hash=hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest()
    train_rows=[r for r in rows if r['split']=='train'];val_rows=[r for r in rows if r['split']=='val']
    if args.limit:
        # Smoke tests only; never use this checkpoint for final comparisons.
        train_rows=train_rows[:args.limit];val_rows=val_rows[:args.limit]
    cfg={k:v for k,v in vars(args).items() if k not in ['resume','command']}
    cfg.update(manifest_sha256=manifest_hash,classes=CLASSES,torch_version=torch.__version__,
               device=str(dev),gpu=torch.cuda.get_device_name(0) if dev.type=='cuda' else None)
    if args.resume:
        previous=json.loads((run/'config.json').read_text())
        for key in ['model','seed','size','batch_size','epochs','head_epochs','patience','class_weights','limit','manifest_sha256']:
            if previous[key]!=cfg[key]:raise ValueError(f'Resume configuration mismatch: {key}')
    else:save_json(run/'config.json',cfg)
    model=build_model(args.model,pretrained=args.model!='A' and not args.resume).to(dev)
    if dev.type=='cuda':torch.cuda.reset_peak_memory_stats()
    counts=np.bincount([int(r['label']) for r in train_rows],minlength=7)
    if (counts==0).any() and not args.limit:raise ValueError('Training split is missing a class')
    weights=torch.tensor(len(train_rows)/(7*np.maximum(counts,1)),dtype=torch.float32,device=dev) if args.class_weights else None
    loss_fn=nn.CrossEntropyLoss(weight=weights)
    # Register all parameters so the optimizer remains valid when layers are unfrozen.
    optimizer=torch.optim.Adam(model.parameters(),lr=1e-3)
    start,best,bad,history=0,-1,0,[]
    if args.resume:
        ck=torch.load(run/'last.pt',map_location=dev,weights_only=False)
        model.load_state_dict(ck['model']);optimizer.load_state_dict(ck['optimizer'])
        start=ck['epoch']+1;best=ck['best'];bad=ck['bad'];history=ck['history']
        random.setstate(ck['python_rng']);np.random.set_state(ck['numpy_rng']);torch.set_rng_state(ck['torch_rng'].cpu())
        if dev.type=='cuda' and ck.get('cuda_rng') is not None:torch.cuda.set_rng_state_all([s.cpu() for s in ck['cuda_rng']])
    if bad>=args.patience and (args.model=='A' or start>args.head_epochs):
        print('This run already reached early stopping; keeping its saved checkpoint.');return
    train_loader=DataLoader(Faces(args.data,train_rows,transform(args.size,True,args.model=='C')),batch_size=args.batch_size,shuffle=True,num_workers=0,pin_memory=dev.type=='cuda')
    val_loader=DataLoader(Faces(args.data,val_rows,transform(args.size)),batch_size=args.batch_size,num_workers=0)
    print(f'Device: {dev}; train={len(train_rows)}, val={len(val_rows)}; output={run}')
    for epoch in range(start,args.epochs):
        phase=configure_phase(model,args.model,epoch,args.head_epochs)
        for group in optimizer.param_groups:group['lr']=1e-3 if phase in ['head','full'] else 1e-4
        # Do not let head-only early stopping prevent the planned fine-tuning phase.
        if args.model!='A' and epoch==args.head_epochs:bad=0
        train_mode(model,args.model,phase);begin=time.perf_counter();total=0
        for x,y in train_loader:
            x,y=x.to(dev),y.to(dev);optimizer.zero_grad(set_to_none=True)
            loss=loss_fn(model(x),y);loss.backward();optimizer.step();total+=float(loss.detach())*len(y)
        metrics,_,_=infer(model,val_loader,dev,loss_fn)
        record={'epoch':epoch+1,'phase':phase,'train_loss':total/len(train_rows),'val_loss':metrics['loss'],
                'val_macro_f1':metrics['macro_f1'],'val_accuracy':metrics['accuracy'],'seconds':time.perf_counter()-begin}
        history.append(record)
        if metrics['macro_f1']>best:
            best=metrics['macro_f1'];bad=0
            atomic_torch_save(run/'best.pt',{'model':model.state_dict(),'config':cfg,'epoch':epoch,'val':metrics})
        else:bad+=1
        checkpoint={'model':model.state_dict(),'optimizer':optimizer.state_dict(),'epoch':epoch,'best':best,'bad':bad,'history':history,
                    'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),'torch_rng':torch.get_rng_state(),
                    'cuda_rng':torch.cuda.get_rng_state_all() if dev.type=='cuda' else None}
        atomic_torch_save(run/'last.pt',checkpoint)
        write_csv(run/'history.csv',history)
        print(json.dumps(record),flush=True)
        if bad>=args.patience and (args.model=='A' or epoch>=args.head_epochs):break
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    axes[0].plot([r['epoch'] for r in history],[r['train_loss'] for r in history],label='train')
    axes[0].plot([r['epoch'] for r in history],[r['val_loss'] for r in history],label='validation');axes[0].legend();axes[0].set_title('Loss')
    axes[1].plot([r['epoch'] for r in history],[r['val_macro_f1'] for r in history]);axes[1].set_title('Validation macro-F1')
    for ax in axes:ax.set_xlabel('Epoch')
    fig.tight_layout();fig.savefig(run/'learning_curves.png');plt.close(fig)
    save_json(run/'training_summary.json',{'best_val_macro_f1':best,'total_epoch_seconds':sum(r['seconds'] for r in history),
              'parameters':sum(p.numel() for p in model.parameters()),'peak_gpu_bytes':torch.cuda.max_memory_allocated() if dev.type=='cuda' else None})

def atomic_torch_save(path,value):
    temporary=Path(str(path)+'.tmp');torch.save(value,temporary);temporary.replace(path)

def evaluate(args):
    dev=device();run=Path(args.run);cfg=json.loads((run/'config.json').read_text())
    if cfg['limit']:raise ValueError('Smoke-test checkpoints cannot be used for final evaluation.')
    if hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest()!=cfg['manifest_sha256']:
        raise ValueError('Manifest does not match training manifest')
    if args.split=='test' and not args.final_test:raise ValueError('Use --final-test only after freezing all settings.')
    evaluation=run/f'evaluation_{args.split}';evaluation.mkdir(exist_ok=True)
    protocol_path=Path(args.protocol)
    if not protocol_path.exists():raise FileNotFoundError('Run freeze-protocol first, before evaluating test images.')
    if json.loads(protocol_path.read_text())!=PROTOCOL:raise ValueError('Frozen protocol differs from engine.py')
    model=build_model(cfg['model']).to(dev)
    # Load only your own locally generated checkpoints.
    ck=torch.load(run/'best.pt',map_location=dev,weights_only=False);model.load_state_dict(ck['model']);model.eval()
    rows=[r for r in load_manifest(args.manifest) if r['split']==args.split]
    results=[]
    conditions=[('clean',0)]+[(kind,s) for kind in ['brightness','blur','occlusion'] for s in range(1,4)]
    for kind,severity in conditions:
        repetitions=range(3) if kind=='occlusion' else range(1)
        for rep in repetitions:
            loader=DataLoader(Faces(args.data,rows,transform(cfg['size']),kind,severity,rep),batch_size=cfg['batch_size'],num_workers=0)
            metrics,y,pred=infer(model,loader,dev)
            results.append({'condition':kind,'severity':severity,'replicate':rep,'accuracy':metrics['accuracy'],'macro_f1':metrics['macro_f1']})
            stem=f'{kind}_{severity}_rep{rep}'
            save_json(evaluation/f'{stem}.json',metrics)
            write_csv(evaluation/f'{stem}_predictions.csv',[{'path':r['path'],'true':a,'predicted':b} for r,a,b in zip(rows,y,pred)])
            cm=confusion_matrix(y,pred,labels=range(7))
            fig,ax=plt.subplots(figsize=(7,6));ax.imshow(cm,cmap='Blues')
            ax.set(xticks=range(7),yticks=range(7),xticklabels=CLASSES,yticklabels=CLASSES,xlabel='Predicted',ylabel='True',title=stem)
            plt.setp(ax.get_xticklabels(),rotation=45,ha='right')
            for i in range(7):
                for j in range(7):ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=8,color='white' if cm[i,j]>cm.max()/2 else 'black')
            fig.tight_layout();fig.savefig(evaluation/f'{stem}_confusion.png');plt.close(fig)
            print(results[-1],flush=True)
    clean=results[0]['macro_f1'];condition_means=[]
    for kind in ['brightness','blur','occlusion']:
        for severity in range(1,4):
            condition_means.append(float(np.mean([r['macro_f1'] for r in results if r['condition']==kind and r['severity']==severity])))
    x=torch.zeros(1,3,cfg['size'],cfg['size'],device=dev)
    with torch.inference_mode():
        for _ in range(10):model(x)
        if dev.type=='cuda':torch.cuda.synchronize()
        start=time.perf_counter()
        for _ in range(50):model(x)
        if dev.type=='cuda':torch.cuda.synchronize()
    latency=1000*(time.perf_counter()-start)/50
    write_csv(evaluation/'metrics.csv',results)
    save_json(evaluation/'summary.json',{'model':cfg['model'],'seed':cfg['seed'],'split':args.split,'clean_macro_f1':clean,
        'mean_degraded_macro_f1':float(np.mean(condition_means)),'macro_f1_drop':clean-float(np.mean(condition_means)),
        'network_only_batch1_ms':latency,'device':str(dev),'gpu':torch.cuda.get_device_name(0) if dev.type=='cuda' else None,
        'parameters':sum(p.numel() for p in model.parameters()),'protocol_sha256':hashlib.sha256(protocol_path.read_bytes()).hexdigest()})
    fig,ax=plt.subplots(figsize=(7,4))
    for kind in ['brightness','blur','occlusion']:
        values=[np.mean([r['macro_f1'] for r in results if r['condition']==kind and r['severity']==s]) for s in range(1,4)]
        ax.plot(range(4),[clean]+values,marker='o',label=kind)
    ax.set(xlabel='Severity (0 = original)',ylabel='Macro-F1',ylim=(0,1),xticks=range(4));ax.legend();fig.tight_layout()
    fig.savefig(evaluation/'robustness_curves.png');plt.close(fig)
