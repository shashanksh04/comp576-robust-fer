"""CLI entry point. See FER_Colab.ipynb for the recommended sequence."""
import argparse
from pathlib import Path
from data import prepare, save_json

def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('prepare');a.add_argument('--data',required=True);a.add_argument('--output',required=True)
    a.add_argument('--seed',type=int,default=42);a.add_argument('--val-fraction',type=float,default=.15)
    t=sub.add_parser('train')
    for name in ['data','manifest','output']:t.add_argument('--'+name,required=True)
    t.add_argument('--model',choices=['A','B','C'],required=True);t.add_argument('--seed',type=int,default=42)
    t.add_argument('--size',type=int,default=96);t.add_argument('--batch-size',type=int,default=64)
    t.add_argument('--epochs',type=int,default=20);t.add_argument('--head-epochs',type=int,default=3)
    t.add_argument('--patience',type=int,default=5);t.add_argument('--class-weights',action='store_true')
    t.add_argument('--resume',action='store_true');t.add_argument('--limit',type=int,default=0,help='Smoke test only')
    e=sub.add_parser('evaluate')
    for name in ['data','manifest','run','protocol']:e.add_argument('--'+name,required=True)
    e.add_argument('--split',choices=['val','test'],default='val');e.add_argument('--final-test',action='store_true')
    f=sub.add_parser('freeze-protocol');f.add_argument('--output',required=True)
    args=p.parse_args()
    if args.command=='prepare':prepare(args.data,args.output,args.val_fraction,args.seed)
    elif args.command=='train':
        if args.epochs<1 or args.batch_size<1 or args.size<32 or args.head_epochs<0 or args.patience<1 or args.limit<0:
            p.error('Invalid training dimensions, epochs, patience, or limit')
        from engine import train
        train(args)
    elif args.command=='evaluate':
        from engine import evaluate
        evaluate(args)
    else:
        from engine import PROTOCOL
        if Path(args.output).exists():raise FileExistsError('Frozen protocol already exists. Reuse it.')
        save_json(args.output,PROTOCOL)
        print('Saved frozen protocol:',args.output)
if __name__=='__main__':main()
