import csv, json, os, random, sys, time
from pathlib import Path
import numpy as np
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / 'examples' / '1_alexnet'
sys.path.insert(0, str(ROOT))
from alexnet import AlexNet

TRAIN_TRANSFORM = transforms.Compose([transforms.RandomResizedCrop(224), transforms.RandomHorizontalFlip(), transforms.ToTensor(), transforms.Normalize((.5,)*3,(.5,)*3)])
VAL_TRANSFORM = transforms.Compose([transforms.Resize((224,224)), transforms.ToTensor(), transforms.Normalize((.5,)*3,(.5,)*3)])

def run(name, fraction, seed, epochs):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    if fraction == .9:
        train_ds = datasets.ImageFolder(str(ROOT/'datasets/train'), transform=TRAIN_TRANSFORM)
        val_ds = datasets.ImageFolder(str(ROOT/'datasets/val'), transform=VAL_TRANSFORM)
    else:
        origin = ROOT/'dataset_flowers'
        base = datasets.ImageFolder(str(origin))
        train_ids, val_ids = [], []
        rng = random.Random(seed)
        for label in range(len(base.classes)):
            ids = [i for i, (_, y) in enumerate(base.samples) if y == label]
            rng.shuffle(ids)
            nval = int(len(ids)*.1); ntrain = int(len(ids)*.5)
            val_ids.extend(ids[:nval]); train_ids.extend(ids[nval:nval+ntrain])
        train_ds = Subset(datasets.ImageFolder(str(origin),transform=TRAIN_TRANSFORM),train_ids)
        val_ds = Subset(datasets.ImageFolder(str(origin),transform=VAL_TRANSFORM),val_ids)
        with (HERE/f'{name}_split.json').open('w') as f: json.dump({'seed':seed,'train':[base.samples[i][0].replace(str(origin)+'/', '') for i in train_ids], 'val':[base.samples[i][0].replace(str(origin)+'/', '') for i in val_ids]},f,indent=2)
    generator = torch.Generator().manual_seed(seed)
    train = DataLoader(train_ds,batch_size=32,shuffle=True,num_workers=4,pin_memory=True,generator=generator)
    val = DataLoader(val_ds,batch_size=64,shuffle=False,num_workers=4,pin_memory=True)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    model=AlexNet(num_classes=5,init_weights=True).to(device)
    opt=torch.optim.Adam(model.parameters(),lr=.0002); loss_fn=torch.nn.CrossEntropyLoss()
    rows=[]; start=time.time()
    for epoch in range(1,epochs+1):
        model.train(); loss_sum=0; count=0
        for x,y in train:
            x,y=x.to(device),y.to(device); opt.zero_grad(set_to_none=True); loss=loss_fn(model(x),y); loss.backward(); opt.step(); loss_sum += loss.item()*len(y); count+=len(y)
        model.eval(); correct=0; total=0
        with torch.no_grad():
            for x,y in val:
                y=y.to(device); correct+=(model(x.to(device)).argmax(1)==y).sum().item(); total+=len(y)
        row={'run':name,'seed':seed,'epoch':epoch,'train_count':count,'val_count':total,'train_loss':loss_sum/count,'val_correct':correct,'val_accuracy':correct/total,'seconds':time.time()-start}
        rows.append(row); print(json.dumps(row),flush=True)
        with (HERE/f'{name}_metrics.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=row.keys());w.writeheader();w.writerows(rows)
    torch.save(model.state_dict(),HERE/f'{name}_final.pth')

if __name__=='__main__':
    torch.set_num_threads(8)
    for args in [('full_20',.9,0,20),('half_seed_11',.5,11,10),('half_seed_22',.5,22,10),('half_seed_33',.5,33,10)]: run(*args)
