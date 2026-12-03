from pathlib import Path
import csv, json, random, time
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models
from resnet import resnet34

HERE=Path(__file__).resolve().parent
COURSE=HERE.parent
DEVICE=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SEED=42

def reset(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def loaders(train_ds,val_ds,batch):
    return (DataLoader(train_ds,batch_size=batch,shuffle=True,num_workers=6,pin_memory=True,generator=torch.Generator().manual_seed(SEED)),
            DataLoader(val_ds,batch_size=batch,shuffle=False,num_workers=6,pin_memory=True))

def fit(name, net, train, val, epochs, lr):
    net.to(DEVICE); optimizer=torch.optim.Adam(net.parameters(),lr=lr); criterion=nn.CrossEntropyLoss(); rows=[]; best=-1.; start=time.time()
    for epoch in range(1,epochs+1):
        net.train(); running=0.; count=0
        for x,y in train:
            x=x.to(DEVICE,non_blocking=True);y=y.to(DEVICE,non_blocking=True)
            optimizer.zero_grad(set_to_none=True);out=net(x);loss=criterion(out,y);loss.backward();optimizer.step()
            running+=loss.item()*len(y);count+=len(y)
        net.eval(); correct=0; total=0
        with torch.no_grad():
            for x,y in val:
                out=net(x.to(DEVICE,non_blocking=True));correct+=(out.argmax(1)==y.to(DEVICE,non_blocking=True)).sum().item();total+=len(y)
        row={'name':name,'epoch':epoch,'train_count':count,'val_count':total,'train_loss':running/count,'val_correct':correct,'val_accuracy':correct/total,'seconds':time.time()-start}
        rows.append(row)
        with (HERE/f'{name}.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=row.keys());w.writeheader();w.writerows(rows)
        if row['val_accuracy']>best:
            best=row['val_accuracy'];torch.save(net.state_dict(),HERE/f'{name}_best.pth')
        print(json.dumps(row),flush=True)
    return net

class LeNet(nn.Module):
    def __init__(self):
        super().__init__();self.features=nn.Sequential(nn.Conv2d(1,6,5,padding=2),nn.ReLU(),nn.AvgPool2d(2),nn.Conv2d(6,16,5),nn.ReLU(),nn.AvgPool2d(2))
        self.classifier=nn.Sequential(nn.Flatten(),nn.Linear(16*5*5,120),nn.ReLU(),nn.Linear(120,84),nn.ReLU(),nn.Linear(84,10))
    def forward(self,x):return self.classifier(self.features(x))

def flowers():
    data=COURSE/'examples/1_alexnet/datasets'
    norm=([.485,.456,.406],[.229,.224,.225])
    train_transform=transforms.Compose([transforms.RandomResizedCrop(224),transforms.RandomHorizontalFlip(),transforms.ToTensor(),transforms.Normalize(*norm)])
    val_transform=transforms.Compose([transforms.Resize(256),transforms.CenterCrop(224),transforms.ToTensor(),transforms.Normalize(*norm)])
    train_ds=datasets.ImageFolder(data/'train',transform=train_transform);val_ds=datasets.ImageFolder(data/'val',transform=val_transform)
    for name,pretrained,epochs in [('flower_pretrained',True,3),('flower_scratch',False,20)]:
        reset();train,val=loaders(train_ds,val_ds,16);net=resnet34()
        if pretrained:
            weights=torch.load(HERE/'resnet34-pre.pth',map_location='cpu',weights_only=True);net.load_state_dict(weights,strict=True)
        net.fc=nn.Linear(net.fc.in_features,5)
        fit(name,net,train,val,epochs,.0001)
    # deterministic comparison across the same validation images and baseline weights
    import sys
    sys.path.insert(0,str(COURSE/'examples/1_alexnet'))
    from alexnet import AlexNet
    a=AlexNet(num_classes=5);a.load_state_dict(torch.load(COURSE/'examples/1_alexnet/AlexNet.pth',map_location='cpu',weights_only=True));a.to(DEVICE).eval()
    r=resnet34(num_classes=5);r.load_state_dict(torch.load(HERE/'flower_pretrained_best.pth',map_location='cpu',weights_only=True));r.to(DEVICE).eval()
    from PIL import Image
    anorm=transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),transforms.Normalize((.5,)*3,(.5,)*3)])
    samples=[]
    with torch.no_grad():
        for cls in range(5):
            selected=[(p,l) for p,l in val_ds.samples if l==cls][0]
            img=Image.open(selected[0]).convert('RGB');pr=torch.softmax(r(val_transform(img).unsqueeze(0).to(DEVICE)),1)[0];pa=torch.softmax(a(anorm(img).unsqueeze(0).to(DEVICE)),1)[0]
            samples.append({'file':str(Path(selected[0]).relative_to(data)),'actual':val_ds.classes[cls], 'resnet':val_ds.classes[pr.argmax().item()],'resnet_prob':pr.max().item(),'alexnet':val_ds.classes[pa.argmax().item()],'alexnet_prob':pa.max().item()})
    (HERE/'flower_predictions.json').write_text(json.dumps(samples,indent=2))
    print('FLOWER_SAMPLES',json.dumps(samples),flush=True)

def mnist():
    root=COURSE/'examples/0_resnet18/mnist'; transform=transforms.ToTensor()
    full=datasets.MNIST(root,train=True,download=False,transform=transform);test=datasets.MNIST(root,train=False,download=False,transform=transform)
    perm=torch.randperm(len(full),generator=torch.Generator().manual_seed(SEED)).tolist();train_ds=Subset(full,perm[:50000]);val_ds=Subset(full,perm[50000:])
    test_loader=DataLoader(test,batch_size=256,num_workers=6,pin_memory=True); results={}
    for name in ['mnist_resnet18','mnist_lenet']:
        reset();train,val=loaders(train_ds,val_ds,128)
        if name=='mnist_resnet18':
            net=models.resnet18(weights=None,num_classes=10);net.conv1=nn.Conv2d(1,64,kernel_size=7,stride=2,padding=3,bias=False)
        else:net=LeNet()
        net=fit(name,net,train,val,3,.001)
        net.load_state_dict(torch.load(HERE/f'{name}_best.pth',map_location=DEVICE,weights_only=True));net.eval();correct=0
        with torch.no_grad():
            for x,y in test_loader:correct+=(net(x.to(DEVICE)).argmax(1)==y.to(DEVICE)).sum().item()
        results[name]={'correct':correct,'count':len(test),'accuracy':correct/len(test)};print('MNIST_TEST',name,results[name],flush=True)
    (HERE/'mnist_test.json').write_text(json.dumps(results,indent=2))

if __name__=='__main__':
    torch.set_num_threads(8); torch.backends.cudnn.benchmark=True
    print('DEVICE',DEVICE,torch.cuda.get_device_name(0), 'TORCH',torch.__version__,flush=True)
    flowers();mnist();print('ALL_COMPLETE',flush=True)
