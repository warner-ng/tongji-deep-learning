import json
import torch
from torch import nn
from torch.utils.data import DataLoader,Subset
from torchvision import datasets,transforms,models
from run_experiment import HERE,COURSE,DEVICE,SEED,reset,loaders,fit

torch.set_num_threads(8);torch.backends.cudnn.benchmark=True
full=datasets.MNIST(COURSE/'examples/0_resnet18/mnist',train=True,download=False,transform=transforms.ToTensor())
test=datasets.MNIST(COURSE/'examples/0_resnet18/mnist',train=False,download=False,transform=transforms.ToTensor())
perm=torch.randperm(len(full),generator=torch.Generator().manual_seed(SEED)).tolist()
reset(); train,val=loaders(Subset(full,perm[:50000]),Subset(full,perm[50000:]),128)
model=models.resnet18(weights=None);model.load_state_dict(torch.load(HERE/'resnet18-pre.pth',map_location='cpu',weights_only=True),strict=True)
conv=nn.Conv2d(1,64,kernel_size=7,stride=2,padding=3,bias=False)
with torch.no_grad():conv.weight.copy_(model.conv1.weight.sum(dim=1,keepdim=True))
model.conv1=conv;model.fc=nn.Linear(model.fc.in_features,10)
fit('mnist_resnet18_pretrained',model,train,val,3,.001)
model.load_state_dict(torch.load(HERE/'mnist_resnet18_pretrained_best.pth',map_location=DEVICE,weights_only=True));model.eval();correct=0
with torch.no_grad():
 for x,y in DataLoader(test,batch_size=256,num_workers=6,pin_memory=True):correct+=(model(x.to(DEVICE)).argmax(1)==y.to(DEVICE)).sum().item()
result={'correct':correct,'count':len(test),'accuracy':correct/len(test)}
(HERE/'mnist_pretrained_test.json').write_text(json.dumps(result,indent=2));print('MNIST_TEST_PRETRAINED',result,flush=True)
