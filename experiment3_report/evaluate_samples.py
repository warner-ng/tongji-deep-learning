from pathlib import Path
import json,random,sys
import torch
from PIL import Image
from torchvision import datasets,transforms
from resnet import resnet34
P=Path(__file__).resolve().parent; C=P.parent;D=C/'examples/1_alexnet/datasets'
sys.path.insert(0,str(C/'examples/1_alexnet'))
from alexnet import AlexNet
resnet=resnet34(num_classes=5);resnet.load_state_dict(torch.load(P/'flower_pretrained_best.pth',map_location='cpu',weights_only=True));resnet.cuda().eval()
alex=AlexNet(num_classes=5);alex.load_state_dict(torch.load(C/'examples/1_alexnet/AlexNet.pth',map_location='cpu',weights_only=True));alex.cuda().eval()
rt=transforms.Compose([transforms.Resize(256),transforms.CenterCrop(224),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])]);at=transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),transforms.Normalize((.5,)*3,(.5,)*3)])
d=datasets.ImageFolder(D/'val'); rng=random.Random(42);rows=[]
with torch.no_grad():
 for i,name in enumerate(d.classes):
  path,_=rng.choice([item for item in d.samples if item[1]==i]);img=Image.open(path).convert('RGB')
  r=torch.softmax(resnet(rt(img).unsqueeze(0).cuda()),1)[0];a=torch.softmax(alex(at(img).unsqueeze(0).cuda()),1)[0]
  rows.append({'file':str(Path(path).relative_to(D)),'actual':name,'resnet':d.classes[r.argmax().item()],'resnet_prob':r.max().item(),'alexnet':d.classes[a.argmax().item()],'alexnet_prob':a.max().item()})
(P/'random_predictions.json').write_text(json.dumps(rows,indent=2))
print(json.dumps(rows,indent=2))
