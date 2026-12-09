"""Compact frame-window models with two independent output heads."""
import math
import numpy as np
import torch
from torch import nn
from data import SIGN,PAUSE

class Network(nn.Module):
 def __init__(self,arch,dim,width=32):
  super().__init__(); self.arch=arch
  self.conv=nn.Sequential(nn.Conv1d(dim,width,3,padding=1),nn.ReLU(),nn.Dropout(.2),nn.Conv1d(width,width,3,padding=1),nn.ReLU())
  if arch in ('M3','M5'): self.sequence=nn.LSTM(width,24,batch_first=True,bidirectional=True); out=48
  elif arch=='M4':
   layer=nn.TransformerEncoderLayer(width,4,64,dropout=.2,batch_first=True)
   self.sequence=nn.TransformerEncoder(layer,1); out=width
  else: out=width
  self.heads=nn.ModuleList([nn.Linear(out,len(SIGN)),nn.Linear(out,len(PAUSE))])
 def forward(self,x):
  z=self.conv(x.transpose(1,2)).transpose(1,2)
  if self.arch in ('M3','M5'): z,_=self.sequence(z)
  elif self.arch=='M4':
   pos=torch.arange(z.shape[1],device=z.device)[:,None]
   scale=torch.exp(torch.arange(0,z.shape[2],2,device=z.device)*(-math.log(10000)/z.shape[2]))
   pe=torch.zeros(z.shape[1],z.shape[2],device=z.device); pe[:,0::2]=torch.sin(pos*scale); pe[:,1::2]=torch.cos(pos*scale)
   z=self.sequence(z+pe)
  z=z.mean(1)
  return [head(z) for head in self.heads]

def columns(feature):
 return {'F1':[0,1,2],'F2':[0,1,2,3,4],'F3':list(range(7)),'F4':list(range(47))}[feature]

def windows(x,seconds):
 half=int(round(seconds/.02))//2
 centers=np.arange(0,len(x),2)
 index=np.clip(centers[:,None]+np.arange(-half,half+1)[None,:],0,len(x)-1)
 return x[index],centers*.02

def forest_features(x):
 return np.concatenate([x.mean(1),x.std(1),x[:,len(x[0])//2],x[:,-1]-x[:,0]],axis=1)

