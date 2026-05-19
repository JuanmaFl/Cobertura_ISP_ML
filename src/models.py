"""src/models.py"""
import torch,torch.nn as nn

class ConvBlock(nn.Module):
    def __init__(self,in_ch,out_ch):
        super().__init__()
        self.block=nn.Sequential(nn.Conv2d(in_ch,out_ch,3,padding=1,bias=False),nn.BatchNorm2d(out_ch),nn.ReLU(inplace=True),nn.Conv2d(out_ch,out_ch,3,padding=1,bias=False),nn.BatchNorm2d(out_ch),nn.ReLU(inplace=True))
    def forward(self,x): return self.block(x)

class AttentionGate(nn.Module):
    def __init__(self,F_g,F_x,F_int):
        super().__init__()
        self.W_g=nn.Conv2d(F_g,F_int,1,bias=True); self.W_x=nn.Conv2d(F_x,F_int,1,bias=False)
        self.psi=nn.Sequential(nn.Conv2d(F_int,1,1,bias=True),nn.Sigmoid()); self.relu=nn.ReLU(inplace=True)
    def forward(self,g,x): return self.psi(self.relu(self.W_g(g)+self.W_x(x)))*x

class AttentionUNet(nn.Module):
    def __init__(self,in_channels=8,out_channels=7,features=[64,128,256,512]):
        super().__init__()
        f=features
        self.enc1=ConvBlock(in_channels,f[0]); self.enc2=ConvBlock(f[0],f[1]); self.enc3=ConvBlock(f[1],f[2]); self.enc4=ConvBlock(f[2],f[3])
        self.pool=nn.MaxPool2d(2,2); self.bottleneck=ConvBlock(f[3],f[3]*2)
        self.ag4=AttentionGate(f[3],f[3],f[3]//2); self.ag3=AttentionGate(f[2],f[2],f[2]//2); self.ag2=AttentionGate(f[1],f[1],f[1]//2); self.ag1=AttentionGate(f[0],f[0],f[0]//2)
        self.up4=nn.ConvTranspose2d(f[3]*2,f[3],2,stride=2); self.up3=nn.ConvTranspose2d(f[3],f[2],2,stride=2); self.up2=nn.ConvTranspose2d(f[2],f[1],2,stride=2); self.up1=nn.ConvTranspose2d(f[1],f[0],2,stride=2)
        self.dec4=ConvBlock(f[3]*2,f[3]); self.dec3=ConvBlock(f[2]*2,f[2]); self.dec2=ConvBlock(f[1]*2,f[1]); self.dec1=ConvBlock(f[0]*2,f[0])
        self.out_conv=nn.Sequential(nn.Conv2d(f[0],out_channels,1),nn.Sigmoid())
        self.aux4=nn.Sequential(nn.Upsample(size=(128,128),mode="bilinear",align_corners=False),nn.Conv2d(f[3],out_channels,1),nn.Sigmoid())
        self.aux3=nn.Sequential(nn.Upsample(size=(128,128),mode="bilinear",align_corners=False),nn.Conv2d(f[2],out_channels,1),nn.Sigmoid())
        self.aux2=nn.Sequential(nn.Upsample(size=(128,128),mode="bilinear",align_corners=False),nn.Conv2d(f[1],out_channels,1),nn.Sigmoid())
    def forward(self,x):
        s1=self.enc1(x); s2=self.enc2(self.pool(s1)); s3=self.enc3(self.pool(s2)); s4=self.enc4(self.pool(s3)); b=self.bottleneck(self.pool(s4))
        d4u=self.up4(b); d4=self.dec4(torch.cat([d4u,self.ag4(d4u,s4)],dim=1))
        d3u=self.up3(d4); d3=self.dec3(torch.cat([d3u,self.ag3(d3u,s3)],dim=1))
        d2u=self.up2(d3); d2=self.dec2(torch.cat([d2u,self.ag2(d2u,s2)],dim=1))
        d1u=self.up1(d2); d1=self.dec1(torch.cat([d1u,self.ag1(d1u,s1)],dim=1))
        out=self.out_conv(d1)
        if self.training: return out,self.aux4(d4),self.aux3(d3),self.aux2(d2)
        return out
    def count_parameters(self): return sum(p.numel() for p in self.parameters() if p.requires_grad)
