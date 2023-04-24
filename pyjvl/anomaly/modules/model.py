import time

import torch
import torch.nn as nn
from torch.nn import functional as F
import timm


class DownLayer(nn.Module):
    def __init__(self, in_c, out_c, k=4, s=1, p=3, pool=True, act='ReLU', norm='None'):
        super().__init__()
        if act == 'ReLU':
            self.act = nn.ReLU(inplace=True)
        elif act == 'GeLU':
            self.act = nn.GELU()
        else:
            self.act = nn.Identity()
        if pool:
            self.pool = nn.AvgPool2d(kernel_size=2, padding=1, stride=2)
        else:
            self.pool = nn.Identity()
        self.conv = nn.Conv2d(in_channels=in_c, out_channels=out_c, kernel_size=k, stride=s, padding=p)
        if norm == 'LayerNorm':
            self.norm = nn.LayerNorm(out_c)
        elif norm == 'BatchNorm':
            self.norm = nn.BatchNorm2d(out_c)
        else:
            self.norm = nn.Identity()

    def forward(self, x):
        if isinstance(self.norm, nn.LayerNorm):
            x = self.act(self.norm(self.conv(x).permute(0, 2, 3, 1)).permute(0, 3, 1, 2))
        else:
            x = self.act(self.norm(self.conv(x)))
        x = self.pool(x)
        return x


class AutoEncoderLocal(nn.Module):
    def __init__(self, out_c=384, act='ReLU', norm='None', dropout_rate=0.2):
        super().__init__()
        self.out_c = out_c
        self.enc_conv1 = DownLayer(out_c, 128, pool=False, s=2, k=4, p=1, act=act, norm=norm)
        self.enc_conv2 = DownLayer(128, 128, pool=False, s=2, k=4, p=1, act=act, norm=norm)
        self.enc_conv3 = DownLayer(128, 256, pool=False, s=2, k=4, p=1, act=act, norm=norm)
        self.enc_conv4 = DownLayer(256, 256, pool=False, s=1, k=3, p=1, act=act, norm=norm)
        self.enc_conv5 = DownLayer(256, 256, pool=False, s=1, k=3, p=1, act=act, norm=norm)
        self.enc_conv6 = nn.Conv2d(in_channels=256, out_channels=256 * 8, kernel_size=8, padding=0, stride=1,
                                   groups=256)
        self.dropout = nn.Dropout2d(dropout_rate)
        self.up1 = nn.Upsample(size=(8, 8), mode='bilinear', align_corners=True)
        self.dec_conv0 = DownLayer(256 * 8, 256, pool=False, s=1, k=1, p=0, act=act, norm=norm)
        self.dec_conv1 = DownLayer(256, 256, pool=False, s=1, k=4, p=2, act=act, norm=norm)
        self.up2 = nn.Upsample(size=(15, 15), mode='bilinear', align_corners=True)
        self.dec_conv2 = DownLayer(256, 128, pool=False, s=1, k=4, p=2, act=act, norm=norm)
        self.up3 = nn.Upsample(size=(32, 32), mode='bilinear', align_corners=True)
        self.dec_conv3 = DownLayer(128, 128, pool=False, s=1, k=4, p=2, act=act, norm=norm)
        self.up4 = nn.Upsample(size=(63, 63), mode='bilinear', align_corners=True)
        self.dec_conv4 = DownLayer(128, 128, pool=False, s=1, k=4, p=2, act=act, norm=norm)
        self.up5 = nn.Upsample(size=(127, 127), mode='bilinear', align_corners=True)
        self.dec_conv5 = DownLayer(128, 128, pool=False, s=1, k=4, p=2, act=act, norm=norm)
        self.up6 = nn.Upsample(size=(64, 64), mode='bilinear', align_corners=True)
        self.dec_conv6 = DownLayer(128, 128, pool=False, s=1, k=3, p=1, act=act, norm=norm)
        self.dec_conv7 = DownLayer(128, out_c, pool=False, s=1, k=3, p=1, act='None', norm='None')
        self.local_code1 = nn.Parameter(torch.ones(1, 256 * 8, 8, 8), requires_grad=True)
        self.init_weights_he()

    def norm_local(self, local_code):
        norms = torch.norm(local_code, p=2, dim=1, keepdim=True)
        local_code_normalized = local_code / norms
        return local_code_normalized

    def init_weights_he(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.normal_(m.weight, mean=0.0, std=1.0)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.enc_conv1(x)
        x = self.enc_conv2(x)
        x = self.enc_conv3(x)
        x = self.enc_conv4(x)
        x = self.enc_conv5(x)
        x = self.enc_conv6(x)

        x = self.up1(x)
        x = self.dec_conv0(x * self.norm_local(self.local_code1))

        x = self.dec_conv1(x)
        x = self.dropout(x)

        x = self.up2(x)
        x = self.dec_conv2(x)
        x = self.dropout(x)

        x = self.up3(x)
        x = self.dec_conv3(x)
        x = self.dropout(x)

        x = self.up4(x)
        x = self.dec_conv4(x)
        x = self.dropout(x)

        x = self.up5(x)
        x = self.dec_conv5(x)
        x = self.dropout(x)

        x = self.up6(x)
        x = self.dec_conv6(x)
        x = self.dec_conv7(x)
        return x


class AutoEncoder(nn.Module):
    def __init__(self, out_c=384, act='ReLU', norm='None', dropout_rate=0.2):
        super().__init__()
        self.out_c = out_c
        self.enc_conv1 = DownLayer(3, 32, pool=False, s=2, k=4, p=1, act=act, norm=norm)
        self.enc_conv2 = DownLayer(32, 32, pool=False, s=2, k=4, p=1, act=act, norm=norm)
        self.enc_conv3 = DownLayer(32, 64, pool=False, s=2, k=4, p=1, act=act, norm=norm)
        self.enc_conv4 = DownLayer(64, 64, pool=False, s=2, k=4, p=1, act=act, norm=norm)
        self.enc_conv5 = DownLayer(64, 64, pool=False, s=2, k=4, p=1, act=act, norm=norm)
        self.enc_conv6 = DownLayer(64, 64, pool=False, s=1, k=8, p=0, act='None', norm='None')
        self.dropout = nn.Dropout2d(dropout_rate)
        self.up1 = nn.Upsample(size=(3, 3), mode='bilinear', align_corners=True)
        self.dec_conv1 = DownLayer(64, 64, pool=False, s=1, k=4, p=2, act=act, norm=norm)
        self.up2 = nn.Upsample(size=(8, 8), mode='bilinear', align_corners=True)
        self.dec_conv2 = DownLayer(64, 64, pool=False, s=1, k=4, p=2, act=act, norm=norm)
        self.up3 = nn.Upsample(size=(15, 15), mode='bilinear', align_corners=True)
        self.dec_conv3 = DownLayer(64, 64, pool=False, s=1, k=4, p=2, act=act, norm=norm)
        self.up4 = nn.Upsample(size=(32, 32), mode='bilinear', align_corners=True)
        self.dec_conv4 = DownLayer(64, 64, pool=False, s=1, k=4, p=2, act=act, norm=norm)
        self.up5 = nn.Upsample(size=(63, 63), mode='bilinear', align_corners=True)
        self.dec_conv5 = DownLayer(64, 64, pool=False, s=1, k=4, p=2, act=act, norm=norm)
        self.up6 = nn.Upsample(size=(127, 127), mode='bilinear', align_corners=True)
        self.dec_conv6 = DownLayer(64, 64, pool=False, s=1, k=4, p=2, act=act, norm=norm)
        self.up7 = nn.Upsample(size=(64, 64), mode='bilinear', align_corners=True)
        self.dec_conv7 = DownLayer(64, 64, pool=False, s=1, k=3, p=1, act=act, norm=norm)
        self.dec_conv8 = DownLayer(64, out_c, pool=False, s=1, k=3, p=1, act='None', norm='None')
        self.init_weights_he()

    def init_weights_he(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.normal_(m.weight, mean=0.0, std=1.0)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.enc_conv1(x)
        x = self.enc_conv2(x)
        x = self.enc_conv3(x)
        x = self.enc_conv4(x)
        x = self.enc_conv5(x)
        x = self.enc_conv6(x)

        x = self.up1(x)
        x = self.dec_conv1(x)
        x = self.dropout(x)

        x = self.up2(x)
        x = self.dec_conv2(x)
        x = self.dropout(x)

        x = self.up3(x)
        x = self.dec_conv3(x)
        x = self.dropout(x)

        x = self.up4(x)
        x = self.dec_conv4(x)
        x = self.dropout(x)

        x = self.up5(x)
        x = self.dec_conv5(x)
        x = self.dropout(x)

        x = self.up6(x)
        x = self.dec_conv6(x)
        x = self.dropout(x)

        x = self.up7(x)
        x = self.dec_conv7(x)
        x = self.dec_conv8(x)
        return x


class PDNSLayer(nn.Module):
    def __init__(self, out_c=384, act='ReLU', norm='None'):
        super().__init__()
        # 第一个卷积层
        self.out_c = out_c
        self.layer1 = DownLayer(3, 128, pool=True, k=3, p=3, act=act, norm=norm)
        self.layer2 = DownLayer(128, 256, pool=True, k=3, p=3, act=act, norm=norm)
        self.layer3 = DownLayer(256, 256, pool=False, k=1, p=1, act=act, norm=norm)
        self.layer4 = DownLayer(256, out_c, pool=False, k=3, p=0, act='None', norm='None')
        self.init_weights_he()

    def init_weights_he(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.normal_(m.weight, mean=0.0, std=1.0)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return x


class PDNLayer(nn.Module):
    def __init__(self, out_c=384, act='ReLU', norm='None'):
        super().__init__()
        # 第一个卷积层
        self.out_c = out_c
        self.layer1 = DownLayer(3, 128, pool=True, k=4, p=3, act=act, norm=norm)
        self.layer2 = DownLayer(128, 256, pool=True, k=4, p=3, act=act, norm=norm)
        self.layer3 = DownLayer(256, 256, pool=False, k=3, p=1, act=act, norm=norm)
        self.layer4 = DownLayer(256, out_c, pool=False, k=4, p=0, act='None', norm='None')
        self.init_weights_he()

    def init_weights_he(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.normal_(m.weight, mean=0.0, std=1.0)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return x


class PDNMLayer(nn.Module):
    def __init__(self, out_c=384, act='ReLU', norm='None'):
        super().__init__()
        # 第一个卷积层
        self.out_c = out_c
        self.layer1 = DownLayer(3, 256, pool=True, k=4, p=3, act=act, norm=norm)
        self.layer2 = DownLayer(256, 512, pool=True, k=4, p=3, act=act, norm=norm)
        self.layer3 = DownLayer(512, 512, pool=False, k=1, p=0, act=act, norm=norm)
        self.layer4 = DownLayer(512, 512, pool=False, k=3, p=1, act=act, norm=norm)
        self.layer5 = DownLayer(512, out_c, pool=False, k=4, p=0, act=act, norm=norm)
        self.layer6 = DownLayer(out_c, out_c, pool=False, k=1, p=0, act='None', norm='None')
        self.init_weights_he()

    def init_weights_he(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.normal_(m.weight, mean=0.0, std=1.0)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x)
        x = self.layer6(x)
        return x


class PretrainModel(nn.Module):
    def __init__(self, name='wide_resnet101_2', device='cuda'):
        super().__init__()
        self.model = timm.create_model(name, features_only=True, pretrained=True, out_indices=(1, 2))
        self.m = torch.nn.AvgPool2d(3, 1, 1)
        self.device = device
        if device == 'cuda':
            self.model.to('cuda')
            self.m.to('cuda')
        for param in self.parameters():
            param.requires_grad = False

    def embedding_concat(self, x, y):
        # from https://github.com/xiahaifeng1995/PaDiM-Anomaly-Detection-Localization-master
        B, C1, H1, W1 = x.size()
        _, C2, H2, W2 = y.size()
        s = int(H1 / H2)
        x = F.unfold(x, kernel_size=s, dilation=1, stride=s)
        x = x.view(B, C1, -1, H2, W2)
        z = torch.zeros(B, C1 + C2, x.size(2), H2, W2)
        if self.device == 'cuda':
            z = z.cuda()
        for i in range(x.size(2)):
            z[:, :, i, :, :] = torch.cat((x[:, :, i, :, :], y), 1)
        z = z.view(B, -1, H2 * W2)
        z = F.fold(z, kernel_size=s, output_size=(H1, W1), stride=s)
        return z

    def forward(self, x):
        embeddings = []
        y0, y1 = self.model(x)
        embeddings.append(self.m(y0))
        embeddings.append(self.m(y1))
        embedding = self.embedding_concat(embeddings[0], embeddings[1])
        return embedding


class TSNet(nn.Module):
    def __init__(self, out_c=384, act='ReLU', norm='None', fix=False, scale='small'):
        super().__init__()
        self.out_c = out_c
        if scale == 'small':
            self.PDN = PDNLayer(out_c=out_c, act=act, norm=norm)
        else:
            self.PDN = PDNMLayer(out_c=out_c, act=act, norm=norm)
        if fix:
            for param in self.parameters():
                param.requires_grad = False

    def forward(self, x):
        x = self.PDN(x)
        return x
