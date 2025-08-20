'''VGG11/13/16/19 in Pytorch.'''
import torch
import torch.nn as nn
from collections import OrderedDict

cfg = {
    'VGG11': [64, 'M', 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512, 'M'],
    'VGG13': [64, 64, 'M', 128, 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512, 'M'],
    'VGG16': [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 'M', 512, 512, 512, 'M', 512, 512, 512, 'M'],
    'VGG19': [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 256, 'M', 512, 512, 512, 512, 'M', 512, 512, 512, 512, 'M'],
}


class VGG(nn.Module):
    def __init__(self, vgg_name='VGG13', num_classes=10, input_channel=3):
        super(VGG, self).__init__()
        self.features = self._make_layers(cfg[vgg_name], input_channel)
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        x = torch.nn.functional.pad(x, (2, 2, 2, 2))
        out = self.features(x)
        out = out.view(out.size(0), -1)
        out = self.classifier(out)
        return out

    def _make_layers(self, cfg, input_channel):
        layers = []
        layer_names = []
        pool_count = 0
        conv_count = 0
        for x in cfg:
            if x == 'M':
                layers += [nn.MaxPool2d(kernel_size=2, stride=2)]
                layer_names += [f'maxpool{pool_count}']
                pool_count += 1
            else:
                layers += [nn.Conv2d(input_channel, x, kernel_size=3, padding=1),
                           nn.BatchNorm2d(x),
                           nn.ReLU(inplace=True)]
                layer_names += [f'conv{conv_count}', f'bn{conv_count}', f'relu{conv_count}']
                conv_count += 1
                input_channel = x
        layers += [nn.AvgPool2d(kernel_size=1, stride=1)]
        layer_names += ['avgpool']
        return nn.Sequential(OrderedDict([
            (layer_names[i], layers[i]) for i in range(len(layers))
        ]))


def test():
    net = VGG()
    # x = torch.randn(2,3,32,32)
    # y = net(x)
    # print(y.size())
    for name, param in net.named_parameters():
        print(name, param.shape)

# test()
