import torch.nn as nn

class ConvNet3(nn.Module):
    def __init__(self, num_classes=100, in_channels=3):
        super(ConvNet3, self).__init__()

        self.conv1 = nn.Conv2d(in_channels, 8, kernel_size=5, padding=0, stride=1)
        self.conv2 = nn.Conv2d(8, 6, kernel_size=5, padding=0, stride=1)
        self.conv3 = nn.Conv2d(6, 4, kernel_size=2, padding=0, stride=1)

        self.max_pool = nn.MaxPool2d(kernel_size=2)

        self.linear1 = nn.Linear(36, 20)
        self.linear2 = nn.Linear(20, num_classes)

        self.relu = nn.ReLU()
        
    def forward(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.max_pool(x)

        x = self.conv2(x)
        x = self.relu(x)
        x = self.max_pool(x)

        x = self.conv3(x)
        x = self.relu(x)

        x = x.view(x.size(0), -1)

        x = self.linear1(x)
        x = self.relu(x)
        x = self.linear2(x)

        return x
        