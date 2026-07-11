import torch.nn as nn
import torch
class SimpleNeuralNetwork(nn.Module):
    # co cac layer nao
    def __init__(self):
        super().__init__()
        self.flatten= nn.Flatten()
        self.fc1= nn.Sequential(
        nn.Linear(in_features=3072, out_features=16),
        nn.ReLU()
        )
        
        self.fc2= nn.Sequential(
        nn.Linear(in_features=16, out_features=32),
        nn.ReLU()
        )
        self.fc3= nn.Sequential(
        nn.Linear(in_features=32, out_features=64),
        nn.ReLU()
        )
        self.fc4= nn.Linear(in_features=64, out_features=5)
    # forward ket noi nhu nao
    def forward(self,x):
        x= self.flatten(x)
        x= self.fc1(x)
        x= self.fc2(x)
        x=self.fc3(x)
        return x

# if __name__=='__main__':
#     fake_date= torch.randn((8,3,32,32))
#     model= SimpleNeuralNetwork()
#     output= model(fake_date)
#     print(output)
# out_channels: luy thua cua 2
#
class AdvancedCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1= nn.Conv2d(in_channels=3, out_channels=8, kernel_size=3, stride=1, padding=1)
        # num_features= out_channels o tren
        self.bn1= nn.BatchNorm2d(num_features=8)
        self.act1= nn.LeakyReLU()

        self.conv2= nn.Conv2d(in_channels=8, out_channels=8, kernel_size=3, stride=1, padding=1)
        self.bn2= nn.BatchNorm2d(num_features=8)
        self.act2= nn.LeakyReLU()
        self.pool12= nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.conv3= nn.Conv2d(in_channels=8, out_channels=16, kernel_size=3, stride=1, padding=1)
        self.bn3= nn.BatchNorm2d(num_features=16)
        self.act3= nn.LeakyReLU()
        
        self.conv4= nn.Conv2d(in_channels=16, out_channels=16,kernel_size=3, stride=1, padding=1)
        self.bn4= nn.BatchNorm2d(num_features=16)
        self.act4= nn.LeakyReLU()
        self.pool34= nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv5= nn.Conv2d(in_channels=16, out_channels=16, kernel_size=3, stride=1, padding=1)
        self.bn5= nn.BatchNorm2d(num_features=16)
        self.act5= nn.LeakyReLU()
        
        self.conv6= nn.Conv2d(in_channels=16, out_channels=16,kernel_size=3, stride=1, padding=1)
        self.bn6= nn.BatchNorm2d(num_features=16)
        self.act6= nn.LeakyReLU()
        self.pool56= nn.MaxPool2d(kernel_size=2, stride=2)

        self.flatten= nn.Flatten()
    def forward(self,x):
        x= self.conv1(x)
        x= self.bn1(x)
        x= self.act1(x)
        x= self.conv2(x)
        x= self.bn2(x)
        x= self.act2(x)
        x= self.pool12(x)

        x= self.conv3(x)
        x= self.bn3(x)
        x= self.act3(x)
        x= self.conv4(x)
        x= self.bn4(x)
        x= self.act4(x)
        x= self.pool34(x)

        x= self.conv5(x)
        x= self.bn5(x)
        x= self.act5(x)
        x= self.conv6(x)
        x= self.bn6(x)
        x= self.act6(x)
        x= self.pool56(x)
        # thay vi dung flatten 
        #b,c,h,w= x.shape
        # x= x.view(x.shape[0], x.shape[1]*x.shape[2]*x.shape[3])
        # sử dụng chiều ko tường minh 
        x= x.view(x.shape[0], -1)
        return x

if __name__=='__main__':
    fake_date= torch.randn((8,3,224,224))
    model= AdvancedCNN()
    num_epoch=100
    criterion= nn.CrossEntropyLoss()
    optimizer= torch.optim.SGD(model.parameters())
    for epoch in range(num_epoch):
        output=model(fake_date)
        loss= criterion(output)
        print(loss)