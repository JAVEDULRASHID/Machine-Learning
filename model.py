import torch
import torch.nn as nn
import matplotlib.pyplot as plt

# Dataset preparation
# y = 4 * x + 10

x = torch.arange(0,100,2,dtype=torch.float32)
noise = 2 * torch.randn(x.shape[0]) + 30 
y = 4 * x + 10 + noise
x = x.view(-1,1)
y = y.view(-1,1)
fig, ax = plt.subplots(figsize = (14,10))
#ax.plot(x,y, 'o-r',label='ground truth')

# Normalization of data
class Normalizer:
    def __init__(self,data):
        self.data = data
        self.data_mean = data.mean()
        self.data_std = data.std()

    def process(self):
        return (self.data-self.data_mean)/self.data_std


# model define
class LinearModel(nn.Module):
    def __init__(self, input:int,output:int):
        super().__init__()
        self.input = input
        self.output = output
        self.layer1 = nn.Linear(in_features=self.input, out_features=self.output)
    def forward(self,x):
        return self.layer1(x)

model = LinearModel(1,1)
# Loss criteria
criteria = nn.MSELoss()
# Optimizer
optimizer = torch.optim.SGD(model.parameters(),lr=0.01)
loss_values = []
loops = 500
normx = Normalizer(x)
normy = Normalizer(y)
x_data = normx.process()
y_data = normy.process()
plt.ion()
ax.scatter(x_data,y_data,label="Training data")
with torch.no_grad():
    yy = model(x_data)
line, = ax.plot(x_data,yy,color = 'red',label = 'Model prediction')
for i in range(loops):

    optimizer.zero_grad()
    y_pred = model(x_data)
    loss = criteria(y_pred,y_data)
    loss_values.append(loss.item())
    loss.backward()
    optimizer.step()
    print(f" Epoch: {i} and loss: {loss.item()}")
    if i%5==0:
        line.set_ydata(y_pred.detach())
        plt.pause(0.05)
#ax.plot([x for x in range(loops)],loss_values)
plt.ioff()
plt.show()
