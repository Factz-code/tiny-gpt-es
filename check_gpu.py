import torch
import torch.nn as nn

if torch.cuda.is_available() == True:
    device = "cuda" 
else:
    device = "cpu"

print(device)
print(torch.cuda.get_device_name(0))

N = 1000
x = torch.randn(N, 1, device=device)
ruido  = torch.randn(N, 1, device=device) * 0.1
y = 3 * x + 2 + ruido
print(x.shape)
print(x.device)
print(y[:5])

model = nn.Linear(1, 1).to(device)
loss_fn = nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
print(model.weight.item())
print(model.bias.item())
print(next(model.parameters()).device)

for paso in range(200):
    pred = model(x)
    loss = loss_fn(pred, y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if paso % 20 == 0:
        print(paso, loss.item())

print(model.weight.item())
print(model.bias.item())
print(next(model.parameters()).device)