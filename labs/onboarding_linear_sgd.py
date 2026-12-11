import torch

x = torch.tensor([[1., 2.], [3., 4.]], dtype=torch.float64, requires_grad=True)
w = x.new_tensor([[2., 0.], [1., 3.]])
layer = torch.nn.Linear(2, 2, bias=False, dtype=x.dtype)
with torch.no_grad():
    layer.weight.copy_(w.T)
before = layer.weight.detach().clone()

y = layer(x)
loss = y[1].sum()
torch.testing.assert_close(y, x.new_tensor([[4., 6.], [10., 12.]]))
loss.backward()
torch.testing.assert_close(x.grad, x.new_tensor([[0., 0.], [2., 4.]]))
torch.testing.assert_close(layer.weight.grad, x.new_tensor([[3., 4.], [3., 4.]]))

torch.optim.SGD(layer.parameters(), lr=0.1).step()
torch.testing.assert_close(
    layer.weight.detach() - before, x.new_tensor([[-0.3, -0.4], [-0.3, -0.4]])
)
