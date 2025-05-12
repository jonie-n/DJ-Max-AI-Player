from torchviz import make_dot
import torch
from model import DJMaxModel

device = torch.device("cuda")
model = DJMaxModel().to(device)
dummy_input = torch.randn(1, 3, 112, 64, dtype=torch.float32).to(device)

y = model.inference_forward(dummy_input)
make_dot(y, params=dict(model.named_parameters())).render("model", format="png")
