from model import Rigel

model = Rigel()

print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")