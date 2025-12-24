import torch

def save_checkpoint(model, optimizer, path: str, epoch: int = None):
    state = {'model_state': model.state_dict(), 'optimizer_state': optimizer.state_dict()}
    if epoch is not None:
        state['epoch'] = epoch
    torch.save(state, path)

def load_checkpoint(model, optimizer, path: str, map_location=None):
    state = torch.load(path, map_location=map_location)
    model.load_state_dict(state['model_state'])
    if optimizer is not None and 'optimizer_state' in state:
        optimizer.load_state_dict(state['optimizer_state'])
    return state.get('epoch', None)
