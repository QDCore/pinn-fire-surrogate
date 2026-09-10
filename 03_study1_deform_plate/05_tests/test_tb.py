from torch.utils.tensorboard import SummaryWriter
import os
print('About to make dirs...')
os.makedirs('logs/tensorboard_test', exist_ok=True)
print('Creating SummaryWriter...')
w = SummaryWriter(log_dir='logs/tensorboard_test')
print('Writer created OK')
w.add_scalar('test/x', 1, 0)
w.close()
print('Wrote scalar and closed')
