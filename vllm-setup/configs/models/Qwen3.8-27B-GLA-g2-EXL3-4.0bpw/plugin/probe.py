import os,sys
print('PYTHONPATH', os.environ.get('PYTHONPATH'))
print('sys.path', sys.path)
print('plugin', os.listdir('/plugin'))
import qwen_mla
print('qwen_mla ok')
