"""Download the fixed Part A checkpoint into this workspace's model cache."""
from pathlib import Path
import os
ROOT=Path(__file__).resolve().parents[1]
os.environ['HF_HOME']=str(ROOT/'.cache/huggingface')
os.environ['HF_HUB_DISABLE_XET']='1'
from huggingface_hub import snapshot_download
print(snapshot_download('Qwen/Qwen2.5-1.5B-Instruct',revision='989aa7980e4cf806f80c7fef2b1adb7bc71aa306',allow_patterns=['*.json','*.safetensors','*.txt','*.jinja','LICENSE','README.md']))
