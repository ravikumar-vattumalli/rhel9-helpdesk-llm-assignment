"""Execute the prepared notebook locally; preserve real kernel outputs after each cell."""
from pathlib import Path
import os, sys
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpec
ROOT=Path(__file__).resolve().parents[1]
os.environ['HF_HOME']=str(ROOT/'.cache/huggingface')
os.environ['HF_HUB_OFFLINE']='1'
os.environ['IPYTHONDIR']=str(ROOT/'.cache/ipython')
os.environ['JUPYTER_RUNTIME_DIR']=str(ROOT/'.cache/jupyter')
nb=nbformat.read(ROOT/'Part_A_IT_Helpdesk.ipynb',as_version=4)
nb.cells[1].source='''import importlib.metadata as metadata
for package in ["torch", "transformers", "accelerate", "pypdf", "langdetect", "pandas"]:
    print(package, metadata.version(package))'''
nb.cells[2].source=nb.cells[2].source.replace('Path.cwd() / "part_a_work"','Path.cwd() if (Path.cwd() / "raw_pdfs").exists() else Path.cwd() / "part_a_work"')
# Package only task artifacts, never the local runtime or model cache.
nb.cells[12].source='''assert len(list((ROOT / "domain_corpus").glob("*.txt"))) >= 5
assert len(results) == 3 and all(r["response"].strip() for r in results)
assert architecture["dtype"] == "torch.bfloat16"
print("Part A execution checks passed: five cleaned documents, architecture, three bfloat16 responses.")'''
nb.cells=nb.cells[:13]
out=ROOT/'Part_A_IT_Helpdesk_Executed.ipynb'
class LocalKernel(KernelManager):
    @property
    def kernel_spec(self):
        return KernelSpec(argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],display_name='Part A Python',language='python')
def save(**kwargs):
    nbformat.write(nb,out)
    print('Saved cell',kwargs.get('cell_index'),flush=True)
client=NotebookClient(nb,timeout=1800,kernel_manager_class=LocalKernel,resources={'metadata':{'path':str(ROOT)}},on_cell_executed=save)
try:
    if '--resume-baseline' in sys.argv:
        nb = nbformat.read(out, as_version=4)
        nb.cells[9].source = 'import pandas as pd\nfrom IPython.display import display\n' + nb.cells[9].source
        client.nb = nb
        with client.setup_kernel():
            count = max((c.get('execution_count') or 0 for c in nb.cells), default=0)
            for index in [1, 2, 9, 10, 12]:
                count += 1
                client.execute_cell(nb.cells[index], index, execution_count=count)
    else:
        client.execute()
finally:
    nbformat.write(nb,out)
print('Executed:',out,flush=True)
