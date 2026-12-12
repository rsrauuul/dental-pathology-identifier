import zipfile
from huggingface_hub import hf_hub_download

print("Download starting (~11 GB)...")
path = hf_hub_download(repo_id="ibrahimhamamci/DENTEX",
                       filename="DENTEX/training_data.zip",
                       repo_type="dataset")
print("Download ho gaya:", path)

with zipfile.ZipFile(path) as z:
    names = [n for n in z.namelist() if "disease" in n]
    z.extractall("dentex_raw", members=names)
print("Extracted:", len(names), "files")