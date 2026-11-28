import os, time
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_WRITE"])
repo = f"{api.whoami()['name']}/capstone-results"
api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
print("Backing up to", repo, flush=True)
while True:
    try:
        api.upload_folder(folder_path=".", repo_id=repo, repo_type="dataset",
                          allow_patterns=["results/*", "log_*.txt", "*.py"])
        print(time.strftime("%H:%M"), "backup OK", flush=True)
    except Exception as e:
        print(time.strftime("%H:%M"), "backup failed:", e, flush=True)
    time.sleep(900)   # every 15 minutes
