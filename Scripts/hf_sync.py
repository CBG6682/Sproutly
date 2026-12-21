"""hf_sync.py: upload notebook run results to a HF repo (used by thin demo.ipynb on Kaggle/Colab).

Usage: python Scripts/hf_sync.py upload --repo user/name [--type model] [--paths Assets Logs Outputs ...] [--run Run_003]
Token lookup: env HF_TOKEN -> Kaggle secret HF_TOKEN -> Colab userdata HF_TOKEN. Never printed.
Layout produced: Runs/Run_NNN/<files>, DONE.json is uploaded LAST (marker for agent: run finished).
"""
import argparse, json, os, re, subprocess, sys, time


def get_token():
    tok = os.environ.get("HF_TOKEN")
    if tok:
        return tok
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        pass
    try:
        from google.colab import userdata
        return userdata.get("HF_TOKEN")
    except Exception:
        sys.exit("HF_TOKEN not found (env / Kaggle secret / Colab secret)")


def collect_env():
    def sh(c):
        try:
            return subprocess.run(c, shell=True, capture_output=True, text=True, timeout=20).stdout.strip()
        except Exception:
            return ""
    env = {"python": sys.version.split()[0], "gpu": sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader"),
           "commit": sh("git rev-parse --short HEAD"), "nvcc": sh("nvcc --version | tail -1")}
    try:
        import torch
        env.update(torch=torch.__version__, torch_cuda=torch.version.cuda, cuda_available=torch.cuda.is_available())
    except Exception:
        pass
    return env


def next_run(api, repo, rtype):
    files = api.list_repo_files(repo, repo_type=rtype)
    nums = [int(m.group(1)) for f in files for m in [re.match(r"Runs/Run_(\d+)/", f)] if m]
    return "Run_%03d" % (max(nums, default=0) + 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["upload"])
    ap.add_argument("--repo", required=True)
    ap.add_argument("--type", default="model")
    ap.add_argument("--paths", nargs="*", default=["Assets", "Logs", "Outputs", "Configs", "Benchmark/Results"])
    ap.add_argument("--run", default="")
    ap.add_argument("--note", default="")
    a = ap.parse_args()

    from huggingface_hub import HfApi
    api = HfApi(token=get_token())
    run = a.run or next_run(api, a.repo, a.type)
    for p in a.paths:
        if not os.path.exists(p):
            continue
        if os.path.isdir(p):
            api.upload_folder(repo_id=a.repo, repo_type=a.type, folder_path=p, path_in_repo="Runs/%s/%s" % (run, os.path.basename(p)),
                              ignore_patterns=["*.pt", "*.pth", "*.ckpt", "__pycache__/*"], commit_message="run: %s %s" % (run, p))
        else:
            api.upload_file(repo_id=a.repo, repo_type=a.type, path_or_fileobj=p, path_in_repo="Runs/%s/%s" % (run, os.path.basename(p)))
    for f in os.listdir("."):  # root-level result files (executed notebook, wheels, reports)
        if f.endswith((".ipynb", ".whl", ".ncu-rep", ".csv")):
            api.upload_file(repo_id=a.repo, repo_type=a.type, path_or_fileobj=f, path_in_repo="Runs/%s/%s" % (run, f))
    import tempfile
    with tempfile.TemporaryDirectory() as tmpdir:
        env = collect_env()
        env_path = os.path.join(tmpdir, "env.json")
        with open(env_path, "w") as f:
            json.dump(env, f, indent=1)
        api.upload_file(repo_id=a.repo, repo_type=a.type, path_or_fileobj=env_path, path_in_repo="Runs/%s/env.json" % run)
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
        done = {"run": run, "time": time.strftime("%F %T"), "commit": commit, "note": a.note}
        done_path = os.path.join(tmpdir, "DONE.json")
        with open(done_path, "w") as f:
            json.dump(done, f)
        api.upload_file(repo_id=a.repo, repo_type=a.type, path_or_fileobj=done_path, path_in_repo="Runs/%s/DONE.json" % run)
    print("uploaded", run)


if __name__ == "__main__":
    main()
