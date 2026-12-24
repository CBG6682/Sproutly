"""hf_sync.py: upload notebook run results to a HF repo (used by thin demo.ipynb on Kaggle/Colab).

Usage: python Scripts/hf_sync.py upload --repo user/name [--type model] [--paths Assets Logs Outputs ...] [--run Run_003]
Token lookup: env HF_TOKEN -> Kaggle secret HF_TOKEN -> Colab userdata HF_TOKEN. Never printed.
Layout produced: Runs/Run_NNN/<files>, DONE.json is uploaded LAST (marker for agent: run finished).
"""
import argparse, fnmatch, json, os, re, subprocess, sys, tempfile, time


def get_token():
    tok = os.environ.get("HF_TOKEN")
    if tok:
        return tok
    try:
        from kaggle_secrets import UserSecretsClient
        tok = UserSecretsClient().get_secret("HF_TOKEN")
        if tok:
            return tok
    except Exception:
        pass
    try:
        from google.colab import userdata
        tok = userdata.get("HF_TOKEN")
        if tok:
            return tok
    except Exception:
        pass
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

    from huggingface_hub import CommitOperationAdd, HfApi
    api = HfApi(token=get_token())
    run = a.run or next_run(api, a.repo, a.type)
    ignore_pats = ["*.pt", "*.pth", "*.ckpt", "*.safetensors", "*.bin"]
    ops = []
    seen_paths = set()

    def add_op(path_in_repo, file_path):
        if path_in_repo in seen_paths:
            return
        seen_paths.add(path_in_repo)
        ops.append(CommitOperationAdd(path_in_repo=path_in_repo, path_or_fileobj=file_path))

    for p in a.paths:
        if not os.path.exists(p):
            continue
        norm_p = os.path.normpath(p).replace(os.sep, "/").lstrip("/")
        if norm_p.startswith("./"):
            norm_p = norm_p[2:]
        if norm_p in ("", ".") or ".." in norm_p.split("/"):
            continue
        if os.path.isdir(p):
            for dp, dns, fns in os.walk(p):
                dns[:] = sorted(d for d in dns if d != "__pycache__")
                for fn in sorted(fns):
                    if any(fnmatch.fnmatch(fn, pat) for pat in ignore_pats):
                        continue
                    full = os.path.join(dp, fn)
                    rel = os.path.relpath(full, p).replace(os.sep, "/")
                    add_op(f"Runs/{run}/{norm_p}/{rel}", full)
        else:
            add_op(f"Runs/{run}/{norm_p}", p)
    for f in sorted(os.listdir(".")):  # root-level result files (executed notebook, wheels, reports)
        if os.path.isfile(f) and f.endswith((".ipynb", ".whl", ".ncu-rep", ".csv")):
            add_op(f"Runs/{run}/{f}", f)
    with tempfile.TemporaryDirectory() as tmpdir:
        env = collect_env()
        env_path = os.path.join(tmpdir, "env.json")
        with open(env_path, "w") as f:
            json.dump(env, f, indent=1)
        ops.append(CommitOperationAdd(
            path_in_repo=f"Runs/{run}/env.json",
            path_or_fileobj=env_path,
        ))
        api.create_commit(
            repo_id=a.repo,
            repo_type=a.type,
            operations=ops,
            commit_message=f"run: {run}",
        )
        # Upload DONE.json strictly last as the completion marker
        done = {"run": run, "time": time.strftime("%F %T"), "commit": env["commit"], "note": a.note}
        done_path = os.path.join(tmpdir, "DONE.json")
        with open(done_path, "w") as f:
            json.dump(done, f)
        api.upload_file(repo_id=a.repo, repo_type=a.type, path_or_fileobj=done_path, path_in_repo=f"Runs/{run}/DONE.json")
    print("uploaded", run)


if __name__ == "__main__":
    main()
