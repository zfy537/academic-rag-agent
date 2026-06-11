"""
PDF → Markdown 批量转换脚本 (MinerU 3.x + pipeline 后端)

用法:
    conda activate mineru
    python pdf_markdown.py
"""
import os
import sys
import glob
import subprocess

# ⚠️ 必须设置 HF 镜像 + 离线模式 (模型已下载)
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_OFFLINE", "1")


def convert_one(pdf_path: str, output_dir: str, backend: str = "pipeline",
                timeout: int = 600) -> bool:
    """转换单个 PDF 为 Markdown"""
    mineru = os.path.join(sys.prefix, "Scripts", "mineru.exe")
    cmd = [mineru, "-p", pdf_path, "-o", output_dir, "-b", backend]
    env = os.environ.copy()
    env["HF_ENDPOINT"] = "https://hf-mirror.com"
    env["HF_HUB_OFFLINE"] = "1"
    result = subprocess.run(cmd, env=env, timeout=timeout)
    if result.returncode != 0:
        print(f"[exit={result.returncode}]", end=" ", flush=True)
        return False
    return True


def batch_convert(input_dir: str = "data", output_dir: str = "data_md",
                  backend: str = "pipeline"):
    """批量转换 data/ 下所有 PDF"""
    os.makedirs(output_dir, exist_ok=True)

    # Windows 下 glob 大小写不敏感，单个 *.pdf 即可
    pdf_files = glob.glob(os.path.join(input_dir, "*.pdf"))

    if not pdf_files:
        print(f"[WARN] {input_dir}/ 下没有 PDF 文件")
        return

    print(f"[INFO] 找到 {len(pdf_files)} 个 PDF, 后端: {backend}")
    print("-" * 50)

    ok = fail = skip = 0
    for i, pdf in enumerate(pdf_files, 1):
        name = os.path.basename(pdf)
        name_no_ext = os.path.splitext(name)[0]
        out_md = os.path.join(output_dir, name_no_ext, "auto", f"{name_no_ext}.md")
        if os.path.exists(out_md):
            print(f"[{i}/{len(pdf_files)}] {name} ... SKIP (已存在)")
            skip += 1
            continue
        print(f"[{i}/{len(pdf_files)}] {name} ...", end=" ", flush=True)
        if convert_one(pdf, output_dir, backend, timeout=600):
            print("OK")
            ok += 1
        else:
            print("FAILED")
            fail += 1

    print("-" * 50)
    print(f"[DONE] 成功 {ok} / 失败 {fail} / 跳过 {skip}, 输出目录: {output_dir}")


if __name__ == "__main__":
    batch_convert()
