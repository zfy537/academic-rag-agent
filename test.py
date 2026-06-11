import os
import json

print("🕵️ 正在 D:\\MinerU 目录下地毯式搜索核心模型...")
found_path = None
for root, dirs, files in os.walk("D:\\MinerU"):
    if "yolo_v8_ft.pt" in files:
        # 截取真实的 models 父目录
        found_path = root.replace("\\", "/").split("/MFD")[0].rstrip('/')
        break

if found_path:
    print(f"\n🎯 破案了！模型真实的根目录是: {found_path}")
    config_path = os.path.join(os.path.expanduser("~"), "magic-pdf.json")
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            config_data = json.load(f)
    except:
        config_data = {}
        
    config_data["models-dir"] = found_path
    config_data["device-mode"] = "cuda"
    
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config_data, f, indent=2)
    print("✅ magic-pdf.json 配置文件已自动修复完美！")
    print("🚀 请输入 exit() 退出，然后直接运行 python pdf_markdown.py")
else:
    print("\n❌ 严重警报：你的电脑里根本没有 yolo_v8_ft.pt 这个文件！")
    print("👉 原因：刚才的模型下载中断了，那个 models 其实是个残缺的文件夹。")
    print("👉 终极解决办法（请复制以下一行命令在正常的终端里执行）：")
    print("\npython -c \"from modelscope import snapshot_download; snapshot_download('opendatalab/PDF-Extract-Kit', cache_dir='D:/MinerU/CoreModels')\"\n")
    print("下载完成后，把 magic-pdf.json 里的 models-dir 改为: D:/MinerU/CoreModels/opendatalab/PDF-Extract-Kit/models")