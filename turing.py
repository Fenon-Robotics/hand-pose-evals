"""Build a local FP16 variant of the ViDiHand2 runtime for pre-Ampere GPUs."""

from pathlib import Path


def build():
    import shutil

    Path("lib/vidihand_v2").mkdir(parents=True, exist_ok=True)
    shutil.copyfile("vidi/vidihand_v2/config.yaml", "lib/vidihand_v2/config.yaml")
    for src in Path("vidi/vidihand_v2").rglob("*.py"):
        dst = Path("lib") / src.relative_to("vidi")
        dst.parent.mkdir(parents=True, exist_ok=True)
        code = src.read_text().replace("torch.bfloat16", "torch.float16")
        if src.name == "inference.py":
            code = code.replace(
                "self.tower = self.tower.eval()",
                """for p in self.tower.parameters():
                if p.dtype == torch.bfloat16:
                    p.data = p.data.half()
            self.tower = self.tower.eval()""",
            )
        if src.name == "wan.py":
            code = code.replace("x.pow(2).mean", "x.float().pow(2).mean")
        dst.write_text(code)


if __name__ == "__main__":
    build()
