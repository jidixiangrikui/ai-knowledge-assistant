from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


PROJECT_DIR = Path(__file__).resolve().parents[1]
OUTPUT_PATH = PROJECT_DIR / "assets" / "app-screenshot.png"


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    font_name = "msyhbd.ttc" if bold else "msyh.ttc"
    font_path = Path("C:/Windows/Fonts") / font_name
    if font_path.exists():
        return ImageFont.truetype(str(font_path), size=size)
    return ImageFont.load_default()


def rounded_box(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    fill: str,
    outline: str | None = None,
    radius: int = 12,
    width: int = 1,
) -> None:
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def text(draw: ImageDraw.ImageDraw, xy: tuple[int, int], value: str, size: int, color: str, bold: bool = False) -> None:
    draw.text(xy, value, font=load_font(size, bold=bold), fill=color)


def pill(draw: ImageDraw.ImageDraw, xy: tuple[int, int], value: str, fill: str, color: str, width: int = 132) -> None:
    x, y = xy
    rounded_box(draw, (x, y, x + width, y + 34), fill=fill, radius=17)
    text(draw, (x + 16, y + 6), value, 16, color, bold=True)


def card_title(draw: ImageDraw.ImageDraw, xy: tuple[int, int], title: str, subtitle: str | None = None) -> None:
    text(draw, xy, title, 21, "#0f172a", bold=True)
    if subtitle:
        text(draw, (xy[0], xy[1] + 31), subtitle, 15, "#64748b")


def render() -> None:
    width, height = 1440, 960
    image = Image.new("RGB", (width, height), "#eef2f7")
    draw = ImageDraw.Draw(image)

    # Outer application shell.
    rounded_box(draw, (28, 28, width - 28, height - 28), "#f8fafc", outline="#d8e0ea", radius=18)
    draw.rectangle((28, 28, width - 28, 84), fill="#f8fafc")
    text(draw, (62, 49), "AI 个人知识库问答助手", 24, "#0f172a", bold=True)
    text(draw, (360, 54), "RAG 文档问答 · DeepSeek + 通义千问 Embedding · FAISS 本地索引", 16, "#64748b")
    pill(draw, (1198, 43), "localhost:8501", "#e0f2fe", "#0369a1", width=170)
    draw.line((28, 86, width - 28, 86), fill="#d8e0ea", width=1)

    # Sidebar.
    sidebar = (52, 112, 390, 908)
    rounded_box(draw, sidebar, "#ffffff", outline="#dbe3ee", radius=12)
    text(draw, (78, 138), "知识库", 23, "#0f172a", bold=True)
    text(draw, (78, 184), "回答模式", 16, "#334155", bold=True)

    modes = [
        ("严谨问答", False),
        ("分析解读", False),
        ("全库深搜", True),
        ("自由讨论", False),
    ]
    y = 218
    for label, active in modes:
        fill = "#dcfce7" if active else "#f8fafc"
        outline = "#22c55e" if active else "#e2e8f0"
        color = "#166534" if active else "#475569"
        rounded_box(draw, (78, y, 364, y + 42), fill, outline=outline, radius=9)
        dot = "#16a34a" if active else "#cbd5e1"
        draw.ellipse((94, y + 14, 108, y + 28), fill=dot)
        text(draw, (122, y + 10), label, 17, color, bold=active)
        y += 50

    text(draw, (78, 434), "索引状态", 16, "#334155", bold=True)
    status_items = [
        ("本地大索引已加载", "#16a34a"),
        ("3592 个文本片段", "#0ea5e9"),
        ("向量维度 1024", "#8b5cf6"),
        ("来源 1 个文件", "#f97316"),
    ]
    y = 470
    for label, color in status_items:
        draw.ellipse((82, y + 7, 96, y + 21), fill=color)
        text(draw, (110, y), label, 16, "#475569")
        y += 34

    rounded_box(draw, (78, 630, 210, 672), "#2563eb", radius=8)
    text(draw, (122, 640), "保存", 17, "#ffffff", bold=True)
    rounded_box(draw, (226, 630, 358, 672), "#f8fafc", outline="#dbe3ee", radius=8)
    text(draw, (255, 640), "清空聊天", 17, "#475569", bold=True)

    text(draw, (78, 716), "已上传文件", 16, "#334155", bold=True)
    rounded_box(draw, (78, 752, 364, 836), "#f8fafc", outline="#e2e8f0", radius=9)
    text(draw, (98, 772), "soushu2025...穹顶之上.txt", 15, "#0f172a", bold=True)
    text(draw, (98, 802), "3592 个片段 · local_index", 14, "#64748b")

    # Main work surface.
    main = (422, 112, 1388, 908)
    rounded_box(draw, main, "#ffffff", outline="#dbe3ee", radius=12)
    text(draw, (456, 138), "面向 300 万字资料的个人知识库问答", 27, "#0f172a", bold=True)
    text(draw, (456, 179), "上传文档、离线建立索引后，可进行检索问答、分析解读和全库深搜。", 16, "#64748b")

    rounded_box(draw, (456, 224, 1354, 306), "#f8fafc", outline="#e2e8f0", radius=10)
    text(draw, (482, 246), "问题", 16, "#334155", bold=True)
    text(draw, (482, 274), "穹顶之上的核心冲突是什么？主角的选择反映了什么？", 18, "#0f172a")
    rounded_box(draw, (1228, 249, 1326, 290), "#2563eb", radius=8)
    text(draw, (1252, 258), "提问", 17, "#ffffff", bold=True)

    rounded_box(draw, (456, 336, 1354, 542), "#ffffff", outline="#dbe3ee", radius=10)
    card_title(draw, (482, 362), "AI 回答", "模式：全库深搜 · 已基于检索片段生成")
    answer_lines = [
        "根据资料，故事的核心冲突不是单一的外部灾难，而是秩序压力、个人选择",
        "和信息不对称之间的持续碰撞。主角的行动体现出一种从被动求生到主动",
        "承担的转变：他先判断局势，再利用已有线索建立方案，而不是脱离资料凭空",
        "推断。资料中没有明确说明的部分，回答会标注为推测。"
    ]
    y = 428
    for line in answer_lines:
        text(draw, (482, y), line, 18, "#1f2937")
        y += 31

    rounded_box(draw, (456, 574, 1354, 858), "#f8fafc", outline="#dbe3ee", radius=10)
    card_title(draw, (482, 600), "引用来源 / 参考片段（3 条）", "每条引用包含文件名、片段编号、相关度和原文摘录")

    references = [
        ("片段 #1048 · 相似度 0.82", "人物在压力下做出选择，并反复提到穹顶、规则与代价之间的关系。"),
        ("片段 #1050 · 相似度 0.79", "主角从已有信息中寻找突破口，说明其行动依赖资料内线索而非凭空判断。"),
        ("片段 #1061 · 相似度 0.74", "文本描述多方势力对同一事件的不同解释，为后续分析提供依据。"),
    ]
    y = 664
    for label, body in references:
        rounded_box(draw, (482, y, 1328, y + 54), "#ffffff", outline="#e2e8f0", radius=8)
        text(draw, (504, y + 10), label, 15, "#2563eb", bold=True)
        text(draw, (704, y + 10), "soushu2025.com@穹顶之上[搜书吧].txt", 14, "#64748b")
        text(draw, (504, y + 32), body, 15, "#334155")
        y += 66

    OUTPUT_PATH.parent.mkdir(exist_ok=True)
    image.save(OUTPUT_PATH)
    print(f"saved {OUTPUT_PATH}")


if __name__ == "__main__":
    render()
