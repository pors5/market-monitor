"""앱 아이콘 만들기 (한 번만 실행, 결과 PNG를 커밋). 짙은 바탕에 오르내리는 선."""
from PIL import Image, ImageDraw

def icon(size, maskable):
    s = size * 4  # 크게 그려서 줄이면 계단이 덜 보인다
    im = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    bg = (26, 26, 25, 255)
    if maskable:
        d.rectangle([0, 0, s, s], fill=bg)
        pad = s * 0.22  # 안전 영역(가운데 80%) 안에 그림
    else:
        d.rounded_rectangle([0, 0, s, s], radius=s * 0.22, fill=bg)
        pad = s * 0.18
    w = s - 2 * pad
    pts = [(0, .70), (.18, .52), (.34, .62), (.52, .30), (.68, .44), (.84, .18), (1, .26)]
    xy = [(pad + x * w, pad + y * w) for x, y in pts]
    d.line([(pad, pad + w), (pad + w, pad + w)], fill=(90, 90, 86, 255), width=int(s * .018))
    d.line(xy, fill=(57, 135, 229, 255), width=int(s * .055), joint="curve")
    r = s * .045
    x, y = xy[-1]
    d.ellipse([x - r, y - r, x + r, y + r], fill=(235, 104, 52, 255))
    return im.resize((size, size), Image.LANCZOS)

for n, m in [(192, False), (512, False), (512, True)]:
    icon(n, m).save(f"monitor/static/icon-{n}{'-maskable' if m else ''}.png")
print("ok")
