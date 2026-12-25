from PIL import Image, ImageDraw

S = 256
img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
d = ImageDraw.Draw(img)
d.rounded_rectangle((8, 8, S - 8, S - 8), radius=44, fill=(26, 77, 143, 255))

# Isometric cube wireframe (bone/solid block surrogate).
cx, cy, r = 128, 132, 62
top = [(cx, cy - r), (cx + r * 0.87, cy - r * 0.5), (cx, cy), (cx - r * 0.87, cy - r * 0.5)]
left = [(cx - r * 0.87, cy - r * 0.5), (cx, cy), (cx, cy + r), (cx - r * 0.87, cy + r * 0.5)]
right = [(cx + r * 0.87, cy - r * 0.5), (cx, cy), (cx, cy + r), (cx + r * 0.87, cy + r * 0.5)]
d.polygon(top, fill=(235, 245, 255, 255), outline=(255, 255, 255, 255))
d.polygon(left, fill=(168, 205, 240, 255), outline=(255, 255, 255, 255))
d.polygon(right, fill=(205, 228, 250, 255), outline=(255, 255, 255, 255))
for pts in (top, left, right):
    d.line(pts + [pts[0]], fill=(255, 255, 255, 255), width=5)

img.save("assets/app.ico", sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
print("icon written")
