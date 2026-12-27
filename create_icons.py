from PIL import Image, ImageDraw

# Create icons using TruthLens AI theme
background = "#0b1220"

for size in [192, 512]:
    img = Image.new("RGB", (size, size), background)
    draw = ImageDraw.Draw(img)

    # Draw a simple magnifying glass
    cx, cy = size // 2, size // 2
    radius = size // 5

    draw.ellipse(
        (cx-radius, cy-radius, cx+radius, cy+radius),
        outline="#38bdf8",
        width=max(4, size // 40)
    )

    draw.line(
        (cx + radius//2, cy + radius//2,
         cx + radius*2, cy + radius*2),
        fill="#38bdf8",
        width=max(5, size // 30)
    )

    img.save(f"static/icon-{size}.png")

print("192x192 and 512x512 icons created successfully!")