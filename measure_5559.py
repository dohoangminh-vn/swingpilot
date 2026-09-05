import cv2

frame = cv2.imread("C:/Users/Thinkpad/.gemini/antigravity-ide/brain/73dd1993-8c46-4795-ba9e-d58f4c48aa56/f5559_raw.jpg")
h, w = frame.shape[:2]
print(f"Frame size: w={w}, h={h}")
print(f"Screen center x={w//2}, y={h//2}")

# Let's draw vertical grid lines every 100 pixels from 0 to 1920
grid = frame.copy()
for x in range(0, w, 100):
    cv2.line(grid, (x, 0), (x, h), (0, 255, 255) if x == w//2 else (100, 100, 100), 1)
    cv2.putText(grid, str(x), (x + 2, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255) if x == w//2 else (200, 200, 200), 1)

cv2.imwrite("C:/Users/Thinkpad/.gemini/antigravity-ide/brain/73dd1993-8c46-4795-ba9e-d58f4c48aa56/f5559_grid.jpg", grid)
print("Saved grid.")
