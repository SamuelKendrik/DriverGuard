import sys
from pathlib import Path
import time

# Add DriverGuard project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.drowsiness_engine import DrowsinessEngine


engine = DrowsinessEngine()

print("Testing DriverGuard Drowsiness Engine\n")

start = time.monotonic()

# TEST 1: Eyes open
for i in range(10):
    result = engine.update(
        eye_closed=False,
        yawning=False,
        timestamp=start + i * 0.2
    )

print("TEST 1: Eyes open")
print(result)

# TEST 2: Prolonged eye closure
for i in range(20):
    result = engine.update(
        eye_closed=True,
        yawning=False,
        timestamp=start + 2.0 + i * 0.2
    )

print("\nTEST 2: Prolonged eye closure")
print(result)

# TEST 3: Sustained yawn
engine.reset()

for i in range(10):
    result = engine.update(
        eye_closed=False,
        yawning=True,
        timestamp=start + i * 0.2
    )

print("\nTEST 3: Sustained yawn")
print(result)

print("\nAll engine tests completed.")