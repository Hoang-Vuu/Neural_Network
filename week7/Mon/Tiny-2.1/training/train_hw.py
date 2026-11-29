import sys
import train2
import my_data

# Redirect dataset
train2.gen2.sample = lambda rng, *args, **kwargs: my_data.sample(rng)

minutes = float(sys.argv[1]) if len(sys.argv) > 1 else 5.0
out_pt = sys.argv[2] if len(sys.argv) > 2 else "python_model.pt"

cfg = train2.Cfg(
    D=64,
    L=3,
    H=4,
    HID=128
)

model = train2.train(
    minutes,
    out_pt,
    cfg=cfg,
    bs=32,
    log_every=100
)

train2.export(model, "python_model.bin")

test_questions = [
    "What is Python?",
    "Explain Python",
    "What is a class?",
    "Tell me about lists",
    "What is Java?",
]

answers = train2.answer_many(model, test_questions)

for q, a in answers.items():
    print("\nQ:", q)
    print("A:", a)