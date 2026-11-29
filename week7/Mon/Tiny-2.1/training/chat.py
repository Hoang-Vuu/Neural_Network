import train2

model = train2.load_model("python_model.pt")

print("Python Q&A Chat")
print("Type quit to exit")

while True:

    q = input("\nYou: ")

    if q.lower() == "quit":
        break

    answers = train2.answer_many(model, [q])

    print("Bot:", answers[q])