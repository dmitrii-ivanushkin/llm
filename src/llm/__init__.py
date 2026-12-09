from llm.dataset import create_dataloader


def main() -> None:
    with open("./data/meditations.txt", "r", encoding="utf-8") as f:
        raw_text = f.read()

    dataloader = create_dataloader(
        raw_text, batch_size=8, max_length=4, stride=4, shuffle=False
    )
    data_iter = iter(dataloader)
    inputs, targets = next(data_iter)
    print("Inputs:\n", inputs)
    print("\nTargets:\n", targets)
