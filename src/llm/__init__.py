import torch

from llm.attention import MultiHeadAttention
from llm.dataset import create_dataloader


def main() -> None:
    with open("./data/meditations.txt", "r", encoding="utf-8") as f:
        raw_text = f.read()

    vocab_size = 50257
    output_dim = 256
    context_length = 1024

    token_embedding_layer = torch.nn.Embedding(vocab_size, output_dim)
    pos_embedding_layer = torch.nn.Embedding(context_length, output_dim)
    input_embeddings = None

    max_length = 4
    dataloader = create_dataloader(
        raw_text, batch_size=8, max_length=max_length, stride=max_length
    )

    for batch in dataloader:
        x, _ = batch

        token_embeddings = token_embedding_layer(x)
        pos_embeddings = pos_embedding_layer(torch.arange(max_length))

        input_embeddings = token_embeddings + pos_embeddings

        break

    torch.manual_seed(123)

    context_length = max_length
    d_in = output_dim
    d_out = d_in

    mha = MultiHeadAttention(d_in, d_out, context_length, 0.0, num_heads=2)

    batch = input_embeddings
    context_vecs = mha(batch)

    print("context_vecs.shape:", context_vecs.shape)
