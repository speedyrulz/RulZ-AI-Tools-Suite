"""List candidate Hugging Face repo ids for the seam families (metadata only, no downloads)."""
from huggingface_hub import HfApi

api = HfApi()
for author, search in [("Qwen", "Qwen3-8B"), ("Qwen", "Qwen3.6"), ("google", "gemma-4"), ("ibm-granite", "granite-4.1")]:
    print(f"== {author} / {search}")
    for m in api.list_models(author=author, search=search, limit=40):
        print("  ", m.id, "gated=" + str(getattr(m, "gated", None)))
