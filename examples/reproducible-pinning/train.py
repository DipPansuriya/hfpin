from datasets import load_dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("example-org/review-classifier")
model = AutoModelForSequenceClassification.from_pretrained(
    "example-org/review-classifier",
    revision="main",
)
reviews = load_dataset("example-org/reviews")
