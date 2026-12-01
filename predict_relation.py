import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
)


MODEL_DIR = "models/scibert_relations_scier_v3"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
model.to(device)
model.eval()


def predict_relation(sentence: str, subject: str, object_text: str) -> None:
    text = (
        f"{sentence} "
        f"[SUBJECT] {subject} "
        f"[OBJECT] {object_text}"
    )

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=192,
    )
    inputs = {key: value.to(device) for key, value in inputs.items()}

    with torch.no_grad():
        logits = model(**inputs).logits[0]
        probabilities = torch.softmax(logits, dim=0)

    best_ids = torch.argsort(probabilities, descending=True)[:3]
    best_id = int(best_ids[0])
    best_label = model.config.id2label[best_id]
    best_score = probabilities[best_id].item()

    if best_score < 0.60:
        print(f"Résultat incertain — à vérifier : {best_label} ({best_score:.3f})")
    else:
        print(f"Relation proposée : {best_label} ({best_score:.3f})")

    print("\nTrois catégories les plus probables :")
    for label_id in best_ids:
        label_id = int(label_id)
        label = model.config.id2label[label_id]
        score = probabilities[label_id].item()
        print(f"{label} : {score:.3f}")


if __name__ == "__main__":
    sentence = (
        "Specifically, we investigate the attention and feature extraction "
        "mechanisms of state-of-the-art recurrent neural networks and "
        "self-attentive architectures for sentiment analysis, entailment "
        "and machine translation under adversarial attacks."
    )
    subject = "entailment"
    object_text = "machine translation"

    print("Relation attendue : NO_RELATION")
    predict_relation(sentence, subject, object_text)