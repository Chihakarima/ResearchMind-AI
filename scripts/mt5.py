from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

name = "csebuetnlp/mT5_multilingual_XLSum"
tokenizer = AutoTokenizer.from_pretrained(name, use_fast=False)
model = AutoModelForSeq2SeqLM.from_pretrained(name)
model.eval()

texts = [
    "summarize: BM25 is a lexical search algorithm. Sentence-BERT creates semantic embeddings. A Cross-Encoder reranks retrieved passages. RAG uses retrieved documents to generate answers.",
    "BM25 is a lexical search algorithm. Sentence-BERT creates semantic embeddings. A Cross-Encoder reranks retrieved passages. RAG uses retrieved documents to generate answers."
]

for i, text in enumerate(texts, 1):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
    outputs = model.generate(**inputs, max_new_tokens=80, num_beams=4)
    print(f"\n--- TEST {i} ---")
    print(tokenizer.decode(outputs[0], skip_special_tokens=True))
