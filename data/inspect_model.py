from transformers import SpeechT5ForSpeechToText, SpeechT5Processor, SpeechT5Tokenizer

ckpt = "MBZUAI/artst_asr"  # ~619 MB download on first run
tokenizer = SpeechT5Tokenizer.from_pretrained(ckpt)
processor = SpeechT5Processor.from_pretrained(ckpt, tokenizer=tokenizer)
model = SpeechT5ForSpeechToText.from_pretrained(ckpt)

print("Config summary:")
print("  vocab_size:", model.config.vocab_size)
print("  pad_token_id:", model.config.pad_token_id)
print("  decoder_start_token_id:", model.config.decoder_start_token_id)
print("  len(tokenizer):", len(tokenizer))

vocab = tokenizer.get_vocab()
print("\nVocab keys sorted:", sorted(vocab.keys()))

for label, chars in [
    ("ASCII digits", "0123456789"),
    ("Arabic-Indic digits", "٠١٢٣٤٥٦٧٨٩"),
    ("Allowed punct", "@%"),
    ("Orthography chars", "أإآاىةؤئء"),
]:
    present = [c for c in chars if c in vocab]
    missing = [c for c in chars if c not in vocab]
    print(f"{label}: present={present} | missing={missing}")