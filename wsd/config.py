# Settings shared by all experiments (Table 2 of the paper).

ENCODER = "CAMeL-Lab/bert-base-arabic-camelbert-msa"

WINDOW = 4        # words on each side of the target, so the window has 9 positions
CONTEXT = 40      # words on each side given to CAMeLBERT
MAX_LEN = 128     # sub-word limit for CAMeLBERT

SEEDS = [42, 43, 44, 45, 46]

TRAIN = dict(
    batch=32,
    epochs=30,
    patience=5,
    weight_decay=1e-4,
    clip=1.0,
    lr_fixed=1e-3,     # heads on GloVe, ELMo or frozen CAMeLBERT
    lr_encoder=2e-5,   # CAMeLBERT when it is fine-tuned
    lr_head=1e-3,      # head on top of a fine-tuned CAMeLBERT
)

HEADS = dict(
    lstm_hidden=256,
    lstm_layers=2,
    lstm_dropout=0.3,
    cnn_sizes=(2, 3, 4, 5),
    cnn_maps=128,
    cnn_dropout=0.4,
)

# context-gloss cross-encoder (TSV)
GLOSS = dict(epochs=4, max_len=192, context=20, batch=32)
