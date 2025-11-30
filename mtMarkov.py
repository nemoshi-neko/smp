import os
import glob
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader
from miditok import REMI, TokenizerConfig
from transformers import GPT2Config, GPT2LMHeadModel, Trainer, TrainingArguments, DataCollatorForLanguageModeling
from tqdm import tqdm

# --- Configuration ---
MIDI_DIR = "./midi/"      # 学習データのディレクトリ
MODEL_DIR = "./model_output/" # モデル保存先
os.makedirs(MODEL_DIR, exist_ok=True)

# 400ファイル規模なら、巨大なモデルは過学習するため軽量なGPT-2構成にします
# コンテキスト長(n_positions)はメモリに応じて調整してください
MODEL_CONFIG = GPT2Config(
    vocab_size=30000,     # トークナイザ構築後に更新されます
    n_positions=1024,     # 文脈の長さ（トークン数）。長い曲を扱うなら2048推奨
    n_ctx=1024,
    n_embd=512,           # 埋め込み次元 (default: 768)
    n_layer=6,            # レイヤー数 (default: 12) -> データが少ないので減らす
    n_head=8,             # 注意機構のヘッド数 (default: 12)
)

# --- 1. Tokenizer Setup (miditok v3) ---
# マルチトラック学習の肝: use_programs=True で楽器情報を埋め込む
tokenizer_config = TokenizerConfig(
    num_velocities=16,      # ベロシティの量子化（細かすぎると語彙爆発する）
    use_chords=True,        # 和音情報の明示的学習
    use_programs=True,      # ★重要: トラック（楽器）情報の保持
    use_tempos=True,
    nb_tempos=16,
    pitch_range=(21, 109),  # ピアノ88鍵盤相当
)

# REMIはポップス/クラシック全般に強い表現形式です
tokenizer = REMI(tokenizer_config)

def prepare_dataset(midi_paths):
    """MIDIファイルを読み込み、トークンIDの列に変換する"""
    print("Tokenizing MIDI files...")
    input_ids = []
    
    # プログレスバー付きで処理
    for path in tqdm(midi_paths):
        try:
            # MIDIをトークン化 (miditokが全トラックをマージして時系列順に並べます)
            tokens = tokenizer(str(path))
            
            # miditokの戻り値仕様への対応 (バージョンにより戻り値の構造が異なる場合があるため)
            # 基本的に tokens は list[int] または list[TokSequence]
            ids = tokens[0].ids if hasattr(tokens[0], 'ids') else tokens
            
            # 短すぎるデータは除外
            if len(ids) > 50:
                input_ids.append(torch.tensor(ids, dtype=torch.long))
        except Exception as e:
            print(f"Skipped {path}: {e}")
            continue
            
    return input_ids

# --- 2. Dataset Class ---
class MidiDataset(Dataset):
    def __init__(self, token_sequences, seq_length=1024):
        self.examples = []
        # 長いシーケンスを seq_length で分割 (Sliding window or Chunking)
        for seq in token_sequences:
            for i in range(0, len(seq) - seq_length, seq_length):
                self.examples.append(seq[i : i + seq_length])
                
    def __len__(self):
        return len(self.examples)

    def __getitem__(self, item):
        return self.examples[item]

# --- Main Execution ---
if __name__ == "__main__":
    # ファイルリスト取得
    midi_paths = glob.glob(os.path.join(MIDI_DIR, "**/*.mid*"), recursive=True)
    print(f"Found {len(midi_paths)} MIDI files.")

    if not midi_paths:
        exit("Error: No MIDI files found.")

    # データ準備
    token_seqs = prepare_dataset(midi_paths)
    
    # トークナイザの語彙サイズに合わせてモデル設定を更新
    MODEL_CONFIG.vocab_size = len(tokenizer)
    print(f"Vocab size: {MODEL_CONFIG.vocab_size}")
    
    # データセット作成
    dataset = MidiDataset(token_seqs, seq_length=MODEL_CONFIG.n_positions)
    print(f"Created {len(dataset)} training sequences.")

    # モデル初期化
    model = GPT2LMHeadModel(MODEL_CONFIG)

    # Data Collator (パディング等はここで行う)
    # miditokのトークナイザーはPADトークンを持っていますが、
    # transformers側が認識できるように pad_token_id 属性を確実にセットします
    if not hasattr(tokenizer, "pad_token_id") or tokenizer.pad_token_id is None:
        # "PAD_None" が語彙にあるか確認し、なければ0などを割り当て
        if "PAD_None" in tokenizer.vocab:
            tokenizer.pad_token_id = tokenizer.vocab["PAD_None"]
        else:
            tokenizer.pad_token_id = 0  # フォールバック

    # モデルのconfigにもpad_token_idを渡しておくと安全です
    MODEL_CONFIG.pad_token_id = tokenizer.pad_token_id
    
    # モデル初期化 (Config更新後に再初期化)
    model = GPT2LMHeadModel(MODEL_CONFIG)

    # --- 修正ポイント2: DataCollatorにトークナイザーを渡す ---
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,  # ★ここを None から tokenizer に変更
        mlm=False
    )

    # --- 修正ポイント3: no_cuda警告の解消 ---
    training_args = TrainingArguments(
        output_dir=MODEL_DIR,
        overwrite_output_dir=True,
        num_train_epochs=10,
        per_device_train_batch_size=4, 
        save_steps=500,
        save_total_limit=2,
        logging_steps=100,
        learning_rate=1e-4,
        prediction_loss_only=True,
        remove_unused_columns=False,
        # no_cuda=... ではなく use_cpu を使用します
        use_cpu=not torch.cuda.is_available(), 
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        data_collator=data_collator,
        train_dataset=dataset,
    )

    # --- 3. Train ---
    print("Starting training...")
    trainer.train()
    
    # モデルとトークナイザの保存
    trainer.save_model(MODEL_DIR)
    tokenizer.save(os.path.join(MODEL_DIR, "tokenizer.json"))
    print("Training finished and model saved.")

    # --- 4. Generation (Inference) ---
    print("Generating new music...")
    model.eval()
    
    # 開始トークンの設定 (PADトークン等で埋める)
    # miditokのpad_token_idを取得
    pad_id = tokenizer.pad_token_id
    
    # 開始トークン (BOSがあればそれを使うが、なければPADや特定の開始マーカー)
    # ここでは1つのトークンから始めます
    start_token = [pad_id] 
    input_ids = torch.tensor([start_token], dtype=torch.long)

    # Attention Maskを作成 (1は有効、0は無視)
    attention_mask = torch.ones_like(input_ids)

    if torch.cuda.is_available():
        input_ids = input_ids.cuda()
        attention_mask = attention_mask.cuda()
        model = model.cuda()

    # 生成実行
    generated_ids = model.generate(
        input_ids,
        attention_mask=attention_mask, # ★警告対策: マスクを明示的に渡す
        max_length=512,
        do_sample=True,
        temperature=0.9,
        top_k=50,
        top_p=0.95,
        pad_token_id=pad_id
    )

    # 生成されたID列を取得 (バッチサイズ1なので0番目)
    generated_seq = generated_ids[0].cpu().numpy()

    # ★修正箇所: デコード処理
    # miditok v3では .decode() を明示的に呼ぶのが安全です
    generated_score = tokenizer.decode(generated_seq)
    
    output_path = os.path.join(MODEL_DIR, "generated_multitrack.mid")
    
    # ★修正箇所: symusicの保存メソッドは .dump_midi() です
    generated_score.dump_midi(output_path)
    
    print(f"Generated MIDI saved to: {output_path}")