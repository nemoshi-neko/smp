import os
import torch
from miditok import REMI
from transformers import GPT2LMHeadModel

# --- Configuration ---
# 学習時にモデルが保存されたディレクトリへのパス
# 例: "./model_output/" または "./model_output/checkpoint-500/"
CHECKPOINT_PATH = "./model_output/" 

# トークナイザの設定ファイル（前回 tokenizer.save() で保存したもの）
TOKENIZER_FILE = os.path.join(CHECKPOINT_PATH, "tokenizer.json")

# 出力ファイル名
OUTPUT_MIDI = "generated_from_ckpt.mid"

# デバイス設定 (GPUがあれば使う)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

def generate_music():
    # 1. トークナイザの読み込み
    # miditok v3系: params引数にjsonパスを渡してロード
    if not os.path.exists(TOKENIZER_FILE):
        raise FileNotFoundError(f"Tokenizer file not found at {TOKENIZER_FILE}")
    
    # tokenizer.json から設定を復元
    tokenizer = REMI(params=TOKENIZER_FILE)
    print("Tokenizer loaded.")

    # 2. 学習済みモデルの読み込み
    # config.json と pytorch_model.bin (または model.safetensors) があるフォルダを指定
    try:
        model = GPT2LMHeadModel.from_pretrained(CHECKPOINT_PATH)
        model.to(device)
        model.eval() # 推論モードへ切り替え
        print("Model loaded from checkpoint.")
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    # 3. 生成の実行
    print("Generating sequence...")
    
    # 生成の「種」となる開始トークンを作成
    # 何も指定しないとエラーになることがあるため、ダミーの開始トークン(BOS)を与えます
    # ここではトークナイザの語彙にある安全なトークンを使用
    start_token = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    input_ids = torch.tensor([[start_token]], dtype=torch.long).to(device)

    # 生成パラメータ（ここを調整すると曲調が変わります）
    generated_ids = model.generate(
        input_ids,
        max_length=1024,        # 曲の長さ（トークン数）
        do_sample=True,        # ランダム性を持たせる（Falseだと毎回同じ曲になる）
        temperature=0.9,       # 1.0より大きくするとカオスに、小さくすると保守的に
        top_k=40,              # 上位k個の候補から選ぶ
        top_p=0.9,             # 累積確率pまでの候補から選ぶ
        repetition_penalty=1.1, # 同じフレーズの繰り返しを抑制する（必要に応じて調整）
        pad_token_id=tokenizer.pad_token_id
    )

    # 4. MIDIへの変換と保存
    # GPU上のテンソルをCPUのNumPy配列に戻す
    generated_seq = generated_ids[0].cpu().numpy()
    
    # トークン列をMIDIオブジェクトに変換
    generated_midi = tokenizer(generated_seq)
    
    # ファイル書き出し
    generated_midi.dump_midi(OUTPUT_MIDI)
    print(f"Successfully saved MIDI to: {OUTPUT_MIDI}")

if __name__ == "__main__":
    generate_music()