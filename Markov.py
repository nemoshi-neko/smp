import os
import glob
import random
import pretty_midi
import collections

# 設定
MIDI_FOLDER = "./midi/"      # 読み込むフォルダ
OUTPUT_FILENAME = "01.mid" # 出力ファイル名
GENERATE_LENGTH = 1000        # 生成するノートの数
MARKOV_ORDER = 1             # マルコフ連鎖の次数（現在は1のみ対応: 直前の1音から次を予測）

def load_midi_files(folder_path):
    """指定フォルダ内のMIDIファイルをすべて読み込む"""
    files = glob.glob(os.path.join(folder_path, "*.mid*"))
    all_notes = []
    
    print(f"{len(files)} 個のMIDIファイルが見つかりました。学習を開始します...")

    for f in files:
        try:
            pm = pretty_midi.PrettyMIDI(f)
            # ドラム以外のインストゥルメントからノートを抽出
            for instrument in pm.instruments:
                if not instrument.is_drum:
                    # ノート情報の抽出 (ピッチ, 長さ)
                    # 長さは0.05秒単位で丸めて、状態のヒット率を上げる
                    notes = [
                        (n.pitch, round(n.end - n.start, 2)) 
                        for n in instrument.notes
                    ]
                    all_notes.append(notes)
        except Exception as e:
            print(f"Error reading {f}: {e}")
            
    return all_notes

def build_markov_chain(all_notes_sequences):
    """ノートの連なりからマルコフ連鎖の辞書を作成する"""
    # key: 現在のノート (pitch, duration)
    # value: 次に来る可能性があるノートのリスト [(pitch, duration), ...]
    chain = collections.defaultdict(list)
    
    for sequence in all_notes_sequences:
        for i in range(len(sequence) - 1):
            current_note = sequence[i]
            next_note = sequence[i + 1]
            chain[current_note].append(next_note)
            
    return chain

def generate_music(chain, length=100):
    """マルコフ連鎖辞書をもとに新しいメロディを生成する"""
    if not chain:
        print("エラー: 学習データがありません。midiフォルダを確認してください。")
        return []

    # ランダムな開始地点を選ぶ
    current_note = random.choice(list(chain.keys()))
    generated_sequence = [current_note]
    
    for _ in range(length):
        if current_note in chain:
            # 候補の中からランダムに次を選ぶ（確率的選択）
            next_note = random.choice(chain[current_note])
            generated_sequence.append(next_note)
            current_note = next_note
        else:
            # 次の候補がない場合（曲の終わりなど）、ランダムにリセット
            current_note = random.choice(list(chain.keys()))
            generated_sequence.append(current_note)
            
    return generated_sequence

def save_midi(sequence, filename):
    """生成されたシーケンスをMIDIファイルとして保存する"""
    pm = pretty_midi.PrettyMIDI()
    # ピアノ音色 (Program 0) を作成
    instrument = pretty_midi.Instrument(program=0)
    
    current_time = 0.0
    
    for pitch, duration in sequence:
        # ノートを作成
        note = pretty_midi.Note(
            velocity=100,        # 音の強さ
            pitch=pitch,         # 音程
            start=current_time,  # 開始時間
            end=current_time + duration # 終了時間
        )
        instrument.notes.append(note)
        # 次の音の開始時間を更新（単音メロディとして生成）
        current_time += duration

    pm.instruments.append(instrument)
    pm.write(filename)
    print(f"生成完了: {filename} に保存しました。")

def main():
    # 1. データの読み込み
    if not os.path.exists(MIDI_FOLDER):
        os.makedirs(MIDI_FOLDER)
        print(f"フォルダ {MIDI_FOLDER} を作成しました。中に.midファイルを入れて再実行してください。")
        return

    sequences = load_midi_files(MIDI_FOLDER)
    
    if not sequences:
        print("有効なノートデータが見つかりませんでした。")
        return

    # 2. マルコフ連鎖の構築
    chain = build_markov_chain(sequences)
    print(f"マルコフ連鎖モデル構築完了。ユニークな状態数: {len(chain)}")

    # 3. 新しい曲の生成
    new_melody = generate_music(chain, length=GENERATE_LENGTH)

    # 4. ファイル保存
    save_midi(new_melody, OUTPUT_FILENAME)

    # 3. 新しい曲の生成
    new_melody = generate_music(chain, length=GENERATE_LENGTH)

    # 4. ファイル保存
    save_midi(new_melody, "02.mid")

    # 3. 新しい曲の生成
    new_melody = generate_music(chain, length=GENERATE_LENGTH)

    # 4. ファイル保存
    save_midi(new_melody, "03.mid")

    # 3. 新しい曲の生成
    new_melody = generate_music(chain, length=GENERATE_LENGTH)

    # 4. ファイル保存
    save_midi(new_melody, "04.mid")

    # 3. 新しい曲の生成
    new_melody = generate_music(chain, length=GENERATE_LENGTH)

    # 4. ファイル保存
    save_midi(new_melody, "05.mid")

if __name__ == "__main__":
    main()