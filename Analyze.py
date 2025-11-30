import os
import glob
import numpy as np
import pretty_midi
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
from collections import Counter

# 解析結果を格納するデータクラス
@dataclass
class CorpusStats:
    total_files: int = 0
    total_duration_sec: float = 0.0
    total_notes: int = 0
    
    # Pitch Statistics (Non-Drum)
    pitch_range: Tuple[int, int] = (0, 0)
    avg_pitch: float = 0.0
    pitch_class_distribution: np.ndarray = field(default_factory=lambda: np.zeros(12))
    pitch_entropy: float = 0.0
    
    # Rhythm & Velocity
    avg_velocity: float = 0.0
    velocity_std: float = 0.0
    avg_ioi: float = 0.0  # Inter-Onset Interval
    avg_duration: float = 0.0
    notes_per_second: float = 0.0
    
    # Instrument
    top_instruments: List[Tuple[int, int]] = field(default_factory=list)

class MidiCorpusAnalyzer:
    """
    指定されたディレクトリ内のMIDIファイルを一括解析し、
    音楽的特徴の統計分布を算出するクラス。
    """
    def __init__(self, directory: str = "./midi/"):
        self.directory = directory
        self.midi_files = glob.glob(os.path.join(directory, "**/*.mid*"), recursive=True)
        
        # Raw data containers for numpy processing
        self._all_pitches: List[int] = []
        self._all_velocities: List[int] = []
        self._all_durations: List[float] = []
        self._all_iois: List[float] = [] # Inter-Onset Intervals
        self._instrument_counter = Counter()
        self._total_duration = 0.0
        self._processed_count = 0

    def execute(self) -> Optional[CorpusStats]:
        """解析を実行し、統計データを返します。"""
        if not self.midi_files:
            print(f"Warning: No MIDI files found in {self.directory}")
            return None

        print(f"Starting analysis of {len(self.midi_files)} MIDI files in '{self.directory}'...")

        for fpath in self.midi_files:
            try:
                self._process_single_file(fpath)
            except Exception as e:
                print(f"Error processing {os.path.basename(fpath)}: {e}")

        if self._processed_count == 0:
            return None

        return self._compute_statistics()

    def _process_single_file(self, file_path: str):
        """単一ファイルのデータを抽出して内部バッファに蓄積"""
        try:
            pm = pretty_midi.PrettyMIDI(file_path)
            self._total_duration += pm.get_end_time()
            
            # Note onset extraction for global IOI
            # トラックごとの解析ではなく、楽曲全体としての密度を見るためにフラット化も検討できるが、
            # ここでは楽器ごとのフレーズ感を重視して楽器単位で処理する
            
            for inst in pm.instruments:
                self._instrument_counter[inst.program] += 1
                
                # ドラムはピッチ統計から除外（リズム統計には含めるか議論の余地があるが、今回はPitchのみ除外）
                is_drum = inst.is_drum

                if len(inst.notes) < 2:
                    continue

                # ノートごとの処理
                sorted_notes = sorted(inst.notes, key=lambda x: x.start)
                starts = np.array([n.start for n in sorted_notes])
                durations = np.array([n.end - n.start for n in sorted_notes])
                velocities = np.array([n.velocity for n in sorted_notes])
                pitches = np.array([n.pitch for n in sorted_notes])

                # 統計用リストに追加
                self._all_durations.extend(durations)
                self._all_velocities.extend(velocities)
                
                if not is_drum:
                    self._all_pitches.extend(pitches)

                # IOI (Inter-Onset Interval) の計算
                # ノート間の発音タイミングの差分。リズムの「詰まり具合」を表す
                iois = np.diff(starts)
                # 異常に長い休符（無音区間）は統計を歪めるため、一定閾値(例: 4秒=1小節@60BPM以上)でカットすることも可能だが
                # ここではRawデータを採用する
                self._all_iois.extend(iois[iois > 0]) # 同時発音(0)は除外してリズム間隔を見る

            self._processed_count += 1
            
        except Exception as e:
            raise e

    def _compute_statistics(self) -> CorpusStats:
        """蓄積されたRawデータからNumpyを使用して統計量を算出"""
        
        # Convert to numpy arrays
        arr_pitches = np.array(self._all_pitches)
        arr_velocities = np.array(self._all_velocities)
        arr_durations = np.array(self._all_durations)
        arr_iois = np.array(self._all_iois)

        stats = CorpusStats()
        stats.total_files = self._processed_count
        stats.total_duration_sec = self._total_duration
        stats.total_notes = len(arr_velocities)

        # Pitch Statistics
        if len(arr_pitches) > 0:
            stats.pitch_range = (int(np.min(arr_pitches)), int(np.max(arr_pitches)))
            stats.avg_pitch = float(np.mean(arr_pitches))
            
            # Pitch Class Distribution (Chroma calculation)
            # 0=C, 1=C#, ... 11=B
            pitch_classes = arr_pitches % 12
            counts = np.bincount(pitch_classes, minlength=12)
            total_p = np.sum(counts)
            stats.pitch_class_distribution = counts / total_p if total_p > 0 else np.zeros(12)

            # Entropy Calculation (Information Entropy)
            # 調性の曖昧さを測る: エントロピーが高いほど半音階的/無調的、低いほどダイアトニック/調的
            p_dist = stats.pitch_class_distribution
            p_dist = p_dist[p_dist > 0] # 0除算回避
            stats.pitch_entropy = -np.sum(p_dist * np.log2(p_dist))

        # Rhythm & Velocity Statistics
        if len(arr_velocities) > 0:
            stats.avg_velocity = float(np.mean(arr_velocities))
            stats.velocity_std = float(np.std(arr_velocities))
        
        if len(arr_durations) > 0:
            stats.avg_duration = float(np.mean(arr_durations))
        
        if len(arr_iois) > 0:
            stats.avg_ioi = float(np.mean(arr_iois))

        # Global Density
        if self._total_duration > 0:
            stats.notes_per_second = stats.total_notes / self._total_duration

        # Top Instruments
        stats.top_instruments = self._instrument_counter.most_common(5)

        return stats

    def print_report(self, stats: CorpusStats):
        """解析結果をフォーマットして出力"""
        if not stats:
            print("No stats to report.")
            return

        print("\n" + "="*40)
        print(f" MIDI CORPUS ANALYSIS REPORT")
        print("="*40)
        print(f"Processed Files : {stats.total_files}")
        print(f"Total Duration  : {stats.total_duration_sec/60:.2f} min")
        print(f"Total Notes     : {stats.total_notes}")
        print(f"Density         : {stats.notes_per_second:.2f} notes/sec")
        
        print("-" * 40)
        print(" [PITCH STATISTICS (Non-Drum)]")
        print(f" Range          : MIDI {stats.pitch_range[0]} - {stats.pitch_range[1]}")
        print(f" Average Pitch  : {stats.avg_pitch:.2f} ({pretty_midi.note_number_to_name(int(stats.avg_pitch))})")
        print(f" PC Entropy     : {stats.pitch_entropy:.4f} bits")
        print(" Pitch Class Distribution:")
        pcs = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
        # 簡易的なアスキーグラフ表示
        max_bar = 20
        max_val = np.max(stats.pitch_class_distribution)
        for i, pc in enumerate(pcs):
            val = stats.pitch_class_distribution[i]
            bar_len = int((val / max_val) * max_bar) if max_val > 0 else 0
            print(f"   {pc:<3}: {'#'*bar_len:<20} ({val*100:.1f}%)")

        print("-" * 40)
        print(" [RHYTHM & DYNAMICS]")
        print(f" Avg Velocity   : {stats.avg_velocity:.2f} (std: {stats.velocity_std:.2f})")
        print(f" Avg Note Dur   : {stats.avg_duration:.3f} sec")
        print(f" Avg IOI        : {stats.avg_ioi:.3f} sec (avg interval between notes)")

        print("-" * 40)
        print(" [TOP 5 INSTRUMENTS (General MIDI)]")
        for prog, count in stats.top_instruments:
            try:
                name = pretty_midi.program_to_instrument_name(prog)
            except:
                name = f"Program {prog}"
            print(f"   {name:<25} : {count} tracks")
        print("="*40 + "\n")

# --- Main Execution Block ---
if __name__ == "__main__":
    # ユーザー指定のパスがあれば変更してください
    TARGET_DIR = "./midi/"
    
    # ディレクトリの存在確認
    if not os.path.exists(TARGET_DIR):
        print(f"Error: Directory '{TARGET_DIR}' does not exist.")
        # テスト用に現在のディレクトリで実行する場合はコメントアウトを外す
        # TARGET_DIR = "." 
    else:
        analyzer = MidiCorpusAnalyzer(TARGET_DIR)
        stats = analyzer.execute()
        analyzer.print_report(stats)