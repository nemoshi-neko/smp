
import os
import glob
import random
import argparse
import numpy as np
import pretty_midi
import collections
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
from collections import Counter

# PyTorch and Transformers imports (optional, only for transformer mode)
try:
    import torch
    from torch.utils.data import Dataset, DataLoader
    from miditok import REMI, TokenizerConfig
    from transformers import GPT2Config, GPT2LMHeadModel, Trainer, TrainingArguments, DataCollatorForLanguageModeling
    from tqdm import tqdm
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

# --- Part 1: MIDI Corpus Analyzer (from Analyze.py) ---

@dataclass
class CorpusStats:
    total_files: int = 0
    total_duration_sec: float = 0.0
    total_notes: int = 0
    pitch_range: Tuple[int, int] = (0, 0)
    avg_pitch: float = 0.0
    pitch_class_distribution: np.ndarray = field(default_factory=lambda: np.zeros(12))
    pitch_entropy: float = 0.0
    avg_velocity: float = 0.0
    velocity_std: float = 0.0
    avg_ioi: float = 0.0
    avg_duration: float = 0.0
    notes_per_second: float = 0.0
    top_instruments: List[Tuple[int, int]] = field(default_factory=list)

class MidiCorpusAnalyzer:
    """Analyzes a corpus of MIDI files to extract musical statistics."""
    def __init__(self, directory: str):
        self.directory = directory
        self.midi_files = glob.glob(os.path.join(directory, "**/*.mid*"), recursive=True)
        self._all_pitches: List[int] = []
        self._all_velocities: List[int] = []
        self._all_durations: List[float] = []
        self._all_iois: List[float] = []
        self._instrument_counter = Counter()
        self._total_duration = 0.0
        self._processed_count = 0

    def execute(self) -> Optional[CorpusStats]:
        if not self.midi_files:
            print(f"Warning: No MIDI files found in {self.directory}")
            return None
        print(f"Starting analysis of {len(self.midi_files)} MIDI files...")
        for fpath in self.midi_files:
            try:
                self._process_single_file(fpath)
            except Exception as e:
                print(f"Error processing {os.path.basename(fpath)}: {e}")
        if self._processed_count == 0:
            return None
        return self._compute_statistics()

    def _process_single_file(self, file_path: str):
        try:
            pm = pretty_midi.PrettyMIDI(file_path)
            self._total_duration += pm.get_end_time()
            for inst in pm.instruments:
                self._instrument_counter[inst.program] += 1
                if inst.is_drum or len(inst.notes) < 2:
                    continue
                sorted_notes = sorted(inst.notes, key=lambda x: x.start)
                starts = np.array([n.start for n in sorted_notes])
                self._all_durations.extend([n.end - n.start for n in sorted_notes])
                self._all_velocities.extend([n.velocity for n in sorted_notes])
                self._all_pitches.extend([n.pitch for n in sorted_notes])
                iois = np.diff(starts)
                self._all_iois.extend(iois[iois > 0])
            self._processed_count += 1
        except Exception as e:
            raise e

    def _compute_statistics(self) -> CorpusStats:
        arr_pitches = np.array(self._all_pitches)
        arr_velocities = np.array(self._all_velocities)
        arr_durations = np.array(self._all_durations)
        arr_iois = np.array(self._all_iois)
        stats = CorpusStats(
            total_files=self._processed_count,
            total_duration_sec=self._total_duration,
            total_notes=len(arr_velocities)
        )
        if len(arr_pitches) > 0:
            stats.pitch_range = (int(np.min(arr_pitches)), int(np.max(arr_pitches)))
            stats.avg_pitch = float(np.mean(arr_pitches))
            pitch_classes = arr_pitches % 12
            counts = np.bincount(pitch_classes, minlength=12)
            total_p = np.sum(counts)
            stats.pitch_class_distribution = counts / total_p if total_p > 0 else np.zeros(12)
            p_dist = stats.pitch_class_distribution[stats.pitch_class_distribution > 0]
            stats.pitch_entropy = -np.sum(p_dist * np.log2(p_dist))
        if len(arr_velocities) > 0:
            stats.avg_velocity = float(np.mean(arr_velocities))
            stats.velocity_std = float(np.std(arr_velocities))
        if len(arr_durations) > 0:
            stats.avg_duration = float(np.mean(arr_durations))
        if len(arr_iois) > 0:
            stats.avg_ioi = float(np.mean(arr_iois))
        if self._total_duration > 0:
            stats.notes_per_second = stats.total_notes / self._total_duration
        stats.top_instruments = self._instrument_counter.most_common(5)
        return stats

    def print_report(self, stats: CorpusStats):
        if not stats:
            print("No stats to report.")
            return
        print("\n" + "="*40 + "\n MIDI CORPUS ANALYSIS REPORT\n" + "="*40)
        print(f"Processed Files : {stats.total_files}")
        print(f"Total Duration  : {stats.total_duration_sec/60:.2f} min")
        print(f"Total Notes     : {stats.total_notes}")
        print(f"Density         : {stats.notes_per_second:.2f} notes/sec")
        print("-" * 40 + "\n [PITCH STATISTICS (Non-Drum)]")
        print(f" Range          : MIDI {stats.pitch_range[0]} - {stats.pitch_range[1]}")
        print(f" Average Pitch  : {stats.avg_pitch:.2f} ({pretty_midi.note_number_to_name(int(stats.avg_pitch))})")
        print(f" PC Entropy     : {stats.pitch_entropy:.4f} bits")
        print(" Pitch Class Distribution:")
        pcs = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
        max_bar, max_val = 20, np.max(stats.pitch_class_distribution)
        for i, pc in enumerate(pcs):
            val = stats.pitch_class_distribution[i]
            bar_len = int((val / max_val) * max_bar) if max_val > 0 else 0
            print(f"   {pc:<3}: {'#'*bar_len:<20} ({val*100:.1f}%)")
        print("-" * 40 + "\n [RHYTHM & DYNAMICS]")
        print(f" Avg Velocity   : {stats.avg_velocity:.2f} (std: {stats.velocity_std:.2f})")
        print(f" Avg Note Dur   : {stats.avg_duration:.3f} sec")
        print(f" Avg IOI        : {stats.avg_ioi:.3f} sec")
        print("-" * 40 + "\n [TOP 5 INSTRUMENTS (General MIDI)]")
        for prog, count in stats.top_instruments:
            name = pretty_midi.program_to_instrument_name(prog) if prog in range(128) else f"Program {prog}"
            print(f"   {name:<25} : {count} tracks")
        print("="*40 + "\n")

# --- Part 2: Simple Markov Chain Generator (from Markov.py) ---

class MarkovGenerator:
    """Generates a simple monophonic melody using a Markov chain."""
    def __init__(self, midi_folder: str):
        self.midi_folder = midi_folder
        self.chain = collections.defaultdict(list)

    def train(self):
        files = glob.glob(os.path.join(self.midi_folder, "*.mid*"))
        print(f"Found {len(files)} MIDI files for Markov chain training.")
        all_notes_sequences = []
        for f in files:
            try:
                pm = pretty_midi.PrettyMIDI(f)
                for instrument in pm.instruments:
                    if not instrument.is_drum:
                        notes = [(n.pitch, round(n.end - n.start, 2)) for n in instrument.notes]
                        if notes:
                            all_notes_sequences.append(notes)
            except Exception as e:
                print(f"Error reading {f}: {e}")
        
        for sequence in all_notes_sequences:
            for i in range(len(sequence) - 1):
                self.chain[sequence[i]].append(sequence[i+1])
        print(f"Markov chain model built. Unique states: {len(self.chain)}")

    def generate(self, output_filename: str, length: int = 500):
        if not self.chain:
            print("Error: The model has not been trained. Run training first.")
            return
        
        current_note = random.choice(list(self.chain.keys()))
        generated_sequence = [current_note]
        
        for _ in range(length - 1):
            if current_note in self.chain:
                current_note = random.choice(self.chain[current_note])
                generated_sequence.append(current_note)
            else:
                current_note = random.choice(list(self.chain.keys()))
        
        self.save_midi(generated_sequence, output_filename)

    def save_midi(self, sequence: List[Tuple[int, float]], filename: str):
        pm = pretty_midi.PrettyMIDI()
        instrument = pretty_midi.Instrument(program=0)
        current_time = 0.0
        for pitch, duration in sequence:
            if duration <= 0: continue # Skip invalid notes
            note = pretty_midi.Note(velocity=100, pitch=pitch, start=current_time, end=current_time + duration)
            instrument.notes.append(note)
            current_time += duration
        pm.instruments.append(instrument)
        pm.write(filename)
        print(f"Generated melody saved to: {filename}")

# --- Part 3: Transformer-based Generator (from mtMarkov.py and remtMarkov.py) ---

if TORCH_AVAILABLE:
    class MidiDataset(Dataset):
        def __init__(self, token_sequences, seq_length=1024):
            self.examples = []
            for seq in token_sequences:
                for i in range(0, len(seq) - seq_length, seq_length):
                    self.examples.append(seq[i : i + seq_length])
        def __len__(self): return len(self.examples)
        def __getitem__(self, item): return self.examples[item]

    class TransformerGenerator:
        """Trains a GPT-2 model on MIDI data and generates new multi-track music."""
        def __init__(self, midi_dir: str, model_dir: str):
            self.midi_dir = midi_dir
            self.model_dir = model_dir
            os.makedirs(self.model_dir, exist_ok=True)
            
            # Tokenizer Config
            self.tokenizer_config = TokenizerConfig(
                num_velocities=16, use_chords=True, use_programs=True,
                use_tempos=True, nb_tempos=16, pitch_range=(21, 109)
            )
            self.tokenizer = REMI(self.tokenizer_config)

            # Model Config
            self.model_config = GPT2Config(
                vocab_size=30000, n_positions=1024, n_ctx=1024,
                n_embd=512, n_layer=6, n_head=8
            )

        def train(self, epochs=10, batch_size=4, lr=1e-4):
            midi_paths = glob.glob(os.path.join(self.midi_dir, "**/*.mid*"), recursive=True)
            if not midi_paths:
                print("Error: No MIDI files found for training.")
                return

            print("Tokenizing MIDI files for transformer training...")
            input_ids = []
            for path in tqdm(midi_paths):
                try:
                    tokens = self.tokenizer(str(path))
                    ids = tokens[0].ids if hasattr(tokens[0], 'ids') else tokens
                    if len(ids) > 50:
                        input_ids.append(torch.tensor(ids, dtype=torch.long))
                except Exception as e:
                    print(f"Skipped {path}: {e}")
            
            self.model_config.vocab_size = len(self.tokenizer)
            print(f"Tokenizer vocab size: {self.model_config.vocab_size}")

            dataset = MidiDataset(input_ids, seq_length=self.model_config.n_positions)
            print(f"Created {len(dataset)} training sequences.")

            if not hasattr(self.tokenizer, "pad_token_id") or self.tokenizer.pad_token_id is None:
                self.tokenizer.pad_token_id = self.tokenizer.vocab.get("PAD_None", 0)
            
            self.model_config.pad_token_id = self.tokenizer.pad_token_id
            model = GPT2LMHeadModel(self.model_config)

            data_collator = DataCollatorForLanguageModeling(tokenizer=self.tokenizer, mlm=False)
            
            training_args = TrainingArguments(
                output_dir=self.model_dir, overwrite_output_dir=True,
                num_train_epochs=epochs, per_device_train_batch_size=batch_size,
                save_steps=500, save_total_limit=2, logging_steps=100,
                learning_rate=lr, prediction_loss_only=True, remove_unused_columns=False,
                use_cpu=not torch.cuda.is_available(),
            )

            trainer = Trainer(
                model=model, args=training_args,
                data_collator=data_collator, train_dataset=dataset,
            )

            print("Starting transformer model training...")
            trainer.train()
            trainer.save_model(self.model_dir)
            self.tokenizer.save(os.path.join(self.model_dir, "tokenizer.json"))
            print("Training finished and model saved.")

        def generate(self, output_filename: str, total_tokens=4000, temperature=0.9, top_k=40, top_p=0.9):
            """Generates a long sequence of music using iterative generation (sliding window)."""
            tokenizer_file = os.path.join(self.model_dir, "tokenizer.json")
            if not os.path.exists(tokenizer_file):
                print(f"Error: Tokenizer file not found at {tokenizer_file}. Please train a model first.")
                return

            tokenizer = REMI(params=tokenizer_file)
            device = "cuda" if torch.cuda.is_available() else "cpu"
            
            try:
                model = GPT2LMHeadModel.from_pretrained(self.model_dir)
                model.to(device)
                model.eval()
            except Exception as e:
                print(f"Error loading model from {self.model_dir}: {e}")
                return

            context_length = model.config.n_positions
            # Use a sliding window of half the context length
            window_overlap = context_length // 2

            start_token = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
            generated_ids = torch.tensor([[start_token]], dtype=torch.long).to(device)
            
            print(f"Starting iterative generation for approximately {total_tokens} tokens...")
            pbar = tqdm(total=total_tokens, bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]')

            # 1. Initial generation to fill the first context window
            initial_chunk = model.generate(
                generated_ids,
                max_length=min(total_tokens, context_length),
                do_sample=True,
                temperature=temperature, top_k=top_k, top_p=top_p,
                repetition_penalty=1.1,
                pad_token_id=tokenizer.pad_token_id
            )
            generated_ids = initial_chunk
            pbar.update(generated_ids.shape[1])

            # 2. Iterative generation using a sliding window
            while generated_ids.shape[1] < total_tokens:
                # Take the last part of the sequence as the new prompt
                prompt = generated_ids[:, -window_overlap:]
                
                # Calculate max_length for the next chunk to avoid overshooting the total_tokens
                remaining_tokens = total_tokens - generated_ids.shape[1]
                tokens_to_generate_in_chunk = min(context_length - window_overlap, remaining_tokens)
                
                if tokens_to_generate_in_chunk <= 0:
                    break

                next_chunk = model.generate(
                    prompt,
                    max_length=window_overlap + tokens_to_generate_in_chunk, # Generate just enough new tokens
                    do_sample=True,
                    temperature=temperature, top_k=top_k, top_p=top_p,
                    repetition_penalty=1.1,
                    pad_token_id=tokenizer.pad_token_id
                )
                
                # Append only the newly generated part, excluding the overlap
                new_tokens = next_chunk[:, window_overlap:]
                if new_tokens.shape[1] == 0: # Break if generation stalls
                    print("\nWarning: Generation stalled. Finishing with current tokens.")
                    break
                generated_ids = torch.cat([generated_ids, new_tokens], dim=1)
                
                pbar.update(new_tokens.shape[1])
            
            pbar.close()
            print(f"\nGenerated a total of {generated_ids.shape[1]} tokens.")

            # Trim to the desired length just in case of minor overshoot
            generated_seq = generated_ids[0, :total_tokens].cpu().numpy()
            
            print("Converting tokens to MIDI...")
            generated_midi = tokenizer(generated_seq)
            generated_midi.dump_midi(output_filename)
            print(f"Generated long multi-track MIDI saved to: {output_filename}")

# --- Main Execution Logic ---

def main():
    parser = argparse.ArgumentParser(description="MIDI Analysis and Generation Tool")
    parser.add_argument("mode", choices=["analyze", "train-markov", "train-transformer", "generate"], 
                        help="The operation to perform.")
    parser.add_argument("--midi_dir", default="./midi/", help="Directory containing MIDI files.")
    parser.add_argument("--model_dir", default="./model_output/", help="Directory to save/load transformer models.")
    parser.add_argument("--output", default="output.mid", help="Output MIDI file name.")
    parser.add_argument("--length", type=int, default=4000, help="Length of the generated sequence (notes for markov, tokens for transformer).")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs for transformer.")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size for transformer training.")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate for transformer training.")

    args = parser.parse_args()

    midi_output_dir = "./midi_output/"
    os.makedirs(midi_output_dir, exist_ok=True)

    # Ensure midi directory exists
    if not os.path.exists(args.midi_dir):
        os.makedirs(args.midi_dir)
        print(f"Created directory: {args.midi_dir}. Please add MIDI files to it.")
        return

    if args.mode == "analyze":
        analyzer = MidiCorpusAnalyzer(args.midi_dir)
        stats = analyzer.execute()
        analyzer.print_report(stats)

    elif args.mode == "train-markov":
        # Simple Markov chain does not save a model, it just trains and generates
        generator = MarkovGenerator(args.midi_dir)
        generator.train()
        if generator.chain:
             for i in range(5):
                output_file = os.path.join(midi_output_dir, f"markov_output_{i+1}.mid")
                print(f"--- Generating sample {i+1} ---")
                generator.generate(output_file, length=args.length)
        else:
            print("Could not generate music as the model is empty.")

    elif args.mode == "train-transformer":
        if not TORCH_AVAILABLE:
            print("Error: PyTorch and Transformers are not installed. Please install them to use this feature.")
            print("pip install torch miditok transformers tqdm")
            return
        generator = TransformerGenerator(args.midi_dir, args.model_dir)
        generator.train(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)

    elif args.mode == "generate":
        if not TORCH_AVAILABLE:
            print("Error: PyTorch and Transformers are not installed. Please install them to use this feature.")
            return
        
        # If output is just a filename, place it in the midi_output directory
        if not os.path.dirname(args.output):
            output_path = os.path.join(midi_output_dir, args.output)
        else:
            output_path = args.output
            # Ensure the directory exists if a full path is provided
            os.makedirs(os.path.dirname(output_path), exist_ok=True)

        generator = TransformerGenerator(args.midi_dir, args.model_dir)
        # The 'length' argument now specifies the total number of tokens for iterative generation.
        generator.generate(output_path, total_tokens=args.length)

if __name__ == "__main__":
    main()
